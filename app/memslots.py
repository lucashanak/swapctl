"""Per-model GPU memory and live session slots for the dashboard.

GPU memory per model comes from the amdgpu fdinfo of the server process (found
via the listening port of the model's proxy URL); process RSS is the fallback.
Slots come from the llama-server compatible GET /slots, proxied by llama-swap.
Every upstream call is short-timeout and concurrent so a busy model cannot
stall the dashboard.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .config import settings

UPSTREAM_TIMEOUT_S = 1.0
_MIB = 1024 * 1024
_UNITS = {"": 1, "b": 1, "kib": 1024, "mib": _MIB, "gib": 1024 ** 3}
_FDINFO_RE = re.compile(r"^drm-(total|memory)-(gtt|vram):\s*(\d+)\s*([A-Za-z]*)\s*$")


def parse_fdinfo(texts: list[str]) -> int | None:
    """Sum amdgpu GTT+VRAM bytes over fdinfo texts, one count per drm-client-id.

    `drm-total-*` (newer kernels) wins over the older `drm-memory-*` of the same
    pool. None when no text carries any amdgpu memory line."""
    clients: dict[str, int] = {}
    found = False
    for idx, text in enumerate(texts):
        if "drm-driver:" in text and "amdgpu" not in text:
            continue
        client = f"anon{idx}"
        vals: dict[tuple[str, str], int] = {}
        for line in text.splitlines():
            if line.startswith("drm-client-id:"):
                client = line.split(":", 1)[1].strip()
                continue
            m = _FDINFO_RE.match(line.strip())
            if m:
                vals[(m.group(1), m.group(2))] = int(m.group(3)) * _UNITS.get(m.group(4).lower(), 1)
        if not vals:
            continue
        found = True
        total = 0
        for pool in ("gtt", "vram"):
            total += vals.get(("total", pool), vals.get(("memory", pool), 0))
        clients[client] = max(clients.get(client, 0), total)
    return sum(clients.values()) if found else None


def parse_slots(data: object) -> list[dict]:
    """Normalise a /slots array to the fields the dashboard shows."""
    if not isinstance(data, list):
        return []
    out = []
    for s in data:
        if not isinstance(s, dict):
            continue
        nt = s.get("next_token")
        if isinstance(nt, list):
            nt = nt[0] if nt else {}
        nt = nt if isinstance(nt, dict) else {}
        out.append({
            "id": s.get("id"),
            "busy": bool(s.get("is_processing")),
            "n_ctx": s.get("n_ctx"),
            "prompt": s.get("n_prompt_tokens"),
            "cached": s.get("n_prompt_tokens_cache"),
            "processed": s.get("n_prompt_tokens_processed"),
            "decoded": nt.get("n_decoded"),
            "remain": nt.get("n_remain"),
            "speculative": s.get("speculative"),
        })
    return out


def _listen_inodes(port: int) -> set[str]:
    want = f":{port:04X}"
    inodes: set[str] = set()
    for name in ("tcp", "tcp6"):
        try:
            lines = Path(f"/proc/net/{name}").read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            f = line.split()
            if len(f) > 9 and f[3] == "0A" and f[1].upper().endswith(want):
                inodes.add(f[9])
    return inodes


def pid_for_port(port: int) -> int | None:
    """PID owning the TCP listener on `port` (scans /proc/*/fd socket inodes)."""
    inodes = _listen_inodes(port)
    if not inodes:
        return None
    targets = {f"socket:[{i}]" for i in inodes}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            for fd in (proc / "fd").iterdir():
                try:
                    if str(fd.readlink()) in targets:
                        return int(proc.name)
                except OSError:
                    continue
        except OSError:
            continue
    return None


def process_memory(pid: int) -> tuple[int | None, str]:
    """(bytes, source): amdgpu fdinfo when readable, else RSS, else (None, "")."""
    texts = []
    try:
        for fd in (Path("/proc") / str(pid) / "fdinfo").iterdir():
            try:
                t = fd.read_text()
            except OSError:
                continue
            if "drm-" in t:
                texts.append(t)
    except OSError:
        pass
    gpu = parse_fdinfo(texts)
    if gpu is not None:
        return gpu, "fdinfo"
    try:
        for line in (Path("/proc") / str(pid) / "status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024, "rss"
    except (OSError, ValueError, IndexError):
        pass
    return None, ""


def _kind(cmd: str) -> str:
    if "flm serve" in cmd:
        return "npu"
    if "gufo" in cmd or "llama-server" in cmd:
        return "slots"
    return "other"


def _memory_for(proxy: str) -> tuple[int | None, str]:
    port = urlparse(proxy or "").port
    pid = pid_for_port(port) if port else None
    return process_memory(pid) if pid else (None, "")


async def _slots_for(client: httpx.AsyncClient, model_id: str) -> list[dict]:
    url = f"{settings.swap_endpoint.rstrip('/')}/upstream/{model_id}/slots"
    try:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        return parse_slots(resp.json())
    except (httpx.HTTPError, ValueError):
        return []


async def _no_slots() -> list[dict]:
    return []


def aggregate(total_mb: int | None, used_mb: int | None, models: list[dict]) -> dict:
    """Bar segments: GPU-attributed models, remainder as other, then free."""
    attributed = sum(m["mem_mb"] for m in models if m["source"] == "fdinfo")
    used = used_mb or 0
    return {
        "total_mb": total_mb,
        "used_mb": used_mb,
        "other_mb": max(used - attributed, 0),
        "free_mb": max((total_mb or 0) - max(used, attributed), 0),
    }


def fit_preview(free_mb: int | None, running: set[str]) -> list[dict]:
    """Estimated footprint (registry weights + KV reserve) of not-loaded models."""
    try:
        from . import swap_config
        sizes = swap_config._model_sizes()
    except Exception:
        return []
    out = [{"model_id": mid, "est_mb": b // _MIB,
            "fits": free_mb is not None and b // _MIB <= free_mb}
           for mid, b in sizes.items() if mid not in running]
    return sorted(out, key=lambda x: x["est_mb"])


async def collect() -> dict:
    from . import system

    gpu = await asyncio.to_thread(system.gpu_memory_mb)
    base = settings.swap_endpoint.rstrip("/")
    async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT_S) as client:
        try:
            resp = await client.get(f"{base}/running")
            items = resp.json().get("running", [])
            running = [r for r in items if isinstance(r, dict)
                       and isinstance(r.get("model"), str) and r.get("state") in (None, "ready")]
        except (httpx.HTTPError, ValueError, AttributeError):
            running = []
        mems, slots = await asyncio.gather(
            asyncio.gather(*(asyncio.to_thread(_memory_for, r.get("proxy") or "") for r in running)),
            asyncio.gather(*(_slots_for(client, r["model"]) if _kind(r.get("cmd") or "") == "slots"
                             else _no_slots() for r in running)),
        )
    models = [{
        "model_id": r["model"],
        "kind": _kind(r.get("cmd") or ""),
        "mem_mb": (mem or 0) // _MIB,
        "source": source,
        "slots": sl,
    } for r, (mem, source), sl in zip(running, mems, slots)]
    out = aggregate(gpu[1] if gpu else None, gpu[0] if gpu else None, models)
    out["models"] = models
    out["fit"] = await asyncio.to_thread(
        fit_preview, out["free_mb"], {m["model_id"] for m in models})
    return out
