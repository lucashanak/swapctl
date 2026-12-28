"""Per-model GPU memory and live session slots for the dashboard.

GPU memory per model comes from the amdgpu fdinfo of the server process (found
via the listening port of the model's proxy URL), split per card by drm-pdev:
on the iGPU VRAM and GTT are the same shared pool, on a discrete card only VRAM
is the card's own and its GTT is pinned host RAM. Process RSS is shown beside
it (it holds mmapped tables such as n-gram files). Slots come from the
llama-server compatible GET /slots and the request counters from GET /metrics,
both proxied by llama-swap. Every upstream call is short-timeout and concurrent
so a busy model cannot stall the dashboard.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx

from . import log_live
from .config import settings

UPSTREAM_TIMEOUT_S = 1.0
_MIB = 1024 * 1024
_UNITS = {"": 1, "b": 1, "kib": 1024, "mib": _MIB, "gib": 1024 ** 3}
_FDINFO_RE = re.compile(r"^drm-(total|memory|shared)-(gtt|vram):\s*(\d+)\s*([A-Za-z]*)\s*$")


def parse_fdinfo_devices(texts: list[str]) -> dict[str, dict[str, int]]:
    """amdgpu fdinfo texts -> {pdev: {"vram": bytes, "gtt": bytes}}, one count
    per drm-client-id. `drm-total-*` (newer kernels) wins over the older
    `drm-memory-*` of the same pool. Texts without a pdev go under "?"."""
    clients: dict[str, tuple[str, dict[str, int]]] = {}
    for idx, text in enumerate(texts):
        if "drm-driver:" in text and "amdgpu" not in text:
            continue
        client, pdev = f"anon{idx}", "?"
        vals: dict[tuple[str, str], int] = {}
        for line in text.splitlines():
            if line.startswith("drm-client-id:"):
                client = line.split(":", 1)[1].strip()
                continue
            if line.startswith("drm-pdev:"):
                pdev = line.split(":", 1)[1].strip()
                continue
            m = _FDINFO_RE.match(line.strip())
            if m:
                vals[(m.group(1), m.group(2))] = int(m.group(3)) * _UNITS.get(m.group(4).lower(), 1)
        if not vals:
            continue
        pools = {pool: vals.get(("total", pool), vals.get(("memory", pool), 0)) for pool in ("gtt", "vram")}
        size = sum(pools.values())
        if vals.get(("shared", "gtt")):
            pools["shared_gtt"] = vals[("shared", "gtt")]
        prev = clients.get(client)
        if prev is None or size > prev[1]["vram"] + prev[1]["gtt"]:
            clients[client] = (pdev, pools)
    out: dict[str, dict[str, int]] = {}
    for pdev, pools in clients.values():
        dev = out.setdefault(pdev, {"vram": 0, "gtt": 0})
        dev["vram"] += pools["vram"]
        dev["gtt"] += pools["gtt"]
        if "shared_gtt" in pools:
            dev["shared_gtt"] = dev.get("shared_gtt", 0) + pools["shared_gtt"]
    return out


def parse_fdinfo(texts: list[str]) -> int | None:
    """Total amdgpu GTT+VRAM bytes over every card, None without any."""
    devs = parse_fdinfo_devices(texts)
    return sum(d["vram"] + d["gtt"] for d in devs.values()) if devs else None


_METRIC_KEYS = {
    # gufo / llama-server
    "llamacpp:requests_processing": "running",
    "llamacpp:requests_deferred": "queued",
    "llamacpp:kv_cache_usage_ratio": "kv_ratio",
    "llamacpp:tokens_predicted_total": "decoded_total",
    "llamacpp:prompt_tokens_total": "prompt_total",
    # Crimson (AMD-Engine): pending is queued + running
    "amd_engine_requests_pending": "pending",
    "amd_engine_tokens_predicted_total": "decoded_total",
    "amd_engine_prompt_tokens_total": "prompt_total",
}


def parse_metrics(text: str) -> dict[str, float]:
    """The few Prometheus samples the dashboard shows, under neutral names."""
    out: dict[str, float] = {}
    for line in (text or "").splitlines():
        if not line or line[0] == "#" or "{" in line:
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0] in _METRIC_KEYS:
            try:
                out[_METRIC_KEYS[parts[0]]] = float(parts[1])
            except ValueError:
                continue
    return out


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
            # the xtx engine has no /metrics: phase, tokens in the slot, queue
            "phase": s.get("state") if isinstance(s.get("state"), str) else None,
            "used": s.get("n_ctx_used"),
            "queued": s.get("n_queued"),
            "rate": round(s["tg_tps"]) if isinstance(s.get("tg_tps"), (int, float)) and s["tg_tps"] > 0
                    and s.get("is_processing") else None,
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


def _rss_bytes(pid: int) -> int | None:
    try:
        for line in (Path("/proc") / str(pid) / "status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def process_devices(pid: int) -> tuple[dict[str, dict[str, int]], int | None]:
    """({pdev: {"vram", "gtt"}}, RSS bytes) of one server process."""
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
    return parse_fdinfo_devices(texts), _rss_bytes(pid)


def process_memory(pid: int) -> tuple[int | None, str]:
    """(bytes, source): amdgpu fdinfo total when readable, else RSS, else (None, "")."""
    devs, rss = process_devices(pid)
    if devs:
        return sum(d["vram"] + d["gtt"] for d in devs.values()), "fdinfo"
    if rss is not None:
        return rss, "rss"
    return None, ""


def _kind(cmd: str) -> str:
    if "flm serve" in cmd:
        return "npu"
    if "/opt/crucible" in cmd:
        return "crucible"
    # "/opt/xtx/" and not "xtx": every discrete-card command goes through xtx-ram-gate
    if "gufo" in cmd or "llama-server" in cmd or "crimson-server" in cmd or "/opt/xtx/" in cmd:
        return "slots"
    return "other"


def _memory_for(proxy: str) -> tuple[dict[str, dict[str, int]], int | None]:
    port = urlparse(proxy or "").port
    pid = pid_for_port(port) if port else None
    return process_devices(pid) if pid else ({}, None)


async def _slots_for(client: httpx.AsyncClient, model_id: str, base: str | None = None) -> list[dict]:
    url = f"{(base or settings.swap_endpoint).rstrip('/')}/upstream/{model_id}/slots"
    try:
        resp = await client.get(url)
        if resp.status_code != 200:
            return []
        return parse_slots(resp.json())
    except (httpx.HTTPError, ValueError):
        return []


async def _metrics_for(client: httpx.AsyncClient, model_id: str, base: str | None = None) -> dict[str, float]:
    url = f"{(base or settings.swap_endpoint).rstrip('/')}/upstream/{model_id}/metrics"
    try:
        resp = await client.get(url)
        return parse_metrics(resp.text) if resp.status_code == 200 else {}
    except httpx.HTTPError:
        return {}


async def _no_slots() -> list[dict]:
    return []


async def _nothing() -> None:
    return None


async def _no_metrics() -> dict[str, float]:
    return {}


def device_usage(devs: dict[str, dict[str, int]], cards: list[dict]) -> tuple[dict[str, int], int]:
    """({pci: bytes charged to that card's pool}, pinned host bytes). The iGPU's
    VRAM and GTT are one shared pool; a discrete card's GTT is host memory."""
    integrated = {c["pci"]: c["integrated"] for c in cards}
    on_card: dict[str, int] = {}
    host = 0
    for pdev, pools in devs.items():
        if integrated.get(pdev, True):
            on_card[pdev] = on_card.get(pdev, 0) + pools["vram"] + pools["gtt"]
        else:
            on_card[pdev] = on_card.get(pdev, 0) + pools["vram"]
            host += pools["gtt"]
    return on_card, host


def dgpu_pinned_seen_by_igpu(devs: dict[str, dict[str, int]], cards: list[dict]) -> int:
    """Bytes of host RAM a discrete-card server pinned (HIP), which the kernel lists
    as shared GTT under BOTH cards. It is not memory the iGPU works with."""
    integrated = {c["pci"]: c["integrated"] for c in cards}
    ig = sum(p.get("shared_gtt", 0) for d, p in devs.items() if integrated.get(d, True))
    dg = sum(p.get("shared_gtt", 0) for d, p in devs.items() if not integrated.get(d, True))
    return min(ig, dg)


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


def fit_preview(free_mb: int | None, running: set[str],
                dgpu_free_mb: int | None = None) -> list[dict]:
    """Estimated footprint (registry weights + KV reserve) of not-loaded models,
    against the free memory of the card each one runs on."""
    try:
        from . import swap_config
        blocks = swap_config.all_models()
        on_xtx = swap_config.xtx_model_ids()
        sizes = swap_config._model_sizes(blocks)
    except Exception:
        return []
    out = []
    for mid, b in sizes.items():
        if mid in running:
            continue
        dgpu = mid in on_xtx or swap_config._is_dgpu_block(blocks.get(mid) or {})
        free = dgpu_free_mb if dgpu else free_mb
        out.append({"model_id": mid, "est_mb": b // _MIB, "device": "dgpu" if dgpu else "igpu",
                    "fits": free is not None and b // _MIB <= free})
    return sorted(out, key=lambda x: x["est_mb"])


def _gpu_pools() -> list[dict]:
    """Every card with its pool: the iGPU's GTT+VRAM total, a dGPU's VRAM."""
    from . import gpus, system

    pools = []
    cards = gpus.cards()
    for c in cards:
        if c["integrated"]:
            mem = system.gpu_memory_mb()
            pools.append({"pci": c["pci"], "name": "iGPU", "integrated": True,
                          "total_mb": mem[1] if mem else None, "used_mb": mem[0] if mem else None})
    for d in gpus.dgpu_status():
        pools.append({"pci": d["pci"], "name": d["name"], "integrated": False,
                      "total_mb": d["vram_total_mb"], "used_mb": d["vram_used_mb"]})
    return cards, pools


async def collect() -> dict:
    cards, pools = await asyncio.to_thread(_gpu_pools)
    from . import system
    # Every instance: the main llama-swap's /running does not list the models
    # of its discrete-card peer, and their slots are proxied by the peer.
    bases = await asyncio.to_thread(system.swap_endpoints)
    async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT_S) as client:
        running = []
        for base in bases:
            try:
                resp = await client.get(f"{base}/running")
                items = resp.json().get("running", [])
                running += [{**r, "_base": base} for r in items if isinstance(r, dict)
                            and isinstance(r.get("model"), str) and r.get("state") in (None, "ready")]
            except (httpx.HTTPError, ValueError, AttributeError):
                pass
        kinds = [_kind(r.get("cmd") or "") for r in running]
        slot_kind = [k == "slots" for k in kinds]
        mems, slots, metrics, crucible = await asyncio.gather(
            asyncio.gather(*(asyncio.to_thread(_memory_for, r.get("proxy") or "") for r in running)),
            asyncio.gather(*(_slots_for(client, r["model"], r["_base"]) if k else _no_slots()
                             for r, k in zip(running, slot_kind))),
            asyncio.gather(*(_metrics_for(client, r["model"], r["_base"]) if k else _no_metrics()
                             for r, k in zip(running, slot_kind))),
            asyncio.gather(*(log_live.collect(client, r["model"], r["_base"]) if k == "crucible" else _nothing()
                             for r, k in zip(running, kinds))),
        )
    igpu_pci = next((p["pci"] for p in pools if p["integrated"]), None)
    models = []
    for r, (devs, rss), sl, met, cru in zip(running, mems, slots, metrics, crucible):
        rates = None
        if cru is not None:
            sl, met, rates = cru
        elif "--embeddings" in (r.get("cmd") or ""):
            rates = log_live.embedding_rates(r["model"], r["_base"])
        on_card, host = device_usage(devs, cards)
        on_card = {k: v for k, v in on_card.items() if v >= _MIB * 64}  # drop idle contexts
        models.append({
            "model_id": r["model"],
            "kind": _kind(r.get("cmd") or ""),
            "devices": {k: v // _MIB for k, v in on_card.items()},
            "host_pinned_mb": host // _MIB,
            # part of the iGPU share that is only RAM pinned for the discrete card
            "dgpu_ram_mb": dgpu_pinned_seen_by_igpu(devs, cards) // _MIB,
            "rss_mb": (rss or 0) // _MIB,
            # back-compat: the iGPU share, or RSS when the process has no GPU memory
            "mem_mb": (on_card.get(igpu_pci, 0) if devs else (rss or 0)) // _MIB,
            "source": "fdinfo" if devs else ("rss" if rss else ""),
            "slots": sl,
            "metrics": met,
            "rates": rates,  # measured by the server; None = the page derives them
        })
    gpus_out = []
    for p in pools:
        segs = [m for m in models if p["pci"] in m["devices"]]
        agg = aggregate(p["total_mb"], p["used_mb"],
                        [{"mem_mb": m["devices"][p["pci"]], "source": "fdinfo"} for m in segs])
        gpus_out.append({**p, **agg, "models": [{"model_id": m["model_id"], "mem_mb": m["devices"][p["pci"]]}
                                                 for m in segs]})
    ig = next((g for g in gpus_out if g["integrated"]), None)
    dg = next((g for g in gpus_out if not g["integrated"]), None)
    out = aggregate(ig["total_mb"] if ig else None, ig["used_mb"] if ig else None,
                    [m for m in models if m["source"] == "fdinfo"])
    out["gpus"] = gpus_out
    out["models"] = models
    out["fit"] = await asyncio.to_thread(
        fit_preview, out["free_mb"], {m["model_id"] for m in models},
        dg["free_mb"] if dg else None)
    return out
