"""Speed test: serving metrics of one model over HTTP, through llama-swap.

Method v2 (2026-12-27); results of other versions are kept but not compared:

  c1       single-stream decode over three code and three prose prompts, 256
           tokens each, tokens per second over all of them together
  agent    a 30K conversation that grows by about 1K tokens per turn: the wait
           for the next 128-token step of a tool loop
  prefill  wall time of a long prompt with 8 output tokens, at 8K/31K/43K/175K
  ttft     short requests arriving while a 43K prompt prefills
  conc     C4 and C8: N streams released together, aggregate decode, aggregate
           wall and median time to first token; with fewer sessions than
           streams, the served and the queued ones are also shown apart
  sensors  memory of the model's own processes, energy per token, shader clock
           and power of every card the model runs on

Every request is greedy with thinking off (`enable_thinking: false`). A model
that thinks anyway is measured on its thinking, and the result says so.

The c1 prompts are the same bytes in every run, because the text a model
writes decides how many draft tokens are accepted. An answer that ends early
says little about speed: it is dropped and a spare prompt takes its place. All
other requests start with a unique nonce so no server can reuse a cached
prefix. A warm-up request (which also loads the model and gives the load time)
and one uncounted 31K prefill come first.

A prompt that would not fit the model's per-request context is skipped and
recorded as skipped, so 175K is simply absent on a 64K model.

Prompts come from SWAPCTL_SPEED_PROMPT_DIRS when set (files named after the
case, e.g. code_5k.txt), otherwise from a deterministic built-in generator. The
prompt set's hash is stored with every run: runs are comparable only when it
matches, and when the engine hash says which binary and cmd produced them.
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import logging
import os
import random
import re
import shlex
import statistics
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import httpx

from . import SwapctlError
from .config import settings

log = logging.getLogger("swapctl.speedtest")

RESULT_VERSION = 2
HISTORY_CAP = 20

# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

_C1 = {"cases": ["code_5k", "prose_4k", "cc_code_0", "cc_prose_0", "cc_code_1", "cc_prose_1"],
       "spare": ["cc_code_2", "cc_prose_2", "cc_code_3", "cc_prose_3"], "max_tokens": 256, "min_tokens": 200}
# depths: the first one that fits the context of one request is used
_AGENT = {"case": "prose_31k", "depths": [30, 16], "turns": 4, "max_tokens": 128, "min_tokens": 48}

PRESETS: dict[str, dict] = {
    # ~2-5 min: single stream, agent steps, one prefill depth, C8.
    "quick": {
        "warm_prefill": "prose_31k",
        "sections": [
            ("c1", _C1),
            ("agent", _AGENT),
            ("prefill", {"cases": ["prose_31k"], "reps": 1}),
            ("conc", {"levels": [8], "reps": 2, "max_tokens": 512}),
        ],
    },
    # Every scoreboard row.
    "full": {
        "warm_prefill": "prose_31k",
        "sections": [
            ("c1", _C1),
            ("agent", _AGENT),
            ("prefill", {"cases": ["code_8k", "prose_31k", "code_43k", "code_175k"], "reps": 2}),
            ("ttft", {"long": "code_43k", "arrivals": [1.0, 3.0, 5.0], "reps": 2}),
            ("conc", {"levels": [4, 8], "reps": 3, "max_tokens": 512}),
        ],
    },
}

_CONC_PROMPTS = [f"cc_{k}_{i}" for i in range(4) for k in ("code", "prose")]
_SHORT_QUESTION = "In two sentences, explain why the sky looks blue at noon and red at sunset."
_DEPTH_LABEL = {"code_8k": "8K", "prose_31k": "31K", "code_43k": "43K", "code_175k": "175K"}


class Cancelled(SwapctlError):
    """The job was cancelled between two requests."""


class LockTimeout(SwapctlError):
    """Another window held a coordination lock for longer than the timeout."""


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_NOUNS = ("account adapter buffer cache channel config counter cursor device driver event filter "
          "frame handle header index kernel layer ledger matrix module node offset packet parser "
          "pool queue record region request route sample schema scope segment session signal slot "
          "socket stream table target thread token tracker vector window worker").split()
_VERBS = ("build check collect compute decode encode fetch flush format load merge parse plan read "
          "reset resolve scan select sort split store sync trim update validate write").split()
_ADJ = ("stale pending shared local remote cached partial sorted empty fixed small large first "
        "last idle busy ordered unique").split()

_CODE_TASK = ("\n\nTask: write a new Python file with pytest unit tests for the code in the last "
              "file above. Output only the code, no explanation.")
_PROSE_TASK = ("\n\nTask: write a plain-English essay (no lists, no code, no headings) that explains "
               "the main ideas of the documentation above to a new team member.")


def _case_tokens(case: str) -> int:
    m = re.search(r"_(\d+)k$", case)
    if m:
        return int(m.group(1)) * 1000
    return 3000  # cc_* concurrency prompts


def _gen_code(rng: random.Random, n_chars: int) -> str:
    out: list[str] = []
    size = 0
    while size < n_chars:
        a, b = rng.sample(_NOUNS, 2)
        mod = [f"# ===== File: src/{a}_{b}.py =====",
               f'"""Helpers for the {a} {b} path."""', "from __future__ import annotations", ""]
        for _ in range(rng.randint(4, 8)):
            v, n1, n2, adj = rng.choice(_VERBS), rng.choice(_NOUNS), rng.choice(_NOUNS), rng.choice(_ADJ)
            k, lim = rng.randint(2, 9), rng.randint(8, 256)
            form = rng.randrange(3)
            if form == 0:
                mod += [f"def {v}_{adj}_{n1}(items, limit={lim}):",
                        f'    """{v.capitalize()} the {adj} {n1}s and return at most limit {n2} values."""',
                        "    result = []", "    for index, item in enumerate(items):",
                        f"        if item.{n1} > {k} and not item.{adj}:",
                        f"            result.append(item.{n2} * {k} + index)",
                        "        if len(result) >= limit:", "            break", "    return result", ""]
            elif form == 1:
                cls = f"{adj.capitalize()}{n1.capitalize()}{n2.capitalize()}"
                mod += [f"class {cls}:", f'    """Keeps the {adj} {n1} state of one {n2}."""', "",
                        f"    def __init__(self, {n1}, capacity={lim}):",
                        f"        self.{n1} = {n1}", "        self.capacity = capacity", "        self.entries = {}", "",
                        f"    def {v}(self, key, value):",
                        "        if len(self.entries) >= self.capacity:",
                        "            oldest = next(iter(self.entries))", "            del self.entries[oldest]",
                        f"        self.entries[key] = value * {k}", "        return len(self.entries)", ""]
            else:
                mod += [f"def {v}_{n1}_{n2}(table, key, default=None):",
                        f'    """Return the {n2} stored for key in the {n1} table, or default."""',
                        "    if key not in table:", "        return default",
                        "    value = table[key]", f"    if isinstance(value, list) and len(value) > {k}:",
                        f"        return value[:{k}]", "    return value", ""]
        text = "\n".join(mod) + "\n"
        out.append(text)
        size += len(text)
    return "".join(out)[:n_chars]


def _gen_prose(rng: random.Random, n_chars: int) -> str:
    out: list[str] = []
    size = 0
    while size < n_chars:
        a, b = rng.sample(_NOUNS, 2)
        par = [f"## The {a} and the {b}", ""]
        for _ in range(rng.randint(5, 9)):
            n = rng.sample(_NOUNS, 4)
            v, adj = rng.choice(_VERBS), rng.choice(_ADJ)
            par.append(rng.choice((
                f"Every {n[0]} has to {v} its {adj} {n[1]} before the {n[2]} is written, so a later {n[3]} never sees half of it.",
                f"When the {n[0]} is {adj}, the service does not {v} the {n[1]} again; it keeps the old {n[2]} until the next {n[3]} arrives.",
                f"We measured this on a busy {n[0]}: the {adj} {n[1]} costs more than the {n[2]} it saves, which is why the {n[3]} path stays simple.",
                f"A {n[0]} that cannot {v} its {n[1]} reports the failure to the {n[2]} instead of retrying, because a retry would hide a {adj} {n[3]}.",
            )))
        text = " ".join(par[2:])
        text = par[0] + "\n\n" + text + "\n\n"
        out.append(text)
        size += len(text)
    return "".join(out)[:n_chars]


def builtin_prompt(case: str) -> str:
    """Deterministic synthetic prompt for a case name, e.g. code_5k or cc_prose_2."""
    rng = random.Random(f"swapctl-speed-v1:{case}")
    tokens = _case_tokens(case)
    if "code" in case:
        return _gen_code(rng, int(tokens * 3.4)) + _CODE_TASK
    return _gen_prose(rng, int(tokens * 3.9)) + _PROSE_TASK


def _prompt_dirs() -> list[Path]:
    return [Path(p) for p in (settings.speed_prompt_dirs or "").split(":") if p.strip()]


def load_prompt(case: str, dirs: list[Path] | None = None) -> dict:
    """-> {"text", "est_tokens", "source"}. est_tokens is conservative (it
    decides what fits the context): a manifest count when one exists, else
    chars / 3."""
    for d in (_prompt_dirs() if dirs is None else dirs):
        p = d / f"{case}.txt"
        if not p.is_file():
            continue
        text = p.read_text()
        est = None
        try:
            est = json.loads((d / "manifest.json").read_text()).get(case)
        except (OSError, ValueError, AttributeError):
            pass
        return {"text": text, "est_tokens": int(est) if est else len(text) // 3, "source": str(d)}
    text = builtin_prompt(case)
    return {"text": text, "est_tokens": len(text) // 3, "source": "builtin-v1"}


def prompt_set(prompts: dict[str, dict]) -> dict:
    h = hashlib.sha256()
    for case in sorted(prompts):
        h.update(case.encode() + b"\0" + hashlib.sha256(prompts[case]["text"].encode()).digest())
    return {"sha": h.hexdigest()[:16],
            "sources": sorted({p["source"] for p in prompts.values()})}


# ---------------------------------------------------------------------------
# Engine facts from the llama-swap cmd
# ---------------------------------------------------------------------------

def _flag(toks: list[str], names: tuple[str, ...]) -> str | None:
    for i, t in enumerate(toks):
        for n in names:
            if t == n and i + 1 < len(toks):
                return toks[i + 1]
            if t.startswith(n + "="):
                return t.split("=", 1)[1]
    return None


def _int(v: str | None) -> int | None:
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def engine_limits(cmd: str, registry_ctx: int = 0) -> dict:
    """Per-request context and session count from a llama-swap cmd line.

    gufo's --context is per session, and so is crucible's --ctx with --streams. llama-server's -c is shared by its
    --parallel slots unless --kv-unified, so one request gets c / parallel.
    """
    try:
        toks = shlex.split(cmd.replace("\\\n", " "))
    except ValueError:
        toks = cmd.split()
    is_gufo = any(Path(t).name == "gufo" and toks[i + 1:i + 2] == ["serve"] for i, t in enumerate(toks))
    ctx = _int(_flag(toks, ("--context", "-c", "--ctx-size", "--ctx")))
    sessions = _int(_flag(toks, ("--sessions", "-j") if is_gufo else ("--parallel", "-np", "--streams")))
    per_request = ctx
    if ctx and not is_gufo and sessions and sessions > 1 and not (
            "--streams" in toks or "--kv-unified" in toks or "-kvu" in toks):
        per_request = ctx // sessions
    if not per_request:
        per_request = registry_ctx or None
    return {"ctx_per_request": per_request, "sessions": sessions, "engine": "gufo" if is_gufo else "other"}


def fits(est_tokens: int, max_tokens: int, ctx: int | None) -> bool:
    return not ctx or est_tokens + max_tokens + 64 <= ctx


# ---------------------------------------------------------------------------
# Locks (flock(1) compatible)
# ---------------------------------------------------------------------------

def _acquire(path: str, mode: int, timeout_s: float, on_wait, cancelled, poll_s: float) -> int:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    t0 = time.monotonic()
    while True:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
            return fd
        except OSError as exc:
            if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                os.close(fd)
                raise
        waited = time.monotonic() - t0
        if waited >= timeout_s:
            os.close(fd)
            raise LockTimeout(f"{path} still held after {int(waited)} s")
        if cancelled and cancelled():
            os.close(fd)
            raise Cancelled("cancelled while waiting for " + path)
        if on_wait:
            on_wait(path, waited)
        time.sleep(poll_s)


@contextmanager
def held_locks(gpu_lock: str = "", build_lock: str = "", timeout_s: float = 14400,
               on_wait: Callable[[str, float], None] | None = None,
               cancelled: Callable[[], bool] | None = None, poll_s: float = 2.0):
    """GPU lock exclusive, then build lock shared — the order the scoreboard
    windows take them, so two tools cannot deadlock on each other."""
    fds: list[int] = []
    try:
        if gpu_lock:
            fds.append(_acquire(gpu_lock, fcntl.LOCK_EX, timeout_s, on_wait, cancelled, poll_s))
        if build_lock:
            fds.append(_acquire(build_lock, fcntl.LOCK_SH, timeout_s, on_wait, cancelled, poll_s))
        yield
    finally:
        for fd in reversed(fds):
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


# ---------------------------------------------------------------------------
# Sensors
# ---------------------------------------------------------------------------

def _cards() -> dict[str, dict]:
    """{"igpu" | "dgpu": {dev, hwmon, pci}} of the amdgpu cards of this host."""
    from . import gpus
    out: dict[str, dict] = {}
    for c in gpus.cards():
        if c["hwmon"]:
            out.setdefault("igpu" if c["integrated"] else "dgpu",
                           {"dev": str(c["dev"]), "hwmon": str(c["hwmon"]), "pci": c["pci"]})
    return out


def gpu_memory(pid: int | str, proc: Path = Path("/proc")) -> dict[str, dict[str, float]]:
    """GPU memory of one process from its DRM fdinfo: {pci: {"gtt": GiB, "vram": GiB}}.
    Several file descriptors of one DRM client report the same memory once."""
    out: dict[str, dict[str, float]] = {}
    seen = set()
    try:
        fds = list((proc / str(pid) / "fdinfo").iterdir())
    except OSError:
        return out
    for fd in fds:
        try:
            text = fd.read_text()
        except OSError:
            continue
        if "drm-client-id:" not in text:
            continue
        kv = {k: v.strip() for k, _, v in (ln.partition(":") for ln in text.splitlines())}
        key = (kv.get("drm-pdev"), kv.get("drm-client-id"))
        if key in seen or not key[0]:
            continue
        seen.add(key)
        for kind in ("gtt", "vram"):
            m = re.match(r"(\d+)\s*(KiB|MiB)?", kv.get(f"drm-memory-{kind}") or kv.get(f"drm-resident-{kind}") or "")
            if m:
                gib = int(m.group(1)) / {"KiB": 2 ** 20, "MiB": 2 ** 10}.get(m.group(2), 2 ** 30)
                mem = out.setdefault(key[0], {"gtt": 0.0, "vram": 0.0})
                mem[kind] += gib
    return out


def gpu_pids(proc: Path = Path("/proc")) -> set[int]:
    """Processes that hold GPU memory now."""
    try:
        pids = [int(p.name) for p in proc.iterdir() if p.name.isdigit()]
    except OSError:
        return set()
    return {p for p in pids if any(m["gtt"] + m["vram"] > 0.05 for m in gpu_memory(p, proc).values())}


def _cmdline(pid: int) -> str:
    try:
        return shlex.join(Path(f"/proc/{pid}/cmdline").read_text().rstrip("\0").split("\0"))
    except OSError:
        return ""


def _read_num(path: str, scale: float) -> float | None:
    try:
        return int(Path(path).read_text().strip()) / scale
    except (OSError, ValueError):
        return None


def _read_sclk(dev: str, hwmon: str) -> float | None:
    v = _read_num(hwmon + "/freq1_input", 1e6)
    if v is not None:
        return v
    try:
        for ln in Path(dev, "pp_dpm_sclk").read_text().splitlines():
            if ln.rstrip().endswith("*"):
                return float(re.search(r":\s*(\d+)", ln).group(1))
    except (OSError, AttributeError):
        pass
    return None


class Sensors:
    """0.2 s samples of shader clock and power of every card, and the GPU
    memory of the model's processes once `watch` has named them (memory in GTT
    is system RAM). A no-op without amdgpu sysfs."""

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.samples: list[dict] = []
        self.pids: list[int] = []
        self._cards = _cards()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def available(self) -> bool:
        return bool(self._cards)

    def read(self) -> dict:
        s: dict = {"t": time.time()}
        for k, c in self._cards.items():
            ppt = _read_num(c["hwmon"] + "/power1_input", 1e6)
            s[f"{k}_ppt"] = ppt if ppt is not None else _read_num(c["hwmon"] + "/power1_average", 1e6)
            s[f"{k}_sclk"] = _read_sclk(c["dev"], c["hwmon"])
        if self.pids:
            s.update(self.memory())
        return s

    def memory(self) -> dict:
        """{igpu, dgpu: GiB on that card, ram, vram: GiB in system RAM and in discrete VRAM}"""
        out = {"ram": 0.0, "vram": 0.0, **{k: 0.0 for k in self._cards}}
        by_pci = {c["pci"]: k for k, c in self._cards.items()}
        for pid in self.pids:
            for pci, m in gpu_memory(pid).items():
                k = by_pci.get(pci)
                if k:
                    out[k] += m["gtt"] + m["vram"]
                    out["ram"] += m["gtt"] + (m["vram"] if k == "igpu" else 0.0)
                    out["vram"] += m["vram"] if k == "dgpu" else 0.0
        return out

    def watch(self, pids: Iterable[int]) -> None:
        self.pids = sorted(pids)

    def used_cards(self) -> list[str]:
        """Cards that held at least 0.5 GiB of the model."""
        return [k for k in self._cards if max((s.get(k) or 0.0 for s in self.samples), default=0.0) >= 0.5]

    def idle(self) -> dict:
        """Memory in use on the integrated GPU before the load, for the error text."""
        c = self._cards.get("igpu")
        gtt = _read_num(c["dev"] + "/mem_info_gtt_used", 2 ** 30) if c else None
        return {} if gtt is None else {"gtt": gtt}

    def start(self) -> None:
        if self._cards:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="speed-sensors")
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples.append(self.read())
            self._stop.wait(self.interval)

    def stop(self) -> list[dict]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        return self.samples


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

def consume_stream(lines: Iterable[str], clock: Callable[[], float] = time.monotonic) -> dict:
    """Read an OpenAI chat-completions SSE stream. first/last are the clock at
    the first and last chunk carrying text (content or reasoning)."""
    first = last = None
    usage = finish = timings = None
    chunks = 0
    content: list[str] = []
    reasoning: list[str] = []
    for line in lines:
        if not line or not line.startswith("data:"):
            continue
        d = line[5:].strip()
        if d == "[DONE]":
            break
        try:
            o = json.loads(d)
        except ValueError:
            continue
        if o.get("usage"):
            usage = o["usage"]
        if isinstance(o.get("timings"), dict):
            timings = o["timings"]  # llama.cpp and gufo: draft counts for speculative decoding
        ch = o.get("choices") or []
        if not ch:
            continue
        finish = ch[0].get("finish_reason") or finish
        dl = ch[0].get("delta") or {}
        c = dl.get("content") or ""
        r = dl.get("reasoning_content") or dl.get("reasoning") or ""
        if c or r:
            now = clock()
            first = first if first is not None else now
            last = now
            chunks += 1
            content.append(c)
            reasoning.append(r)
    return {"first": first, "last": last, "usage": usage, "finish": finish, "chunks": chunks,
            "text": "".join(content), "reasoning": "".join(reasoning),
            "reasoning_chars": sum(map(len, reasoning)), "timings": timings}


def request_metrics(t0: float, end: float, s: dict) -> dict:
    """Per-request numbers from a consumed stream. Without a usage block the
    chunk count stands in for the token count, and the record says so."""
    u = s.get("usage") or {}
    ct = u.get("completion_tokens")
    counted = ct is not None
    if ct is None:
        ct = s["chunks"]
    first, last = s["first"], s["last"]
    ttft = (first - t0) if first is not None else None
    dec = (ct - 1) / (last - first) if first is not None and last and last > first and ct > 1 else None
    tm = s.get("timings") or {}
    drafted = tm.get("draft_n") or 0
    accept = round(100.0 * (tm.get("draft_n_accepted") or 0) / drafted, 1) if drafted else None
    return {"t0": t0, "end": end, "first": first, "last": last, "ttft": ttft, "decode_tps": dec,
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": ct,
            "usage_reported": counted, "finish": s["finish"], "reasoning_chars": s["reasoning_chars"],
            "content_chars": len(s["text"]),
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "draft_accept_pct": accept, "sha": hashlib.sha1(s["text"].encode()).hexdigest()[:12]}


def _body(model: str, content: str | list[dict], max_tokens: int, stream: bool) -> dict:
    messages = [{"role": "user", "content": content}] if isinstance(content, str) else content
    body = {"model": model, "messages": messages,
            "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    else:
        body["cache_prompt"] = False
    return body


def stream_chat(base: str, model: str, content: str | list[dict], max_tokens: int, timeout: float = 1800.0) -> dict:
    """One streamed request; content is a prompt or a whole conversation. _reply is the assistant message."""
    t0 = time.monotonic()
    err = None
    s = {"first": None, "last": None, "usage": None, "finish": None, "chunks": 0, "text": "",
         "reasoning_chars": 0}
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout, connect=30.0)) as c:
            with c.stream("POST", base + "/v1/chat/completions",
                          json=_body(model, content, max_tokens, True)) as r:
                if r.status_code >= 400:
                    err = f"HTTP {r.status_code} {r.read()[:300].decode(errors='replace')}"
                else:
                    s = consume_stream(r.iter_lines())
    except httpx.HTTPError as exc:
        err = f"{type(exc).__name__}: {str(exc)[:200]}"
    rec = request_metrics(t0, time.monotonic(), s)
    rec["err"] = err
    rec["_reply"] = {"role": "assistant", "content": s["text"],
                     **({"reasoning_content": s["reasoning"]} if s.get("reasoning") else {})}
    return rec


def prefill_call(base: str, model: str, content: str, timeout: float = 3600.0) -> dict:
    """Non-streamed, 8 output tokens, wall time; prompt cache off."""
    e0 = time.time()
    t0 = time.monotonic()
    err = None
    data: dict = {}
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout, connect=30.0)) as c:
            r = c.post(base + "/v1/chat/completions", json=_body(model, content, 8, False))
            if r.status_code >= 400:
                err = f"HTTP {r.status_code} {r.text[:300]}"
            else:
                data = r.json()
    except (httpx.HTTPError, ValueError) as exc:
        err = f"{type(exc).__name__}: {str(exc)[:200]}"
    wall = time.monotonic() - t0
    u = data.get("usage") or {}
    return {"wall": wall, "e0": e0, "e1": e0 + wall, "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"), "err": err}


def _nonce_run(prompt: str) -> str:
    return f"Run id: {uuid.uuid4().hex}\n\n" + prompt


def _fixed_run(case: str, prompt: str) -> str:
    """Same shape as _nonce_run, same bytes in every run."""
    return f"Run id: {hashlib.sha256(f'speed-v2:{case}'.encode()).hexdigest()[:32]}\n\n" + prompt


def _nonce_read(prompt: str) -> str:
    return f"Request {uuid.uuid4().hex[:12]}. Read the following and answer briefly at the end.\n\n" + prompt


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _fmt(x: float, m: float) -> str:
    if abs(m) >= 100:
        return f"{x:.0f}"
    if abs(m) < 10:
        return f"{x:.2f}"
    return f"{x:.1f}"


def _row(key: str, label: str, values: list[float], better: str, value: float | None = None) -> dict | None:
    """One result row. Its value is the median unless the caller aggregates otherwise."""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    m = statistics.median(vals) if value is None else value
    text = _fmt(m, m) + (f" [{_fmt(min(vals), m)}–{_fmt(max(vals), m)}]" if len(vals) > 1 else "")
    return {"key": key, "label": label, "better": better, "median": round(m, 4),
            "min": round(min(vals), 4), "max": round(max(vals), 4), "n": len(vals),
            "values": [round(v, 4) for v in vals], "text": text}


def _window(samples: list[dict], a: float, b: float, cards: list[str]) -> dict | None:
    """Energy of the given cards together, and mean power and clock of each."""
    w = [s for s in samples if a <= s["t"] <= b and all(s.get(f"{c}_ppt") is not None for c in cards)]
    if len(w) < 2 or not cards:
        return None
    out: dict = {"J": sum((w[i + 1]["t"] - w[i]["t"]) * sum(w[i][f"{c}_ppt"] for c in cards)
                          for i in range(len(w) - 1))}
    for c in cards:
        sclk = [s[f"{c}_sclk"] for s in w if s.get(f"{c}_sclk") is not None]
        out[c] = {"ppt": statistics.mean(s[f"{c}_ppt"] for s in w),
                  "sclk": statistics.mean(sclk) if sclk else None}
    return out


def _pooled_tps(recs: list[dict]) -> float | None:
    """Tokens per second over several answers together."""
    ok = [(r["completion_tokens"] - 1, r["decode_tps"]) for r in recs
          if r.get("decode_tps") and (r.get("completion_tokens") or 0) > 1]
    return sum(n for n, _ in ok) / sum(n / t for n, t in ok) if ok else None


def _good_c1(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("section") == "c1" and not r.get("err") and not r.get("short")]


_CARD_NAME = {"igpu": "iGPU", "dgpu": "discrete GPU"}


def summarize(records: list[dict], sensors: list[dict] | None = None,
              windows: dict | None = None, cards: list[str] | None = None) -> list[dict]:
    """Result rows in display order from the run's raw records. Errored records
    and answers that ended early do not count; a C-level rep with any errored
    stream is dropped whole. cards are the ones the model runs on."""
    sensors = sensors or []
    windows = windows or {}
    cards = cards or []
    out: list[dict] = []
    keyed: dict[str, list] = {}
    pooled: dict[str, float | None] = {}
    order: list[tuple[str, str, str]] = []

    def add(key, label, value, better):
        if value is None:
            return
        if key not in keyed:
            keyed[key] = []
            order.append((key, label, better))
        keyed[key].append(value)

    for r in records:
        if r.get("section") == "load":
            add("load_s", "load + first reply (s)", r.get("wall"), "lo")
    c1 = _good_c1(records)
    for kind in ("code", "prose"):
        mine = [r for r in c1 if kind in r["case"].split("_")]
        for r in mine:
            add(f"c1_decode_{kind}", f"C1 decode {kind} (tok/s)", r.get("decode_tps"), "hi")
        pooled[f"c1_decode_{kind}"] = _pooled_tps(mine)
    for kind in ("code", "prose"):
        for r in c1:
            if kind in r["case"].split("_"):
                add(f"c1_accept_{kind}", f"C1 draft acceptance {kind} (%)", r.get("draft_accept_pct"), "info")
    for r in records:
        if r.get("section") == "agent" and r.get("turn") and not r.get("err"):
            d = f"{r['depth_k']}K"
            add("agent_step", f"agent step at {d}: 1K new, 128 out (s)", r.get("step_s"), "lo")
    for r in records:
        if r.get("section") == "agent" and r.get("turn") and not r.get("err"):
            add("agent_ttft", "agent step, time to first token (s)", r.get("ttft"), "lo")
            if r.get("cached_tokens") is not None and r.get("prompt_tokens"):
                add("agent_cached", "agent step, prompt from cache (%)",
                    100.0 * r["cached_tokens"] / r["prompt_tokens"], "info")
    for r in records:
        if r.get("section") == "conc" and not r.get("errors"):
            n = r["n"]
            add(f"conc{n}_agg_decode", f"CONC{n} aggregate decode (tok/s)", r.get("agg_decode_tps"), "hi")
            add(f"conc{n}_agg_wall", f"CONC{n} aggregate wall (tok/s)", r.get("agg_tps_wall"), "hi")
            add(f"conc{n}_ttft", f"CONC{n} median TTFT (s)", r.get("median_ttft"), "lo")
            q = r.get("sessions")
            if q and q < n:
                t = sorted(p["ttft"] for p in r.get("per", []) if p.get("ttft") is not None)
                if len(t) == n:
                    add(f"conc{n}_ttft_served", f"CONC{n} TTFT of the first {q} (s)", statistics.median(t[:q]), "lo")
                    add(f"conc{n}_ttft_queued", f"CONC{n} TTFT of the {n - q} queued, {q} sessions (s)",
                        statistics.median(t[q:]), "lo")
    for r in records:
        if r.get("section") == "prefill" and not r.get("err"):
            d = _DEPTH_LABEL.get(r["case"], r["case"])
            add(f"prefill_{d.lower()}_wall", f"prefill {d} wall (s)", r["wall"], "lo")
            if r.get("prompt_tokens") and r["wall"] > 0:
                add(f"prefill_{d.lower()}_tps", f"prefill {d} (tok/s)", r["prompt_tokens"] / r["wall"], "hi")
    for r in records:
        if r.get("section") != "ttft":
            continue
        short = [s["ttft"] for s in r.get("short", []) if s.get("ttft") is not None and not s.get("err")]
        for x in short:
            add("ttft_short", "short TTFT during a 43K prefill (s)", x, "lo")
        if short:
            add("ttft_short_worst", "worst short TTFT during a 43K prefill (s)", max(short), "lo")
        lg = r.get("long") or {}
        if lg.get("ttft") is not None and not lg.get("err"):
            add("ttft_long", f"43K TTFT with {len(r.get('short', []))} short arrivals (s)", lg["ttft"], "lo")

    for k, label in (("ram", "model memory, system RAM (GiB)"), ("vram", "model memory, discrete GPU (GiB)")):
        peak = max((s[k] for s in sensors if s.get(k) is not None), default=0.0)
        if peak > 0.05:
            add(f"mem_{k}", label, peak, "lo")
    for r in records:
        if r.get("section") != "prefill" or r.get("err") or not r.get("prompt_tokens"):
            continue
        if r["case"] not in ("code_43k", "code_175k", "prose_31k"):
            continue
        w = _window(sensors, r["e0"], r["e1"], cards)
        if w:
            d = _DEPTH_LABEL.get(r["case"], r["case"])
            add(f"prefill_{d.lower()}_energy", f"prefill {d} energy (mJ/prompt token)",
                w["J"] / r["prompt_tokens"] * 1e3, "lo")
    cw = windows.get("conc")
    w = _window(sensors, cw[0], cw[1], cards) if cw else None
    if w:
        toks = sum(r.get("total_tokens") or 0 for r in records
                   if r.get("section") == "conc" and not r.get("errors"))
        levels = "+".join(f"C{n}" for n in sorted({r["n"] for r in records if r.get("section") == "conc"}))
        if toks:
            add("conc_energy", f"{levels} energy (J/output token)", w["J"] / toks, "lo")
        for c in cards:
            add(f"conc_sclk_{c}", f"conc mean clock {_CARD_NAME[c]} (MHz)", w[c]["sclk"], "info")
            add(f"conc_ppt_{c}", f"conc mean power {_CARD_NAME[c]} (W)", w[c]["ppt"], "info")

    for key, label, better in order:
        row = _row(key, label, keyed[key], better, pooled.get(key))
        if row:
            out.append(row)
    return out


def headline(rows: list[dict], records: list[dict]) -> dict:
    """The few numbers the model table shows."""
    by = {r["key"]: r for r in rows}
    c1 = _pooled_tps(_good_c1(records))
    conc = [k for k in by if re.fullmatch(r"conc\d+_agg_decode", k)]
    top = max(conc, key=lambda k: int(re.search(r"\d+", k).group())) if conc else None
    # The depth every preset measures, so a quick and a full run show the same thing.
    pf = [k for k in by if re.fullmatch(r"prefill_\d+k_tps", k)]
    depth = ("prefill_31k_tps" if "prefill_31k_tps" in by else
             max(pf, key=lambda k: int(re.search(r"\d+", k).group())) if pf else None)
    agent = next((r for r in records if r.get("section") == "agent"), {})
    return {
        "c1_decode": round(c1, 1) if c1 else None,
        "agent_step_s": round(by["agent_step"]["median"], 2) if "agent_step" in by else None,
        "agent_depth": f"{agent['depth_k']}K" if "agent_step" in by else None,
        "conc_agg_decode": round(by[top]["median"], 1) if top else None,
        "conc_level": int(re.search(r"\d+", top).group()) if top else None,
        "prefill_tps": round(by[depth]["median"]) if depth else None,
        "prefill_depth": by[depth]["label"].split()[1] if depth else None,
        "ram_gib": round(by["mem_ram"]["median"], 1) if "mem_ram" in by else None,
        "vram_gib": round(by["mem_vram"]["median"], 1) if "mem_vram" in by else None,
    }


# Differences between two runs of an unchanged engine stay below these (percent).
_NOISE = {"c1_decode": 4, "prefill": 4, "conc": 6, "agent": 15}


def compare(run: dict, runs: list[dict]) -> dict:
    """{row key: {"pct", "better", "was"}} of a run against the previous one with the
    same method, preset and prompts; only the rows that moved more than noise."""
    before = runs[:next((i for i, r in enumerate(runs) if r is run), len(runs))]
    same = lambda r: (r.get("version"), r.get("preset"), (r.get("prompt_set") or {}).get("sha"),
                      (r.get("thinking") or {}).get("measured_on"))
    prev = next((r for r in reversed(before) if same(r) == same(run)), None)
    if not prev or run.get("version") != RESULT_VERSION:
        return {}
    was = {r["key"]: r for r in prev["rows"]}
    out = {}
    for r in run["rows"]:
        old = was.get(r["key"])
        limit = next((v for k, v in _NOISE.items() if r["key"].startswith(k)), None)
        if not old or old["label"] != r["label"] or not old["median"] or limit is None or r["better"] == "info":
            continue
        pct = 100.0 * (r["median"] / old["median"] - 1)
        if abs(pct) > limit:
            out[r["key"]] = {"pct": round(pct), "better": (pct > 0) == (r["better"] == "hi"), "was": old["text"]}
    return out


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _running(base: str) -> list[str]:
    try:
        r = httpx.get(base + "/running", timeout=5.0)
        items = r.json().get("running") or []
        return [str(i.get("model")) for i in items if isinstance(i, dict) and i.get("model")]
    except (httpx.HTTPError, ValueError, AttributeError):
        return []


def _unload(base: str, model_id: str) -> bool:
    """Unload only the model under test (llama-swap per-model unload), so the
    idle reading and the load time start from a cold engine."""
    if model_id not in _running(base):
        return False
    try:
        httpx.post(f"{base}/api/models/unload/{model_id}", timeout=120.0)
    except httpx.HTTPError:
        return False
    for _ in range(60):
        if model_id not in _running(base):
            return True
        time.sleep(1)
    return False


def free_discrete_card(model_id: str) -> list[str]:
    """Unload split models before a model of the discrete card loads. A split is
    served by the main llama-swap, which knows nothing of the card's own instance,
    so nobody else makes room and the load would fail. -> models unloaded"""
    from . import gpus, swap_config, system

    try:
        blocks = swap_config.all_models()
    except SwapctlError:  # no readable config: the load itself will say so
        return []
    if swap_config.device_of(blocks.get(model_id) or {}) != "dgpu":
        return []
    gone = [m for m, b in blocks.items()
            if swap_config.device_of(b) == "both" and _unload(system.endpoint_for(m).rstrip("/"), m)]
    card = next((c for c in gpus.cards() if not c["integrated"]), None) if gone else None
    for _ in range(90 if card else 0):  # the memory is free only when the process has ended
        if (_read_num(str(card["dev"]) + "/mem_info_vram_used", 2 ** 30) or 0) < 1.5:
            break
        time.sleep(1)
    return gone


def _engine(model_id: str) -> dict:
    from . import runlog
    fp = runlog.fingerprint(model_id)
    cmd = str(fp.get("cmd") or "")
    b = fp.get("binary") or {}
    return {"binary": b.get("path"), "binary_sha256": b.get("sha256"),
            "version": (b.get("version") or "").splitlines()[0][:120] if b.get("version") else None,
            "cmd_sha256": hashlib.sha256(cmd.encode()).hexdigest() if cmd else None,
            "cmd": cmd, "swapctl_commit": fp.get("swapctl_commit")}


def plan(preset: str) -> list[tuple[str, dict]]:
    if preset not in PRESETS:
        raise SwapctlError(f"unknown speed preset: {preset!r} (use {', '.join(PRESETS)})")
    return PRESETS[preset]["sections"]


def _cases(preset: str) -> list[str]:
    cases = [PRESETS[preset]["warm_prefill"]]
    for sec, cfg in plan(preset):
        if sec in ("c1", "prefill"):
            cases += cfg["cases"] + cfg.get("spare", [])
        elif sec == "agent":
            cases.append(cfg["case"])
        elif sec == "ttft":
            cases.append(cfg["long"])
        elif sec == "conc":
            cases += _CONC_PROMPTS[:max(cfg["levels"])]
    return list(dict.fromkeys(cases))


def _steps(preset: str) -> int:
    n = 2  # warm + uncounted prefill
    for sec, cfg in plan(preset):
        if sec == "c1":
            n += len(cfg["cases"])
        elif sec == "agent":
            n += 1 + cfg["turns"]
        elif sec == "prefill":
            n += len(cfg["cases"]) * cfg["reps"]
        elif sec == "ttft":
            n += cfg["reps"]
        elif sec == "conc":
            n += len(cfg["levels"]) * cfg["reps"]
    return n


def run(model_id: str, preset: str = "quick",
        progress: Callable[[dict], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
        base: str | None = None) -> dict:
    """Run one preset against a model and return the result (not stored)."""
    from . import registry, swap_config, system

    sections = plan(preset)
    # The instance that serves the model: its /running and per-model unload
    # do not see a peer's models through the main one.
    base = (base or system.endpoint_for(model_id)).rstrip("/")
    total = _steps(preset)
    step = {"n": 0}

    def report(text: str, advance: bool = True):
        if advance:
            step["n"] += 1
        if progress:
            progress({"step": text, "current": step["n"], "total": total,
                      "percent": round(min(step["n"], total) / total * 100, 1)})

    def check():
        if cancelled and cancelled():
            raise Cancelled("cancelled")

    def waiting(path: str, waited: float):
        if progress:
            progress({"step": f"waiting for {Path(path).name} ({int(waited)} s)",
                      "current": 0, "total": total, "percent": 0})

    rec = registry.get(model_id)
    entry = swap_config.all_models().get(model_id) or {}
    limits = engine_limits(str(entry.get("cmd") or ""), (rec.ctx_size if rec else 0) or 0)
    prompts = {c: load_prompt(c) for c in _cases(preset)}

    t_start = time.time()
    with held_locks(settings.speed_gpu_lock, settings.speed_build_lock,
                    settings.speed_lock_timeout_s, on_wait=waiting, cancelled=cancelled):
        started_at = _now_iso()
        engine = _engine(model_id)
        report("unloading for an idle reading", advance=False)
        free_discrete_card(model_id)
        _unload(base, model_id)
        running = _running(base)
        cold = model_id not in running  # also true when it was not loaded to begin with
        others_before = [m for m in running if m != model_id]
        sensors = Sensors()
        idle = sensors.idle()
        pids_before = gpu_pids() if sensors.available else set()
        sensors.start()
        records: list[dict] = []
        skipped: list[dict] = []
        windows: dict = {}
        try:
            report("loading + warm-up", advance=False)
            w = stream_chat(base, model_id, _nonce_run("Say hello in five words."), 16, timeout=1800.0)
            if w["err"]:
                # A load that dies at once is usually another process holding
                # GPU memory (e.g. a server left behind by a killed window).
                held = f"; GTT in use before the load {idle['gtt']:.1f} GiB" if idle.get("gtt") is not None else ""
                others = f"; other models loaded: {', '.join(others_before)}" if others_before else ""
                raise SwapctlError(f"warm-up failed: {w['err'][:300]}{held}{others}")
            records.append({"section": "load", "wall": w["end"] - w["t0"], "cold": cold,
                            "reasoning_chars": w["reasoning_chars"]})
            if sensors.available:
                sensors.watch(gpu_pids() - pids_before)
                for pid in sensors.pids:  # a start script hides the session count from the config
                    live = engine_limits(_cmdline(pid))
                    limits = {k: limits[k] or live[k] for k in limits}
            report("warm-up done")
            check()
            wp = PRESETS[preset]["warm_prefill"]
            if fits(prompts[wp]["est_tokens"], 8, limits["ctx_per_request"]):
                report(f"uncounted {wp} prefill", advance=False)
                prefill_call(base, model_id, _nonce_read(prompts[wp]["text"]))
            report("warm prefill done")

            for sec, cfg in sections:
                check()
                if sec == "c1":
                    spare = list(cfg["spare"])
                    for i, first in enumerate(cfg["cases"], 1):
                        kind = "code" if "code" in first else "prose"
                        case: str | None = first
                        r: dict = {}
                        while case:
                            check()
                            p = prompts[case]
                            if not fits(p["est_tokens"], cfg["max_tokens"], limits["ctx_per_request"]):
                                skipped.append({"section": sec, "case": case, "reason": "context"})
                                break
                            r = stream_chat(base, model_id, _fixed_run(case, p["text"]), cfg["max_tokens"])
                            r.pop("_reply", None)
                            r["short"] = not r["err"] and (r["completion_tokens"] or 0) < cfg["min_tokens"]
                            records.append({"section": "c1", "case": case, **r})
                            if not r["short"]:
                                break
                            skipped.append({"section": sec, "case": case,
                                            "reason": f"answer ended after {r['completion_tokens']} tokens"})
                            case = next((c for c in spare if kind in c), None)
                            if case:
                                spare.remove(case)
                        report(f"C1 {kind} {i}/{len(cfg['cases'])}"
                               + (f": {r['decode_tps']:.1f} tok/s" if r.get("decode_tps") else ""))
                elif sec == "agent":
                    _agent_leg(base, model_id, prompts[cfg["case"]], cfg, limits["ctx_per_request"],
                               records, skipped, report, check)
                elif sec == "prefill":
                    for rep in range(cfg["reps"]):
                        for case in cfg["cases"]:
                            check()
                            p = prompts[case]
                            if not fits(p["est_tokens"], 8, limits["ctx_per_request"]):
                                if rep == 0:
                                    skipped.append({"section": sec, "case": case, "reason": "context",
                                                    "est_tokens": p["est_tokens"],
                                                    "ctx": limits["ctx_per_request"]})
                                report(f"prefill {case} skipped (context)")
                                continue
                            report(f"prefill {case} rep {rep + 1}/{cfg['reps']}", advance=False)
                            r = prefill_call(base, model_id, _nonce_read(p["text"]))
                            records.append({"section": "prefill", "case": case, "rep": rep, **r})
                            report(f"prefill {case} rep {rep + 1}/{cfg['reps']}: {r['wall']:.1f} s")
                elif sec == "ttft":
                    p = prompts[cfg["long"]]
                    if not fits(p["est_tokens"], 8, limits["ctx_per_request"]):
                        skipped.append({"section": sec, "case": cfg["long"], "reason": "context"})
                        for _ in range(cfg["reps"]):
                            report("ttft skipped (context)")
                        continue
                    for rep in range(cfg["reps"]):
                        check()
                        records.append({"section": "ttft", "rep": rep,
                                        **_ttft_leg(base, model_id, p["text"], cfg["arrivals"])})
                        report(f"TTFT during {cfg['long']} rep {rep + 1}/{cfg['reps']}")
                elif sec == "conc":
                    c0 = time.time()
                    for rep in range(cfg["reps"]):
                        for n in cfg["levels"]:
                            check()
                            report(f"C{n} rep {rep + 1}/{cfg['reps']}", advance=False)
                            agg = _conc_leg(base, model_id, [prompts[c]["text"] for c in _CONC_PROMPTS[:n]],
                                            cfg["max_tokens"])
                            records.append({"section": "conc", "rep": rep, "sessions": limits["sessions"], **agg})
                            report(f"C{n} rep {rep + 1}/{cfg['reps']}: "
                                   + (f"{agg['agg_decode_tps']:.0f} tok/s" if agg.get("agg_decode_tps") else "error"))
                    windows["conc"] = (c0, time.time())
        finally:
            samples = sensors.stop()
            others_after = [m for m in _running(base) if m != model_id]

    # A model on the discrete card may park cold data in system RAM through the
    # other card, so the configured device decides; memory only says what is there.
    device = swap_config.device_of(entry)
    cards = [c for c in sensors.used_cards() if device in (c, "both")]
    rows = summarize(records, samples, windows, cards)
    c1 = _good_c1(records)
    thought = sum(r["reasoning_chars"] for r in c1) > sum(r.get("content_chars") or 0 for r in c1)
    reasoning = sum(r.get("reasoning_chars") or 0 for r in records)
    reasoning += sum((s.get("reasoning_chars") or 0) for r in records for s in r.get("per", []))
    errors = [{"section": r["section"], "case": r.get("case"), "err": r["err"]}
              for r in records if r.get("err")]
    errors += [{"section": "conc", "n": r["n"], "rep": r["rep"], "errors": r["errors"]}
               for r in records if r.get("section") == "conc" and r.get("errors")]
    return {
        "kind": "speedtest", "version": RESULT_VERSION,
        "tested_at": started_at, "preset": preset, "model_id": model_id,
        "duration_s": round(time.time() - t_start, 1),
        "engine": engine, "limits": limits,
        "prompt_set": prompt_set(prompts),
        "thinking": {"requested": "off", "reasoning_chars": reasoning,
                     "measured_on": "thinking" if thought else "answer"},
        "cards": cards,
        "cold_start": cold,
        "other_models_running": sorted(set(others_before) | set(others_after)),
        "sensors_available": bool(samples),
        "rows": rows, "headline": headline(rows, records),
        "skipped": skipped, "errors": errors,
        "_records": records, "_samples": samples,
    }


def _tool_output(turn: int) -> str:
    """About 1K tokens of new text per turn, the size of a file read or a test log."""
    rng = random.Random(f"swapctl-speed-v2:agent:{turn}")
    return ("Tool result:\n\n" + _gen_code(rng, 3400)
            + "\n\nExplain in a few paragraphs of plain text what this result shows and what you would check next.")


def agent_depth(text: str, est_tokens: int, cfg: dict, ctx: int | None) -> tuple[int, str] | None:
    """(depth in K, conversation start of that size), or None when no depth fits."""
    grown = cfg["turns"] * 1700 + (cfg["turns"] + 1) * cfg["max_tokens"]
    for k in cfg["depths"]:
        if fits(k * 1000 + grown, 0, ctx) and est_tokens >= k * 1000:
            return k, text[:int(len(text) * k * 1000 / est_tokens)]
    return None


def _agent_leg(base: str, model: str, prompt: dict, cfg: dict, ctx: int | None,
               records: list[dict], skipped: list[dict], report, check) -> None:
    """One conversation as a tool loop sends it: the whole history every turn,
    replies returned as the server sent them. The first turn only builds the
    context. step_s is what the user waits for a step of max_tokens tokens."""
    got = agent_depth(prompt["text"], prompt["est_tokens"], cfg, ctx)
    if not got:
        skipped.append({"section": "agent", "case": "agent", "reason": "context"})
        for _ in range(cfg["turns"] + 1):
            report("agent steps skipped (context)")
        return
    depth, text = got
    messages: list[dict] = [{"role": "user", "content": _nonce_read(text)}]
    failed = False
    for turn in range(cfg["turns"] + 1):
        check()
        if failed:
            report("agent step skipped (error)")
            continue
        if turn:
            messages.append({"role": "user", "content": _tool_output(turn)})
        r = stream_chat(base, model, messages, cfg["max_tokens"])
        messages.append(r.pop("_reply", None) or {"role": "assistant", "content": ""})
        n = r.get("completion_tokens") or 0
        step = None
        if not r["err"] and r.get("decode_tps") and n >= cfg["min_tokens"]:
            step = r["ttft"] + (cfg["max_tokens"] - 1) / r["decode_tps"]
        records.append({"section": "agent", "case": f"turn {turn}", "turn": turn, "depth_k": depth, "step_s": step, **r})
        failed = bool(r["err"])
        report(f"agent step {turn}/{cfg['turns']}" + (f": {step:.1f} s" if step and turn else ""))


def _ttft_leg(base: str, model: str, long_text: str, arrivals: list[float]) -> dict:
    res: dict = {}
    t0 = time.monotonic()

    def call(key, content, max_tokens):
        r = stream_chat(base, model, content, max_tokens)
        res[key] = {"start": r["t0"] - t0, "ttft": r["ttft"], "end": r["end"] - t0, "err": r["err"],
                    "reasoning_chars": r["reasoning_chars"]}

    th = [threading.Thread(target=call, args=("long", _nonce_read(long_text), 8))]
    th[0].start()
    for i, a in enumerate(arrivals):
        time.sleep(max(0.0, t0 + a - time.monotonic()))
        content = f"Request {uuid.uuid4().hex[:12]}. " + _SHORT_QUESTION
        t = threading.Thread(target=call, args=(f"s{i}", content, 32))
        t.start()
        th.append(t)
    for t in th:
        t.join()
    return {"long": res.get("long"), "short": [res.get(f"s{i}") or {} for i in range(len(arrivals))]}


def _conc_leg(base: str, model: str, texts: list[str], max_tokens: int) -> dict:
    n = len(texts)
    res: list[dict | None] = [None] * n
    bar = threading.Barrier(n)

    def w(i):
        bar.wait()
        res[i] = stream_chat(base, model, _nonce_run(texts[i]), max_tokens)

    th = [threading.Thread(target=w, args=(i,)) for i in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return conc_aggregate([r for r in res if r is not None], n)


def conc_aggregate(res: list[dict], n: int) -> dict:
    t0 = min(r["t0"] for r in res)
    tend = max(r["end"] for r in res)
    firsts = [r["first"] for r in res if r.get("first") is not None]
    lasts = [r["last"] for r in res if r.get("last") is not None]
    ttfts = [r["ttft"] for r in res if r.get("ttft") is not None]
    tot = sum(r.get("completion_tokens") or 0 for r in res)
    span = (max(lasts) - min(firsts)) if firsts and lasts else 0
    return {"n": n, "wall": tend - t0, "total_tokens": tot,
            "agg_tps_wall": tot / (tend - t0) if tend > t0 else None,
            "agg_decode_tps": tot / span if span > 0 else None,
            "median_ttft": statistics.median(ttfts) if ttfts else None,
            "max_ttft": max(ttfts) if ttfts else None,
            "errors": sum(1 for r in res if r.get("err")) + (n - len(res)),
            "per": [{k: r.get(k) for k in ("ttft", "decode_tps", "prompt_tokens", "completion_tokens",
                                            "finish", "err", "sha", "reasoning_chars")} for r in res]}


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def store(model_id: str, result: dict, run_id: str = "") -> dict:
    """Append the run (without raw records) to the model's speed_history and
    write the raw requests and sensor series to a run file. -> stored entry."""
    from . import registry, runlog

    entry = {k: v for k, v in result.items() if not k.startswith("_")}
    if run_id:
        try:
            w = runlog.RunWriter(run_id, {"model_id": model_id, "test_type": "speed",
                                          "started_at": result.get("tested_at"),
                                          "settings": {"preset": result.get("preset")},
                                          "environment": result.get("engine")})
            for i, r in enumerate(result.get("_records") or []):
                w.add_question({"id": f"{r.get('section')}-{i}", **r})
            w.write({"status": "complete", "finished_at": _now_iso(), "rows": entry.get("rows"),
                     "sensors": _compact(result.get("_samples") or [])})
            entry["run_id"] = run_id
        except Exception:
            log.exception("speed: run file for %s not written", model_id)
    rec = registry.get(model_id)
    if rec is None:
        raise SwapctlError(f"model not in registry: {model_id}")
    hist = list(rec.speed_history or [])
    hist.append(entry)
    runs = [e for e in hist if e.get("kind") == "speedtest"]
    drop = {id(e) for e in runs[:-HISTORY_CAP]}
    rec.speed_history = [e for e in hist if id(e) not in drop]
    c1 = (entry.get("headline") or {}).get("c1_decode")
    if c1:
        tr = dict(rec.test_results or {})
        tr["best_speed"] = c1
        rec.test_results = tr
    registry.upsert(rec)
    return entry


def _compact(samples: list[dict]) -> dict:
    if not samples:
        return {"available": False}
    t0 = samples[0]["t"]
    keys = sorted({k for s in samples for k in s} - {"t"})
    return {"available": True, "t0": t0,
            **{k: [None if s.get(k) is None else round(s[k], 3) for s in samples] for k in keys},
            "dt_s": [round(s["t"] - t0, 2) for s in samples]}


def runs_of(rec) -> list[dict]:
    """Speed-test runs on a registry record, oldest first. Entries the removed
    per-backend benchmark left behind have no kind and are not runs."""
    return [e for e in (getattr(rec, "speed_history", None) or []) if e.get("kind") == "speedtest"]


def latest(rec) -> dict | None:
    r = runs_of(rec)
    return r[-1] if r else None


def outdated(run: dict | None) -> bool:
    """No run yet, or one measured with an earlier method: its numbers do not compare."""
    return not run or (run.get("version") or 1) < RESULT_VERSION
