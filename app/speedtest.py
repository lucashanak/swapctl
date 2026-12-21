"""Speed test: serving metrics of one model over HTTP, through llama-swap.

The method is the scoreboard used for engine work, so its numbers line up with
an engine comparison run by hand:

  c1       single-stream decode on a code and a prose prompt, 512 tokens
  prefill  wall time of a long prompt with 8 output tokens, at 8K/31K/43K/175K
  ttft     short requests arriving while a 43K prompt prefills
  conc     C4 and C8: N streams released together, aggregate decode, aggregate
           wall and median time to first token
  sensors  peak GTT above idle, energy per token, mean shader clock and PPT

Every request is greedy, thinking off (`enable_thinking: false`, and any
reasoning that still comes back is counted and recorded), and starts with a
unique nonce so no server can reuse a cached prefix. A warm-up request (which
also loads the model and gives the load time) and one uncounted 31K prefill
come first. Each value is the median over repeated legs, with min and max.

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

RESULT_VERSION = 1
HISTORY_CAP = 20

# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

_C1 = {"cases": ["code_5k", "prose_4k"], "reps": 2, "max_tokens": 512}

PRESETS: dict[str, dict] = {
    # ~3-5 min on a 35B-A3B MoE: single stream, C8, one prefill depth.
    "quick": {
        "warm_prefill": "prose_31k",
        "sections": [
            ("c1", _C1),
            ("prefill", {"cases": ["prose_31k"], "reps": 2}),
            ("conc", {"levels": [8], "reps": 2, "max_tokens": 512}),
        ],
    },
    # Every scoreboard row.
    "full": {
        "warm_prefill": "prose_31k",
        "sections": [
            ("c1", _C1),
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

    gufo's --context is per session. llama-server's -c is shared by its
    --parallel slots unless --kv-unified, so one request gets c / parallel.
    """
    try:
        toks = shlex.split(cmd.replace("\\\n", " "))
    except ValueError:
        toks = cmd.split()
    is_gufo = any(Path(t).name == "gufo" for t in toks[:6])
    ctx = _int(_flag(toks, ("--context", "-c", "--ctx-size")))
    sessions = _int(_flag(toks, ("--sessions", "-j") if is_gufo else ("--parallel", "-np")))
    per_request = ctx
    if ctx and not is_gufo and sessions and sessions > 1 and not (
            "--kv-unified" in toks or "-kvu" in toks):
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

def _find_gpu() -> dict | None:
    from . import runlog
    return runlog._find_gpu_sysfs()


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
    """0.2 s samples of shader clock, package power (PPT), GTT and VRAM used.
    A no-op without amdgpu sysfs."""

    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.samples: list[dict] = []
        self._paths = _find_gpu()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def available(self) -> bool:
        return self._paths is not None

    def read(self) -> dict:
        dev, hw = self._paths["dev"], self._paths["hwmon"]
        ppt = _read_num(hw + "/power1_input", 1e6)
        if ppt is None:
            ppt = _read_num(hw + "/power1_average", 1e6)
        return {"t": time.time(), "sclk": _read_sclk(dev, hw), "ppt": ppt,
                "gtt": _read_num(dev + "/mem_info_gtt_used", 2 ** 30),
                "vram": _read_num(dev + "/mem_info_vram_used", 2 ** 30)}

    def idle(self, seconds: float = 1.0) -> dict:
        if not self._paths:
            return {}
        s = []
        end = time.time() + seconds
        while time.time() < end:
            s.append(self.read())
            time.sleep(0.1)
        out = {}
        for k in ("gtt", "vram"):
            vals = [x[k] for x in s if x.get(k) is not None]
            if vals:
                out[k] = statistics.median(vals)
        return out

    def start(self) -> None:
        if self._paths:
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
    reasoning_chars = 0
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
            reasoning_chars += len(r)
    return {"first": first, "last": last, "usage": usage, "finish": finish, "chunks": chunks,
            "text": "".join(content), "reasoning_chars": reasoning_chars, "timings": timings}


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
            "draft_accept_pct": accept, "sha": hashlib.sha1(s["text"].encode()).hexdigest()[:12]}


def _body(model: str, content: str, max_tokens: int, stream: bool) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    else:
        body["cache_prompt"] = False
    return body


def stream_chat(base: str, model: str, content: str, max_tokens: int, timeout: float = 1800.0) -> dict:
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


def _row(key: str, label: str, values: list[float], better: str) -> dict | None:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    m = statistics.median(vals)
    text = _fmt(m, m) + (f" [{_fmt(min(vals), m)}–{_fmt(max(vals), m)}]" if len(vals) > 1 else "")
    return {"key": key, "label": label, "better": better, "median": round(m, 4),
            "min": round(min(vals), 4), "max": round(max(vals), 4), "n": len(vals),
            "values": [round(v, 4) for v in vals], "text": text}


def _window(samples: list[dict], a: float, b: float) -> dict | None:
    w = [s for s in samples if a <= s["t"] <= b and s.get("ppt") is not None]
    if len(w) < 2:
        return None
    joules = sum((w[i + 1]["t"] - w[i]["t"]) * w[i]["ppt"] for i in range(len(w) - 1))
    sclk = [s["sclk"] for s in w if s.get("sclk") is not None]
    return {"J": joules, "ppt": statistics.mean(s["ppt"] for s in w),
            "sclk": statistics.mean(sclk) if sclk else None}


def summarize(records: list[dict], sensors: list[dict] | None = None,
              windows: dict | None = None, idle: dict | None = None) -> list[dict]:
    """Rows in scoreboard order from the run's raw records. Errored records do
    not count; a C-level rep with any errored stream is dropped whole."""
    sensors = sensors or []
    windows = windows or {}
    idle = idle or {}
    out: list[dict] = []
    keyed: dict[str, list] = {}
    order: list[tuple[str, str, str]] = []

    def add(key, label, value, better):
        if value is None:
            return
        if key not in keyed:
            keyed[key] = []
            order.append((key, label, better))
        keyed[key].append(value)

    for r in records:
        sec = r.get("section")
        if sec == "load":
            add("load_s", "load + first reply (s)", r.get("wall"), "lo")
        elif sec == "c1" and not r.get("err"):
            kind = r["case"].split("_")[0]
            add(f"c1_decode_{kind}", f"C1 decode {kind} (tok/s)", r.get("decode_tps"), "hi")
    for r in records:
        if r.get("section") == "c1" and not r.get("err"):
            kind = r["case"].split("_")[0]
            add(f"c1_accept_{kind}", f"C1 draft acceptance {kind} (%)", r.get("draft_accept_pct"), "info")
    for r in records:
        if r.get("section") == "conc" and not r.get("errors"):
            n = r["n"]
            add(f"conc{n}_agg_decode", f"CONC{n} aggregate decode (tok/s)", r.get("agg_decode_tps"), "hi")
            add(f"conc{n}_agg_wall", f"CONC{n} aggregate wall (tok/s)", r.get("agg_tps_wall"), "hi")
            add(f"conc{n}_ttft", f"CONC{n} median TTFT (s)", r.get("median_ttft"), "lo")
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

    if sensors:
        for k, label in (("gtt", "peak GTT above idle (GiB)"), ("vram", "peak VRAM above idle (GiB)")):
            vals = [s[k] for s in sensors if s.get(k) is not None]
            if vals and idle.get(k) is not None:
                peak = max(vals) - idle[k]
                if k == "gtt" or peak > 0.05:
                    add(f"{k}_peak", label, peak, "lo")
        for r in records:
            if r.get("section") != "prefill" or r.get("err") or not r.get("prompt_tokens"):
                continue
            if r["case"] not in ("code_43k", "code_175k", "prose_31k"):
                continue
            w = _window(sensors, r["e0"], r["e1"])
            if w:
                d = _DEPTH_LABEL.get(r["case"], r["case"])
                add(f"prefill_{d.lower()}_energy", f"prefill {d} energy (mJ/prompt token)",
                    w["J"] / r["prompt_tokens"] * 1e3, "lo")
        cw = windows.get("conc")
        if cw:
            w = _window(sensors, cw[0], cw[1])
            toks = sum(r.get("total_tokens") or 0 for r in records
                       if r.get("section") == "conc" and not r.get("errors"))
            levels = "+".join(f"C{n}" for n in sorted({r["n"] for r in records if r.get("section") == "conc"}))
            if w and toks:
                add("conc_energy", f"{levels} energy (J/output token)", w["J"] / toks, "lo")
            if w:
                add("conc_sclk", "conc mean sclk (MHz)", w["sclk"], "info")
                add("conc_ppt", "conc mean PPT (W)", w["ppt"], "info")

    for key, label, better in order:
        row = _row(key, label, keyed[key], better)
        if row:
            out.append(row)
    return out


def headline(rows: list[dict], records: list[dict]) -> dict:
    """The few numbers the model table shows."""
    by = {r["key"]: r for r in rows}
    c1 = [r["decode_tps"] for r in records
          if r.get("section") == "c1" and not r.get("err") and r.get("decode_tps")]
    conc = [k for k in by if re.fullmatch(r"conc\d+_agg_decode", k)]
    top = max(conc, key=lambda k: int(re.search(r"\d+", k).group())) if conc else None
    pf = [k for k in by if re.fullmatch(r"prefill_\d+k_tps", k)]
    deepest = max(pf, key=lambda k: int(re.search(r"\d+", k).group())) if pf else None
    return {
        "c1_decode": round(statistics.median(c1), 1) if c1 else None,
        "conc_agg_decode": round(by[top]["median"], 1) if top else None,
        "conc_level": int(re.search(r"\d+", top).group()) if top else None,
        "prefill_tps": round(by[deepest]["median"]) if deepest else None,
        "prefill_depth": by[deepest]["label"].split()[1] if deepest else None,
        "gtt_peak_gib": round(by["gtt_peak"]["median"], 2) if "gtt_peak" in by else None,
    }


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
            cases += cfg["cases"]
        elif sec == "ttft":
            cases.append(cfg["long"])
        elif sec == "conc":
            cases += _CONC_PROMPTS[:max(cfg["levels"])]
    return list(dict.fromkeys(cases))


def _steps(preset: str) -> int:
    n = 2  # warm + uncounted prefill
    for sec, cfg in plan(preset):
        if sec in ("c1", "prefill"):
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
        _unload(base, model_id)
        running = _running(base)
        cold = model_id not in running  # also true when it was not loaded to begin with
        others_before = [m for m in running if m != model_id]
        sensors = Sensors()
        idle = sensors.idle()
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
                    for rep in range(cfg["reps"]):
                        for case in cfg["cases"]:
                            check()
                            p = prompts[case]
                            if not fits(p["est_tokens"], cfg["max_tokens"], limits["ctx_per_request"]):
                                skipped.append({"section": sec, "case": case, "reason": "context"})
                                report(f"C1 {case} skipped (context)")
                                continue
                            r = stream_chat(base, model_id, _nonce_run(p["text"]), cfg["max_tokens"])
                            records.append({"section": "c1", "case": case, "rep": rep, **r})
                            report(f"C1 {case} rep {rep + 1}/{cfg['reps']}"
                                   + (f": {r['decode_tps']:.1f} tok/s" if r.get("decode_tps") else ""))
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
                            records.append({"section": "conc", "rep": rep, **agg})
                            report(f"C{n} rep {rep + 1}/{cfg['reps']}: "
                                   + (f"{agg['agg_decode_tps']:.0f} tok/s" if agg.get("agg_decode_tps") else "error"))
                    windows["conc"] = (c0, time.time())
        finally:
            samples = sensors.stop()
            others_after = [m for m in _running(base) if m != model_id]

    rows = summarize(records, samples, windows, idle)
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
        "thinking": {"requested": "off", "reasoning_chars": reasoning},
        "cold_start": cold,
        "other_models_running": sorted(set(others_before) | set(others_after)),
        "sensors_available": bool(samples),
        "rows": rows, "headline": headline(rows, records),
        "skipped": skipped, "errors": errors,
        "_records": records, "_samples": samples,
    }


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
    return {"available": True, "t0": t0,
            **{k: [None if s.get(k) is None else round(s[k], 3) for s in samples]
               for k in ("sclk", "ppt", "gtt", "vram")},
            "dt_s": [round(s["t"] - t0, 2) for s in samples]}


def runs_of(rec) -> list[dict]:
    """Speed-test runs on a registry record, oldest first. Entries the removed
    per-backend benchmark left behind have no kind and are not runs."""
    return [e for e in (getattr(rec, "speed_history", None) or []) if e.get("kind") == "speedtest"]


def latest(rec) -> dict | None:
    r = runs_of(rec)
    return r[-1] if r else None
