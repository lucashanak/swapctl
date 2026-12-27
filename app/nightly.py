"""Night tests: fills in missing IQ, agent and speed results while nobody uses the machine.

Runs inside a daily time window (Options page). It starts only when no request came for a
while, gives the card back as soon as somebody else asks for another model on it or another
tool takes the GPU lock, and continues a broken-off IQ test from its saved answers."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import threading
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, available_timezones

from .config import settings

log = logging.getLogger("swapctl.nightly")

SETTINGS_FILE = Path("/var/lib/swapctl/nightly.json")
STATE_FILE = Path("/var/lib/swapctl/nightly_state.json")
DEFAULTS = {"enabled": False, "start": "23:00", "end": "06:00", "timezone": "UTC", "idle_minutes": 15,
            "iq": True, "speed": True, "changed": True, "skip": []}
MIN_SIZE = 10 * 1024**3        # embeddings, speech and OCR models are smaller; the batch buttons use the same limit
MIN_LEFT = 30                  # minutes of the window a new test needs
MAX_FAILURES = 2
_state_lock = threading.Lock()
_status = {"text": ""}


# ---- settings and history

def _read(path: Path, default: dict) -> dict:
    try:
        data = json.loads(path.read_text())
        return {**default, **{k: v for k, v in data.items() if k in default}}
    except (OSError, ValueError, AttributeError):
        return json.loads(json.dumps(default))


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def get_settings() -> dict:
    return _read(SETTINGS_FILE, DEFAULTS)


def set_settings(**new) -> dict:
    s = {**get_settings(), **{k: v for k, v in new.items() if k in DEFAULTS}}
    for k in ("start", "end"):
        s[k] = datetime.strptime(str(s[k]).strip(), "%H:%M").strftime("%H:%M")
    if s["start"] == s["end"]:
        raise ValueError("start and end must differ")
    if s["timezone"] not in available_timezones():
        raise ValueError(f"unknown time zone {s['timezone']!r}")
    s["idle_minutes"] = min(240, max(1, int(s["idle_minutes"])))
    s["skip"] = sorted({str(x) for x in s["skip"]})
    _write(SETTINGS_FILE, s)
    return s


def get_state() -> dict:
    return _read(STATE_FILE, {"failures": {}, "log": []})


def minutes_left(s: dict, now: datetime) -> int:
    """Minutes until the window closes, 0 outside it."""
    t = now.astimezone(ZoneInfo(s["timezone"]))
    m = t.hour * 60 + t.minute
    a, b = (int(x[:2]) * 60 + int(x[3:]) for x in (s["start"], s["end"]))
    inside = a <= m < b if a < b else m >= a or m < b
    return (b - m) % 1440 if inside else 0


# ---- what is missing

def _eligible() -> list:
    from . import registry, swap_config

    blocks = swap_config.all_models()
    out = []
    for r in registry.list_all():
        b = blocks.get(r.model_id)
        if (b is None or b.get("unlisted") or r.model_id.startswith("npu/") or (r.size_bytes or 0) < MIN_SIZE
                or "image" in (r.model_tags or [])):
            continue
        out.append(r)
    return out


def _iq_time(r) -> float:
    """Rough seconds of a quick IQ test: from the model's IQ result, else from its measured speed; unknown last."""
    from . import speedtest

    iq = (r.test_results or {}).get("iq3") or {}
    if iq.get("duration") and iq.get("total"):
        return iq["duration"] / iq["total"] * 39
    head = (speedtest.latest(r) or {}).get("headline") or {}
    rate = head.get("conc_agg_decode") or head.get("c1_decode")
    return 39 * 3000 / rate if rate else float("inf")


def missing(s: dict, failures: dict | None = None) -> list[tuple[str, str]]:
    """(model, test type) still to run: speed first, it takes minutes, then every quick IQ test, and only when none is left the full ones.
    IQ tests go from the fastest model to the slowest."""
    from . import auto, iq3, speedtest, tester

    failures = failures or {}
    unplugged = bool(auto.missing())
    quick, full, speed = [], [], []
    short = bool(iq3.quick_ids())
    for r in sorted(_eligible(), key=_iq_time):
        mid, tr, now = r.model_id, r.test_results or {}, tester.engine_sig(r.model_id)
        if mid in s["skip"] or (unplugged and auto.device(mid) != "igpu"):
            continue            # with the eGPU gone its models would only fail and be given up
        todo = None             # answers do not depend on the engine version, so an IQ result stays valid
        if s["iq"] and iq3.available() and (not tr.get("iq3") or tr["iq3"].get("quick")):
            todo = "quick" if short and not tr.get("iq3") else "iq3"
        elif s["iq"] and iq3.agent_available() and not tr.get("agent3"):
            todo = "agent3"
        if todo and failures.get(f"{mid} {todo} {now}", 0) < MAX_FAILURES:
            (quick if todo == "quick" else full).append((mid, todo))
        if s["speed"]:
            last = speedtest.latest(r)
            changed = bool(last and s["changed"] and (last.get("engine") or {}).get("cmd")
                           and tester.cmd_sig(last["engine"]["cmd"]) != now)
            if (speedtest.outdated(last) or changed) and failures.get(f"{mid} speed {now}", 0) < MAX_FAILURES:
                speed.append((mid, "speed"))
    return speed + (quick or full)


# ---- who else uses the machine

def _local(ip: str) -> bool:
    ip = ip.removeprefix("ip:")
    return ip.startswith("127.") or ip in ("::1", "")


def traffic() -> dict:
    """{"inflight": [(model, is ours)], "last": time of the last finished request from elsewhere or None}."""
    base = settings.swap_endpoint.rstrip("/")
    inflight = []
    with urllib.request.urlopen(base + "/api/events", timeout=5) as r:
        for _ in range(200):
            line = r.readline()
            if not line:
                break
            if line.startswith(b"data:"):
                d = json.loads(line[5:])
                if d.get("type") == "inflight":
                    x = json.loads(d["data"])
                    inflight = [(q.get("model") or "", _local(q.get("remote_ip") or "")) for q in x.get("requests") or []]
                    break
    with urllib.request.urlopen(base + "/api/metrics/activity?limit=300", timeout=5) as r:
        d = json.load(r)
    rows = d if isinstance(d, list) else next((v for v in d.values() if isinstance(v, list)), [])
    times = [datetime.fromisoformat(x["timestamp"][:19] + "+00:00") for x in rows
             if x.get("timestamp") and not _local(str(x.get("src") or ""))]
    return {"inflight": inflight, "last": max(times, default=None)}


def _resolve(name: str, blocks: dict) -> str:
    for n in (name, name.split("/", 1)[-1]):
        if n in blocks:
            return n
        for mid, b in blocks.items():
            if n in (b.get("aliases") or []):
                return mid
    return name


def _in_the_way(job: dict, inflight: list[tuple[str, bool]]) -> str | None:
    """The model somebody else waits for on the card of this job."""
    from . import swap_config

    blocks = swap_config.all_models()
    for name, ours in inflight:
        if ours or name.startswith("npu/"):
            continue
        mid = _resolve(name, blocks)
        if job["test_type"] == "speed":
            return mid
        card = swap_config.device_of(blocks.get(mid) or {})
        if mid != job["model_id"] and ("both" in (card, job["device"]) or card == job["device"]):
            return mid
    return None


def lock_taken(path: str) -> bool:
    if not path:
        return False
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o644)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


# ---- one step

def _note_finished(jobs: list[dict]) -> None:
    from . import tester

    with _state_lock:
        st = get_state()
        for j in jobs:
            kind = "quick" if j.get("quick") else j["test_type"]
            key = f"{j['model_id']} {kind} {tester.engine_sig(j['model_id'])}"
            res = j.get("result") or {}
            if j["status"] == "done":
                st["failures"].pop(key, None)
                if j["test_type"] == "speed":
                    head = res.get("headline") or {}
                    what = f"{head.get('c1_decode')} t/s" + (
                        f" · agent step {head['agent_step_s']} s" if head.get("agent_step_s") else "")
                else:
                    agent = (res.get("agent") or {}).get("score")
                    what = " · ".join(x for x in (f"IQ {res['score']}%" if "score" in res else "",
                                                  f"agent {agent}%" if agent is not None else "") if x)
            elif j["status"] == "paused":
                what = j.get("note") or ""
            else:
                what = str(j.get("error") or "")[:200]
                if j["status"] == "error":
                    st["failures"][key] = st["failures"].get(key, 0) + 1
            st["log"].append({"ts": j.get("finished_at") or datetime.now(timezone.utc).isoformat(), "model_id": j["model_id"],
                              "test": {"quick": "quick IQ", "iq3": "full IQ", "agent3": "agent"}.get(kind, kind),
                              "status": j["status"], "what": what})
        st["log"] = st["log"][-40:]
        _write(STATE_FILE, st)


def tick(now: datetime | None = None) -> str:
    """One look at the machine; returns what the service is doing."""
    from . import tester

    now = now or datetime.now(timezone.utc)
    s = get_settings()
    ended = tester.take_finished_night_jobs()
    if ended:
        _note_finished(ended)
    mine, others = tester.active_jobs()
    left = minutes_left(s, now) if s["enabled"] else 0
    if not mine and not left:
        return "off" if not s["enabled"] else "waiting for the night"
    try:
        t = traffic()
    except (OSError, ValueError, KeyError, TypeError) as e:
        if left:
            return f"cannot see the traffic: {type(e).__name__}"
        t = {"inflight": [], "last": now}
    if mine:
        measuring = any(j["test_type"] == "speed" and j["status"] == "running" for j in mine)
        why_all = ("the night window ended" if not left else "another test was queued" if others
                   else "the GPU lock was taken" if not measuring and lock_taken(settings.speed_gpu_lock) else None)
        for j in mine:
            other = None if why_all else _in_the_way(j, t["inflight"])
            if why_all or other:
                tester.pause_job(j["job_id"], why_all or f"{other} was needed")
        if why_all:
            return f"paused: {why_all}"
        mine, others = tester.active_jobs()
    if others:
        return "waiting: other tests are in the queue"
    if left < MIN_LEFT:
        return "finishing" if mine else "too little time left for another test"
    foreign = any(not ours for _, ours in t["inflight"])
    if foreign or (t["inflight"] and not mine) or (t["last"] and now - t["last"] < timedelta(minutes=s["idle_minutes"])):
        return "testing" if mine else "waiting for a quiet moment"
    if not mine and lock_taken(settings.speed_gpu_lock):
        return "waiting for the GPU lock"
    todo = missing(s, get_state()["failures"])
    if any(j["test_type"] == "speed" for j in mine):
        return "testing"
    if todo and todo[0][1] == "speed":
        if not mine:                    # it measures alone; a running IQ test ends first
            tester.enqueue(todo[0][0], "speed", preset="quick", night=True)
        return "testing"
    busy = {j["device"] for j in mine}
    running = {j["model_id"] for j in mine}
    for mid, kind in todo:
        dev = tester.placement(mid)[0]
        if mid in running or dev in busy or "both" in busy or (dev == "both" and busy):
            continue
        tester.enqueue(mid, "iq3" if kind == "quick" else kind, night=True, quick=kind == "quick")
        busy.add(dev)
    return "testing" if busy else "nothing is missing"


def overview() -> dict:
    s = get_settings()
    st = get_state()
    todo = missing(s, st["failures"])
    names = {"quick": "quick IQ", "iq3": "full IQ + agent", "agent3": "agent", "speed": "speed"}
    return {**s, "models": [r.model_id for r in _eligible()], "todo": [(m, names[k]) for m, k in todo],
            "status": _status["text"], "log": list(reversed(st["log"]))[:15],
            "given_up": sorted({" ".join(k.split()[:2]) for k, n in st["failures"].items() if n >= MAX_FAILURES})}


def _loop() -> None:
    wait = threading.Event()
    while True:
        try:
            _status["text"] = tick()
        except Exception as e:
            log.exception("night tests: step failed")
            _status["text"] = f"error: {e}"[:200]
        wait.wait(5 if _status["text"] in ("testing", "finishing") else 20)


def start() -> None:
    threading.Thread(target=_loop, name="swapctl-nightly", daemon=True).start()
