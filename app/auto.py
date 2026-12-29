"""The virtual model "auto": up to three real models in order of preference (Options page).

A request goes to the first model whose cards are free. A card is taken while a development
window or a manual test holds it, or while somebody else's model is computing on it. Runs as
its own service (app.auto_server); this module holds the settings and the decision."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

import httpx

from . import SwapctlError, gpus, nightly, swap_config
from .config import settings

log = logging.getLogger("uvicorn.error")
SETTINGS_FILE = Path("/var/lib/swapctl/auto.json")
STATE_FILE = Path("/run/swapctl-auto.json")      # written by the service, shown on the Options page
TESTS_FILE = Path("/run/swapctl-tests.json")     # written by the tester: {"pid", "cards", "manual"}
WINDOW_FILE = Path("/run/gpu-window")            # "<igpu|dgpu|both|none> <pid> <name>", by the holder of the GPU lock
NAME = "auto"
SLOTS = ("primary", "secondary", "third")
DEFAULTS = {"primary": "", "secondary": "", "third": "", "back_minutes": 1, "pool_first": "", "pool_second": ""}
POOL = "pool"                                   # see app.pool; may stand in a slot like a real model
BUSY_PERCENT = 20
COOLDOWN_S = 300                                 # a model that failed to load is left out this long
BACK_WAIT_S = 180                                # "return now" waits this long for running answers
RESTART_S = 20                                   # its llama-swap did not answer, probably a restart


def get_settings() -> dict:
    return nightly._read(SETTINGS_FILE, DEFAULTS)


def set_settings(**new) -> dict:
    s = {**get_settings(), **{k: v for k, v in new.items() if k in DEFAULTS}}
    s["back_minutes"] = int(s["back_minutes"])
    if not 0 <= s["back_minutes"] <= 240:
        raise ValueError("minutes must be 0 to 240")
    known = models()
    chosen = [s[k] for k in SLOTS if s[k]]
    pair = [s[k] for k in ("pool_first", "pool_second") if s[k]]
    for m in chosen + pair:
        if m not in known and not (m == POOL and m in chosen):
            raise ValueError(f"unknown model: {m}")
    if len(pair) == 2 and (device(pair[0]) == device(pair[1]) or "both" in map(device, pair)):
        raise ValueError("the two models of the pool must run on different cards")
    if POOL in chosen and not pair:
        raise ValueError("choose the models of the pool first")
    if len(set(chosen)) != len(chosen):
        raise ValueError("each model can be chosen only once")
    nightly._write(SETTINGS_FILE, s)
    return s


# ---- models

_cache: dict = {"key": None, "models": {}, "xtx": set()}


def _load() -> dict:
    paths = [p for p in (swap_config._path(), swap_config.xtx_path()) if p]
    key = tuple((str(p), p.stat().st_mtime_ns if p.exists() else 0) for p in paths)
    if key != _cache["key"]:
        _cache.update(models=swap_config.all_models(), xtx=swap_config.xtx_model_ids(), key=key)
    return _cache


def models() -> dict:
    try:
        return _load()["models"]
    except (SwapctlError, OSError):
        return _cache["models"]


def resolve(name: str) -> str:
    """The model id behind an alias or the peer spelling xtx/<id>."""
    blocks = models()
    name = name.removeprefix("xtx/")
    if name in blocks:
        return name
    return next((m for m, b in blocks.items() if name in (b.get("aliases") or [])), name)


def device(model_id: str) -> str:
    return swap_config.device_of(models().get(model_id) or {})


def endpoint(model_id: str) -> str:
    models()
    return (settings.swap_xtx_endpoint if model_id in _cache["xtx"] else settings.swap_endpoint).rstrip("/")


def _split(card: str) -> set[str]:
    return {"igpu", "dgpu"} if card == "both" else {card} & {"igpu", "dgpu"}


# ---- who holds the cards

def _alive(pid) -> bool:
    return str(pid).isdigit() and Path(f"/proc/{pid}").exists()


def publish_tests(jobs: list[dict]) -> None:
    """The tester calls this whenever its running jobs change."""
    cards, manual = set(), set()
    for j in jobs:
        c = _split(j.get("device") or "both")
        cards |= c
        if not j.get("night"):
            manual |= c
    try:
        nightly._write(TESTS_FILE, {"pid": os.getpid(), "cards": sorted(cards), "manual": sorted(manual)})
    except OSError:
        pass


def _tests() -> dict:
    t = nightly._read(TESTS_FILE, {"pid": 0, "cards": [], "manual": []})
    return t if _alive(t["pid"]) else {"cards": [], "manual": []}


def missing() -> dict[str, str]:
    """An eGPU can be unplugged; its card then disappears from the system."""
    here = gpus.cards()
    if here and not any(not c["integrated"] for c in here):
        return {"dgpu": "the discrete GPU is not connected"}
    return {}


def taken() -> dict[str, str]:
    """card -> reason, for cards that development or a manual test holds. A lock whose
    holder does not say which card it needs counts for both."""
    tests = _tests()
    out = missing() | {c: "a test is running" for c in tests["manual"]}
    if not nightly.lock_taken(settings.speed_gpu_lock):
        return out
    try:
        card, pid, name = (WINDOW_FILE.read_text().split(None, 2) + ["", "", ""])[:3]
    except OSError:
        card = pid = name = ""
    if card in ("igpu", "dgpu", "both", "none") and _alive(pid):
        return out | {c: f"development window {name.strip()}" for c in _split(card)}
    if tests["cards"]:
        return out | {c: "a test is running" for c in tests["cards"]}
    return out | {c: "development window" for c in ("igpu", "dgpu")}


def cooldown(model_id: str, text: bytes) -> float:
    """How long to leave out a model that answered with an error. One that was stopped from
    outside (a window took its card, somebody unloaded it) is not broken."""
    stopped = b"model unloaded" in text or b"engine was stopped" in text.lower()
    return RESTART_S if stopped or _split(device(model_id)) & set(taken()) else COOLDOWN_S


def loaded() -> set[str]:
    out = set()
    for ep in {settings.swap_endpoint, settings.swap_xtx_endpoint} - {"", None}:
        try:
            r = httpx.get(ep.rstrip("/") + "/running", timeout=3.0).json()
            out |= {resolve(x["model"]) for x in r.get("running") or []}
        except (httpx.HTTPError, ValueError, KeyError):
            pass
    return out


def computing() -> set[str]:
    """Cards that are working right now."""
    out = set()
    for _ in range(3):
        for c in gpus.cards():
            if (gpus._read_int(c["dev"] / "gpu_busy_percent") or 0) >= BUSY_PERCENT:
                out.add("igpu" if c["integrated"] else "dgpu")
        time.sleep(0.15)
    return out


# ---- the decision

class Chooser:
    def __init__(self) -> None:
        from . import pool
        self.pool = pool.Pool()
        self.cold: set[str] = set()      # pool models whose last request had to load them
        self.per_model: dict[str, int] = {}
        self.draining = 0.0
        self.current = ""
        self.last_used = 0.0
        self.active = 0
        self.failed: dict[str, float] = {}
        self.returning = ""              # "return now": requests for "auto" wait for this model
        self.back = {"busy": False, "text": ""}
        self.lock = threading.Lock()

    def choose(self, now: float | None = None, skip: tuple[str, ...] = ()) -> tuple[str, dict[str, str]]:
        """-> (model or "", reason per model that was passed over)"""
        now = time.monotonic() if now is None else now
        s = get_settings()
        order = [s[k] for k in SLOTS if s[k] and (s[k] in models() or s[k] == POOL)]
        agents = self.pool.warm(now, s["back_minutes"] * 60) or now < self.draining
        held, why, free, cooling = taken(), {}, [], []
        for m in order:
            hit = None if m == POOL else next((held[c] for c in sorted(_split(device(m))) if c in held), None)
            if m == POOL:
                if self.members(held, now, skip):
                    free.append(m)
                else:
                    why[m] = next(iter(held.values()), "did not answer")
            elif m in skip:
                why[m] = "did not answer"
            elif agents and POOL in order and device(m) == "both":
                why[m] = "agents work on the pool"
            elif hit:
                why[m] = hit
            elif now < self.failed.get(m, 0):
                why[m] = "failed a moment ago"
                cooling.append(m)
            else:
                free.append(m)
        if not free:
            if not cooling:
                return "", why
            free = cooling  # better another try than no answer
            why.pop(cooling[0])
        # Stay on the model in use until a pause: going up costs a load and re-reads the conversation.
        idle = not self.active and now - self.last_used >= s["back_minutes"] * 60
        if self.current in free and not idle:
            for m in free[:free.index(self.current)]:
                why[m] = f"free again, used after {s['back_minutes']} min without requests"
            return self.current, why
        up = loaded()
        busy = None
        for m in free:
            if m in up or m == POOL:
                return m, why
            others = {c for x in up for c in _split(device(x))} & _split(device(m))
            busy = computing() if busy is None and others else busy
            if others & (busy or set()):
                why[m] = "another model is answering on its card"
                continue
            return m, why
        # Everything is in use: queue on a single-card model, as a direct request would.
        m = next((x for x in free if device(x) != "both"), "")
        why.pop(m, None)
        return m, why

    def members(self, held: dict, now: float, skip: tuple[str, ...] = ()) -> list[str]:
        s = get_settings()
        ok = [m for m in (s["pool_first"], s["pool_second"])
              if m and m in models() and m not in skip and not _split(device(m)) & set(held)]
        return [m for m in ok if now >= self.failed.get(m, 0)] or ok

    def pick_pool(self, cid: str, tokens: int, skip: tuple[str, ...] = ()) -> tuple[str, str]:
        """-> (model or "", reason). Waits for the answers a split model is still giving."""
        with self.lock:
            now, held = time.monotonic(), taken()
            free = self.members(held, now, skip)
            if not free:
                return "", "; ".join(f"{c}: {w}" for c, w in held.items()) or "no model answers"
            up = loaded()
            splits = [m for m in up if device(m) == "both"]
            if splits:
                self.draining = now + 300
        for _ in range(360):
            if not splits or not any(self.per_model.get(m) for m in splits):
                break
            time.sleep(0.5)
        with self.lock:
            now = time.monotonic()
            foreign = {c for m in up if m not in free and m not in splits for c in _split(device(m))}
            busy = computing() if foreign else set()
            quiet = [m for m in free if m in up or not _split(device(m)) & foreign & busy]
            m, why = self.pool.choose(cid, tokens, quiet or free[:1], up, now)
            self.make_room(m)
            self.pool.start(cid, m, tokens, now)
            self.draining = 0.0          # from here on the conversation itself keeps the split away
            self.cold = {x for x in self.cold if x != m} | ({m} - up)
            self.active += 1
            self.per_model[m] = self.per_model.get(m, 0) + 1
            self.save(m, {"pool": why})
            return m, why

    def make_room(self, model_id: str) -> None:
        """The two llama-swaps do not know of each other's use of the discrete card."""
        from . import speedtest
        dev = device(model_id)
        if dev == "dgpu":
            up = loaded()
            if any(device(m) == "both" for m in up):
                speedtest.free_discrete_card(model_id)
        elif dev == "both":
            for m in loaded():
                if device(m) == "dgpu":
                    speedtest._unload(endpoint(m), m)

    # ---- "return now" on the Options page
    def go_back(self) -> dict:
        """Leave the model in use for the best one that is free, without waiting for a pause."""
        with self.lock:
            if self.back["busy"]:
                return self.back
            s, now, held, why = get_settings(), time.monotonic(), taken(), ""
            target = ""
            for m in (s[k] for k in SLOTS if s[k] and (s[k] in models() or s[k] == POOL)):
                hit = next((held[c] for c in sorted(_split(device(m))) if c in held), "") if m != POOL else ""
                if not hit and (m != POOL or self.members(held, now)):
                    target = m
                    break
                why = why or f"{m} is not available now ({hit or 'cards are taken'})"
            if not target:
                self.back = {"busy": False, "text": why or "no model is chosen"}
            elif target == POOL or target in loaded():
                # Nothing to load: the next request goes there.
                if target != self.current:
                    self.settle(target)
                self.back = {"busy": False, "text": f"{target} is in use" + (f"; {why}" if why else "")}
            else:
                self.returning = target
                self.back = {"busy": True, "text": f"waiting for running answers, then {target}"}
                threading.Thread(target=self._go_back, args=(target,), daemon=True).start()
            return self.back

    def settle(self, target: str) -> None:
        self.current, self.last_used, self.draining = target, time.monotonic(), 0.0
        self.failed.pop(target, None)    # asked for by hand: an earlier failure does not count
        if target != POOL:
            self.pool.convs = {k: c for k, c in self.pool.convs.items() if c["active"]}

    def _quiet(self, target: str) -> bool:
        if self.active:
            return False
        others = {c for m in loaded() if m != target for c in _split(device(m))} & _split(device(target))
        return not others or not others & computing()

    def _go_back(self, target: str) -> None:
        text, began = f"{target} could not be loaded", time.monotonic()
        try:
            while True:
                if time.monotonic() - began > BACK_WAIT_S:
                    text = f"gave up: answers were still running after {BACK_WAIT_S} s"
                    return
                if self._quiet(target):
                    with self.lock:
                        if any(c in taken() for c in _split(device(target))):
                            text = f"{target} is not available any more, its card was taken"
                            return
                        if not self.active:
                            self.make_room(target)
                            self.settle(target)
                            self.active += 1
                            self.per_model[target] = self.per_model.get(target, 0) + 1
                            self.save(target, {})
                            break
                time.sleep(0.5)
            self.returning = ""          # waiting requests now queue on the target
            self.back = {"busy": True, "text": f"loading {target}"}
            t, ok = time.monotonic(), False
            try:
                ok = httpx.get(f"{endpoint(target)}/upstream/{target}/v1/models", timeout=300.0).status_code == 200
            except httpx.HTTPError as exc:
                log.warning("auto: return to %s: %r", target, exc)
            self.done(target, 0 if ok else COOLDOWN_S)
            if ok:
                text = f"{target} is ready, loaded in {time.monotonic() - t:.0f} s"
        except Exception:
            log.exception("auto: return to %s failed", target)
        finally:
            self.returning = ""
            self.back = {"busy": False, "text": text}
            log.info("auto: return now: %s", text)

    def pick(self, skip: tuple[str, ...] = ()) -> tuple[str, dict[str, str]]:
        while self.returning:
            time.sleep(0.5)
        with self.lock:
            m, why = self.choose(skip=skip)
            if m == POOL:
                self.current, self.last_used = m, time.monotonic()
                return m, why
            if m:
                self.make_room(m)
                self.current, self.last_used = m, time.monotonic()
                self.active += 1
                self.per_model[m] = self.per_model.get(m, 0) + 1
            self.save(m, why)
            return m, why

    def answered(self, model_id: str) -> None:
        self.failed.pop(model_id, None)

    def learn(self, model_id: str, cid: str, took: float, text: bytes) -> str:
        """The pool learns from a finished answer; call before done(). -> text for the log"""
        from . import pool
        u = pool.usage(text)
        with self.lock:
            if not u or model_id in self.cold:
                return ""
            r = self.pool.learn(cid, model_id, took, *u, time.monotonic())
        return f"{took:.1f} s, {u[0]} read, {u[1]} written, x{r:.2f} of the computed time" if r else ""

    def done(self, model_id: str, failed: float = 0, cid: str = "") -> None:
        """`failed`: seconds to leave the model out."""
        with self.lock:
            self.active -= 1
            self.per_model[model_id] = max(0, self.per_model.get(model_id, 0) - 1)
            if cid:
                self.pool.done(cid, time.monotonic())
            self.last_used = time.monotonic()
            if failed:
                self.failed[model_id] = time.monotonic() + failed

    def save(self, model_id: str, why: dict) -> None:
        try:
            nightly._write(STATE_FILE, {"pid": os.getpid(), "model": model_id, "why": why, "at": time.time(),
                                       "agents": self.pool.summary()})
        except OSError:
            pass


def overview() -> dict:
    """For the Options page."""
    st = nightly._read(STATE_FILE, {"pid": 0, "model": "", "why": {}, "at": 0, "agents": []})
    s = get_settings()
    blocks = models()
    from . import registry
    big = {r.model_id for r in registry.list_all() if (r.size_bytes or 0) >= nightly.MIN_SIZE}
    names = sorted(m for m in blocks if (m in big and not blocks[m].get("unlisted")) or m in s.values())
    names_by_card = {m: {"both": "both cards", "dgpu": "discrete GPU", "igpu": "iGPU"}[device(m)] for m in names}
    return {**s, "models": names_by_card, "taken": taken(), "running": _alive(st["pid"]),
            "last": st["model"], "why": st["why"], "agents": st["agents"] if time.time() - st["at"] < 900 else [], "port": settings.auto_port}
