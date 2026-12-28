"""Live speed read from a model's log, for engines whose endpoints do not show it.

Crucible has no /slots and its /metrics counters move only when a request ends.
It does log every prefill chunk and one decode line per second and request, and
llama-swap streams each model's log at /logs/stream/<model>. One reader per
running model follows that stream; it stops when nobody looks at the dashboard.
llama.cpp never counts embedding tokens in /metrics, but logs them per request.
"""
from __future__ import annotations

import asyncio
import json
import re
import time

import httpx

_FRESH_S = 4.0      # a rate older than this is not "now" (decode lines come every second)
_REPLAY_S = 0.5     # the stream starts with the buffered history: state, not speed
_IDLE_STOP_S = 30.0
_END = ("crucible_turn", "crucible_cancel", "crucible_error")


class Live:
    """State folded from the log lines. `now` is passed in, so it can be tested."""

    def __init__(self) -> None:
        self.reqs: dict[int, dict] = {}

    def feed(self, line: str, now: float) -> None:
        name, _, body = line.strip().partition(" ")
        if name not in ("crucible_prefill", "crucible_decode", *_END):
            return
        try:
            d = json.loads(body)
            rid = int(d["request_id"])
        except (ValueError, KeyError, TypeError):
            return
        if name in _END:
            self.reqs.pop(rid, None)
            return
        used = {r["slot"] for r in self.reqs.values()}
        r = self.reqs.setdefault(rid, {
            "slot": next(i for i in range(len(used) + 1) if i not in used),
            "prompt": None, "processed": None, "decoded": 0,
            "pp_s": 0.0, "pp_rows": 0, "tg_s": 0.0, "pp": (0.0, 0.0), "tg": (0.0, 0.0), "seen": now})
        r["seen"] = max(r["seen"], now)
        el = float(d.get("elapsed_s") or 0)
        if name == "crucible_prefill":
            if d.get("turn_request_id") is not None:  # a few rows inside a running answer
                return
            # over the whole prompt so far: its last chunk is often a few rows
            rows = (r["pp_rows"] if el > r["pp_s"] else 0) + (d.get("chunk_rows") or 0)
            r.update(prompt=d.get("total"), processed=d.get("done"), pp_s=el, pp_rows=rows)
            if el > 0:
                r["pp"] = (now, rows / el)
        else:
            n = int(d.get("completion_tokens") or 0)
            dt = el - r["tg_s"]
            if dt > 0 and n >= r["decoded"]:
                r["tg"] = (now, (n - r["decoded"]) / dt)
            r.update(decoded=n, tg_s=el)

    def reset(self) -> None:
        self.reqs.clear()

    def settle(self, active: int | None) -> None:
        """Drop requests the engine no longer runs (an end line can be missed)."""
        if active is not None:
            for rid in sorted(self.reqs, key=lambda k: self.reqs[k]["seen"])[:max(0, len(self.reqs) - active)]:
                del self.reqs[rid]

    def view(self, now: float, sessions: int | None, context: int | None,
             active: int | None = None) -> tuple[list[dict], dict]:
        fresh = lambda v: v[1] if now - v[0] <= _FRESH_S else 0.0  # noqa: E731
        by_slot = {r["slot"]: r for r in self.reqs.values()}
        unseen = max(0, (active or 0) - len(self.reqs))  # running, no line yet (first prompt chunk)
        slots = []
        for i in range(max(sessions or 0, max(by_slot, default=-1) + 1)):
            r = by_slot.get(i)
            waiting = r is None and unseen > 0
            unseen -= waiting
            slots.append({"id": i, "busy": r is not None or waiting, "phase": "prefilling" if waiting else None, "n_ctx": context,
                          "prompt": r and r["prompt"], "processed": r and r["processed"],
                          "decoded": r and r["decoded"], "cached": None, "remain": None,
                          "rate": round(fresh(r["tg"])) or None if r else None})
        rates = {"decode": round(sum(fresh(r["tg"]) for r in self.reqs.values())) or None,
                 "prefill": round(sum(fresh(r["pp"]) for r in self.reqs.values())) or None}
        return slots, rates


class EmbedLive:
    """Tokens per second of a llama.cpp embedding server."""
    _DONE = re.compile(r"slot\s+release:.*n_tokens = (\d+)")
    WINDOW_S = 3.0

    def __init__(self) -> None:
        self.done: list[tuple[float, int]] = []
        self.start = 0.0  # of the current burst

    def feed(self, line: str, now: float) -> None:
        if now == float("-inf"):
            return
        if "launch_slot_" in line and not (self.done and now - self.done[-1][0] < self.WINDOW_S):
            self.start, self.done = now, []
        m = self._DONE.search(line)
        if m:
            self.done.append((now, int(m[1])))

    def reset(self) -> None:
        pass

    def rates(self, now: float) -> dict:
        self.done = [d for d in self.done if now - d[0] <= self.WINDOW_S]
        span = max(0.5, min(self.WINDOW_S, now - self.start))
        return {"decode": None, "prefill": round(sum(n for _, n in self.done) / span) or None}


_readers: dict[str, dict] = {}


async def _follow(key: str, url: str, entry: dict) -> None:
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, read=5.0)) as client:
            while time.monotonic() - entry["asked"] < _IDLE_STOP_S:
                try:
                    async with client.stream("GET", url) as resp:
                        if resp.status_code != 200:
                            return
                        start, buf = time.monotonic(), ""
                        entry["live"].reset()
                        async for chunk in resp.aiter_text():
                            now = time.monotonic()
                            buf += chunk
                            *lines, buf = buf.split("\n")
                            buf = buf[-65536:]
                            for line in lines:
                                entry["live"].feed(line, now if now - start > _REPLAY_S else float("-inf"))
                            if now - entry["asked"] >= _IDLE_STOP_S:
                                return
                except httpx.ReadTimeout:
                    continue  # a silent model: reconnect, the history restores the state
                except httpx.HTTPError:
                    await asyncio.sleep(1)
    finally:
        if _readers.get(key) is entry:
            del _readers[key]


def _live(model_id: str, base: str, kind: type):
    entry = _readers.get(base + model_id)
    if entry is None:
        entry = _readers[base + model_id] = {"live": kind(), "asked": time.monotonic()}
        entry["task"] = asyncio.create_task(
            _follow(base + model_id, f"{base}/logs/stream/{model_id}", entry))
    entry["asked"] = time.monotonic()
    return entry["live"]


def embedding_rates(model_id: str, base: str) -> dict:
    return _live(model_id, base.rstrip("/"), EmbedLive).rates(time.monotonic())


async def collect(client: httpx.AsyncClient, model_id: str, base: str) -> tuple[list[dict], dict, dict]:
    """(slots, metrics, rates) of one running Crucible model."""
    base = base.rstrip("/")
    live = _live(model_id, base, Live)
    try:
        h = (await client.get(f"{base}/upstream/{model_id}/health")).json()
    except (httpx.HTTPError, ValueError):
        h = {}
    h = h if isinstance(h, dict) else {}
    live.settle(h.get("active"))
    slots, rates = live.view(time.monotonic(), h.get("sessions"), h.get("context"), h.get("active"))
    met = {k: v for k, v in (("running", h.get("active")), ("queued", h.get("queued"))) if v is not None}
    return slots, met, rates
