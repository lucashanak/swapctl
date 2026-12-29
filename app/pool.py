"""The virtual model "pool": one model on two cards, for several agents at once.

The first model (discrete card) is preferred. A conversation stays where its cache is and
moves only when the other card would finish its next turns clearly sooner, the re-reading of
the conversation included, or when its card is not available. Speeds come from the speed test
and are corrected by how long the answers really take."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time

from . import auto

log = logging.getLogger("uvicorn.error")
KEEP_S = 900          # llama-swap unloads an idle model after this time, the cache goes with it
WARM_S = 45           # an agent between two turns still counts as load
MOVE_GAP_S = 180      # at least this long between two moves of one conversation
MOVE_GAIN = 0.75      # move only when the other card needs at most this share of the time
TURNS = 8             # a move has to pay off within this many turns
NEW_TOKENS, OUT_TOKENS = 1500, 400   # a typical agent turn
LOAD_S = 10
PREFER = 0.9          # a new conversation leaves the preferred card only for at most this share of the time
LEARN_HALF_S = 6 * 3600              # a measurement counts half after this time
LEARN_OUT, LEARN_NEW = 50, 8000      # only normal turns teach: this many tokens written at least, read at most
_USAGE = re.compile(rb'"(output_tokens|completion_tokens|prompt_tokens|input_tokens|cached_tokens|cache_read_input_tokens|'
                    rb'cache_creation_input_tokens)"\s*:\s*(\d+)')
FALLBACK = {"c1": 100.0, "conc": 170.0, "prefill": 3000.0, "slots": 8, "hot": 0, "cold": 0}


def speeds(model_id: str) -> dict:
    from . import registry, speedtest
    out = dict(FALLBACK)
    try:
        h = (speedtest.latest(registry.get(model_id)) or {}).get("headline") or {}
        for k, src in (("c1", "c1_decode"), ("conc", "conc_agg_decode"), ("prefill", "prefill_tps")):
            if h.get(src):
                out[k] = float(h[src])
        cmd = str((auto.models().get(model_id) or {}).get("cmd") or "").split()
        for k, flags in (("slots", ("-np", "--sessions", "--streams")), ("hot", ("--kv-pool-tokens",)),
                         ("cold", ("--kv-cold-tokens",))):
            hit = next((cmd[i + 1] for i, w in enumerate(cmd[:-1]) if w in flags), "")
            if hit.isdigit():
                out[k] = int(hit)
    except Exception:  # an unmeasured model gets the fallback numbers
        log.exception("no speed numbers for %s", model_id)
    return out


def turn_seconds(s: dict, streams: int, tokens_on_card: int, tokens: int,
                 new: int = NEW_TOKENS, out: int = OUT_TOKENS) -> float:
    """One turn of one conversation while `streams` of them (this one included) share the card."""
    share = min(1.0, (streams - 1) / max(1, min(s["slots"], 8) - 1))
    total = s["c1"] + (s["conc"] - s["c1"]) * share
    t = new / s["prefill"] + out * streams / total
    if s["hot"] and tokens_on_card > s["hot"] + s["cold"]:
        t += tokens / s["prefill"]     # the cache no longer fits: read again every turn
    elif s["hot"] and tokens_on_card > s["hot"]:
        t += 1.0                       # brought back from system RAM
    return t


def usage(text: bytes) -> tuple[int, int] | None:
    """(tokens read anew, tokens written) from the usage fields of an answer, None without them."""
    u = {k.decode(): int(v) for k, v in _USAGE.findall(text)}     # the last value of each wins
    out = u.get("output_tokens", u.get("completion_tokens", 0))
    if "prompt_tokens" in u:
        return max(0, u["prompt_tokens"] - u.get("cached_tokens", 0)), out
    if "input_tokens" not in u:
        return None
    if "cached_tokens" in u:           # Responses API: the cached part is included
        return max(0, u["input_tokens"] - u["cached_tokens"]), out
    return u["input_tokens"] + u.get("cache_creation_input_tokens", 0), out


def conversation(headers, data: dict) -> str:
    sid = headers.get("x-claude-code-session-id")
    if sid:
        return f"{sid}/{headers.get('x-claude-code-agent-id') or ''}"
    first = [m for m in (data.get("messages") or [])[:3] if isinstance(m, dict) and m.get("role") == "user"][:1]
    if not first and isinstance(data.get("input"), (str, list)):
        first = data["input"] if isinstance(data["input"], str) else data["input"][:1]
    return hashlib.sha256(json.dumps([data.get("system"), first], sort_keys=True, default=str).encode()).hexdigest()[:24]


class Pool:
    def __init__(self) -> None:
        self.convs: dict[str, dict] = {}   # id -> {model, used, moved, tokens, active, small, moves}
        self.seen: dict[str, dict[int, tuple[float, float, float]]] = {}  # model -> streams -> (log ratio, weight, time)

    def mates(self, cid: str, model: str, now: float) -> list[dict]:
        return [c for k, c in self.convs.items()
                if k != cid and c["model"] == model and (c["active"] or now - c["used"] < WARM_S)]

    def factor(self, model: str, streams: int, now: float) -> float:
        """Real time / computed time on this card, mostly from answers given at a similar load."""
        total, weight = 0.0, 1.0           # one vote for the speed test
        for n, (ratio, w, at) in self.seen.get(model, {}).items():
            w *= 0.5 ** ((now - at) / LEARN_HALF_S) / (1 + (n - streams) ** 2)
            total, weight = total + ratio * w, weight + w
        return math.exp(total / weight)

    def learn(self, cid: str, model: str, took: float, new: int, out: int, now: float) -> float | None:
        """Call before done(). -> real / computed time of this answer, None when it teaches nothing."""
        c = self.convs.get(cid)
        if not c or c["model"] != model or out < LEARN_OUT or new > LEARN_NEW or took <= 0:
            return None
        mates = self.mates(cid, model, now)
        n = len(mates) + 1
        want = turn_seconds(speeds(model), n, sum(x["tokens"] for x in mates) + c["tokens"], c["tokens"], new, out)
        ratio = min(5.0, max(0.2, took / want))
        old, w, at = self.seen.setdefault(model, {}).get(n, (0.0, 0.0, now))
        w = min(9.0, w * 0.5 ** ((now - at) / LEARN_HALF_S))
        self.seen[model][n] = ((old * w + math.log(ratio)) / (w + 1), w + 1, now)
        return ratio

    def warm(self, now: float, pause: float = 300) -> bool:
        """Whether agents are at work here; "auto" then leaves the cards to them."""
        return any(c["active"] or now - c["used"] < pause for c in self.convs.values())

    def choose(self, cid: str, tokens: int, free: list[str], up: set[str], now: float) -> tuple[str, str]:
        """`free`: usable models in order of preference. -> (model, reason)"""
        self.convs = {k: c for k, c in self.convs.items() if c["active"] or now - c["used"] < KEEP_S}
        if not free:
            return "", "no card"
        c = self.convs.get(cid)
        here = c["model"] if c else ""
        size = max(tokens, c["tokens"]) if c else tokens
        if here in free and (len(free) == 1 or c["active"] or now - c["moved"] < MOVE_GAP_S):
            return here, "stays"
        cost = {}
        for m in free:
            s = speeds(m)
            mates = self.mates(cid, m, now)
            n = len(mates) + 1
            cost[m] = TURNS * turn_seconds(s, n, sum(x["tokens"] for x in mates) + size, size) * self.factor(m, n, now)
            if m != here:
                cost[m] += size / s["prefill"]
            if m not in up:
                cost[m] += LOAD_S
        best = min(free, key=lambda m: cost[m])
        if here in free:
            if best != here and cost[best] < MOVE_GAIN * cost[here]:
                return best, f"moved, {cost[best]:.0f} s against {cost[here]:.0f} s for {TURNS} turns"
            return here, "stays"
        if here:
            return best, "moved, its card is not available"
        return (best if cost[best] < PREFER * cost[free[0]] else free[0]), "new"

    def start(self, cid: str, model: str, tokens: int, now: float) -> None:
        c = self.convs.setdefault(cid, {"model": model, "used": now, "moved": -1e9, "tokens": tokens,
                                        "active": 0, "small": 0, "moves": 0})
        if c["model"] != model:
            c.update(model=model, moved=now, moves=c["moves"] + 1)
        # Claude Code also sends short side requests (titles) under the same id.
        c["small"] = c["small"] + 1 if tokens < c["tokens"] / 2 else 0
        if not c["small"] or c["small"] > 3:
            c["tokens"] = tokens
        c["active"] += 1
        c["used"] = now

    def done(self, cid: str, now: float) -> None:
        c = self.convs.get(cid)
        if c:
            c["active"], c["used"] = max(0, c["active"] - 1), now

    def summary(self, now: float | None = None) -> list[dict]:
        now = time.monotonic() if now is None else now
        return [{"id": k[:8], "model": c["model"], "tokens": c["tokens"], "moves": c["moves"],
                 "idle_s": round(now - c["used"])} for k, c in self.convs.items() if now - c["used"] < KEEP_S]
