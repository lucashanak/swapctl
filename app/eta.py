"""Time left of a test that asks many questions of very different length at once.

One question can take 5 minutes and another 1 second, and several run side by
side, so "elapsed / done x remaining" is far off in both directions. Expected
seconds per question come from earlier runs. They are scaled by how this run
compares so far, and the remaining questions are then laid out on the free
slots. A running question counts with what is left of it, so the figure moves
between answers too.
"""
from __future__ import annotations

import gzip
import heapq
import json
import logging
import statistics
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)


class Eta:
    def __init__(self, weights: list[float], workers: int, *, own_history: bool = False,
                 clock=time.monotonic) -> None:
        self.w = [max(0.05, float(x)) for x in weights]
        self.workers = max(1, workers)
        # Seconds' worth of trust in the history before this run's own pace takes over.
        self.prior = (0.10 if own_history else 0.02) * sum(self.w)
        self.clock = clock
        self.t0 = clock()
        self.running: dict[int, float] = {}
        self.done: set[int] = set()
        self.spent = 0.0
        self.expected = 0.0
        self._floor = 0.0
        self._lock = threading.Lock()

    def begin(self, i: int) -> None:
        with self._lock:
            self.running[i] = self.clock()

    def end(self, i: int) -> None:
        with self._lock:
            t = self.running.pop(i, None)
            if i not in self.done:
                self.done.add(i)
                if t is not None:
                    self.spent += self.clock() - t
                    self.expected += self.w[i]

    def snapshot(self) -> dict:
        """{'eta_sec', 'percent'}; percent is the share of the expected total time, never going back."""
        with self._lock:
            now = self.clock()
            spent, expected = self.spent, self.expected
            for i, t in self.running.items():      # a question already past its share is news as well
                if now - t > self.w[i]:
                    spent += now - t
                    expected += self.w[i]
            scale = (spent + self.prior) / (expected + self.prior) if expected + self.prior else 1.0
            slots = [max(self.w[i] * scale - (now - t), 0.25 * (now - t)) for i, t in self.running.items()]
            slots += [0.0] * (self.workers - len(slots))
            heapq.heapify(slots)
            for i, w in enumerate(self.w):
                if i not in self.done and i not in self.running:
                    heapq.heapreplace(slots, slots[0] + w * scale)
            left = max(slots) if len(self.done) < len(self.w) else 0.0
            total = now - self.t0 + left
            self._floor = max(self._floor, 100.0 * (now - self.t0) / total if total else 0.0)
            if len(self.done) == len(self.w):
                self._floor = 100.0
            return {"eta_sec": round(left), "percent": round(self._floor, 1)}


def history_weights(runs_dir: Path, model_id: str, ids: list[str], *, max_files: int = 6) -> tuple[list[float], bool]:
    """Expected seconds per question: this model's last complete IQ run, else the median over recent runs of others."""
    own: dict[str, float] = {}
    others: list[dict[str, float]] = []
    try:
        files = sorted(runs_dir.glob("*.jsonl.gz"), reverse=True)
    except OSError:
        files = []
    for path in files[:200]:
        mine = f"-{model_id}-" in path.name
        if not mine and len(others) >= max_files:
            continue
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                head = json.loads(f.readline())
                if head.get("test_type") != "intelligence" or head.get("only_failed"):
                    continue
                got = {r["id"]: r["wall_s"] for r in map(json.loads, f)
                       if r.get("type") == "question" and r.get("wall_s")}
        except (OSError, EOFError, ValueError, KeyError):
            continue
        if len(got) < 0.9 * len(ids):
            continue
        if mine and head.get("model_id") == model_id:
            own = got
            break
        others.append(got)
    med = {i: statistics.median(v) for i in ids if (v := [o[i] for o in others if i in o])}
    known = own or med
    fill = statistics.median(known.values()) if known else 1.0
    return [own.get(i) or med.get(i) or fill for i in ids], bool(own)
