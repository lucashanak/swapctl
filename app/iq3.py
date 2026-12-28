"""IQ v3: 117 generated questions, each graded by a program. No LLM judge.

This file only asks, times and scores. The questions, keys and graders are kept
out of this public repository: they live in SUITE on the node (parts a, b, c,
each with prompts.jsonl, keys.jsonl and grader.py), readable by root only. Raw
replies go to SUITE/runs. Model code is graded inside bubblewrap.

A second score comes from tool-use tasks (SUITE/agent, 36 episodes in four
simulated workplaces): run_agent. It is never mixed into the IQ score.

Two models are compared question by question (exact McNemar test), so a run is
comparable only with runs on the same form.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

SUITE = Path(os.environ.get("SWAPCTL_IQ3_DIR", "/var/lib/swapctl/suites/iq3"))
PARTS = "abc"
CEILING = 16384            # tokens per answer, thinking included; over it the question counts as failed
ITEM_LIMIT = 60            # seconds to grade one answer
MAX_FAILS = 5              # connection failures in a row before the run gives up
_CTX = re.compile(r"context|too (long|many tokens)|exceed|prompt.{0,20}(long|large)", re.I)


def _rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def available(suite: Path | None = None) -> bool:
    d = suite or SUITE
    return all((d / p / n).is_file() for p in PARTS for n in ("prompts.jsonl", "keys.jsonl", "grader.py"))


def agent_available(suite: Path | None = None) -> bool:
    d = (suite or SUITE) / "agent"
    return all((d / n).is_file() for n in ("prompts.jsonl", "keys.jsonl", "worlds.py"))


def quick_ids(suite: Path | None = None) -> set[str]:
    """The questions of the quick test (SUITE/quick.json, one per family and difficulty), empty if there is none."""
    try:
        return set(json.loads(((suite or SUITE) / "quick.json").read_text()))
    except (OSError, ValueError, TypeError):
        return set()


def form_hash(suite: Path, parts: str | tuple[str, ...] = PARTS) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update((suite / p / "prompts.jsonl").read_bytes())
    return h.hexdigest()[:16]


def load_items(suite: Path, parts: str | tuple[str, ...] = PARTS) -> list[dict]:
    items = [{**r, "part": p} for p in parts for r in _rows(suite / p / "prompts.jsonl")]
    # A fixed mixed order, the same for every model.
    return sorted(items, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())


CATEGORIES = ["reasoning", "code", "repair", "longctx", "format", "czech"]
# What each question family asks for; the questions themselves are not public.
FAMILIES = {
    "a3": "state tracking", "a4": "changed rules", "a5": "counting and number maths", "a6": "conclusions from incomplete facts",
    "a9": "long text, tracing a chain", "b4": "code, transforming records", "b5": "repair, several local bugs", "b6": "repair, rule broken across functions",
    "c1": "Czech noun phrases", "c2": "Czech numerals", "c4": "Czech sentence rewriting", "c8": "tables and quoting", "c10": "rule sequences",
    "b11": "repairing a repository", "b12": "ticket desk", "b13": "stock and orders", "b14": "calendar and files",
}


def current(test_results: dict | None) -> dict:
    """The IQ result shown everywhere: IQ v3 where its questions are installed, else the older test."""
    return (test_results or {}).get("iq3" if available() else "intelligence") or {}


def current_agent(test_results: dict | None) -> dict:
    """The agent result shown everywhere, same rule as current()."""
    return (test_results or {}).get("agent3" if agent_available() else "agentic") or {}


def categories() -> list[str]:
    return CATEGORIES if available() else ["math", "reasoning", "code", "coding", "knowledge", "czech", "instruction",
                                           "summarization", "structured", "sysadmin"]


def details(run_id: str, suite: Path | None = None) -> list[dict]:
    """Per question family: passed, total and average tokens. Neither questions nor answers leave the suite folder."""
    runs = (suite or SUITE) / "runs"
    try:
        replies = _rows(runs / f"{run_id}.jsonl")
        verdicts = json.loads((runs / f"{run_id}.verdicts.json").read_text())
    except (OSError, ValueError):
        return []
    out: dict[str, dict] = {}
    for r in replies:
        g = out.setdefault(r["family"], {"name": FAMILIES.get(r["family"], r["family"]), "category": r["category"],
                                         "passed": 0, "total": 0, "unfinished": 0, "tokens": 0})
        o = verdicts.get(r["id"], {}).get("outcome")
        g["total"] += 1
        g["passed"] += o == "pass"
        g["unfinished"] += o == "unfinished"
        g["tokens"] += r["completion_tokens"] or 0
    for g in out.values():
        g["tokens"] = round(g["tokens"] / g["total"])
    return sorted(out.values(), key=lambda g: (g["passed"] / g["total"], g["name"]))


# ---- asking

class Stopped(Exception):
    pass


class Client:
    """Chat requests that stop() can break off, so a cancelled test frees the model at once."""

    def __init__(self, endpoint: str) -> None:
        self.url = urlsplit(endpoint)
        self.stopped = threading.Event()
        self._open: set[http.client.HTTPConnection] = set()
        self._lock = threading.Lock()

    def stop(self) -> None:
        self.stopped.set()
        with self._lock:
            conns = list(self._open)
        for c in conns:
            try:
                if c.sock:
                    c.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def chat(self, body: dict, timeout: float) -> tuple[dict | None, str, str]:
        """(reply or None, kind, why); kind is ok, context or infra."""
        if self.stopped.is_set():
            raise Stopped
        c = http.client.HTTPConnection(self.url.hostname, self.url.port or 80, timeout=timeout)
        with self._lock:
            self._open.add(c)
        try:
            c.request("POST", self.url.path.rstrip("/") + "/v1/chat/completions", json.dumps(body),
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            raw = r.read()
            if r.status in (400, 413) and _CTX.search(text := raw[:2000].decode(errors="replace")):
                return None, "context", text[:300]
            if r.status != 200:
                return None, "infra", f"http {r.status}: {raw[:300].decode(errors='replace')}"
            d = json.loads(raw)
            if not isinstance(d["choices"][0].get("message"), dict):
                raise ValueError("no message")
            return d, "ok", ""
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as e:
            if self.stopped.is_set():
                raise Stopped from None
            return None, "infra", f"{type(e).__name__}: {e}"[:300]
        finally:
            with self._lock:
                self._open.discard(c)
            c.close()

    def ask(self, model: str, messages: str | list[dict], tries: int = 3, **more) -> tuple[dict | None, str, str]:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        body = {"model": model, "messages": messages, "max_tokens": CEILING,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": True}, **more}
        for i in range(tries):
            d, kind, why = self.chat(body, CEILING / 5 + 300)
            if kind != "infra":
                break
            if i + 1 < tries and self.stopped.wait(5 * (i + 1)):
                raise Stopped
        return d, kind, why


def _record(row: dict, d: dict | None, kind: str, why: str, wall: float) -> dict:
    c = d["choices"][0] if d else {}
    m, u = c.get("message") or {}, (d or {}).get("usage") or {}
    return {**{k: row[k] for k in ("id", "part", "family", "category", "rung")},
            "kind": kind, "why": why, "finish_reason": c.get("finish_reason"), "content": m.get("content") or "",
            "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
            "completion_tokens": u.get("completion_tokens"), "prompt_tokens": u.get("prompt_tokens"),
            "wall_s": round(wall, 2), "timings": (d or {}).get("timings")}


def expected_seconds(suite: Path, model_id: str, items: list[dict], runs: Path | None = None) -> tuple[list[float], bool]:
    """Seconds per question for the time estimate: this model's last run, else other runs, else weights.json."""
    def cell(r: dict) -> str:
        return f"{r['family']}.{r['rung']}"
    own: dict[str, float] = {}
    pool: dict[str, list[float]] = {}
    others = 0
    for path in sorted((runs or suite / "runs").glob("*.jsonl"), reverse=True):
        mine = path.stem.split("-", 1)[-1].rsplit("-", 1)[0] == model_id
        if not mine and others >= 6:
            continue
        try:
            rs = _rows(path)
        except (OSError, ValueError):
            continue
        if len(rs) < 0.9 * len(items):
            continue
        if mine:
            own = {r["id"]: r["wall_s"] for r in rs}
            break
        others += 1
        for r in rs:
            pool.setdefault(cell(r), []).append(r["wall_s"])
    if own:
        fill = statistics.median(own.values())
        return [own.get(r["id"], fill) for r in items], True
    known = {k: statistics.mean(v) for k, v in pool.items()}
    if not known:
        try:
            known = json.loads((suite / "weights.json").read_text())
        except (OSError, ValueError):
            known = {}
    fill = statistics.median(known.values()) if known else 1.0
    return [known.get(cell(r), fill) for r in items], False


# ---- grading

def _answer_text(rec: dict) -> str | None:
    """Only the final content counts. None = cut off, or thinking that never closed."""
    if rec["finish_reason"] == "length":
        return None
    t = rec["content"]
    if t.lstrip().startswith("<think>"):
        if "</think>" not in t:
            return None
        t = t.split("</think>", 1)[1]
    return t


def _grade_part(suite: Path, part: str) -> None:
    """Child process: replies on stdin, verdicts on stdout. Each part brings its own grader module."""
    d = suite.resolve() / part
    sys.path[:0] = [str(d), str(d.parent / "common")]
    import grader  # type: ignore[import-not-found]
    keys = {k["id"]: k["key"] for k in _rows(d / "keys.jsonl")}

    def alarm(*_):
        raise TimeoutError("grading limit")
    signal.signal(signal.SIGALRM, alarm)
    for line in sys.stdin:
        r = json.loads(line)
        if r["kind"] == "context":
            v = {"outcome": "context", "detail": r["why"]}
        elif (t := _answer_text(r)) is None:
            v = {"outcome": "unfinished", "detail": f"{r['completion_tokens']} tokens"}
        else:
            signal.alarm(ITEM_LIMIT)
            try:
                g = grader.grade(r["family"], keys[r["id"]], t)
                v = {"outcome": g["verdict"], "detail": g["detail"]}
            except Exception as e:
                v = {"outcome": "grader_error", "detail": f"{type(e).__name__}: {e}"[:300]}
            finally:
                signal.alarm(0)
        print(json.dumps({"id": r["id"], **v}, ensure_ascii=False), flush=True)


def grade(suite: Path, replies: list[dict]) -> dict[str, dict]:
    """{id: {'outcome', 'detail'}} for every reply; raises when any grader broke, so no wrong score is stored."""
    out: dict[str, dict] = {}
    for p in PARTS:
        mine = [r for r in replies if r["part"] == p]
        if not mine:
            continue
        pr = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "_part", str(suite), p], text=True,
                            capture_output=True, input="".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mine))
        got = {v["id"]: v for v in map(json.loads, pr.stdout.splitlines())}
        if pr.returncode or len(got) != len(mine):
            raise RuntimeError(f"grading part {p} broke off: {pr.stderr[-400:]}")
        broken = [v for v in got.values() if v["outcome"] == "grader_error"]
        if broken:
            raise RuntimeError(f"{len(broken)} grader errors in part {p}, first {broken[0]['id']}: {broken[0]['detail']}")
        out.update(got)
    return out


# ---- scoring

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 100.0
    p, q = k / n, z * z / n
    mid = (p + q / 2) / (1 + q)
    half = z * math.sqrt(p * (1 - p) / n + q / (4 * n)) / (1 + q)
    return round(100 * max(0.0, mid - half), 1), round(100 * min(1.0, mid + half), 1)


def summarize(replies: list[dict], verdicts: dict[str, dict]) -> dict:
    ok = {r["id"]: verdicts[r["id"]]["outcome"] == "pass" for r in replies}

    def group(key: str) -> dict:
        out: dict = {}
        for r in replies:
            g = out.setdefault(str(r[key]), {"passed": 0, "total": 0})
            g["total"] += 1
            g["passed"] += ok[r["id"]]
        for g in out.values():
            g["score"] = round(100 * g["passed"] / g["total"], 1)
        return dict(sorted(out.items()))
    k, n = sum(ok.values()), len(ok)
    lo, hi = wilson(k, n)
    tokens = [r["completion_tokens"] or 0 for r in replies]
    tps = [t for r in replies if (t := (r.get("timings") or {}).get("predicted_per_second"))]
    return {"score": round(100 * k / n, 1), "passed": k, "total": n, "lo": lo, "hi": hi,
            "categories": group("category"), "rungs": group("rung"),
            "unfinished": sum(v["outcome"] == "unfinished" for v in verdicts.values()),
            "avg_tokens": round(statistics.mean(tokens)), "decode_samples": len(tps),
            "decode_tps": round(statistics.median(tps), 1) if tps else None,
            "outcomes": {i: int(v) for i, v in sorted(ok.items())}}


def mcnemar(a: dict[str, int], b: dict[str, int]) -> tuple[int, int, float]:
    """(only a passed, only b passed, two-sided exact p) over the shared questions."""
    x = sum(1 for i in a if i in b and a[i] and not b[i])
    y = sum(1 for i in a if i in b and b[i] and not a[i])
    n = x + y
    if not n:
        return 0, 0, 1.0
    return x, y, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def on_full_scale(results: dict[str, dict]) -> dict[str, dict]:
    """The results with est, est_lo, est_hi and est_dur, which compare across full and quick tests.

    The quick questions are easier than the whole set. Every full test contains them, so the mean
    difference there is taken off the quick scores; the time grows with the number of questions."""
    from .tester import iq_duration

    full = [r for r in results.values() if r and not r.get("quick") and r.get("outcomes")]
    ids = quick_ids()
    gaps = [100 * sum(r["outcomes"][i] for i in ids) / len(ids) - r["score"]
            for r in full if ids and ids <= r["outcomes"].keys()]
    gap = statistics.mean(gaps) if len(gaps) >= 3 else 0.0
    total = max((r["total"] for r in full), default=117)
    out = {}
    for mid, r in results.items():
        quick, dur = bool(r.get("quick")), iq_duration(r)
        est = {"est" + k: r.get(src) for k, src in (("", "score"), ("_lo", "lo"), ("_hi", "hi"))}
        if quick:
            est = {k: None if v is None else round(max(0.0, v - gap), 1) for k, v in est.items()}
            if dur and r.get("total"):
                dur = round(dur * total / r["total"])
        out[mid] = {**r, **est, "est_dur": dur, "est_gap": round(gap, 1)} if r else r
    return out


def board(results: dict[str, dict]) -> list[dict]:
    """Models best first, each with its paired comparison to the best one on the same form."""
    order = sorted(results.items(), key=lambda kv: (-kv[1].get("est", kv[1]["score"]), kv[1].get("avg_tokens") or 0))
    full = [kv for kv in order if not kv[1].get("quick")]
    if not order:
        return []
    form = max(full or order, key=lambda kv: kv[1].get("tested_at") or "")[1].get("form")
    top_id, top = next(kv for kv in full or order if kv[1].get("form") == form)
    out = []
    for mid, r in order:
        row = {"model_id": mid, **r, "is_best": mid == top_id, "comparable": r.get("form") == form}
        if row["comparable"] and not row["is_best"]:
            row["best_only"], row["own_only"], row["p"] = mcnemar(top["outcomes"], r["outcomes"])
        out.append(row)
    return out


# ---- continuing a run that broke off

KEEP_PARTIAL = 90 * 86400


def _resume(runs: Path, run_id: str, sig: str, fresh: bool = False) -> list[dict]:
    """Start run_id's answer file with the answers an unfinished run of the same model, weights and questions left.

    An unfinished run has a .part file beside its answers; it goes away when the run gets its full score.
    With fresh the saved answers are dropped."""
    kept: dict[str, dict] = {}
    for part in sorted(runs.glob("*.part")):
        old = part.with_suffix(".jsonl")
        try:
            if part.read_text() != sig or time.time() - part.stat().st_mtime > KEEP_PARTIAL:
                continue
            rows = [json.loads(line) for line in old.read_text(encoding="utf-8").splitlines() if line.endswith("}")]
        except (OSError, ValueError):
            continue
        if not fresh:
            kept.update({r["id"]: r for r in rows if r.get("kind", r.get("outcome")) not in ("infra", "grader_error")})
        part.unlink()
        if not part.with_suffix(".verdicts.json").exists():     # a scored quick test keeps its answers
            old.unlink()

    def private(p, fl):
        return os.open(p, fl, 0o600)
    with open(runs / f"{run_id}.jsonl", "w", encoding="utf-8", opener=private) as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept.values())
    with open(runs / f"{run_id}.part", "w", encoding="utf-8", opener=private) as f:
        f.write(sig)
    return list(kept.values())


# ---- one run

def run(endpoint: str, model_id: str, run_id: str, workers: int, *, progress=lambda tracker, step, done, total: None,
        cancelled=lambda: False, suite: Path | None = None, engine: str = "", quick: bool = False,
        fresh: bool = False) -> dict:
    """All questions, or with quick only the short set; a later full run then goes on from its answers."""
    from .eta import Eta

    suite = suite or SUITE
    if not available(suite):
        raise RuntimeError(f"the IQ v3 questions are not installed in {suite}")
    items = load_items(suite)
    short = quick_ids(suite) if quick else set()
    if short:
        items = [r for r in items if r["id"] in short]
    client = Client(endpoint)
    over = threading.Event()

    def watch() -> None:
        while not over.wait(1):
            if cancelled():
                client.stop()
                return
    threading.Thread(target=watch, daemon=True).start()
    runs = suite / "runs"
    runs.mkdir(mode=0o700, exist_ok=True)
    path = runs / f"{run_id}.jsonl"
    wanted = {r["id"] for r in items}
    replies = [r for r in _resume(runs, run_id, f"{model_id} {form_hash(suite)} {engine}", fresh) if r["id"] in wanted]
    have = {r["id"] for r in replies}
    todo = [i for i in range(len(items)) if items[i]["id"] not in have]
    before = sum(r["wall_s"] for r in replies) / workers
    try:
        progress(None, "loading model", 0, len(items))
        d, kind, why = client.ask(model_id, "What is 17 * 23? End with a line 'ANSWER: <number>'.")
        if kind != "ok":
            raise RuntimeError(f"the model did not answer the first request: {why}")
        weights, own = expected_seconds(suite, model_id, items)
        tracker = Eta([weights[i] for i in todo], workers, own_history=own)
        t0 = time.monotonic()
        progress(tracker, "answering", len(replies), len(items))

        def work(n: int) -> dict:
            if client.stopped.is_set():
                raise Stopped
            i = todo[n]
            tracker.begin(n)
            t = time.monotonic()
            d, kind, why = client.ask(model_id, items[i]["prompt"])
            tracker.end(n)
            return _record(items[i], d, kind, why, time.monotonic() - t)
        fails, lost = 0, []
        with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
            for fut in as_completed([pool.submit(work, n) for n in range(len(todo))]):
                try:
                    rec = fut.result()
                except Stopped:
                    continue
                if rec["kind"] == "infra":
                    fails += 1
                    lost.append(f"{rec['id']}: {rec['why']}")
                    if fails >= MAX_FAILS:
                        client.stop()
                    continue
                fails = 0
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                replies.append(rec)
                progress(tracker, "answering", len(replies), len(items))
        secs = time.monotonic() - t0 + before
        if cancelled():
            raise Stopped("cancelled")
        if len(replies) != len(items):
            raise RuntimeError(f"{len(items) - len(replies)} questions got no answer, no score stored; first {lost[0]}")
        progress(tracker, "grading", len(items), len(items))
        res = summarize(replies, verdicts := grade(suite, replies))
        with open(runs / f"{run_id}.verdicts.json", "w", encoding="utf-8",
                  opener=lambda p, fl: os.open(p, fl, 0o600)) as f:
            json.dump(verdicts, f, ensure_ascii=False)
        if not short:
            path.with_suffix(".part").unlink(missing_ok=True)
        return {**res, "quick": bool(short), "duration": round(secs), "form": form_hash(suite), "parallel": workers, "run_id": run_id}
    finally:
        over.set()


# ---- tool-use tasks

def _episode(client: Client, model: str, row: dict, key: dict, world_cls) -> dict:
    """One task: the model calls tools in a simulated workplace until it stops; the end state is checked, not the way."""
    w, t0 = world_cls(row, key), time.monotonic()
    msgs = ([{"role": "system", "content": row["system"]}] if row.get("system") else [])
    msgs.append({"role": "user", "content": row["prompt"]})
    limit, turns, tokens, last = key["meta"]["max_turns"], 0, 0, ""
    outcome, why, parts, log = None, "", {}, []
    while outcome is None:
        if turns >= limit:
            outcome, why = "fail", f"turn limit {limit}"
            break
        d, kind, err = client.ask(model, msgs, tools=w.tools())
        if kind != "ok":
            outcome, why = kind, err
            break
        turns += 1
        c = d["choices"][0]
        m = c["message"]
        tokens += (d.get("usage") or {}).get("completion_tokens") or 0
        if c.get("finish_reason") == "length":
            outcome, why = "unfinished", "token ceiling"
            break
        msgs.append(m)                     # exactly as the server sent it, reasoning included
        calls = m.get("tool_calls") or []
        for tc in calls:
            fn = tc.get("function") or {}
            res = w.call(fn.get("name"), fn.get("arguments"))
            log.append({"call": fn.get("name"), "args": fn.get("arguments"), "result": res[:600]})
            msgs.append({"role": "tool", "tool_call_id": tc.get("id"), "content": res})
        if not calls:
            last = m.get("content") or ""
            log.append({"say": last})
            nxt = w.user_reply(last)
            if nxt is None:
                break
            log.append({"user": nxt})
            msgs.append({"role": "user", "content": nxt})
    if outcome is None:
        try:
            v = w.finish(last)
            outcome, why, parts = v["verdict"], v["detail"], v["parts"]
        except Exception as e:
            outcome, why = "grader_error", f"{type(e).__name__}: {e}"[:300]
    return {"id": row["id"], "family": row["family"], "category": "agent", "rung": row["rung"], "outcome": outcome,
            "why": why, "turns": turns, "completion_tokens": tokens, "parts": parts,
            "wall_s": round(time.monotonic() - t0, 2), "log": log}


def _agent_child(suite: Path, endpoint: str, model: str, out: Path, workers: int) -> None:
    """Child process: plays every task. The private workplace code never loads into swapctl, and killing this
    process cancels the run. Prints one JSON line when a task starts and one when it ends."""
    d = suite.resolve() / "agent"
    sys.path[:0] = [str(d), str(d.parent / "common")]
    from worlds import World  # type: ignore[import-not-found]
    have = {r["id"] for r in _rows(out)}
    items = [r for r in load_items(suite, ("agent",)) if r["id"] not in have]
    keys = {k["id"]: k for k in _rows(d / "keys.jsonl")}
    client, say = Client(endpoint), threading.Lock()

    def tell(**kw) -> None:
        with say:
            print(json.dumps(kw), flush=True)

    def work(i: int) -> dict:
        tell(begin=i)
        return _episode(client, model, items[i], keys[items[i]["id"]], World)
    fails = 0
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(work, i): i for i in range(len(items))}
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except Stopped:
                continue
            fails = fails + 1 if r["outcome"] == "infra" else 0
            if fails >= MAX_FAILS:
                client.stop()
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            tell(end=futs[fut])


def run_agent(endpoint: str, model_id: str, run_id: str, workers: int, *,
              progress=lambda tracker, step, done, total: None, cancelled=lambda: False, suite: Path | None = None,
              engine: str = "") -> dict:
    from .eta import Eta

    suite = suite or SUITE
    if not agent_available(suite):
        raise RuntimeError(f"the agent tasks are not installed in {suite}")
    items = load_items(suite, ("agent",))
    runs = suite / "runs" / "agent"
    runs.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = runs / f"{run_id}.jsonl"
    weights, own = expected_seconds(suite, model_id, items, runs)
    kept = _resume(runs, run_id, f"{model_id} {form_hash(suite, ('agent',))} {engine}")
    have = {r["id"] for r in kept}
    tracker = Eta([w for w, r in zip(weights, items) if r["id"] not in have], workers, own_history=own)
    progress(tracker, "agent tasks", len(kept), len(items))
    t0, done, over = time.monotonic() - sum(r["wall_s"] for r in kept) / workers, len(kept), threading.Event()
    child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "_agent", str(suite), endpoint, model_id,
                              str(out), str(workers)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def watch() -> None:
        while not over.wait(1):
            if cancelled():
                child.kill()
                return
    threading.Thread(target=watch, daemon=True).start()
    err: list[str] = []
    reader = threading.Thread(target=lambda: err.append(child.stderr.read()), daemon=True)
    reader.start()
    try:
        for line in child.stdout:
            e = json.loads(line)
            if "begin" in e:
                tracker.begin(e["begin"])
            else:
                tracker.end(e["end"])
                done += 1
                progress(tracker, "agent tasks", done, len(items))
        rc = child.wait()
    finally:
        over.set()
        child.kill()
        child.wait()
        reader.join(5)
    if cancelled():
        raise Stopped("cancelled")
    eps = _rows(out)
    lost = [e for e in eps if e["outcome"] in ("infra", "grader_error")]
    if rc or lost or len(eps) != len(items):
        why = f"{lost[0]['id']}: {lost[0]['why']}" if lost else "".join(err)[-300:]
        raise RuntimeError(f"{len(items) - len(eps) + len(lost)} agent tasks broke off, no agent score stored; {why}")
    out.with_suffix(".part").unlink(missing_ok=True)
    res = summarize(eps, {e["id"]: e for e in eps})
    fams: dict[str, dict] = {}
    for e in eps:
        g = fams.setdefault(e["family"], {"name": FAMILIES.get(e["family"], e["family"]), "passed": 0, "total": 0, "turns": 0})
        g["total"] += 1
        g["passed"] += e["outcome"] == "pass"
        g["turns"] += e["turns"]
    for g in fams.values():
        g["turns"] = round(g["turns"] / g["total"], 1)
    return {**{k: res[k] for k in ("score", "passed", "total", "lo", "hi", "rungs", "unfinished", "avg_tokens", "outcomes")},
            "families": list(fams.values()), "avg_turns": round(statistics.mean(e["turns"] for e in eps), 1),
            "avg_tool_calls": round(statistics.mean((e["parts"] or {}).get("calls") or 0 for e in eps), 1),
            "duration": round(time.monotonic() - t0), "form": form_hash(suite, ("agent",)), "parallel": workers, "run_id": run_id}


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_part":
        _grade_part(Path(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) == 7 and sys.argv[1] == "_agent":
        _agent_child(Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5]), int(sys.argv[6]))
    else:
        sys.exit("internal: iq3.py _part SUITE PART | _agent SUITE ENDPOINT MODEL OUT WORKERS")
