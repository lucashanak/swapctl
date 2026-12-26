"""IQ v3 runner, its scoring, and the time estimate shared with the IQ test."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app import iq3
from app.eta import Eta

GRADER = '''def grade(family, key, text):
    if text == "boom": raise ValueError("broken")
    return {"verdict": "pass" if text == key["want"] else "fail", "detail": ""}
'''


def make_suite(root, n=4):
    for p in "abc":
        d = root / p
        d.mkdir(parents=True)
        (d / "grader.py").write_text(GRADER)
        ids = [f"A.{p}1.r2.{i:02}" for i in range(n)]
        (d / "prompts.jsonl").write_text("".join(json.dumps(
            {"id": i, "family": p + "1", "category": "code", "rung": 2, "prompt": i}) + "\n" for i in ids))
        (d / "keys.jsonl").write_text("".join(json.dumps({"id": i, "key": {"want": "ok"}}) + "\n" for i in ids))
    return root


@pytest.fixture
def server():
    """A chat server; reply(prompt) gives (status, content, finish_reason)."""
    state = {"reply": lambda p: (200, "ok", "stop"), "hold": None}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][0]["content"]
            if state["hold"] and prompt.startswith("A."):
                state["hold"].wait(20)
            code, text, fin = state["reply"](prompt)
            raw = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": fin}],
                              "usage": {"completion_tokens": 7}}).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except OSError:
                pass

        def log_message(self, *a):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{s.server_port}"
    yield state
    s.shutdown()


def test_run_scores_and_keeps_replies_private(tmp_path, server):
    suite = make_suite(tmp_path / "s")
    server["reply"] = lambda p: (200, "no", "stop") if p.endswith("00") else (200, "ok", "length" if p.endswith("01") else "stop")
    steps = []
    res = iq3.run(server["url"], "m", "20260101T000000Z-m-abc", 3, suite=suite,
                  progress=lambda t, step, d, n: steps.append((step, d, n)))
    assert (res["passed"], res["total"], res["unfinished"], res["score"]) == (6, 12, 3, 50.0)
    assert steps[0] == ("loading model", 0, 12) and steps[-1] == ("grading", 12, 12)
    f = suite / "runs" / "20260101T000000Z-m-abc.jsonl"
    assert f.stat().st_mode & 0o077 == 0
    items = iq3.load_items(suite)
    assert iq3.expected_seconds(suite, "m", items)[1] and not iq3.expected_seconds(suite, "other", items)[1]


def test_no_score_when_answers_are_missing_or_a_grader_breaks(tmp_path, server, monkeypatch):
    suite = make_suite(tmp_path / "s")
    monkeypatch.setattr(iq3.Client.ask, "__defaults__", (1,))
    server["reply"] = lambda p: (500, "", "stop") if p.startswith("A.") else (200, "ok", "stop")
    with pytest.raises(RuntimeError, match="no score stored"):
        iq3.run(server["url"], "m", "r1", 2, suite=suite)
    server["reply"] = lambda p: (200, "boom", "stop")
    with pytest.raises(RuntimeError, match="grader errors"):
        iq3.run(server["url"], "m", "r2", 2, suite=suite)


def test_cancel_breaks_off_running_requests(tmp_path, server):
    suite = make_suite(tmp_path / "s")
    server["hold"] = threading.Event()
    flag = threading.Event()
    threading.Timer(0.3, flag.set).start()
    import time
    t = time.monotonic()
    with pytest.raises(iq3.Stopped):
        iq3.run(server["url"], "m", "r", 2, suite=suite, cancelled=flag.is_set)
    assert time.monotonic() - t < 5
    server["hold"].set()


def test_board_compares_the_same_questions_only():
    a = {str(i): 1 for i in range(20)}
    b = {str(i): int(i >= 8) for i in range(20)}
    base = {"avg_tokens": 1, "tested_at": "2026"}
    rows = iq3.board({"x": {"score": 60.0, "outcomes": b, "form": "f", **base},
                      "y": {"score": 100.0, "outcomes": a, "form": "f", **base},
                      "z": {"score": 99.0, "outcomes": a, "form": "old", **base, "tested_at": "2025"}})
    assert [r["model_id"] for r in rows] == ["y", "z", "x"]
    assert rows[0]["is_best"] and not rows[1]["comparable"]
    assert rows[2]["best_only"] == 8 and rows[2]["p"] == pytest.approx(2 / 2 ** 8)


def test_eta_counts_parallel_slots_once_and_moves_between_answers():
    now = [0.0]
    e = Eta([10.0] * 16, 8, own_history=True, clock=lambda: now[0])
    for i in range(8):
        e.begin(i)
    assert e.snapshot()["eta_sec"] == 20
    now[0] = 5.0
    assert e.snapshot() == {"eta_sec": 15, "percent": 25.0}
    now[0] = 10.0
    for i in range(8):
        e.end(i)
        e.begin(8 + i)
    assert e.snapshot() == {"eta_sec": 10, "percent": 50.0}
    now[0] = 40.0
    assert e.snapshot()["eta_sec"] > 0          # late answers: never "0 s left" while something runs
    for i in range(8, 16):
        e.end(i)
    assert e.snapshot() == {"eta_sec": 0, "percent": 100.0}


def test_eta_follows_a_slower_run_than_expected():
    now = [0.0]
    e = Eta([1.0] * 100, 1, clock=lambda: now[0])
    for i in range(10):
        e.begin(i)
        now[0] += 5
        e.end(i)
    assert 360 < e.snapshot()["eta_sec"] <= 450


def test_old_scores_never_stand_in_for_the_new_iq(tmp_path, monkeypatch):
    tr = {"intelligence": {"score": 97.3}}
    monkeypatch.setattr(iq3, "SUITE", tmp_path / "s")
    assert iq3.current(tr)["score"] == 97.3 and "math" in iq3.categories()
    make_suite(tmp_path / "s")
    assert iq3.current(tr) == {} and iq3.current({**tr, "iq3": {"score": 60}})["score"] == 60


def test_details_give_counts_only(tmp_path, server):
    suite = make_suite(tmp_path / "s")
    server["reply"] = lambda p: (200, "no" if ".b1." in p else "ok", "stop")
    iq3.run(server["url"], "m", "r9", 2, suite=suite)
    rows = iq3.details("r9", suite)
    assert [(r["name"], r["passed"], r["total"]) for r in rows] == [("b1", 0, 4), ("Czech noun phrases", 4, 4), ("a1", 4, 4)]
    assert set(rows[0]) == {"name", "category", "passed", "total", "unfinished", "tokens"}


WORLD = '''
class World:
    def __init__(self, row, key): self.row, self.n = row, 0
    def tools(self): return [{"type": "function", "function": {"name": "step", "parameters": {}}}]
    def call(self, name, args): self.n += 1; return "done"
    def user_reply(self, text): return None
    def finish(self, text): return {"verdict": "pass" if self.n == 1 else "fail", "detail": "", "parts": {"calls": self.n}}
'''


def add_agent(suite, n=3):
    d = suite / "agent"
    d.mkdir()
    (d / "worlds.py").write_text(WORLD)
    ids = [f"A.b11.r2.{i:02}" for i in range(n)]
    (d / "prompts.jsonl").write_text("".join(json.dumps(
        {"id": i, "family": "b11", "category": "agentic", "rung": 2, "prompt": i, "system": "s", "tools": []}) + "\n" for i in ids))
    (d / "keys.jsonl").write_text("".join(json.dumps({"id": i, "key": {}, "meta": {"max_turns": 4}}) + "\n" for i in ids))


@pytest.fixture
def agent_server():
    """Calls the tool once, then answers; the task ending in 01 answers without the tool. status can be made 500."""
    state = {"status": 200, "delay": 0}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            import time
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            time.sleep(state["delay"])
            done = b["messages"][-1]["role"] == "tool" or b["messages"][1]["content"].endswith("01")
            m = {"role": "assistant", "content": "ok"} if done else {
                "role": "assistant", "content": None, "tool_calls": [{"id": "1", "function": {"name": "step", "arguments": "{}"}}]}
            raw = json.dumps({"choices": [{"message": m, "finish_reason": "stop"}], "usage": {"completion_tokens": 5}}).encode()
            self.send_response(state["status"])
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{s.server_port}"
    yield state
    s.shutdown()


def test_agent_tasks_are_scored_apart_from_the_iq(tmp_path, agent_server):
    suite = make_suite(tmp_path / "s")
    before = iq3.form_hash(suite)
    add_agent(suite)
    assert iq3.form_hash(suite) == before
    seen = []
    r = iq3.run_agent(agent_server["url"], "m", "20260101T000000Z-m-x", 2, suite=suite, progress=lambda t, s, d, n: seen.append((s, d, n)))
    assert (r["passed"], r["total"], r["avg_turns"]) == (2, 3, 1.7)
    assert r["families"] == [{"name": "repairing a repository", "passed": 2, "total": 3, "turns": 1.7}]
    assert seen[-1] == ("agent tasks", 3, 3)
    assert not list((suite / "runs").glob("*.jsonl"))       # never mistaken for an IQ run


def test_agent_run_can_be_cancelled(tmp_path, agent_server):
    import time
    suite = make_suite(tmp_path / "s")
    add_agent(suite)
    agent_server["delay"] = 15
    t = time.monotonic()
    with pytest.raises(iq3.Stopped):
        iq3.run_agent(agent_server["url"], "m", "r", 2, suite=suite, cancelled=lambda: time.monotonic() - t > 1)
    assert time.monotonic() - t < 6
