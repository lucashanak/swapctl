"""Night tests: when they start, when they step aside, and how a broken-off run goes on."""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app import iq3, nightly, tester
from tests.test_iq3_eta import add_agent, agent_server, make_suite  # noqa: F401

NIGHT = datetime(2026, 12, 26, 23, 0, tzinfo=timezone.utc)       # midnight in Prague
BLOCKS = {"ig": {"cmd": "gufo serve"}, "ig2": {"cmd": "gufo serve", "aliases": ["short"]},
          "dg": {"cmd": "env SWAPCTL_DEVICE=dgpu xtx serve"}, "hidden": {"cmd": "x", "unlisted": True}}


@pytest.fixture
def night(monkeypatch, tmp_path):
    monkeypatch.setattr("app.auto.missing", lambda: {})
    monkeypatch.setattr(nightly, "SETTINGS_FILE", tmp_path / "s.json")
    monkeypatch.setattr(nightly, "STATE_FILE", tmp_path / "st.json")
    for n in ("_jobs", "_running", "_trackers"):
        monkeypatch.setattr(tester, n, {})
    monkeypatch.setattr(tester, "_queue", [])
    monkeypatch.setattr(tester, "_cancelled", set())
    monkeypatch.setattr(tester, "_ensure_worker", lambda: None)
    monkeypatch.setattr("app.swap_config.all_models", lambda: BLOCKS)
    recs = {m: SimpleNamespace(model_id=m, size_bytes=20 * 2**30, model_tags=[], test_results={}, speed_history=[])
            for m in ("ig", "ig2", "dg", "hidden")}
    monkeypatch.setattr("app.registry.list_all", lambda: list(recs.values()))
    monkeypatch.setattr("app.registry.get", lambda m: recs.get(m))
    monkeypatch.setattr("app.iq3.available", lambda *a: True)
    monkeypatch.setattr("app.iq3.agent_available", lambda *a: True)
    monkeypatch.setattr("app.speedtest.plan", lambda p: None)
    monkeypatch.setattr("app.speedtest.latest", lambda r: r.speed_history[-1] if r.speed_history else None)
    lab = SimpleNamespace(recs=recs, traffic={"inflight": [], "last": None}, lock=False)
    monkeypatch.setattr(nightly, "traffic", lambda: lab.traffic)
    monkeypatch.setattr(nightly, "lock_taken", lambda p: lab.lock)
    lab.jobs = lambda: [(j["model_id"], j["test_type"], j["status"]) for j in tester._jobs.values()]
    nightly.set_settings(enabled=True, timezone="Europe/Prague", speed=False)
    return lab


def run_all():
    tester._queue.clear()
    for j in tester._jobs.values():
        if j["status"] == "queued":
            j["status"] = "running"


def test_window_over_midnight():
    s = {**nightly.DEFAULTS, "timezone": "Europe/Prague"}
    assert nightly.minutes_left(s, NIGHT) == 360
    assert nightly.minutes_left(s, NIGHT - timedelta(minutes=61)) == 0
    assert nightly.minutes_left(s, NIGHT + timedelta(hours=6)) == 0
    assert nightly.minutes_left({**s, "start": "01:00", "end": "02:00"}, NIGHT) == 0


def test_bad_settings_are_refused(night):
    for bad in ({"start": "25:00"}, {"end": "23:00"}, {"timezone": "Mars/Base"}):
        with pytest.raises(ValueError):
            nightly.set_settings(**bad)


def test_starts_one_test_per_card_and_nothing_by_day(night):
    assert nightly.tick(NIGHT - timedelta(hours=5)) == "waiting for the night" and not night.jobs()
    assert nightly.tick(NIGHT) == "testing"
    assert night.jobs() == [("ig", "iq3", "queued"), ("dg", "iq3", "queued")]
    run_all()
    nightly.tick(NIGHT)
    assert len(night.jobs()) == 2


def test_waits_for_quiet(night):
    night.traffic = {"inflight": [], "last": NIGHT - timedelta(minutes=5)}
    nightly.tick(NIGHT)
    night.traffic = {"inflight": [("ig", True)], "last": None}
    nightly.tick(NIGHT)
    night.traffic, night.lock = {"inflight": [], "last": None}, True
    nightly.tick(NIGHT)
    night.lock = False
    nightly.tick(NIGHT + timedelta(hours=5, minutes=45))
    assert not night.jobs()


def test_steps_aside_only_on_the_wanted_card(night):
    nightly.tick(NIGHT)
    run_all()
    night.traffic = {"inflight": [("ig", True), ("dg", True), ("ig", False), ("npu/x", False)], "last": NIGHT}
    nightly.tick(NIGHT)
    assert [s for *_, s in night.jobs()] == ["running", "running"]      # the same model, or the NPU: no conflict
    night.traffic["inflight"].append(("short", False))
    nightly.tick(NIGHT)
    assert [s for *_, s in night.jobs()] == ["paused", "running"]


@pytest.mark.parametrize("cause", ["end", "lock", "queue"])
def test_steps_aside_completely(night, cause):
    nightly.tick(NIGHT)
    run_all()
    now = NIGHT
    if cause == "end":
        now += timedelta(hours=7)
    elif cause == "lock":
        night.lock = True
    else:
        tester.enqueue("ig2", "iq3")
    assert nightly.tick(now).startswith("paused")
    assert [s for m, _, s in night.jobs() if m != "ig2"] == ["paused", "paused"]


def test_speed_comes_first_and_failures_end(night):
    nightly.set_settings(speed=True)
    for m in ("ig", "ig2", "dg"):
        night.recs[m].test_results = {"iq3": {"score": 1}, "agent3": {"score": 1}}
    night.recs["ig"].speed_history = [{"kind": "speedtest", "version": 2}]
    night.recs["ig"].test_results["iq3"]["engine"] = "older engine"     # an IQ result stays valid
    night.recs["dg"].test_results = {}
    night.recs["dg"].speed_history = [{"kind": "speedtest", "version": 2, "engine": {"cmd": "older engine"}}]
    s = nightly.get_settings()
    assert nightly.missing(s) == [("ig2", "speed"), ("dg", "speed"), ("dg", "iq3")]
    assert nightly.missing({**s, "changed": False, "skip": ["ig2"]}) == [("dg", "iq3")]
    for _ in range(4):
        nightly.tick(NIGHT)
        for j in tester._jobs.values():
            if j["status"] == "queued":
                j.update(status="error", error="boom")
        tester._queue.clear()
    nightly.tick(NIGHT)
    assert [j[:2] for j in night.jobs()] == [("ig2", "speed")] * 2 + [("dg", "speed")] * 2 + [("dg", "iq3")]
    assert nightly.overview()["given_up"] == ["dg speed", "ig2 speed"]


def test_engine_identity_ignores_places():
    a = tester.cmd_sig("gufo serve --port 1 --sessions 8 --cache-disk /a --alias x -m m.gguf")
    assert a == tester.cmd_sig("gufo  serve --port 22 --sessions 8 --cache-disk /b --alias y -m m.gguf")
    assert a == tester.cmd_sig("/usr/bin/x-ram-gate 12 gufo serve --port 1 --sessions 8 -m /new/place/m.gguf")
    assert a != tester.cmd_sig("gufo serve --port 1 --sessions 4 --cache-disk /a --alias x -m m.gguf")


def test_iq_run_goes_on_from_saved_answers(tmp_path, monkeypatch):
    suite = make_suite(tmp_path / "s")
    items = iq3.load_items(suite)
    asked, stop = [], {"after": 2}

    def ask(self, model, messages, tries=3, **more):
        if isinstance(messages, str) and messages.startswith("What is 17"):
            return {}, "ok", ""
        if len(asked) >= stop["after"]:
            return None, "infra", "gone"
        asked.append(messages)
        return {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}, "ok", ""
    monkeypatch.setattr(iq3.Client, "ask", ask)
    monkeypatch.setattr(iq3, "grade", lambda s, rs: {r["id"]: {"id": r["id"], "outcome": "pass"} for r in rs})
    monkeypatch.setattr(iq3, "summarize", lambda rs, v: {"n": len({r["id"] for r in rs})})
    with pytest.raises(RuntimeError):
        iq3.run("http://x", "m", "20260101T000000Z-m-a", 1, suite=suite, engine="e")
    first, stop["after"] = len(asked), 10**6
    assert 0 < first < len(items)
    assert iq3.run("http://x", "m", "20260102T000000Z-m-b", 1, suite=suite, engine="e")["n"] == len(items)
    assert len(asked) == len(items)
    iq3.run("http://x", "m", "20260103T000000Z-m-c", 1, suite=suite, engine="e")
    assert len(asked) == 2 * len(items)                 # a finished run is never reused
    assert not list((suite / "runs").glob("*.part"))


def test_another_engine_starts_over(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps({"id": "1", "kind": "ok"}) + "\n")
    (tmp_path / "a.part").write_text("m form old")
    assert iq3._resume(tmp_path, "b", "m form new") == []
    assert [r["id"] for r in iq3._resume(tmp_path, "c", "m form old")] == ["1"]


def test_agent_run_goes_on(tmp_path, agent_server):  # noqa: F811
    suite = make_suite(tmp_path / "s")
    add_agent(suite)
    runs = suite / "runs" / "agent"
    runs.mkdir(parents=True)
    done = {"id": "A.b11.r2.00", "family": "b11", "category": "agent", "rung": 2, "outcome": "pass", "why": "", "turns": 9,
            "completion_tokens": 1, "parts": {}, "wall_s": 1, "log": []}
    broken = {**done, "id": "A.b11.r2.01", "outcome": "infra"}
    (runs / "old.jsonl").write_text(json.dumps(done) + "\n" + json.dumps(broken) + "\n")
    (runs / "old.part").write_text(f"m {iq3.form_hash(suite, ('agent',))} e")
    r = iq3.run_agent(agent_server["url"], "m", "new", 2, suite=suite, engine="e")
    assert r["total"] == 3 and r["avg_turns"] == 4.0      # 9 kept, then 1 and 2 played now
    assert [p.name for p in runs.iterdir()] == ["new.jsonl"]


def test_quick_tests_come_before_full_ones(night, monkeypatch):
    monkeypatch.setattr("app.iq3.quick_ids", lambda *a: {"1"})
    s = nightly.get_settings()
    night.recs["ig"].test_results = {"iq3": {"score": 1, "quick": True}}
    night.recs["ig2"].test_results = {"iq3": {"score": 1}}
    assert nightly.missing(s) == [("dg", "quick")]
    nightly.tick(NIGHT)
    job, = tester._jobs.values()
    assert (job["model_id"], job["test_type"], job["quick"]) == ("dg", "iq3", True)
    night.recs["dg"].test_results = {"iq3": {"score": 1, "quick": True}}
    assert nightly.missing(s) == [("ig", "iq3"), ("ig2", "agent3"), ("dg", "iq3")]


def test_full_run_adds_to_the_quick_one(tmp_path, monkeypatch):
    suite = make_suite(tmp_path / "s")
    ids = [r["id"] for r in iq3.load_items(suite)]
    (suite / "quick.json").write_text(json.dumps(ids[:2]))
    asked = []

    def ask(self, model, messages, tries=3, **more):
        if not messages.startswith("What is 17"):
            asked.append(messages)
        return {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 1}}, "ok", ""
    monkeypatch.setattr(iq3.Client, "ask", ask)
    monkeypatch.setattr(iq3, "grade", lambda s, rs: {r["id"]: {"id": r["id"], "outcome": "pass"} for r in rs})
    monkeypatch.setattr(iq3, "summarize", lambda rs, v: {"n": len({r["id"] for r in rs})})

    def run(name, **k):
        n = len(asked)
        r = iq3.run("http://x", "m", name, 2, suite=suite, engine="w", **k)
        return r["n"], r["quick"], len(asked) - n
    assert run("20260101T000000Z-m-a", quick=True) == (2, True, 2)
    assert run("20260102T000000Z-m-b", quick=True, fresh=True) == (2, True, 2)
    assert run("20260103T000000Z-m-c") == (len(ids), False, len(ids) - 2)
    assert (suite / "runs" / "20260102T000000Z-m-b.jsonl").exists()      # its detail page still works
    assert run("20260104T000000Z-m-d") == (len(ids), False, len(ids))


def test_a_quick_estimate_never_replaces_a_full_score(monkeypatch):
    rec = SimpleNamespace(test_results={"iq3": {"score": 80}})
    monkeypatch.setattr("app.registry.get", lambda m: rec)
    monkeypatch.setattr("app.registry.upsert", lambda r: None)
    monkeypatch.setattr(tester, "_append_history", lambda *a: None)
    tester._update_registry("m", "iq3", {"score": 60, "quick": True})
    assert rec.test_results["iq3"]["score"] == 80
    tester._update_registry("m", "iq3", {"score": 81, "quick": False})
    assert rec.test_results["iq3"]["score"] == 81


def test_board_compares_estimates_with_the_best_full_score():
    b = iq3.board({"q": {"score": 95, "quick": True, "form": "f", "outcomes": {"1": 1}},
                   "a": {"score": 80, "form": "f", "outcomes": {"1": 1, "2": 1}}})
    assert [(r["model_id"], r["is_best"]) for r in b] == [("q", False), ("a", True)]


def test_iq_goes_from_the_fastest_model(night, monkeypatch):
    monkeypatch.setattr("app.iq3.quick_ids", lambda *a: {"1"})
    speed = {"ig": {"c1_decode": 20}, "ig2": {"c1_decode": 30, "conc_agg_decode": 90}}
    monkeypatch.setattr("app.speedtest.latest", lambda r: {"headline": speed.get(r.model_id)})
    assert [m for m, k in nightly.missing(nightly.get_settings()) if k == "quick"] == ["ig2", "ig", "dg"]
    for m, d in (("ig", 300), ("ig2", 900), ("dg", 100)):
        night.recs[m].test_results = {"iq3": {"quick": True, "duration": d, "total": 39}}
    assert [m for m, k in nightly.missing(nightly.get_settings()) if k == "iq3"] == ["dg", "ig", "ig2"]


def test_an_unplugged_card_is_left_out(night, monkeypatch):
    monkeypatch.setattr("app.auto.missing", lambda: {"dgpu": "gone"})
    monkeypatch.setattr("app.auto.device", lambda m: "dgpu" if m == "dg" else "igpu")
    assert "dg" not in {m for m, _ in nightly.missing(nightly.get_settings())}
