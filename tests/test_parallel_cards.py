"""One test per graphics card at a time; anything that measures speed runs alone."""
import threading
import time

import pytest

from app import swap_config, tester

CARDS = {"x1": ("dgpu", 30), "x2": ("dgpu", 16), "small": ("igpu", 34), "small2": ("igpu", 50),
         "big": ("igpu", 106), "split": ("both", 106)}


@pytest.fixture
def lab(monkeypatch):
    """Jobs run until released by name; `log` holds the start order."""
    for n in ("_jobs", "_running", "_trackers"):
        monkeypatch.setattr(tester, n, {})
    monkeypatch.setattr(tester, "_queue", [])
    monkeypatch.setattr(tester, "_cancelled", set())
    monkeypatch.setattr(tester, "placement", lambda m: CARDS[m])
    monkeypatch.setattr("app.iq3.available", lambda *a: True)
    monkeypatch.setattr("app.iq3.agent_available", lambda *a: False)
    monkeypatch.setattr("app.speedtest.plan", lambda p: None)
    monkeypatch.setattr("app.speedtest.free_discrete_card", lambda m: [])
    monkeypatch.setattr(tester, "_update_registry", lambda *a, **k: None)

    class Lab:
        log: list = []
        gates: dict = {}
        fail: set = set()

        def run(self, job, part="iq3"):
            m = job["model_id"]
            self.log.append(m)
            assert self.gates.setdefault(m, threading.Event()).wait(5)
            if m in self.fail:
                self.fail.discard(m)
                raise RuntimeError("server gone")
            return {"score": 1}

        def loaded(self, m):
            for j in tester._running.values():
                if j["model_id"] == m:
                    j["loaded"] = True
            tester._ensure_worker()

        def end(self, m):
            self.gates.setdefault(m, threading.Event()).set()

        def now(self):
            time.sleep(0.05)
            return sorted(j["model_id"] for j in tester._running.values())
    lab = Lab()
    lab.log, lab.gates, lab.fail = [], {}, set()
    monkeypatch.setattr(tester, "_run_iq3", lab.run)
    monkeypatch.setattr(tester, "_run_speed", lab.run)
    yield lab
    for g in CARDS:
        lab.end(g)
    for _ in range(100):
        if not tester._running:
            break
        time.sleep(0.02)


def put(*models, kind="iq3"):
    return [tester.enqueue(m, kind) for m in models]


def test_one_test_per_card(lab):
    put("x1", "x2", "small", "small2")
    assert lab.now() == ["small", "x1"]             # small passes x2, which waits for the other card
    lab.end("small")
    assert lab.now() == ["small2", "x1"]
    lab.end("x1")
    assert lab.now() == ["small2"]                  # its memory use is not known before it is loaded
    lab.loaded("small2")
    assert lab.now() == ["small2", "x2"]


def test_a_big_model_never_loads_beside_a_running_card_test(lab):
    put("x1", "big", "x2")
    assert lab.now() == ["x1"]
    lab.end("x1")
    assert lab.now() == ["big"]                     # x2 did not pass it and waits until it is loaded
    lab.loaded("big")
    assert lab.now() == ["big", "x2"]


def test_a_split_model_and_a_speed_test_run_alone(lab):
    put("small", "split", "x1")
    lab.loaded("small")
    assert lab.now() == ["small"]
    lab.end("small")
    assert lab.now() == ["split"]
    lab.end("split")
    assert lab.now() == ["x1"]
    put("small2", kind="speed")
    put("small2")
    assert lab.now() == ["x1"]


def test_a_test_that_broke_beside_another_is_repeated_alone(lab):
    a, b = put("small", "x1")
    lab.loaded("small")
    assert lab.now() == ["small", "x1"]
    lab.fail.add("x1")
    lab.end("x1")
    assert lab.now() == ["small"]
    j = tester.get_status(b)
    assert j["status"] == "queued" and "server gone" in j["note"]
    lab.end("small")
    lab.now()
    assert lab.log == ["small", "x1", "x1"]
    assert tester.get_status(b)["status"] == "done"


def test_a_lone_failure_is_not_repeated(lab):
    lab.fail.add("small")
    lab.end("small")
    a, = put("small")
    lab.now()
    assert tester.get_status(a)["status"] == "error" and lab.log == ["small"]


def test_device_of():
    assert swap_config.device_of({"cmd": "env SWAPCTL_DEVICE=dgpu x serve"}) == "dgpu"
    assert swap_config.device_of({"cmd": "env GUFO_FN_SPLIT=1 gufo serve"}) == "both"
    assert swap_config.device_of({"cmd": "gufo serve"}) == "igpu"
