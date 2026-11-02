"""IQ duration excludes judge work; old results are backfilled from llama-swap's journal."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from app import gen_backfill as gb
from app.tester import iq_duration, suite_throughput


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


JOURNAL = (
    "1000.5 host llama-swap[1]: [INFO] matrix: model=tested starting (no models running)\n"
    "1600.0 host llama-swap[1]: [INFO] matrix: model=judge set=solo dsl=\"j\" evict=[tested] target=[judge] cost=15\n"
    "1700.0 host llama-swap[1]: [INFO] matrix: model=tested set=solo dsl=\"t\" evict=[judge] target=[tested] cost=15\n"
)


def test_iq_duration_prefers_gen_and_keeps_unknown_unknown():
    assert iq_duration({"duration": 900}) == 900                      # legacy: wall only
    assert iq_duration({"duration": 900, "gen_duration": 600}) == 600
    assert iq_duration({"duration": 900, "gen_duration": None}) is None  # never guessed
    assert iq_duration(None) is None


def test_throughput_uses_generation_time():
    r = {"details": [{"tokens": 100}] * 10, "duration": 900, "gen_duration": 50}
    assert suite_throughput(r) == 20.0


def test_reconstruct_from_swap_line():
    sw = gb.parse_switches(JOURNAL)
    assert len(sw) == 2  # the line without evict=[] is not a swap away
    # run started at 1000 (wall 750), judge swap at 1600 -> gen 600, judge 150
    out = gb.reconstruct("tested", iso(1750), 750, sw)
    assert out["gen_duration"] == 600 and out["judge_duration"] == 150
    assert out["wall_duration"] == 750 and out["gen_duration_estimated"] is True


def test_reconstruct_ignores_other_models_and_outside_window():
    sw = gb.parse_switches(JOURNAL)
    assert gb.reconstruct("other", iso(1750), 750, sw) is None          # never evicted
    assert gb.reconstruct("tested", iso(5000), 750, sw) is None         # swap not in window


def test_no_swap_and_no_judge_verdicts_is_exact_wall():
    out = gb.reconstruct("tested", iso(1750), 750, [], judged_count=0)
    assert out["gen_duration"] == 750 and out["gen_duration_estimated"] is False


def test_no_trace_is_none_not_fabricated():
    assert gb.reconstruct("tested", iso(1750), 750, [], judged_count=None) is None
    assert gb.reconstruct("tested", iso(1750), None, []) is None


def test_backfill_history(tmp_path):
    p = tmp_path / "h.jsonl"
    rows = [
        {"ts": iso(1750), "model_id": "tested", "test_type": "intelligence", "duration": 750},
        {"ts": iso(9000), "model_id": "tested", "test_type": "intelligence", "duration": 300},
        {"ts": iso(1750), "model_id": "tested", "test_type": "speed", "duration": 5},
        {"ts": iso(1750), "model_id": "tested", "test_type": "intelligence", "duration": 750,
         "gen_duration": 10},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    stats = gb.backfill_history(p, gb.parse_switches(JOURNAL))
    assert stats == {"estimated": 1, "exact": 0, "null": 1, "skipped": 2}
    got = [json.loads(x) for x in p.read_text().splitlines()]
    assert got[0]["gen_duration"] == 600 and got[0]["duration"] == 600 and got[0]["wall_duration"] == 750
    assert got[0]["gen_duration_estimated"] is True and got[0]["gen_duration_method"]
    assert got[1]["gen_duration"] is None and got[1]["wall_duration"] == 300 and got[1]["duration"] == 300
    assert "gen_duration" not in got[2]
    assert got[3]["gen_duration"] == 10
    assert gb.backfill_history(p, gb.parse_switches(JOURNAL))["estimated"] == 0  # idempotent


class Rec:
    def __init__(self, mid, iq):
        self.model_id, self.test_results = mid, {"intelligence": iq}


def test_backfill_registry_exact_and_estimated():
    exact = Rec("tested", {"tested_at": iso(1750), "duration": 750, "details": [{"judge": None}]})
    judged = Rec("tested", {"tested_at": iso(1750), "duration": 750,
                            "details": [{"judge": "pass"}], "judge_model": "judge"})
    saved = []
    # exact: no journal trace and no verdicts
    s1 = gb.backfill_registry([exact], saved.append, [])
    assert s1["exact"] == 1 and exact.test_results["intelligence"]["gen_duration"] == 750
    assert exact.test_results["intelligence"]["judged_count"] == 0
    # judged, no trace -> null; with trace -> estimated plus exact judged_count
    assert gb.backfill_registry([judged], saved.append, [])["null"] == 1
    judged2 = Rec("tested", {"tested_at": iso(1750), "duration": 750,
                             "details": [{"judge": "pass"}, {"judge": "fail"}], "judge_model": "judge"})
    gb.backfill_registry([judged2], saved.append, gb.parse_switches(JOURNAL))
    iq = judged2.test_results["intelligence"]
    assert iq["gen_duration"] == 600 and iq["judged_count"] == 2 and iq["duration"] == 600
