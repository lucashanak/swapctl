"""Quick and full IQ results on one scale."""
from app import iq3

ALL = [f"q{i}" for i in range(12)]


def full(wrong):
    o = {i: int(i not in wrong) for i in ALL}
    k = sum(o.values())
    return {"score": round(100 * k / 12, 1), "passed": k, "total": 12, "lo": 40.0, "hi": 90.0, "outcomes": o, "duration": 1200}


def test_quick_scores_lose_the_head_start_of_the_easier_questions(monkeypatch):
    monkeypatch.setattr(iq3, "quick_ids", lambda *a: {"q0", "q1", "q2", "q3"})
    quick = {"score": 75.0, "passed": 3, "total": 4, "lo": 30.0, "hi": 95.0, "quick": True, "duration": 300,
             "outcomes": {"q0": 1, "q1": 1, "q2": 1, "q3": 0}}
    res = {"a": full({"q9", "q8", "q7"}), "b": full({"q9", "q8", "q7"}), "c": full({"q9", "q8", "q7"}), "k": quick, "none": {}}
    out = iq3.on_full_scale(res)
    assert out["a"]["est"] == 75.0 and out["a"]["est_dur"] == 1200
    assert out["k"]["est"] == 50.0 and (out["k"]["est_lo"], out["k"]["est_hi"]) == (5.0, 70.0)
    assert out["k"]["est_dur"] == 900 and out["k"]["score"] == 75.0 and out["none"] == {}
    assert [r["model_id"] for r in iq3.board({k: v for k, v in out.items() if v})][-1] == "k"
    del res["b"], res["c"]            # too few full tests to know the difference
    assert iq3.on_full_scale(res)["k"]["est"] == 75.0
