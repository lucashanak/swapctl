"""Run records: what is written, how two runs are compared, what history points at."""
from __future__ import annotations

import gzip
import json

import pytest

from app import SwapctlError, registry, runlog, tester


QUESTIONS = [
    {"id": "q1", "category": "knowledge", "tier": "core", "difficulty": "easy",
     "prompt": "capital of France?", "max_tokens": 20, "match": "regex",
     "expected": "Paris", "regex": r"(?i)\bparis\b"},
    {"id": "q2", "category": "knowledge", "tier": "core", "difficulty": "easy",
     "prompt": "capital of Italy?", "max_tokens": 20, "match": "regex",
     "expected": "Rome", "regex": r"(?i)\brome\b"},
    {"id": "q3", "category": "knowledge", "tier": "core", "difficulty": "easy",
     "prompt": "capital of Spain?", "max_tokens": 20, "match": "regex",
     "expected": "Madrid", "regex": r"(?i)\bmadrid\b"},
]


class Rec:
    reasoning_effort = ""
    reasoning_format = "none"
    system_prompt = ""


@pytest.fixture
def env(monkeypatch, tmp_path):
    answers = {"France": "Paris", "Italy": "Rome", "Spain": "Madrid"}
    state = {"answers": dict(answers)}
    monkeypatch.setattr(tester, "_load_benchmark", lambda: {"questions": QUESTIONS})
    monkeypatch.setattr(tester, "_detect_thinking_support", lambda *a, **k: True)
    monkeypatch.setattr(tester, "_get_model_sampling", lambda rec: {})
    monkeypatch.setattr(tester, "_llm_judge", lambda *a, **k: False)
    monkeypatch.setattr(registry, "get", lambda mid: Rec)
    monkeypatch.setattr(tester, "HISTORY_PATH", tmp_path / "hist.jsonl")
    monkeypatch.setattr("app.config.get_iq_parallel", lambda: False)

    def fake_chat(endpoint, model_id, prompt, max_tok, **kw):
        if "Say OK" in prompt:
            return {"choices": [{"message": {"content": "OK"}}], "usage": {}}
        country = next(c for c in answers if c in prompt)
        return {"choices": [{"message": {"content": state["answers"][country],
                                         "reasoning_content": "thinking about " + country},
                             "finish_reason": "stop"}],
                "usage": {"completion_tokens": 7, "prompt_tokens": 12},
                "timings": {"predicted_per_second": 40.0, "prompt_ms": 250.0}}

    monkeypatch.setattr(tester, "_chat", fake_chat)
    return state


def _run(**kw):
    return tester._run_intelligence_test("fake-model", job_id="j1", **kw)


def _lines(run_id):
    with gzip.open(runlog.run_path(run_id), "rt") as f:
        return [json.loads(l) for l in f]


# ---- writer ---------------------------------------------------------------

def test_run_file_records_every_answer_and_header(env):
    res = _run()
    lines = _lines(res["run_id"])
    assert lines[0]["type"] == "header" and lines[-1]["type"] == "footer"
    assert lines[0]["model_id"] == "fake-model"
    assert lines[0]["environment"] == {"stub": True}
    qs = {l["id"]: l for l in lines if l["type"] == "question"}
    assert set(qs) == {"q1", "q2", "q3"}
    q = qs["q1"]
    assert q["content"] == "Paris" and q["reasoning"] == "thinking about France"
    assert q["answer_sha256"] == runlog.answer_hash("thinking about France", "Paris")
    assert q["prompt_tokens"] == 12 and q["completion_tokens"] == 7
    assert q["ttft_s"] == 0.25 and q["decode_tps"] == 40.0
    assert q["passed"] is True
    assert lines[-1]["status"] == "complete" and lines[-1]["score"] == 100.0


def test_judge_verdict_lands_in_run_file(env, monkeypatch):
    env["answers"]["Spain"] = "Barcelona"
    monkeypatch.setattr(tester, "_llm_judge", lambda *a, **k: True)
    monkeypatch.setattr(tester, "resolve_judge", lambda m: "judge-x")
    res = _run()
    q3 = next(l for l in _lines(res["run_id"]) if l.get("id") == "q3")
    assert q3["judge"] == "pass" and q3["judge_model"] == "judge-x" and q3["passed"] is True


def test_unwritable_runs_dir_does_not_fail_the_run(env, monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(runlog, "RUNS_DIR", blocker / "runs")
    res = _run()
    assert res["score"] == 100.0 and res["run_id"] is None


def test_prune_respects_cap_and_keeps_newest():
    runlog.RUNS_DIR.mkdir(parents=True)
    for n in ("a", "b", "c"):
        (runlog.RUNS_DIR / f"{n}.jsonl.gz").write_bytes(b"x" * 100)
    assert runlog.prune_runs(cap=1) == 2
    assert [p.name for p in runlog.RUNS_DIR.iterdir()] == ["c.jsonl.gz"]


def test_prune_unlimited_by_default():
    runlog.RUNS_DIR.mkdir(parents=True)
    (runlog.RUNS_DIR / "a.jsonl.gz").write_bytes(b"x")
    assert runlog.prune_runs() == 0


# ---- history pointer ------------------------------------------------------

def test_history_line_points_at_run_file(env):
    res = _tester_history(_run())
    assert res["run_id"] and res["run_id"] in str(runlog.run_path(res["run_id"]))
    assert "identical_to" not in res


def _tester_history(result):
    tester._append_history("fake-model", "intelligence", result, None)
    return json.loads(tester.HISTORY_PATH.read_text().splitlines()[-1])


def test_old_history_lines_without_run_id_still_parse(tmp_path):
    h = tmp_path / "h.jsonl"
    h.write_text(json.dumps({"ts": "t", "model_id": "m", "test_type": "intelligence", "score": 90}) + "\n")
    with pytest.raises(SwapctlError):
        runlog.find_reference("latest", "m", "intelligence", h)   # no run -> clear error, no crash


# ---- compare --------------------------------------------------------------

def test_identical_run_is_reported_identical(env):
    ref = _tester_history(_run())
    res = _run(reference_run="latest")
    c = res["compare"]
    assert c["identical_to"] == ref["run_id"]
    assert c["identical_count"] == 3 and c["different_count"] == 0 and c["first_diff"] is None
    assert _tester_history(res)["identical_to"] == ref["run_id"]


def test_different_answer_without_stop_runs_everything(env):
    ref = _tester_history(_run())
    env["answers"]["Italy"] = "Roma, Rome"
    res = _run(reference_run=ref["run_id"])
    c = res["compare"]
    assert c["different_count"] == 1 and c["identical_count"] == 2
    assert c["identical_to"] is None and c["first_diff"]["id"] == "q2"
    assert "Roma, Rome" in c["first_diff"]["diff"]
    h = _tester_history(res)
    assert h["first_diff"] == "q2" and h["identical_to"] is None


def test_stop_on_diff_aborts_at_first_difference(env):
    ref = _tester_history(_run())
    env["answers"]["Italy"] = "Roma"
    with pytest.raises(runlog.RunDiff) as ei:
        _run(reference_run=ref["run_id"], stop_on_diff=True)
    info = ei.value.info
    assert info["first_diff"]["id"] == "q2"
    assert info["aborted_after_questions"] == 2        # q3 never asked
    lines = _lines(info["run_id"])
    assert lines[-1]["status"] == "aborted_diff"
    assert {l["id"] for l in lines if l["type"] == "question"} == {"q1", "q2"}


def test_job_ends_with_status_diff(env):
    ref = _tester_history(_run())
    env["answers"]["Italy"] = "Roma"
    job = {"job_id": "j2", "model_id": "fake-model", "test_type": "intelligence",
           "reference_run": ref["run_id"], "stop_on_diff": True, "status": "queued"}
    tester._process_job(job)
    assert job["status"] == "diff"
    assert job["compare"]["first_diff"]["id"] == "q2"


def test_settings_mismatch_is_refused(env, monkeypatch):
    ref = _tester_history(_run())
    monkeypatch.setattr(Rec, "reasoning_effort", "high", raising=False)
    with pytest.raises(SwapctlError, match="settings differ"):
        _run(reference_run=ref["run_id"])
    with pytest.raises(SwapctlError, match="settings differ"):
        tester.enqueue("fake-model", "intelligence", reference_run=ref["run_id"])


def test_reference_for_other_model_is_refused(env):
    ref = _tester_history(_run())
    with pytest.raises(SwapctlError, match="not other-model"):
        runlog.find_reference(ref["run_id"], "other-model", "intelligence", tester.HISTORY_PATH)


def test_reference_run_only_for_intelligence():
    with pytest.raises(SwapctlError):
        tester.enqueue("m", "agentic", reference_run="latest")


# ---- fingerprint / profile ------------------------------------------------

def test_parse_cmd_finds_binary_runtime_and_model_files():
    cmd = ("LD_LIBRARY_PATH=/nix/store/" + "a" * 32 + "-rocm-10.1/lib /opt/gufo/bin/gufo serve "
           "-m /models/x/model.gguf --mmproj /models/x/mm.gguf --port ${PORT}")
    info = runlog.parse_cmd(cmd)
    assert info["binary"] == "/opt/gufo/bin/gufo"
    assert info["ld_library_path"].endswith("rocm-10.1/lib")
    assert info["nix_store_paths"] == ["/nix/store/" + "a" * 32 + "-rocm-10.1"]
    assert info["model_files"] == ["/models/x/model.gguf", "/models/x/mm.gguf"]


def test_profile_slice_writes_summary_next_to_run(env):
    def chat(endpoint, model, prompt, max_tok, **kw):
        return {"usage": {"completion_tokens": 100}, "timings": {"predicted_per_second": 50.0}}
    path = runlog.profile_slice("http://x", "m", "run1", chat, seconds=0.05, concurrencies=(1, 2))
    d = json.loads(path.read_text())
    assert [s["concurrency"] for s in d["slices"]] == [1, 2]
    assert d["slices"][0]["total_tokens"] >= 100
    assert path.parent == runlog.RUNS_DIR
