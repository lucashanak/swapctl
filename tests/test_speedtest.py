"""Speed test: stream parsing, aggregation, context skips, locks, storage, API."""
from __future__ import annotations

import fcntl
import json
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import SwapctlError, speedtest


# ---------------------------------------------------------------- stream parsing

def _sse(*objs) -> list[str]:
    return [f"data: {json.dumps(o)}" for o in objs] + ["data: [DONE]"]


def _delta(text="", reasoning=""):
    d = {}
    if text:
        d["content"] = text
    if reasoning:
        d["reasoning_content"] = reasoning
    return {"choices": [{"delta": d, "finish_reason": None}]}


class Clock:
    def __init__(self, *ticks):
        self.ticks = list(ticks)

    def __call__(self):
        return self.ticks.pop(0)


def test_stream_first_last_usage_and_reasoning():
    lines = ["", ": keep-alive"] + _sse(
        {"choices": [{"delta": {"role": "assistant"}}]},  # no text: does not start the clock
        _delta(reasoning="hmm"), _delta("Hel"), _delta("lo"),
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 5000, "completion_tokens": 512},
         "timings": {"draft_n": 400, "draft_n_accepted": 300}})
    s = speedtest.consume_stream(lines, clock=Clock(10.0, 10.5, 15.11))
    assert s["first"] == 10.0 and s["last"] == 15.11
    assert s["chunks"] == 3 and s["text"] == "Hello" and s["reasoning_chars"] == 3
    assert s["finish"] == "length"
    m = speedtest.request_metrics(9.0, 15.2, s)
    assert m["ttft"] == pytest.approx(1.0)
    assert m["decode_tps"] == pytest.approx(511 / 5.11)  # tokens after the first, over first..last
    assert m["prompt_tokens"] == 5000 and m["usage_reported"] is True
    assert m["draft_accept_pct"] == 75.0


def test_stream_without_usage_counts_chunks_and_says_so():
    s = speedtest.consume_stream(_sse(_delta("a"), _delta("b"), _delta("c")), clock=Clock(1.0, 2.0, 3.0))
    m = speedtest.request_metrics(0.0, 3.0, s)
    assert m["completion_tokens"] == 3 and m["usage_reported"] is False
    assert m["draft_accept_pct"] is None, "no timings, no acceptance"
    assert m["decode_tps"] == pytest.approx(1.0)


def test_empty_stream_has_no_speed():
    m = speedtest.request_metrics(0.0, 1.0, speedtest.consume_stream(["data: [DONE]"]))
    assert m["ttft"] is None and m["decode_tps"] is None


# ---------------------------------------------------------------- aggregation

def _req(t0, first, last, ct, err=None):
    return {"t0": t0, "end": last + 0.1, "first": first, "last": last, "ttft": first - t0,
            "decode_tps": (ct - 1) / (last - first), "completion_tokens": ct, "err": err}


def test_conc_aggregate():
    agg = speedtest.conc_aggregate([_req(0, 1, 5, 401), _req(0, 2, 6, 401), _req(0, 3, 4, 201)], 3)
    assert agg["total_tokens"] == 1003
    assert agg["agg_decode_tps"] == pytest.approx(1003 / 5)      # last token 6 - first token 1
    assert agg["agg_tps_wall"] == pytest.approx(1003 / 6.1)      # first send to last end
    assert agg["median_ttft"] == 2 and agg["max_ttft"] == 3
    assert agg["errors"] == 0


def test_conc_aggregate_counts_errors_and_missing_streams():
    agg = speedtest.conc_aggregate([_req(0, 1, 5, 400), _req(0, 1, 5, 0, err="HTTP 500")], 3)
    assert agg["errors"] == 2


def test_row_median_min_max_text():
    r = speedtest._row("k", "C1 decode code (tok/s)", [157.2, 147.0, 156.9, None], "hi")
    assert r["median"] == pytest.approx(156.9) and r["min"] == 147.0 and r["max"] == 157.2
    assert r["n"] == 3 and r["text"] == "157 [147–157]"
    assert speedtest._row("k", "x", [5.4], "lo")["text"] == "5.40"
    assert speedtest._row("k", "x", [None], "lo") is None


def test_summarize_rows_in_scoreboard_order():
    recs = [
        {"section": "load", "wall": 31.0},
        {"section": "c1", "case": "code_5k", "decode_tps": 150.0, "draft_accept_pct": 80.0, "completion_tokens": 256},
        {"section": "c1", "case": "prose_4k", "decode_tps": 100.0, "completion_tokens": 256},
        {"section": "c1", "case": "cc_code_0", "decode_tps": 300.0, "completion_tokens": 256},
        {"section": "c1", "case": "cc_code_1", "decode_tps": 900.0, "completion_tokens": 9, "short": True},
        {"section": "c1", "case": "prose_4k", "decode_tps": 5.0, "err": "HTTP 500"},
        {"section": "prefill", "case": "prose_31k", "wall": 10.0, "prompt_tokens": 31000, "e0": 0, "e1": 10},
        {"section": "prefill", "case": "prose_31k", "wall": 12.0, "prompt_tokens": 31000, "e0": 0, "e1": 12},
        {"section": "prefill", "case": "code_175k", "wall": 99.0, "err": "context"},
        {"section": "ttft", "long": {"ttft": 16.0}, "short": [{"ttft": 0.3}, {"ttft": 1.1}, {"ttft": 0.5}]},
        {"section": "conc", "n": 8, "rep": 0, "agg_decode_tps": 160.0, "agg_tps_wall": 150.0,
         "median_ttft": 5.4, "total_tokens": 4096, "errors": 0},
        {"section": "conc", "n": 8, "rep": 1, "agg_decode_tps": 1.0, "agg_tps_wall": 1.0,
         "median_ttft": 99.0, "total_tokens": 10, "errors": 1},
    ]
    rows = speedtest.summarize(recs)
    by = {r["key"]: r for r in rows}
    assert [r["key"] for r in rows][:3] == ["load_s", "c1_decode_code", "c1_decode_prose"]
    assert by["c1_decode_code"]["median"] == 200.0 and by["c1_decode_code"]["n"] == 2
    assert by["c1_decode_prose"]["n"] == 1, "an errored request does not count"
    assert by["c1_accept_code"]["values"] == [80.0] and "c1_accept_prose" not in by
    assert by["conc8_agg_decode"]["values"] == [160.0], "a rep with an errored stream is dropped whole"
    assert by["conc8_ttft"]["label"] == "CONC8 median TTFT (s)"
    assert by["prefill_31k_wall"]["median"] == 11.0
    assert by["prefill_31k_tps"]["median"] == pytest.approx((3100 + 31000 / 12) / 2)
    assert "prefill_175k_wall" not in by
    assert by["ttft_short"]["n"] == 3 and by["ttft_short_worst"]["median"] == 1.1
    assert by["ttft_long"]["label"] == "43K TTFT with 3 short arrivals (s)"
    head = speedtest.headline(rows, recs)
    assert head["c1_decode"] == 150.0, "all tokens over all time: 3 / (1/150 + 1/100 + 1/300)"
    assert head["conc_agg_decode"] == 160.0 and head["conc_level"] == 8
    assert head["prefill_depth"] == "31K"


def test_summarize_sensors_memory_and_energy():  # a split: both cards count
    sensors = [{"t": float(t), "igpu_sclk": 2400.0, "igpu_ppt": 60.0, "dgpu_sclk": 2900.0, "dgpu_ppt": 40.0,
                "ram": 10.0 + (t == 5) * 48.4, "vram": 20.0} for t in range(0, 11)]
    recs = [{"section": "conc", "n": 8, "rep": 0, "agg_decode_tps": 160.0, "agg_tps_wall": 150.0,
             "median_ttft": 5.0, "total_tokens": 500, "errors": 0},
            {"section": "prefill", "case": "code_43k", "wall": 4.0, "prompt_tokens": 40000, "e0": 2.0, "e1": 6.0}]
    rows = speedtest.summarize(recs, sensors, {"conc": (0.0, 10.0)}, ["igpu", "dgpu"])
    by = {r["key"]: r for r in rows}
    assert by["mem_ram"]["median"] == pytest.approx(58.4) and by["mem_vram"]["median"] == 20.0
    assert by["conc_energy"]["median"] == pytest.approx(1000.0 / 500)   # 100 W x 10 s / 500 tokens
    assert by["conc_energy"]["label"] == "C8 energy (J/output token)"
    assert by["conc_ppt_igpu"]["median"] == 60.0 and by["conc_sclk_dgpu"]["median"] == 2900.0
    only = {r["key"]: r for r in speedtest.summarize(recs, sensors, {"conc": (0.0, 10.0)}, ["dgpu"])}
    assert only["conc_energy"]["median"] == pytest.approx(400.0 / 500) and "conc_ppt_igpu" not in only
    assert by["prefill_43k_energy"]["median"] == pytest.approx(400.0 / 40000 * 1e3)


# ---------------------------------------------------------------- limits and prompts

def test_engine_limits_gufo_context_is_per_session():
    cmd = "/opt/gufo/bin/gufo serve --host 127.0.0.1 --port 9161 --sessions 8 llm --model /m/a.gguf --context 262144"
    assert speedtest.engine_limits(cmd) == {"ctx_per_request": 262144, "sessions": 8, "engine": "gufo"}


def test_engine_limits_llama_server_slots_share_the_context():
    cmd = "/usr/bin/llama-server -m /m/a.gguf -c 65536 -np 4 --port 9100"
    assert speedtest.engine_limits(cmd)["ctx_per_request"] == 16384
    assert speedtest.engine_limits(cmd + " --kv-unified")["ctx_per_request"] == 65536
    assert speedtest.engine_limits("podman run img", registry_ctx=32768)["ctx_per_request"] == 32768


def test_fits():
    assert speedtest.fits(175000, 8, 262144)
    assert not speedtest.fits(199000, 8, 196608)
    assert speedtest.fits(10 ** 6, 8, None), "unknown context: let the server decide"


def test_builtin_prompts_are_deterministic_and_sized():
    a, b = speedtest.builtin_prompt("code_5k"), speedtest.builtin_prompt("code_5k")
    assert a == b
    assert speedtest.builtin_prompt("cc_code_1") != speedtest.builtin_prompt("cc_code_2")
    assert 15000 < len(a) < 19000 and a.rstrip().endswith("no explanation.")
    assert "pytest" in a and "def " in a
    p = speedtest.builtin_prompt("prose_31k")
    assert 110000 < len(p) < 130000 and "essay" in p


def test_prompt_dir_overrides_builtin_with_manifest_counts(tmp_path):
    (tmp_path / "code_5k.txt").write_text("x" * 600)
    (tmp_path / "manifest.json").write_text(json.dumps({"code_5k": 4991}))
    p = speedtest.load_prompt("code_5k", [tmp_path])
    assert p["text"] == "x" * 600 and p["est_tokens"] == 4991 and p["source"] == str(tmp_path)
    q = speedtest.load_prompt("prose_4k", [tmp_path])
    assert q["source"] == "builtin-v1" and q["est_tokens"] == len(q["text"]) // 3
    s1 = speedtest.prompt_set({"code_5k": p, "prose_4k": q})
    s2 = speedtest.prompt_set({"prose_4k": q, "code_5k": dict(p, text="y")})
    assert s1["sha"] != s2["sha"] and len(s1["sha"]) == 16


def test_unknown_preset_is_refused():
    with pytest.raises(SwapctlError):
        speedtest.plan("medium")


# ---------------------------------------------------------------- locks

def test_lock_waits_then_times_out(tmp_path):
    lock = tmp_path / "gpu.lock"
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)  # another window holds it
    waits = []
    try:
        with pytest.raises(speedtest.LockTimeout):
            with speedtest.held_locks(str(lock), timeout_s=0.3, poll_s=0.05,
                                      on_wait=lambda p, w: waits.append(w)):
                pytest.fail("must not run while the lock is held")
        assert waits, "progress is reported while waiting"
        with pytest.raises(speedtest.Cancelled):
            with speedtest.held_locks(str(lock), timeout_s=10, poll_s=0.05, cancelled=lambda: True):
                pass
    finally:
        os.close(fd)


def test_lock_gpu_exclusive_build_shared_and_released(tmp_path):
    gpu, build = tmp_path / "gpu.lock", tmp_path / "build.lock"
    other = os.open(build, os.O_WRONLY | os.O_CREAT)
    fcntl.flock(other, fcntl.LOCK_SH)  # a scoreboard leg also holds build.lock shared
    try:
        with speedtest.held_locks(str(gpu), str(build), timeout_s=1, poll_s=0.05):
            probe = os.open(gpu, os.O_WRONLY)
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            b = os.open(build, os.O_WRONLY)
            with pytest.raises(BlockingIOError):  # a build cannot start
                fcntl.flock(b, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.close(b)
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)  # released on exit
        os.close(probe)
    finally:
        os.close(other)


def test_no_lock_configured_is_a_no_op():
    with speedtest.held_locks("", ""):
        pass


# ---------------------------------------------------------------- the run, against fakes

@pytest.fixture
def fake_engine(monkeypatch):
    # Host settings (e.g. /etc/swapctl.env on a GPU node) must not leak in: a
    # configured lock path would make the test wait on the real GPU lock.
    monkeypatch.setattr(speedtest, "settings", replace(
        speedtest.settings, speed_gpu_lock="", speed_build_lock="", speed_prompt_dirs="",
        swap_endpoint="http://127.0.0.1:9"))
    rec = SimpleNamespace(ctx_size=65536, speed_history=[], test_results={})
    calls = {"stream": 0, "prefill": []}
    monkeypatch.setattr("app.registry.get", lambda mid: rec)
    monkeypatch.setattr("app.swap_config.load", lambda: {"models": {"m": {
        "cmd": "/x/gufo serve --sessions 8 llm --model /m/a.gguf --context 65536"}}})
    monkeypatch.setattr(speedtest, "_running", lambda base: [])
    monkeypatch.setattr(speedtest, "_engine", lambda mid: {"binary": "/x/gufo", "binary_sha256": "ab" * 32,
                                                           "cmd_sha256": "cd" * 32, "cmd": "c"})

    def stream(base, model, content, max_tokens, timeout=1800.0):
        calls["stream"] += 1
        return {"t0": 0.0, "end": 4.0, "first": 1.0, "last": 4.0, "ttft": 1.0, "decode_tps": 100.0,
                "prompt_tokens": 3000, "completion_tokens": max_tokens, "usage_reported": True,
                "finish": "length", "reasoning_chars": 0, "content_chars": 900, "sha": "s", "err": None,
                "cached_tokens": 2700, "_reply": {"role": "assistant", "content": "ok"}}

    def prefill(base, model, content, timeout=3600.0):
        calls["prefill"].append(len(content))
        return {"wall": 2.0, "e0": 0.0, "e1": 2.0, "prompt_tokens": len(content) // 4,
                "completion_tokens": 8, "err": None}

    monkeypatch.setattr(speedtest, "stream_chat", stream)
    monkeypatch.setattr(speedtest, "prefill_call", prefill)
    monkeypatch.setattr(speedtest.time, "sleep", lambda s: None)
    return calls


def test_full_run_skips_what_does_not_fit_and_reports_progress(fake_engine):
    seen = []
    res = speedtest.run("m", "full", progress=seen.append)
    keys = {r["key"] for r in res["rows"]}
    assert {"c1_decode_code", "c1_decode_prose", "conc4_agg_decode", "conc8_agg_decode",
            "prefill_8k_wall", "prefill_31k_wall", "prefill_43k_wall", "ttft_short"} <= keys
    assert "prefill_175k_wall" not in keys
    assert [s["case"] for s in res["skipped"]] == ["code_175k"]
    assert res["limits"]["ctx_per_request"] == 65536 and res["limits"]["sessions"] == 8
    assert res["thinking"] == {"requested": "off", "reasoning_chars": 0, "measured_on": "answer"}
    assert res["cold_start"] is True, "not loaded before the run = a cold load"
    assert seen[-1]["current"] == seen[-1]["total"] and seen[-1]["percent"] == 100.0
    # warm-up + 6 C1 + 5 agent turns + 2 TTFT legs x 4 streams + 3 reps x (4 + 8) streams
    assert fake_engine["stream"] == 1 + 6 + 5 + 8 + 36


def test_quick_run_is_c1_c8_and_one_prefill_depth(fake_engine):
    res = speedtest.run("m", "quick")
    keys = [r["key"] for r in res["rows"]]
    assert "conc8_agg_decode" in keys and not any(k.startswith("conc4") for k in keys)
    assert [k for k in keys if k.endswith("_wall") and k.startswith("prefill")] == ["prefill_31k_wall"]
    assert len(fake_engine["prefill"]) == 2, "one uncounted warm prefill + 1 counted"
    assert res["headline"]["agent_step_s"] == 2.27 and res["headline"]["agent_depth"] == "30K"


def test_run_stops_when_cancelled(fake_engine):
    with pytest.raises(speedtest.Cancelled):
        speedtest.run("m", "quick", cancelled=lambda: fake_engine["stream"] >= 2)


# ---------------------------------------------------------------- storage

def test_store_caps_runs_keeps_legacy_and_writes_run_file(monkeypatch):
    legacy = {"backend_id": "vulkan", "test": "gen", "gen_tps": 50.0}
    rec = SimpleNamespace(speed_history=[legacy] + [{"kind": "speedtest", "i": i} for i in range(20)],
                          test_results={})
    saved = []
    monkeypatch.setattr("app.registry.get", lambda mid: rec)
    monkeypatch.setattr("app.registry.upsert", saved.append)
    result = {"kind": "speedtest", "preset": "quick", "rows": [], "headline": {"c1_decode": 150.0},
              "_records": [{"section": "c1", "case": "code_5k"}], "_samples": []}
    entry = speedtest.store("m", result, run_id="20261213T000000Z-m-abc")
    assert "_records" not in entry and entry["run_id"] == "20261213T000000Z-m-abc"
    runs = speedtest.runs_of(rec)
    assert len(runs) == speedtest.HISTORY_CAP and runs[-1] is not None and runs[0]["i"] == 1
    assert rec.speed_history[0] is legacy, "entries of the removed benchmark are left alone"
    assert speedtest.latest(rec)["headline"]["c1_decode"] == 150.0
    assert rec.test_results["best_speed"] == 150.0 and saved == [rec]
    from app import runlog
    run = runlog.load_run("20261213T000000Z-m-abc")
    assert run["header"]["test_type"] == "speed" and len(run["questions"]) == 1


# ---------------------------------------------------------------- API

@pytest.fixture()
def authed_client(monkeypatch):
    import app.main as main_mod
    import app.routers.auth as auth_mod
    from app.config import settings

    patched = replace(settings, password="test-pw")
    monkeypatch.setattr(main_mod, "settings", patched)
    monkeypatch.setattr(auth_mod, "settings", patched)
    with TestClient(main_mod.app, base_url="https://testserver", raise_server_exceptions=True) as c:
        resp = c.post(f"{settings.root_path}/login", data={"password": "test-pw"}, follow_redirects=False)
        assert resp.status_code in (302, 303), resp.text
        yield c


def test_api_queues_a_speed_run_with_its_preset(authed_client, monkeypatch):
    from app import tester
    from app.config import settings

    queued = []
    monkeypatch.setattr(tester, "_ensure_worker", lambda: None)
    monkeypatch.setattr(tester, "_queue", [])
    monkeypatch.setattr(tester, "_jobs", {})
    orig = tester.enqueue
    monkeypatch.setattr(tester, "enqueue", lambda *a, **k: queued.append((a, k)) or orig(*a, **k))

    url = f"{settings.root_path}/api/test/run/qwen4-35b-a3b-ud-q4kxl"
    r = authed_client.post(url, data={"test_type": "speed", "preset": "full"})
    assert r.status_code == 200, r.text
    job = tester._jobs[r.json()["job_id"]]
    assert job["test_type"] == "speed" and job["preset"] == "full" and job["status"] == "queued"
    assert queued[0][1]["preset"] == "full"

    assert authed_client.post(url, data={"test_type": "speed"}).status_code == 200
    assert tester._queue[-1]["preset"] == "quick", "quick is the default"
    r = authed_client.post(url, data={"test_type": "speed", "preset": "medium"})
    assert r.status_code == 400 and "unknown speed preset" in r.text
    assert authed_client.post(url, data={"test_type": "bogus"}).status_code == 400


def test_api_lists_speed_runs(authed_client, monkeypatch):
    from app.config import settings

    rec = SimpleNamespace(speed_history=[{"test": "gen"}, {"kind": "speedtest", "preset": "quick"}])
    monkeypatch.setattr("app.registry.get", lambda mid: rec if mid == "m1" else None)
    r = authed_client.get(f"{settings.root_path}/api/test/speed/m1")
    assert r.status_code == 200
    assert r.json()["runs"] == [{"kind": "speedtest", "preset": "quick"}]
    assert r.json()["presets"] == ["quick", "full"]
    assert authed_client.get(f"{settings.root_path}/api/test/speed/nope").status_code == 404


def test_result_partial_renders_a_real_run(fake_engine):
    """The model page renders a stored run: every row, the engine and prompt hashes."""
    from app.routers.views import templates

    res = {k: v for k, v in speedtest.run("m", "quick").items() if not k.startswith("_")}
    html = templates.get_template("partials/speed_result.html").render(
        m={"model_id": "m", "speed": res, "speed_runs": [res, res]}, root_path="")
    for row in res["rows"]:
        assert row["label"] in html and row["text"] in html
    assert "over 3 samples: 100.0, 100.0, 100.0" in html
    assert "abababababab" in html and res["prompt_set"]["sha"] in html and "earlier" in html


def test_failed_load_says_what_held_the_gpu(fake_engine, monkeypatch):
    monkeypatch.setattr(speedtest.Sensors, "idle", lambda self: {"gtt": 61.25})
    monkeypatch.setattr(speedtest, "_running", lambda base: ["other-model"])
    monkeypatch.setattr(speedtest, "stream_chat", lambda *a, **k: {
        "t0": 0.0, "end": 1.0, "err": "HTTP 500 upstream command exited prematurely", "reasoning_chars": 0})
    with pytest.raises(SwapctlError) as e:
        speedtest.run("m", "quick")
    assert "exited prematurely" in str(e.value) and "61.2 GiB" in str(e.value) and "other-model" in str(e.value)


# ---------------------------------------------------------------- method v2

def test_short_answers_are_replaced_by_a_spare_prompt(fake_engine, monkeypatch):
    asked = []
    orig = speedtest.stream_chat

    def stream(base, model, content, max_tokens, timeout=1800.0):
        r = orig(base, model, content, max_tokens)
        if max_tokens == 256:
            asked.append(content)
            if len(asked) == 1:
                r.update(completion_tokens=9, decode_tps=999.0)
        return r

    monkeypatch.setattr(speedtest, "stream_chat", stream)
    res = speedtest.run("m", "quick")
    assert len(asked) == 7 and res["headline"]["c1_decode"] == 100.0
    assert res["skipped"] == [{"section": "c1", "case": "code_5k", "reason": "answer ended after 9 tokens"}]
    first = list(asked)
    asked.clear()
    speedtest.run("m", "quick")
    assert asked == first, "the same bytes in every run"


def test_agent_leg_keeps_the_history_and_measures_the_step(fake_engine, monkeypatch):
    sent = []
    orig = speedtest.stream_chat
    monkeypatch.setattr(speedtest, "stream_chat", lambda b, m, c, n, **k: (
        sent.append([dict(x) for x in c]) if isinstance(c, list) else None, orig(b, m, c, n))[1])
    res = speedtest.run("m", "quick")
    assert [len(m) for m in sent] == [1, 3, 5, 7, 9]
    assert all(b[:len(a)] == a for a, b in zip(sent, sent[1:])), "each turn only appends"
    by = {r["key"]: r for r in res["rows"]}
    assert by["agent_step"]["n"] == 4 and by["agent_cached"]["median"] == 90.0
    text = "x" * 93000
    assert speedtest.agent_depth(text, 31000, speedtest._AGENT, 32768)[0] == 16
    assert speedtest.agent_depth(text, 31000, speedtest._AGENT, 8192) is None


def test_thinking_model_is_marked(fake_engine, monkeypatch):
    orig = speedtest.stream_chat
    monkeypatch.setattr(speedtest, "stream_chat",
                        lambda *a, **k: {**orig(*a, **k), "reasoning_chars": 900, "content_chars": 0})
    assert speedtest.run("m", "quick")["thinking"]["measured_on"] == "thinking"


def test_queued_streams_are_shown_apart():
    rec = {"section": "conc", "n": 4, "rep": 0, "sessions": 2, "agg_decode_tps": 50.0, "agg_tps_wall": 40.0,
           "median_ttft": 5.0, "errors": 0, "per": [{"ttft": t} for t in (9.0, 1.0, 11.0, 2.0)]}
    by = {r["key"]: r for r in speedtest.summarize([rec])}
    assert by["conc4_ttft_served"]["median"] == 1.5 and by["conc4_ttft_queued"]["median"] == 10.0
    assert "conc4_ttft_queued" not in {r["key"] for r in speedtest.summarize([{**rec, "sessions": 4}])}


def test_session_count_of_other_start_commands():
    lim = speedtest.engine_limits
    assert lim("/usr/local/bin/w env -u A B=1 C=2 D=3 E=4 /opt/x/bin/gufo serve llm --sessions 8 --context 262144") == {
        "ctx_per_request": 262144, "sessions": 8, "engine": "gufo"}
    assert lim("/opt/c/run/crucible serve --ctx 262144 --streams 4 /models/x") == {
        "ctx_per_request": 262144, "sessions": 4, "engine": "other"}


def test_gpu_memory_counts_each_client_once(tmp_path):
    d = tmp_path / "42" / "fdinfo"
    d.mkdir(parents=True)
    igpu = "drm-client-id:\t7\ndrm-pdev:\t0000:67:00.0\ndrm-memory-gtt:\t4194304 KiB\ndrm-memory-vram:\t0 KiB\n"
    (d / "3").write_text(igpu)
    (d / "4").write_text(igpu)
    (d / "5").write_text(igpu.replace("id:\t7", "id:\t8").replace("67", "05").replace("vram:\t0", "vram:\t2097152"))
    (d / "6").write_text("pos:\t0\n")
    (tmp_path / "43").mkdir()
    assert speedtest.gpu_memory(42, tmp_path) == {"0000:67:00.0": {"gtt": 4.0, "vram": 0.0},
                                                  "0000:05:00.0": {"gtt": 4.0, "vram": 2.0}}
    assert speedtest.gpu_pids(tmp_path) == {42}


def test_compare_shows_only_real_changes_of_the_same_method():
    def run(tps, ttft=5.0, **more):
        return {"version": speedtest.RESULT_VERSION, "preset": "quick", "prompt_set": {"sha": "a"}, "rows": [
            speedtest._row("c1_decode_code", "c", [tps], "hi"), speedtest._row("conc8_ttft", "t", [ttft], "lo")], **more}
    a, b, c, old = run(100.0), run(102.0), run(120.0, 7.0), run(50.0, version=1)
    assert speedtest.compare(a, [old, a]) == {}, "another method is not a comparison"
    assert speedtest.compare(b, [a, b]) == {}
    d = speedtest.compare(c, [a, b, c])
    assert d["c1_decode_code"]["pct"] == 18 and d["c1_decode_code"]["better"]
    assert d["conc8_ttft"]["pct"] == 40 and not d["conc8_ttft"]["better"]
    assert speedtest.outdated(old) and speedtest.outdated(None) and not speedtest.outdated(a)


def test_a_discrete_card_model_is_not_charged_for_the_other_card(fake_engine, monkeypatch):
    monkeypatch.setattr(speedtest.Sensors, "used_cards", lambda self: ["igpu", "dgpu"])
    for device, cards in (("dgpu", ["dgpu"]), ("igpu", ["igpu"]), ("both", ["igpu", "dgpu"])):
        monkeypatch.setattr("app.swap_config.device_of", lambda b, d=device: d)
        assert speedtest.run("m", "quick")["cards"] == cards


def test_a_loaded_split_makes_room_for_a_discrete_card_model(monkeypatch):
    blocks = {"split": {"cmd": "env GUFO_X_SPLIT=1 gufo"}, "ig": {"cmd": "gufo"},
              "dg": {"cmd": "env SWAPCTL_DEVICE=dgpu xtx"}}
    monkeypatch.setattr("app.swap_config.all_models", lambda: blocks)
    monkeypatch.setattr("app.swap_config._is_dgpu_block", lambda b: "dgpu" in b["cmd"])
    monkeypatch.setattr("app.gpus.cards", lambda: [])
    monkeypatch.setattr("app.system.endpoint_for", lambda m: "http://main")
    asked = []
    monkeypatch.setattr(speedtest, "_unload", lambda base, m: asked.append(m) or True)
    assert speedtest.free_discrete_card("dg") == ["split"] and asked == ["split"]
    assert speedtest.free_discrete_card("ig") == [] and speedtest.free_discrete_card("split") == []


def test_a_replaced_model_table_lets_go_of_its_listener():
    from pathlib import Path
    for page in ("testing", "installed"):
        src = (Path(__file__).parents[1] / f"app/templates/{page}.html").read_text()
        assert src.count(".addEventListener('htmx:afterSwap'") == src.count(".removeEventListener('htmx:afterSwap'") == 1
