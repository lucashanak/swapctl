import json

from app import memslots
from app.log_live import EmbedLive, Live


def _line(name, **d):
    return f"{name} {json.dumps(d)}"


def test_rates_and_slots_follow_the_log():
    v = Live()
    v.feed(_line("crucible_prefill", request_id=32, done=16384, total=19532, chunk_rows=16384, elapsed_s=2.0), 10)
    slots, rates = v.view(10.5, 8, 262144)
    assert len(slots) == 8 and slots[0]["busy"] and slots[0]["processed"] == 16384
    assert rates == {"decode": None, "prefill": 8192}
    v.feed(_line("crucible_decode", request_id=32, completion_tokens=150, elapsed_s=1.0), 12)
    v.feed(_line("crucible_decode", request_id=33, completion_tokens=100, elapsed_s=1.0), 12)
    # rows folded into a running answer are not a prompt
    v.feed(_line("crucible_prefill", request_id=32, done=9, total=9, chunk_rows=9, elapsed_s=.1, turn_request_id=32), 12)
    v.feed(_line("crucible_decode", request_id=32, completion_tokens=350, elapsed_s=2.0), 13)
    slots, rates = v.view(15, 8, 1)
    assert rates == {"decode": 300, "prefill": None}
    assert [s["rate"] for s in slots[:3]] == [200, 100, None]
    v.feed(_line("crucible_turn", request_id=32), 15)
    slots, rates = v.view(15, 8, 1)
    assert not slots[0]["busy"] and slots[1]["busy"]
    v.settle(0)
    assert not any(s["busy"] for s in v.view(15, 8, 1)[0])


def test_small_last_chunk_and_a_request_without_a_line_yet():
    v = Live()
    v.feed(_line("crucible_prefill", request_id=1, done=16000, total=16020, chunk_rows=16000, elapsed_s=4.0), 1)
    v.feed(_line("crucible_prefill", request_id=1, done=16020, total=16020, chunk_rows=20, elapsed_s=4.1), 1)
    slots, rates = v.view(1, 4, 1, active=2)
    assert rates["prefill"] == 3907
    assert [s["busy"] for s in slots] == [True, True, False, False] and slots[1]["phase"] == "prefilling"


def test_replayed_history_gives_no_speed_and_bad_lines_are_ignored():
    v = Live()
    v.feed(_line("crucible_decode", request_id=1, completion_tokens=100, elapsed_s=1.0), float("-inf"))
    v.feed('crucible_error {"request_id": null}', 1)
    v.feed("crucible_decode {broken", 1)
    slots, rates = v.view(1, 2, 1)
    assert slots[0]["busy"] and rates["decode"] is None


def test_crucible_commands_are_recognised():
    assert memslots._kind("/opt/crucible-0.59/serve-qwen4.sh 9157") == "crucible"
    assert memslots._kind("with-sd-paused env GUFO_CRUCIBLE_SPLIT=1 /opt/crucible-split-x/serve.sh 1") == "crucible"
    assert memslots._kind("/usr/local/bin/small-model 1 /usr/local/bin/llama-server-b9946") == "slots"


def test_embedding_tokens_come_from_the_release_lines():
    v = EmbedLive()
    v.feed("I slot      release: id  2 | task 1 | stop processing: n_tokens = 900, truncated = 0", float("-inf"))
    v.feed("I slot launch_slot_: id  3 | task 0 | processing task, is_child = 0", 10)
    for t in (11, 12):
        v.feed("I slot      release: id  2 | task 1 | stop processing: n_tokens = 500, truncated = 0", t)
    assert v.rates(12) == {"decode": None, "prefill": 500}
    assert v.rates(16)["prefill"] is None
