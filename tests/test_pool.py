import pytest

from app import auto, pool

XTX = {"c1": 316.0, "conc": 337.0, "prefill": 6339.0, "slots": 4, "hot": 237568, "cold": 286720}
IG = {"c1": 107.0, "conc": 175.0, "prefill": 3308.0, "slots": 8, "hot": 0, "cold": 0}
BOTH = ["xtx", "ig"]


@pytest.fixture
def p(monkeypatch):
    monkeypatch.setattr(pool, "speeds", lambda m: XTX if m == "xtx" else IG)
    return pool.Pool()


def ask(p, cid, now, tokens=40000, free=BOTH):
    m, why = p.choose(cid, tokens, free, set(BOTH), now)
    p.start(cid, m, tokens, now)
    p.done(cid, now)
    return m


def test_fills_the_fast_card_first_and_overflows_when_it_is_slower(p):
    got = [ask(p, f"a{i}", 100 + i) for i in range(6)]
    assert got[:3] == ["xtx"] * 3 and "ig" in got[3:]


def test_agents_in_a_steady_loop_do_not_hop(p):
    for turn in range(60):
        for i in range(6):
            ask(p, f"a{i}", 100 + turn * 20 + i, 30000 + turn * 1000)
    assert sum(c["moves"] for c in p.convs.values()) <= 1


def test_returns_to_the_free_fast_card_once(p):
    ask(p, "a", 0, free=["ig"])
    assert ask(p, "a", 10) == "xtx"
    assert [ask(p, "a", 20 + 30 * i) for i in range(20)] == ["xtx"] * 20 and p.convs["a"]["moves"] == 1


def test_leaves_a_taken_card_at_once_and_waits_before_going_back(p):
    ask(p, "a", 0)
    assert ask(p, "a", 10, free=["ig"]) == "ig"
    assert ask(p, "a", 20) == "ig"
    assert ask(p, "a", 200) == "xtx"


def test_parallel_and_side_requests_stay(p):
    p.start("a", "ig", 50000, 0)
    assert p.choose("a", 300, BOTH, set(BOTH), 500)[0] == "ig"
    p.start("a", "ig", 300, 1)
    assert p.convs["a"]["tokens"] == 50000


def test_conversation_id():
    h = {"x-claude-code-session-id": "s1"}
    assert pool.conversation(h, {}) == "s1/" and pool.conversation(h | {"x-claude-code-agent-id": "b"}, {}) == "s1/b"
    m = [{"role": "user", "content": "x"}]
    assert pool.conversation({}, {"messages": m}) == pool.conversation({}, {"messages": m + [{"role": "assistant", "content": "y"}]})
    assert pool.conversation({}, {"messages": m}) != pool.conversation({}, {"messages": [{"role": "user", "content": "z"}]})


def test_speeds_come_from_the_last_speed_test(monkeypatch):
    run = {"version": 2, "headline": {"c1_decode": 316.1, "conc_agg_decode": 336.9, "prefill_tps": 6339}}
    monkeypatch.setattr("app.speedtest.runs_of", lambda rec: [run])
    monkeypatch.setattr("app.registry.get", lambda m: None)
    monkeypatch.setattr(auto, "models", lambda: {"m": {"cmd": "serve.sh -np 4 --kv-pool-tokens 237568"}})
    s = pool.speeds("m")
    assert (s["c1"], s["conc"], s["prefill"], s["slots"], s["hot"]) == (316.1, 336.9, 6339, 4, 237568)
