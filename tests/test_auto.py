import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import auto, auto_server

CARDS = {"split": "both", "xtx": "dgpu", "ig": "igpu", "other": "igpu", "act": "dgpu"}


@pytest.fixture
def env(monkeypatch, tmp_path):
    class Env:
        held: dict = {}
        up: set = set()
        busy: set = set()
        unloaded: list = []
    e = Env()
    e.held, e.up, e.busy, e.unloaded = {}, set(), set(), []
    monkeypatch.setattr(auto, "SETTINGS_FILE", tmp_path / "auto.json")
    monkeypatch.setattr(auto, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(auto, "models", lambda: {m: {"aliases": ["ig-alias"] if m == "ig" else []} for m in CARDS})
    monkeypatch.setattr(auto, "device", lambda m: CARDS[m])
    monkeypatch.setattr(auto, "endpoint", lambda m: "http://up")
    e.real_taken = auto.taken
    monkeypatch.setattr(auto, "taken", lambda: dict(e.held))
    monkeypatch.setattr(auto, "missing", lambda: {})
    monkeypatch.setattr(auto, "loaded", lambda: set(e.up))
    monkeypatch.setattr(auto, "computing", lambda: set(e.busy))
    monkeypatch.setattr("app.speedtest._unload", lambda base, m: e.unloaded.append(m) or True)
    monkeypatch.setattr("app.speedtest.free_discrete_card", lambda m: e.unloaded.append("split"))
    auto.set_settings(primary="split", secondary="xtx", third="ig", back_minutes=5)
    return e


@pytest.mark.parametrize("held,want", [({}, "split"), ({"igpu": "w"}, "xtx"), ({"dgpu": "w"}, "ig"),
                                       ({"igpu": "w", "dgpu": "w"}, "")])
def test_first_model_with_free_cards(env, held, want):
    env.held = held
    assert auto.Chooser().choose()[0] == want


def test_goes_down_at_once_and_up_only_after_a_pause(env):
    c = auto.Chooser()
    env.held = {"igpu": "w"}
    assert c.pick()[0] == "xtx"
    c.done("xtx")
    env.held = {}
    assert c.choose()[0] == "xtx"
    assert c.choose(now=c.last_used + 301)[0] == "split"
    c.active = 1
    assert c.choose(now=c.last_used + 301)[0] == "xtx"


def test_does_not_push_out_a_model_that_is_answering(env):
    env.up, env.busy = {"act"}, {"dgpu"}
    assert auto.Chooser().choose()[0] == "ig"
    env.busy = set()
    assert auto.Chooser().pick()[0] == "split" and env.unloaded == ["act"]


def test_a_loaded_split_leaves_before_the_discrete_model_loads(env):
    env.up, env.held = {"split"}, {"igpu": "w"}
    assert auto.Chooser().pick()[0] == "xtx" and env.unloaded == ["split"]


def test_everything_failed_is_still_tried(env):
    c = auto.Chooser()
    c.failed = dict.fromkeys(("split", "xtx", "ig"), 1e12)
    assert c.choose()[0] == "split"


def test_settings_are_checked(env):
    for bad in ({"primary": "nope"}, {"secondary": "split"}, {"back_minutes": 999}):
        with pytest.raises(ValueError):
            auto.set_settings(**bad)


def test_who_holds_the_lock(env, monkeypatch, tmp_path):
    import os
    monkeypatch.setattr(auto, "WINDOW_FILE", tmp_path / "win")
    monkeypatch.setattr(auto, "TESTS_FILE", tmp_path / "tests")
    locked = [False]
    monkeypatch.setattr(auto.nightly, "lock_taken", lambda p: locked[0])
    taken = env.real_taken
    auto.publish_tests([{"device": "igpu", "night": True}])
    assert taken() == {}
    auto.publish_tests([{"device": "dgpu"}])
    assert set(taken()) == {"dgpu"}
    auto.publish_tests([])
    locked[0] = True
    assert set(taken()) == {"igpu", "dgpu"}
    (tmp_path / "win").write_text(f"igpu {os.getpid()} probe one\n")
    assert taken() == {"igpu": "development window probe one"}
    (tmp_path / "win").write_text("igpu 999999999 dead\n")
    assert set(taken()) == {"igpu", "dgpu"}


class Stream(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data

    async def __aiter__(self):
        yield self.data


@pytest.fixture
def client(env, monkeypatch):
    seen = []
    broken = set()

    def up(request):
        body = json.loads(request.content)
        seen.append(body["model"])
        if body["model"] in broken:
            return httpx.Response(502, text="exited prematurely")
        return httpx.Response(200, stream=Stream(b"data: " + body["model"].encode()), headers={"content-type": "text/event-stream"})
    monkeypatch.setattr(auto_server, "chooser", auto.Chooser())
    with TestClient(auto_server.app) as c:
        auto_server.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(up))
        c.seen, c.broken = seen, broken
        yield c


def test_proxy_names_the_real_model_and_falls_through(env, client):
    r = client.post("/v1/chat/completions", json={"model": "auto", "messages": []})
    assert r.text == "data: split" and r.headers["x-auto-model"] == "split" and auto_server.chooser.active == 0
    client.broken.add("split")
    r = client.post("/v1/messages", json={"model": "auto"})
    assert r.text == "data: xtx" and client.seen == ["split", "split", "xtx"] and auto_server.chooser.active == 0


def test_real_names_pass_unless_their_card_is_taken(env, client):
    assert client.post("/v1/chat/completions", json={"model": "ig-alias"}).text == "data: ig-alias"
    env.held = {"igpu": "development window x"}
    r = client.post("/v1/chat/completions", json={"model": "ig-alias"})
    assert r.status_code == 503 and "development window x" in r.text
    assert client.post("/v1/chat/completions", json={"model": "xtx/xtx"}).text == "data: xtx"
    env.held = {"igpu": "a", "dgpu": "b"}
    assert client.post("/v1/chat/completions", json={"model": "auto"}).status_code == 503
    assert client.post("/v1/chat/completions", content=b"x").status_code == 400


def test_pool_in_auto_and_by_name(env, client, monkeypatch):
    auto.set_settings(primary="split", secondary="pool", third="", pool_first="xtx", pool_second="ig")
    h = {"x-claude-code-session-id": "one"}
    assert client.post("/v1/messages", json={"model": "auto"}, headers=h).text == "data: split"
    assert client.post("/v1/messages", json={"model": "pool"}, headers=h).text == "data: xtx"
    assert client.post("/v1/messages", json={"model": "auto"}, headers=h).text == "data: xtx"  # no swap back and forth
    env.held = {"dgpu": "w"}
    assert client.post("/v1/messages", json={"model": "pool"}, headers=h).text == "data: ig"
    env.held = {"igpu": "w", "dgpu": "w"}
    assert client.post("/v1/messages", json={"model": "pool"}, headers=h).status_code == 503
    assert auto_server.chooser.active == 0 and not any(auto_server.chooser.per_model.values())
    with pytest.raises(ValueError):
        auto.set_settings(pool_second="act")


def test_pool_waits_for_the_answers_of_a_split(env, monkeypatch):
    auto.set_settings(pool_first="xtx", pool_second="ig")
    c = auto.Chooser()
    env.up, c.per_model = {"split"}, {"split": 1}
    naps = []
    monkeypatch.setattr(auto.time, "sleep", lambda s: (naps.append(s), c.per_model.update(split=0) if len(naps) == 3 else None))
    assert c.pick_pool("a", 100)[0] == "xtx" and len(naps) == 3 and env.unloaded == ["split"]


def test_a_request_leaves_a_card_that_was_unplugged(env, client, monkeypatch):
    import asyncio
    auto.set_settings(pool_first="xtx", pool_second="ig")
    real = auto_server._send

    async def send(request, model, body):
        if model == "xtx":
            env.held = {"dgpu": "the discrete GPU is not connected"}
            await asyncio.sleep(60)
        return await real(request, model, body)
    monkeypatch.setattr(auto_server, "_send", send)
    monkeypatch.setattr(auto_server, "WATCH_S", 0.05)
    monkeypatch.setattr(auto, "missing", lambda: dict(env.held))
    assert client.post("/v1/messages", json={"model": "pool"}).text == "data: ig"
    assert auto_server.chooser.active == 0


def test_missing_card(monkeypatch):
    monkeypatch.setattr(auto.gpus, "cards", lambda: [{"integrated": True}])
    assert set(auto.missing()) == {"dgpu"}
    monkeypatch.setattr(auto.gpus, "cards", lambda: [{"integrated": True}, {"integrated": False}])
    assert auto.missing() == {}


def test_a_model_that_answers_again_counts_as_healthy(env, client):
    auto.set_settings(pool_first="xtx", pool_second="ig")
    auto_server.chooser.failed["xtx"] = 1e12
    env.held = {"igpu": "w"}
    h = {"x-claude-code-session-id": "one"}
    assert client.post("/v1/messages", json={"model": "pool"}, headers=h).text == "data: xtx"
    env.held = {}
    assert client.post("/v1/messages", json={"model": "pool"}, headers=h).text == "data: xtx"


def limited(monkeypatch, client, room):
    """llama-swap refuses a model once `room[model]` answers were given; None = no limit."""
    real = auto_server._send

    async def send(request, model, body):
        if room.get(model) == 0:
            client.seen.append(model)
            return httpx.Response(429, text="Too many requests", request=httpx.Request("POST", "http://up"))
        return await real(request, model, body)
    monkeypatch.setattr(auto_server, "_send", send)


@pytest.mark.parametrize("name", ["pool", "auto"])
def test_a_full_card_hands_over_to_the_other_one(env, client, monkeypatch, name):
    auto.set_settings(primary="split", secondary="pool", third="", pool_first="xtx", pool_second="ig")
    auto_server.chooser.current, auto_server.chooser.last_used = "pool", 1e12
    limited(monkeypatch, client, {"xtx": 0})
    assert client.post("/v1/messages", json={"model": name}).text == "data: ig"
    assert client.seen == ["xtx", "ig"] and not auto_server.chooser.failed
    assert auto_server.chooser.active == 0 and not any(auto_server.chooser.per_model.values())


@pytest.mark.parametrize("name", ["pool", "auto"])
def test_waits_when_both_cards_are_full(env, client, monkeypatch, name):
    auto.set_settings(primary="split", secondary="pool", third="", pool_first="xtx", pool_second="ig")
    auto_server.chooser.current, auto_server.chooser.last_used = "pool", 1e12
    room = {"xtx": 0, "ig": 0}
    limited(monkeypatch, client, room)
    naps = []

    async def nap(s):
        naps.append(s)
        if len(naps) == 3:
            room["ig"] = None
    monkeypatch.setattr(auto_server.asyncio, "sleep", nap)
    assert client.post("/v1/messages", json={"model": name}).text == "data: ig"
    assert len(naps) == 3 and "split" not in client.seen and auto_server.chooser.active == 0
    room["ig"] = 0
    monkeypatch.setattr(auto_server, "FULL_WAIT_S", 2.0)
    assert client.post("/v1/messages", json={"model": name}).status_code == 429


def test_a_full_split_is_waited_for(env, client, monkeypatch):
    room = {"split": 0}
    limited(monkeypatch, client, room)

    async def nap(s):
        room["split"] = None
    monkeypatch.setattr(auto_server.asyncio, "sleep", nap)
    assert client.post("/v1/messages", json={"model": "auto"}).text == "data: split"
    assert client.seen == ["split", "split"] and auto_server.chooser.active == 0


def test_the_list_says_who_sees_images(env, client, monkeypatch):
    auto.set_settings(primary="split", secondary="pool", third="", pool_first="xtx", pool_second="ig")
    listed = [{"id": "split", "architecture": {"input_modalities": ["text", "image"]}},
              {"id": "ig", "architecture": {"input_modalities": ["text", "image"]}}, {"id": "xtx/xtx"}]
    auto_server.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json={"object": "list", "data": listed})))
    cmds = {"xtx": {"cmd": "serve.sh --mmproj /m/p.gguf"}}
    monkeypatch.setattr(auto, "models", lambda: {m: cmds.get(m, {}) for m in CARDS})

    def seen():
        d = client.get("/v1/models").json()["data"]
        return {x["id"]: x["capabilities"]["vision"] for x in d[:2]}
    assert seen() == {"auto": True, "pool": True}
    listed[0] = {"id": "split"}
    assert seen() == {"auto": False, "pool": True}
    cmds.clear()
    assert seen() == {"auto": False, "pool": False}


def on_pool(env, busy=0):
    auto.set_settings(primary="split", secondary="pool", third="", pool_first="xtx", pool_second="ig", back_minutes=1)
    c = auto.Chooser()
    env.held = {"igpu": "w"}
    assert c.pick()[0] == "pool" and c.pick_pool("a", 100)[0] == "xtx"
    env.held, env.up = {}, {"xtx"}
    if not busy:
        c.done("xtx", cid="a")
    return c


def test_back_after_the_chosen_pause(env):
    c = on_pool(env)
    assert c.choose(now=c.last_used + 50)[0] == "pool"
    assert c.choose(now=c.last_used + 61)[0] == "split"


def wait(c):
    import time
    for _ in range(100):
        if not c.back["busy"]:
            return c.back["text"]
        time.sleep(0.05)
    raise AssertionError(c.back)


def test_return_now_lets_answers_finish(env, monkeypatch):
    import time
    c = on_pool(env, busy=1)
    got = []
    monkeypatch.setattr(auto.httpx, "get", lambda url, timeout: got.append(url) or httpx.Response(200))
    assert c.go_back()["busy"] and c.go_back()["busy"]
    time.sleep(0.2)
    assert c.returning == "split" and not env.unloaded and not got
    c.done("xtx", cid="a")
    assert wait(c).startswith("split is ready") and env.unloaded == ["xtx"] and got == ["http://up/upstream/split/v1/models"]
    assert c.active == 0 and not c.returning and c.pick()[0] == "split"   # the agent does not pull it back to the pool


def test_return_now_when_it_cannot(env, monkeypatch):
    c = on_pool(env, busy=1)
    env.held = {"igpu": "a test is running"}
    assert "a test is running" in c.go_back()["text"] and not c.back["busy"]
    env.held = {}
    monkeypatch.setattr(auto, "BACK_WAIT_S", 0)
    c.go_back()
    assert wait(c).startswith("gave up") and c.pick()[0] == "pool" and not env.unloaded
    c = on_pool(env)
    monkeypatch.setattr(auto, "BACK_WAIT_S", 180)
    monkeypatch.setattr(auto.httpx, "get", lambda url, timeout: httpx.Response(500))
    c.go_back()
    assert "could not be loaded" in wait(c) and c.active == 0 and c.choose()[0] == "pool"


def test_return_now_endpoint(env, client):
    env.up = {"split"}
    assert client.post("/back").json() == {"busy": False, "text": "split is in use"} == client.get("/back").json()


def test_return_now_forgets_an_earlier_failure(env, monkeypatch):
    import time
    c = on_pool(env)
    c.failed["split"] = time.monotonic() + 300
    monkeypatch.setattr(auto.httpx, "get", lambda url, timeout: httpx.Response(200))
    c.go_back()
    assert wait(c).startswith("split is ready") and c.pick()[0] == "split"


def test_a_model_stopped_from_outside_is_not_broken(env, monkeypatch):
    monkeypatch.setattr(auto, "taken", lambda: {})
    assert auto.cooldown("split", b"unspecific error: matrix: model unloaded") == auto.RESTART_S
    assert auto.cooldown("split", b"The engine was stopped. Retry the request.") == auto.RESTART_S
    assert auto.cooldown("split", b"upstream command exited prematurely") == auto.COOLDOWN_S
    monkeypatch.setattr(auto, "taken", lambda: {"dgpu": "development window x"})
    assert auto.cooldown("split", b"upstream command exited prematurely") == auto.RESTART_S
