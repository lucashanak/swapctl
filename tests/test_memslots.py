"""Per-model memory (fdinfo) and session-slot parsing, aggregation and endpoint."""
from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from app import memslots

FDINFO_A = """pos:\t0
flags:\t02100002
drm-driver:\tamdgpu
drm-client-id:\t41
drm-memory-vram:\t4096 KiB
drm-memory-gtt:\t2097152 KiB
drm-memory-cpu:\t0 KiB
"""
FDINFO_A_DUP = FDINFO_A  # same client opened through a second fd
FDINFO_B_NEW = """drm-driver:\tamdgpu
drm-client-id:\t42
drm-total-gtt:\t1 GiB
drm-memory-gtt:\t1 KiB
drm-total-vram:\t0 KiB
"""
FDINFO_OTHER = "drm-driver:\ti915\ndrm-client-id:\t7\ndrm-memory-gtt:\t999 KiB\n"


def test_fdinfo_sums_and_dedupes_clients():
    got = memslots.parse_fdinfo([FDINFO_A, FDINFO_A_DUP, FDINFO_B_NEW])
    assert got == (4096 + 2097152) * 1024 + 1024 ** 3


def test_fdinfo_ignores_other_drivers_and_empty():
    assert memslots.parse_fdinfo([FDINFO_OTHER, "pos:\t0\n"]) is None
    assert memslots.parse_fdinfo([]) is None


SLOTS = [
    {"id": 0, "n_ctx": 4096, "is_processing": True, "n_prompt_tokens": 100,
     "n_prompt_tokens_cache": 40, "n_prompt_tokens_processed": 60,
     "next_token": [{"n_decoded": 12, "n_remain": 88}], "speculative": True},
    {"id": 1, "n_ctx": 4096, "is_processing": False, "next_token": {"n_decoded": 0}},
]


def test_parse_slots():
    s = memslots.parse_slots(SLOTS)
    assert s[0]["busy"] and s[0]["decoded"] == 12 and s[0]["remain"] == 88 and s[0]["cached"] == 40
    assert not s[1]["busy"] and s[1]["prompt"] is None


@pytest.mark.parametrize("bad", [None, {}, "x", [1, "a"]])
def test_parse_slots_tolerates_junk(bad):
    assert memslots.parse_slots(bad) == []


def test_aggregate():
    models = [
        {"mem_mb": 1000, "source": "fdinfo"},
        {"mem_mb": 50, "source": "rss"},
    ]
    a = memslots.aggregate(10000, 3000, models)
    assert (a["other_mb"], a["free_mb"]) == (2000, 7000)
    assert memslots.aggregate(None, None, [])["free_mb"] == 0


def test_kind():
    assert memslots._kind("flm serve x --port 1") == "npu"
    assert memslots._kind("/opt/gufo/bin/gufo serve") == "slots"
    assert memslots._kind("python whisper.py") == "other"


def test_process_memory_rss_fallback(tmp_path, monkeypatch):
    # a real, readable process without amdgpu fds: ourselves
    import os
    mem, source = memslots.process_memory(os.getpid())
    assert source == "rss" and mem and mem > 0


@pytest.fixture()
def authed_client(monkeypatch):
    from dataclasses import replace

    import app.main as main_mod
    import app.routers.auth as auth_mod
    from app.config import settings

    patched = replace(settings, password="test-pw")
    monkeypatch.setattr(main_mod, "settings", patched)
    monkeypatch.setattr(auth_mod, "settings", patched)
    with TestClient(main_mod.app, base_url="https://testserver") as c:
        anon = c.get(f"{settings.root_path}/api/memory-slots")
        assert anon.status_code == 401
        resp = c.post(f"{settings.root_path}/login", data={"password": "test-pw"},
                      follow_redirects=False)
        assert resp.status_code in (302, 303)
        yield c


def test_memory_slots_endpoint(monkeypatch, authed_client):
    running = {"running": [
        {"model": "g1", "state": "ready", "cmd": "/opt/gufo/gufo serve", "proxy": "http://127.0.0.1:9001"},
        {"model": "npu/w", "state": "ready", "cmd": "flm serve w", "proxy": "http://127.0.0.1:9002"},
    ]}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/running":
            return httpx.Response(200, json=running)
        if request.url.path == "/upstream/g1/slots":
            return httpx.Response(200, json=SLOTS)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(memslots.httpx, "AsyncClient",
                        lambda **kw: real(transport=transport, **kw))
    monkeypatch.setattr(memslots, "_memory_for",
                        lambda proxy: (2 * 1024 ** 3, "fdinfo") if ":9001" in proxy else (5 * 1024 ** 2, "rss"))
    from app import system
    monkeypatch.setattr(system, "gpu_memory_mb", lambda: (4096, 16384))
    monkeypatch.setattr(memslots, "fit_preview", lambda free, running: [])

    from app.config import settings
    resp = authed_client.get(f"{settings.root_path}/api/memory-slots")
    assert resp.status_code == 200
    d = resp.json()
    assert d["total_mb"] == 16384 and d["other_mb"] == 2048 and d["free_mb"] == 12288
    g1, npu = d["models"]
    assert g1["mem_mb"] == 2048 and len(g1["slots"]) == 2
    assert npu["slots"] == [] and npu["source"] == "rss"


def test_pid_for_port_finds_own_listener():
    import os
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        assert memslots.pid_for_port(s.getsockname()[1]) == os.getpid()
