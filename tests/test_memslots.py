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


IGPU, DGPU = "0000:66:00.0", "0000:05:00.0"
FDINFO_IGPU = f"drm-driver:\tamdgpu\ndrm-client-id:\t1\ndrm-pdev:\t{IGPU}\ndrm-total-gtt:\t2 GiB\ndrm-total-vram:\t1 MiB\n"
FDINFO_DGPU = f"drm-driver:\tamdgpu\ndrm-client-id:\t2\ndrm-pdev:\t{DGPU}\ndrm-total-gtt:\t64 MiB\ndrm-total-vram:\t20 GiB\n"
METRICS_GUFO = """# HELP x
llamacpp:requests_processing 1
llamacpp:requests_deferred 2
llamacpp:kv_cache_usage_ratio 0.25
llamacpp:tokens_predicted_total 6254
gufo_request_queue_seconds_bucket{le="0.001"} 0
"""
METRICS_CRIMSON = "amd_engine_requests_pending 1\namd_engine_tokens_predicted_total 8\n"


def test_fdinfo_split_per_card():
    devs = memslots.parse_fdinfo_devices([FDINFO_IGPU, FDINFO_DGPU, FDINFO_DGPU])
    gib, mib = 1024 ** 3, 1024 ** 2
    assert devs == {IGPU: {"vram": mib, "gtt": 2 * gib}, DGPU: {"vram": 20 * gib, "gtt": 64 * mib}}
    assert memslots.parse_fdinfo([FDINFO_IGPU, FDINFO_DGPU]) == 2 * gib + mib + 20 * gib + 64 * mib


def test_device_usage_charges_dgpu_gtt_to_host():
    devs = memslots.parse_fdinfo_devices([FDINFO_IGPU, FDINFO_DGPU])
    cards = [{"pci": IGPU, "integrated": True}, {"pci": DGPU, "integrated": False}]
    on_card, host = memslots.device_usage(devs, cards)
    assert on_card == {IGPU: 2 * 1024 ** 3 + 1024 ** 2, DGPU: 20 * 1024 ** 3}
    assert host == 64 * 1024 ** 2


def test_ram_pinned_for_the_dgpu_is_not_igpu_memory():
    """xtx on the real box: one pinned 3.2 GiB block is listed as shared GTT under both cards."""
    ig = f"drm-driver:\tamdgpu\ndrm-client-id:\t1\ndrm-pdev:\t{IGPU}\ndrm-total-gtt:\t3353132 KiB\ndrm-shared-gtt:\t3351072 KiB\ndrm-total-vram:\t32 KiB\n"
    dg = f"drm-driver:\tamdgpu\ndrm-client-id:\t2\ndrm-pdev:\t{DGPU}\ndrm-total-gtt:\t3359296 KiB\ndrm-shared-gtt:\t3351040 KiB\ndrm-total-vram:\t24697912 KiB\n"
    cards = [{"pci": IGPU, "integrated": True}, {"pci": DGPU, "integrated": False}]
    both = memslots.parse_fdinfo_devices([ig, dg])
    assert memslots.dgpu_pinned_seen_by_igpu(both, cards) == 3351040 * 1024
    # an iGPU-only server that shares memory with nobody's dGPU keeps its whole share
    assert memslots.dgpu_pinned_seen_by_igpu(memslots.parse_fdinfo_devices([ig]), cards) == 0


def test_parse_metrics():
    assert memslots.parse_metrics(METRICS_GUFO) == {
        "running": 1.0, "queued": 2.0, "kv_ratio": 0.25, "decoded_total": 6254.0}
    assert memslots.parse_metrics(METRICS_CRIMSON) == {"pending": 1.0, "decoded_total": 8.0}
    assert memslots.parse_metrics("") == {}


def test_kind():
    assert memslots._kind("env SWAPCTL_DEVICE=dgpu /opt/crimson/x/crimson-server --model m") == "slots"
    assert memslots._kind("flm serve x --port 1") == "npu"
    assert memslots._kind("/opt/gufo/bin/gufo serve") == "slots"
    assert memslots._kind("python whisper.py") == "other"
    assert memslots._kind("env SWAPCTL_DEVICE=dgpu /usr/local/bin/xtx-ram-gate 16 /opt/xtx/step11/serve.sh -np 4") == "slots"
    # the gate alone does not make a model an xtx engine
    assert memslots._kind("env SWAPCTL_DEVICE=dgpu /usr/local/bin/xtx-ram-gate 12 /usr/local/bin/citri") == "other"


def test_parse_slots_xtx_engine():
    """xtx has no /metrics and no next_token: phase, used context and queue come from /slots."""
    a, b = memslots.parse_slots([
        {"id": 0, "n_ctx": 262144, "state": "decoding", "is_processing": True, "n_ctx_used": 1200, "tg_tps": 80.0, "n_queued": 2},
        {"id": 1, "n_ctx": 262144, "state": "idle", "is_processing": False, "n_ctx_used": 0, "tg_tps": 0.0, "n_queued": 0}])
    assert (a["busy"], a["phase"], a["used"], a["queued"], a["decoded"]) == (True, "decoding", 1200, 2, None)
    assert (b["busy"], b["phase"], b["used"]) == (False, "idle", 0)
    # llama-server style: a numeric state is not a phase
    assert memslots.parse_slots([{"id": 0, "state": 1, "is_processing": True}])[0]["phase"] is None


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
        {"model": "cr", "state": "ready", "cmd": "env SWAPCTL_DEVICE=dgpu /opt/crimson/crimson-server",
         "proxy": "http://127.0.0.1:9003"},
    ]}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/running":
            return httpx.Response(200, json=running)
        if request.url.path in ("/upstream/g1/slots", "/upstream/cr/slots"):
            return httpx.Response(200, json=SLOTS)
        if request.url.path == "/upstream/g1/metrics":
            return httpx.Response(200, text=METRICS_GUFO)
        if request.url.path == "/upstream/cr/metrics":
            return httpx.Response(200, text=METRICS_CRIMSON)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(memslots.httpx, "AsyncClient",
                        lambda **kw: real(transport=transport, **kw))
    gib = 1024 ** 3

    def mem_for(proxy):
        if ":9001" in proxy:  # gufo on the iGPU, with a tiny context on the dGPU
            return {IGPU: {"vram": 0, "gtt": 2 * gib}, DGPU: {"vram": 0, "gtt": 2 << 20}}, gib
        if ":9003" in proxy:  # Crimson on the dGPU
            return {DGPU: {"vram": 20 * gib, "gtt": gib // 2}}, 11 * gib
        return {}, 5 << 20
    monkeypatch.setattr(memslots, "_memory_for", mem_for)
    cards = [{"pci": IGPU, "integrated": True}, {"pci": DGPU, "integrated": False}]
    pools = [{"pci": IGPU, "name": "iGPU", "integrated": True, "total_mb": 16384, "used_mb": 4096},
             {"pci": DGPU, "name": "XTX", "integrated": False, "total_mb": 24560, "used_mb": 22000}]
    monkeypatch.setattr(memslots, "_gpu_pools", lambda: (cards, pools))
    monkeypatch.setattr(memslots, "fit_preview", lambda free, running, dfree=None: [])

    from app.config import settings
    resp = authed_client.get(f"{settings.root_path}/api/memory-slots")
    assert resp.status_code == 200
    d = resp.json()
    assert d["total_mb"] == 16384 and d["other_mb"] == 2048 and d["free_mb"] == 12288
    g1, npu, cr = d["models"]
    assert g1["mem_mb"] == 2048 and len(g1["slots"]) == 2
    assert g1["devices"] == {IGPU: 2048}  # the idle dGPU context is dropped
    assert g1["metrics"]["queued"] == 2 and g1["metrics"]["decoded_total"] == 6254
    assert npu["slots"] == [] and npu["source"] == "rss" and npu["metrics"] == {}
    assert cr["devices"] == {DGPU: 20480} and cr["host_pinned_mb"] == 512 and cr["rss_mb"] == 11264
    assert cr["mem_mb"] == 0 and cr["kind"] == "slots" and cr["metrics"]["pending"] == 1
    ig, dg = d["gpus"]
    assert ig["models"] == [{"model_id": "g1", "mem_mb": 2048}]
    assert dg["models"] == [{"model_id": "cr", "mem_mb": 20480}]
    assert dg["other_mb"] == 22000 - 20480 and dg["free_mb"] == 24560 - 22000


def test_pid_for_port_finds_own_listener():
    import os
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        assert memslots.pid_for_port(s.getsockname()[1]) == os.getpid()


def test_collect_reads_the_discrete_card_instance_too(monkeypatch):
    """The main llama-swap's /running does not list its peer's models; their
    slots and metrics are proxied by the peer, not by the main instance."""
    from app import system
    monkeypatch.setattr(system, "swap_endpoints", lambda: ["http://main:8080", "http://xtx:8081"])
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.url.host}{request.url.path}")
        if request.url.path == "/running":
            model = "g1" if request.url.host == "main" else "cr"
            cmd = "/opt/gufo/gufo serve" if model == "g1" else "env SWAPCTL_DEVICE=dgpu /opt/crimson/crimson-server"
            return httpx.Response(200, json={"running": [
                {"model": model, "state": "ready", "cmd": cmd, "proxy": "http://127.0.0.1:9001"}]})
        if request.url.path.endswith("/slots"):
            return httpx.Response(200, json=SLOTS)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real = httpx.AsyncClient
    monkeypatch.setattr(memslots.httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))
    monkeypatch.setattr(memslots, "_memory_for", lambda proxy: ({}, None))
    monkeypatch.setattr(memslots, "_gpu_pools", lambda: ([], []))
    monkeypatch.setattr(memslots, "fit_preview", lambda free, running, dfree=None: [])
    import asyncio
    d = asyncio.run(memslots.collect())
    assert [m["model_id"] for m in d["models"]] == ["g1", "cr"]
    assert "xtx/upstream/cr/slots" in seen and "main/upstream/cr/slots" not in seen
    assert "main/upstream/g1/slots" in seen
