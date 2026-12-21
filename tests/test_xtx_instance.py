"""Two llama-swap instances: the main one (iGPU fleet) and the discrete-card one
with its own config. Reads must see both files; a write must land only in the
file that declares the model, because writing the main config reloads the
production fleet."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from app import ConfigError, bootstrap, registry, swap_config, system


MAIN_YAML = """\
models:
  big-igpu:
    cmd: /usr/local/bin/llama-server --model /models/big/model.gguf --port 9100 -ngl 999 --ctx-size 65536
    proxy: http://127.0.0.1:9100
"""

XTX_YAML = """\
# discrete card
globalTTL: 0
matrix:
  vars:
    crimso: crimson-x
    citrim: citri-x
  evict_costs:
    crimso: 15
    citrim: 15
  sets:
    solo_crimso: crimso
    solo_citrim: citrim
models:
  crimson-x:
    cmd: env SWAPCTL_DEVICE=dgpu /opt/crimson/crimson-server --model /models/c/c.gguf --host 127.0.0.1 --port 9101 --ctx 131072 --alias crimson-x
    proxy: http://127.0.0.1:9101
  citri-x:
    cmd: env SWAPCTL_DEVICE=dgpu /usr/local/bin/citri --listen 127.0.0.1:9102 -m /models/m/m.gguf --model-id citri-x
    proxy: http://127.0.0.1:9102
"""


@pytest.fixture
def two(tmp_path: Path, monkeypatch):
    main = tmp_path / "config.yaml"
    xtx = tmp_path / "xtx.yaml"
    main.write_text(MAIN_YAML)
    xtx.write_text(XTX_YAML)
    for mod in (swap_config, system):
        monkeypatch.setattr(mod, "settings", replace(
            mod.settings, swap_config_path=main, swap_xtx_config_path=xtx,
            swap_endpoint="http://main:8080", swap_xtx_endpoint="http://xtx:8081",
            swap_service="llama-swap", swap_xtx_service="llama-swap-xtx"))
    return main, xtx


def test_reads_see_both_files(two):
    assert swap_config.xtx_model_ids() == {"crimson-x", "citri-x"}
    assert set(swap_config.all_models()) == {"big-igpu", "crimson-x", "citri-x"}
    main, xtx = two
    assert swap_config.path_for("crimson-x") == xtx
    assert swap_config.path_for("big-igpu") == main
    assert swap_config.path_for("not-yet-installed") == main


def test_missing_xtx_config_degrades_to_main_only(two):
    _, xtx = two
    xtx.unlink()
    assert swap_config.xtx_path() is None
    assert swap_config.xtx_model_ids() == set()
    assert set(swap_config.all_models()) == {"big-igpu"}
    assert swap_config.path_for("crimson-x") == two[0]
    assert system.endpoint_for("crimson-x") == "http://main:8080"
    assert system.swap_endpoints() == ["http://main:8080"]


def test_free_port_counts_both_files_and_proxy_only_ports(two):
    # 9100 main --port, 9101 xtx --port, 9102 only in citri's --listen/proxy.
    assert swap_config.next_free_port(9100) == 9103


def test_editing_an_xtx_model_leaves_main_config_untouched(two):
    main, xtx = two
    before = main.read_bytes()
    swap_config.update_model_flags("crimson-x", ctx_size=65536,
                                   path=swap_config.path_for("crimson-x"))
    assert main.read_bytes() == before
    cmd = swap_config.load(xtx)["models"]["crimson-x"]["cmd"]
    assert "--ctx 65536" in cmd and "--ctx-size" not in cmd


def test_dgpu_install_goes_to_xtx_file(two):
    main, xtx = two
    before = main.read_bytes()
    swap_config.add_model(model_id="new-dgpu", gguf_path=Path("/models/n/n.gguf"),
                          mmproj_path=None, port=9103, ctx_size=8192, no_mmap=False,
                          device="dgpu")
    assert main.read_bytes() == before
    data = swap_config.load(xtx)
    assert data["models"]["new-dgpu"]["cmd"].startswith("env SWAPCTL_DEVICE=dgpu ")
    vars_ = {str(v): str(k) for k, v in data["matrix"]["vars"].items()}
    # Existing shortcuts kept, the new model gets its own one-at-a-time set.
    assert vars_["crimson-x"] == "crimso" and vars_["citri-x"] == "citrim"
    assert data["matrix"]["sets"][f"solo_{vars_['new-dgpu']}"] == vars_["new-dgpu"]
    assert all("&" not in str(e) for e in data["matrix"]["sets"].values())


def test_dgpu_install_without_xtx_config_is_refused(two):
    main, xtx = two
    xtx.unlink()
    before = main.read_bytes()
    with pytest.raises(ConfigError):
        swap_config.add_model(model_id="n", gguf_path=Path("/m/n.gguf"), mmproj_path=None,
                              port=9103, ctx_size=8192, no_mmap=False, device="dgpu")
    assert main.read_bytes() == before


def test_igpu_install_still_goes_to_main(two):
    main, xtx = two
    before = xtx.read_bytes()
    swap_config.add_model(model_id="small", gguf_path=Path("/models/s/s.gguf"),
                          mmproj_path=None, port=9103, ctx_size=8192, no_mmap=False)
    assert xtx.read_bytes() == before
    assert "small" in swap_config.load(main)["models"]


def test_restart_targets_the_edited_instance(two, monkeypatch):
    main, xtx = two
    waited = []
    monkeypatch.setattr(system, "settings", replace(system.settings, swap_watch_config=True))
    monkeypatch.setattr(system, "_wait_for_reload", lambda endpoint=None, **k: waited.append(endpoint))
    system.restart_swap("crimson-x")
    system.restart_swap("big-igpu")
    # After a removal the model is gone from the file; the path still says which.
    system.restart_swap(config_path=xtx)
    system.restart_swap()
    assert waited == ["http://xtx:8081", "http://main:8080", "http://xtx:8081", "http://main:8080"]


def test_restart_without_watch_config_restarts_the_right_unit(two, monkeypatch):
    calls = []
    monkeypatch.setattr(system, "settings", replace(system.settings, swap_watch_config=False))
    monkeypatch.setattr(system.subprocess, "run", lambda args, **k: calls.append(args))
    system.restart_swap("citri-x")
    assert calls == [["systemctl", "restart", "llama-swap-xtx"]]


class _Resp:
    def __init__(self, payload):
        self._p = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._p


def test_running_models_union_both_instances(two, monkeypatch):
    replies = {
        "http://main:8080/running": {"running": [{"model": "big-igpu", "state": "ready"}]},
        "http://xtx:8081/running": {"running": [{"model": "crimson-x", "state": "ready"},
                                                {"model": "citri-x", "state": "starting"}]},
    }
    monkeypatch.setattr(system.httpx, "get", lambda url, timeout=0: _Resp(replies[url]))
    assert system.swap_running_models() == ["big-igpu", "crimson-x"]


def test_backends_and_ctx_cover_xtx_models(two, monkeypatch):
    assert set(swap_config.detect_all_backends()) == {"big-igpu", "crimson-x", "citri-x"}
    assert swap_config.config_ctx_sizes(two[1])["crimson-x"] == 131072


def test_bootstrap_registers_xtx_models_including_dash_m(two, monkeypatch):
    main, xtx = two
    monkeypatch.setattr(registry, "list_all", lambda: [])
    seen = {}
    monkeypatch.setattr(registry, "upsert", lambda r: seen.__setitem__(r.model_id, r))
    monkeypatch.setattr(registry, "get", lambda mid: seen.get(mid))
    before = (main.read_bytes(), xtx.read_bytes())
    assert bootstrap.sync_xtx_models() == 2
    assert set(seen) == {"crimson-x", "citri-x"}
    assert seen["citri-x"].filename == "m.gguf"
    assert seen["crimson-x"].ctx_size == 131072
    assert (main.read_bytes(), xtx.read_bytes()) == before


def test_bootstrap_without_xtx_config_is_a_no_op(two, monkeypatch):
    two[1].unlink()
    monkeypatch.setattr(registry, "upsert", lambda r: pytest.fail("registered"))
    assert bootstrap.sync_xtx_models() == 0
