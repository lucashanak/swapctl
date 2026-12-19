"""Tests for app.swap_config round-trip editing."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML

from app import swap_config


SEED_YAML = """\
# llama-swap config
# global settings
healthCheckTimeout: 120

models:
  # existing model — leave comment intact
  llama3-8b:
    cmd: /usr/local/bin/llama-server --model /models/llama3-8b/model.gguf --port 9100 -ngl 999 --ctx-size 65536
    proxy: http://127.0.0.1:9100
  qwen3-4b:
    cmd: /usr/local/bin/llama-server --model /models/qwen3-4b/model.gguf --port 9101 -ngl 999 --ctx-size 65536
    proxy: http://127.0.0.1:9101
"""


@pytest.fixture
def cfg_path(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(SEED_YAML)
    return path


def test_load_returns_models_mapping(cfg_path: Path) -> None:
    data = swap_config.load(cfg_path)
    assert "models" in data
    assert "llama3-8b" in data["models"]
    assert "qwen3-4b" in data["models"]


def test_list_model_ids(cfg_path: Path) -> None:
    ids = swap_config.list_model_ids(cfg_path)
    assert ids == ["llama3-8b", "qwen3-4b"]


def test_add_model_then_remove_roundtrip(cfg_path: Path) -> None:
    swap_config.add_model(
        model_id="phi4-mini",
        gguf_path=Path("/models/phi4-mini/model.gguf"),
        mmproj_path=None,
        port=9102,
        ctx_size=65536,
        no_mmap=False,
        path=cfg_path,
    )
    ids_after_add = swap_config.list_model_ids(cfg_path)
    assert "phi4-mini" in ids_after_add
    data = swap_config.load(cfg_path)
    cmd = data["models"]["phi4-mini"]["cmd"]
    assert "--model /models/phi4-mini/model.gguf" in cmd
    assert "--port 9102" in cmd
    assert "--ctx-size 65536" in cmd
    assert "--no-mmap" not in cmd
    assert data["models"]["phi4-mini"]["proxy"] == "http://127.0.0.1:9102"

    swap_config.remove_model("phi4-mini", path=cfg_path)
    ids_after_remove = swap_config.list_model_ids(cfg_path)
    assert "phi4-mini" not in ids_after_remove
    assert "llama3-8b" in ids_after_remove
    assert "qwen3-4b" in ids_after_remove


def test_preserves_comments(cfg_path: Path) -> None:
    swap_config.add_model(
        model_id="phi4-mini",
        gguf_path=Path("/models/phi4-mini/model.gguf"),
        mmproj_path=None,
        port=9102,
        ctx_size=65536,
        no_mmap=False,
        path=cfg_path,
    )
    swap_config.remove_model("phi4-mini", path=cfg_path)
    raw = cfg_path.read_text()
    assert "# llama-swap config" in raw
    assert "# global settings" in raw
    assert "# existing model" in raw


def test_next_free_port_scans_existing(cfg_path: Path) -> None:
    port = swap_config.next_free_port(9100, path=cfg_path)
    assert port == 9102


def test_next_free_port_empty_config(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("models: {}\n")
    port = swap_config.next_free_port(9100, path=path)
    assert port == 9100


def test_next_free_port_respects_base(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(
        "models:\n"
        "  a:\n"
        "    cmd: /x --port 8050\n"
        "    proxy: http://127.0.0.1:8050\n"
    )
    port = swap_config.next_free_port(9100, path=path)
    assert port == 9100


def test_next_free_port_exhaustion_raises(tmp_path: Path) -> None:
    lines = ["models:"]
    for i in range(9100, 9100 + 101):
        lines.append(f"  m{i}:")
        lines.append(f"    cmd: /x --port {i}")
        lines.append(f"    proxy: http://127.0.0.1:{i}")
    path = tmp_path / "full.yaml"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(RuntimeError):
        swap_config.next_free_port(9100, path=path)


def test_add_model_with_mmproj_and_large_file(cfg_path: Path) -> None:
    swap_config.add_model(
        model_id="vision-70b",
        gguf_path=Path("/models/vision-70b/model.gguf"),
        mmproj_path=Path("/models/vision-70b/mmproj.gguf"),
        port=9105,
        ctx_size=131072,
        no_mmap=True,
        path=cfg_path,
    )
    data = swap_config.load(cfg_path)
    cmd = data["models"]["vision-70b"]["cmd"]
    assert "--mmproj /models/vision-70b/mmproj.gguf" in cmd
    assert "--no-mmap" in cmd
    assert "--ctx-size 131072" in cmd


def test_save_is_atomic_and_parses_back(cfg_path: Path) -> None:
    data = swap_config.load(cfg_path)
    swap_config.save(data, cfg_path)
    yaml = YAML()
    reparsed = yaml.load(cfg_path.read_text())
    assert "models" in reparsed
    assert list(reparsed["models"].keys()) == ["llama3-8b", "qwen3-4b"]


def test_validate_happy_and_empty(tmp_path: Path, cfg_path: Path) -> None:
    assert swap_config.validate(cfg_path) is True
    empty = tmp_path / "empty.yaml"
    empty.write_text("models: {}\n")
    assert swap_config.validate(empty) is False


def test_backup_and_restore(cfg_path: Path) -> None:
    original = cfg_path.read_text()
    bak = swap_config.backup(cfg_path)
    assert bak is not None and bak.exists()
    swap_config.remove_model("llama3-8b", path=cfg_path)
    assert "llama3-8b" not in swap_config.list_model_ids(cfg_path)
    swap_config.restore_backup(cfg_path)
    assert cfg_path.read_text() == original


# ---------------------------------------------------------------------------
# Test FIX 5: add_model with vulkan-mtp backend applies backend flags
# ---------------------------------------------------------------------------

def test_add_model_vulkan_mtp_injects_backend_flags(tmp_path: Path) -> None:
    """add_model using the vulkan-mtp binary must inject --spec-type draft-mtp and --parallel 1."""
    import os
    import app.registry as rmod
    from unittest.mock import patch
    from app.backends_registry import BackendsRegistry

    reg_path = tmp_path / "registry.json"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("models: {}\n")

    # Seed backends into tmp registry
    old_path_fn = rmod._path
    rmod._path = lambda: reg_path
    try:
        br = BackendsRegistry()
        # Wire br to use tmp registry
        def _read():
            return rmod.get_backends_raw()
        def _write(data):
            rmod.set_backends_raw(data)
        br._read = _read
        br._write = _write
        br.seed_defaults_if_empty()
    finally:
        rmod._path = old_path_fn

    mtp_binary = "/usr/local/bin/llama-server-vulkan-mtp"

    with (
        patch("app.swap_config.llama_server_binary", return_value=mtp_binary),
        patch("app.registry._path", lambda: reg_path),
    ):
        swap_config.add_model(
            model_id="mtp-model",
            gguf_path=Path("/models/mtp-model/model.gguf"),
            mmproj_path=None,
            port=9150,
            ctx_size=65536,
            no_mmap=False,
            path=cfg_path,
        )

    data = swap_config.load(cfg_path)
    cmd = data["models"]["mtp-model"]["cmd"]

    assert mtp_binary in cmd, f"Expected MTP binary in cmd: {cmd}"
    assert "--spec-type draft-mtp" in cmd, f"Expected --spec-type draft-mtp in cmd: {cmd}"
    assert "--parallel 1" in cmd, f"Expected --parallel 1 in cmd: {cmd}"


# --- KV-aware co-residency budget -----------------------------------------

def test_cmd_kv_params_reads_ctx_and_cache_type() -> None:
    ctx, factor = swap_config._cmd_kv_params(
        "llama-server --ctx-size 262144 --cache-type-k q8_0 --cache-type-v q8_0"
    )
    assert ctx == 262144
    assert factor == 1.0


def test_cmd_kv_params_defaults_to_f16_when_unflagged() -> None:
    """llama.cpp defaults to f16, i.e. 2x the q8_0 baseline the tiers assume —
    an unflagged model must reserve MORE, not less."""
    ctx, factor = swap_config._cmd_kv_params("llama-server --ctx-size 65536")
    assert ctx == 65536
    assert factor == 2.0


def test_cmd_kv_params_accepts_short_flags_and_averages_mixed_types() -> None:
    ctx, factor = swap_config._cmd_kv_params("llama-server -c 32768 -ctk f16 -ctv q8_0")
    assert ctx == 32768
    assert factor == pytest.approx(1.5)


def test_cmd_kv_params_handles_empty_cmd() -> None:
    ctx, factor = swap_config._cmd_kv_params("")
    assert ctx is None
    assert factor == 2.0


def test_kv_reserve_scales_with_cache_type() -> None:
    gib = 1024 ** 3
    assert swap_config._kv_reserve_bytes(262144, 1.0) == 32 * gib
    assert swap_config._kv_reserve_bytes(262144, 2.0) == 64 * gib
    assert swap_config._kv_reserve_bytes(262144, 0.5) == 16 * gib


def test_kv_bytes_falls_back_to_tiers_when_gguf_unreadable(monkeypatch) -> None:
    monkeypatch.setattr(swap_config, "_main_gguf", lambda _mid: None)
    assert swap_config._kv_bytes("absent-model", 65536, 1.0) == 8 * 1024 ** 3
    assert swap_config._kv_bytes("absent-model", 65536, 2.0) == 16 * 1024 ** 3


def test_kv_bytes_prefers_exact_gguf_geometry_over_tiers(monkeypatch, tmp_path: Path) -> None:
    """A hybrid 27B at 256k needs 8 GiB of q8_0 KV — the tier would claim 32."""
    fake = tmp_path / "w.gguf"
    fake.write_bytes(b"x")
    monkeypatch.setattr(swap_config, "_main_gguf", lambda _mid: fake)
    monkeypatch.setattr("app.gguf_meta.kv_bytes_per_token", lambda _p: 64 * 1024)
    assert swap_config._kv_bytes("hybrid", 262144, 1.0) == 8 * 1024 ** 3
    assert swap_config._kv_bytes("hybrid", 262144, 2.0) == 16 * 1024 ** 3


def test_main_gguf_prefers_first_shard_over_largest(tmp_path: Path, monkeypatch) -> None:
    """Split models keep their header in shard 1, which can be far smaller than
    the continuation shards — picking by size loses the geometry."""
    d = tmp_path / "split-model"
    d.mkdir()
    (d / "M-00001-of-00003.gguf").write_bytes(b"x" * 100)      # header, tiny
    (d / "M-00002-of-00003.gguf").write_bytes(b"x" * 100_000)  # biggest
    (d / "M-00003-of-00003.gguf").write_bytes(b"x" * 50_000)
    monkeypatch.setattr(swap_config, "settings",
                        SimpleNamespace(models_dir=tmp_path))
    assert swap_config._main_gguf("split-model").name == "M-00001-of-00003.gguf"


def test_main_gguf_falls_back_to_largest_for_single_file(tmp_path: Path, monkeypatch) -> None:
    d = tmp_path / "solo"
    d.mkdir()
    (d / "weights.gguf").write_bytes(b"x" * 5000)
    (d / "mmproj-F16.gguf").write_bytes(b"x" * 9000)   # must be ignored
    monkeypatch.setattr(swap_config, "settings",
                        SimpleNamespace(models_dir=tmp_path))
    assert swap_config._main_gguf("solo").name == "weights.gguf"


NPU_YAML = SEED_YAML + """\
  npu/qwen3:1.7b:
    cmd: flm serve qwen3:1.7b --port 9201 --host 127.0.0.1
    proxy: http://127.0.0.1:9201
  npu/whisper-v3:turbo:
    cmd: flm serve whisper-v3:turbo --port 9205 --host 127.0.0.1 --asr 1
    proxy: http://127.0.0.1:9205
"""


def test_rebuild_matrix_lets_npu_models_join_any_gpu_set(tmp_path: Path, monkeypatch) -> None:
    """An NPU model can load beside any GPU set instead of evicting it."""
    path = tmp_path / "config.yaml"
    path.write_text(NPU_YAML)
    monkeypatch.setattr(swap_config, "_model_sizes", lambda *a, **k: {})
    swap_config.rebuild_matrix(path)
    mx = swap_config.load(path)["matrix"]
    sc = {str(m): str(s) for s, m in mx["vars"].items()}

    # both NPU models get a shortcut, a cost and a solo set
    for m in ("npu/qwen3:1.7b", "npu/whisper-v3:turbo"):
        assert m in sc
        assert sc[m] in mx["evict_costs"]
        assert mx["sets"][f"solo_{sc[m]}"] == sc[m]

    # every GPU solo set has an NPU twin naming both NPU models as alternatives
    any_npu = f"({sc['npu/qwen3:1.7b']} | {sc['npu/whisper-v3:turbo']})"
    for gpu in ("llama3-8b", "qwen3-4b"):
        twin = mx["sets"][f"solo_{sc[gpu]}_npu"]
        assert twin == f"({sc[gpu]}) & {any_npu}"

    # combos get no twin (llama-swap caps expanded combinations at 1000)
    assert not any(n.startswith("combo_") and n.endswith("_npu") for n in mx["sets"])

    # NPU models are never paired with each other (one flm process at a time)
    for name, dsl in mx["sets"].items():
        if name.startswith("solo_") and str(dsl) in (sc["npu/qwen3:1.7b"], sc["npu/whisper-v3:turbo"]):
            assert f"{name}_npu" not in mx["sets"]


def test_rebuild_matrix_without_npu_models_adds_no_twins(cfg_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(swap_config, "_model_sizes", lambda *a, **k: {})
    swap_config.rebuild_matrix(cfg_path)
    sets = swap_config.load(cfg_path)["matrix"]["sets"]
    assert not any(name.endswith("_npu") for name in sets)


def test_rebuild_matrix_npu_twins_stay_under_expansion_limit(tmp_path: Path, monkeypatch) -> None:
    """Twins stop before the expanded set count passes the combo limit."""
    models = "".join(
        f"  m{i}:\n    cmd: /usr/local/bin/llama-server --model /models/m{i}/x.gguf --port {9300 + i}\n"
        f"    proxy: http://127.0.0.1:{9300 + i}\n" for i in range(60))
    npus = "".join(
        f"  npu/n{i}:\n    cmd: flm serve n{i} --port {9400 + i}\n    proxy: http://127.0.0.1:{9400 + i}\n"
        for i in range(20))
    path = tmp_path / "config.yaml"
    path.write_text("models:\n" + models + npus)
    monkeypatch.setattr(swap_config, "_model_sizes", lambda *a, **k: {})
    monkeypatch.setattr(swap_config, "_COMBO_LIMIT", 500)
    swap_config.rebuild_matrix(path)
    sets = swap_config.load(path)["matrix"]["sets"]
    expanded = sum(20 if n.endswith("_npu") else 1 for n in sets)
    assert expanded <= 500
    assert any(n.endswith("_npu") for n in sets)


DGPU_YAML = NPU_YAML + """\
  crimson-qwen4:
    cmd: env SWAPCTL_DEVICE=dgpu MESA_VK_DEVICE_SELECT=1002:744c /opt/crimson/crimson-server --port 9170
    proxy: http://127.0.0.1:9170
"""


def test_rebuild_matrix_lets_dgpu_model_run_beside_any_igpu_set(tmp_path: Path, monkeypatch) -> None:
    """A model on the eGPU uses no iGPU memory: it joins every single-model iGPU
    set (and its NPU twin) instead of evicting it, and is never put in a combo."""
    path = tmp_path / "config.yaml"
    path.write_text(DGPU_YAML)
    # a huge size must not matter: the dGPU model is outside the iGPU budget
    monkeypatch.setattr(swap_config, "_model_sizes", lambda *a, **k: {"crimson-qwen4": 10 ** 15})
    swap_config.rebuild_matrix(path)
    mx = swap_config.load(path)["matrix"]
    sc = {str(m): str(s) for s, m in mx["vars"].items()}
    x = sc["crimson-qwen4"]
    assert x in mx["evict_costs"] and mx["sets"][f"solo_{x}"] == x
    for gpu in ("llama3-8b", "qwen3-4b"):
        assert mx["sets"][f"solo_{sc[gpu]}_dgpu"] == f"({sc[gpu]}) & ({x})"
        npu_twin = mx["sets"][f"solo_{sc[gpu]}_npu"]
        assert mx["sets"][f"solo_{sc[gpu]}_npu_dgpu"] == f"{npu_twin} & ({x})"
    assert not any(n.startswith("combo_") and x in str(v).split(" & ") for n, v in mx["sets"].items())
    assert f"solo_{x}_dgpu" not in mx["sets"]
    # what llama-swap will read back must still validate
    swap_config._validate_matrix(dict(mx["vars"]), dict(mx["evict_costs"]),
                                 {k: str(v) for k, v in mx["sets"].items()},
                                 set(swap_config.load(path)["models"].keys()))


def test_dgpu_twins_stop_at_the_expansion_limit(tmp_path: Path, monkeypatch) -> None:
    models = "".join(
        f"  m{i}:\n    cmd: /usr/local/bin/llama-server --model /models/m{i}/x.gguf --port {9300 + i}\n"
        f"    proxy: http://127.0.0.1:{9300 + i}\n" for i in range(60))
    dg = "  d0:\n    cmd: env SWAPCTL_DEVICE=dgpu /opt/x --port 9500\n    proxy: http://127.0.0.1:9500\n"
    path = tmp_path / "config.yaml"
    path.write_text("models:\n" + models + dg)
    monkeypatch.setattr(swap_config, "_model_sizes", lambda *a, **k: {})
    monkeypatch.setattr(swap_config, "_COMBO_LIMIT", 100)
    swap_config.rebuild_matrix(path)
    sets = swap_config.load(path)["matrix"]["sets"]
    assert sum(swap_config._set_expansions(str(v)) for v in sets.values()) <= 100
    assert any(n.endswith("_dgpu") for n in sets)


def test_footprint_override_replaces_the_estimate(tmp_path, monkeypatch):
    from app import registry
    recs = [SimpleNamespace(model_id=m, size_bytes=20 * 1024 ** 3, ctx_size=262144)
            for m in ("gufo-ornith", "other")]
    monkeypatch.setattr(registry, "list_all", lambda *a, **k: recs)
    monkeypatch.setattr(swap_config, "_disk_weight_bytes", lambda m: 0)
    monkeypatch.setattr(swap_config, "_kv_bytes", lambda m, ctx, f: 40 * 1024 ** 3)
    f = tmp_path / "footprint_overrides.json"
    monkeypatch.setattr(swap_config, "_FOOTPRINT_OVERRIDES_FILE", f)
    assert swap_config._model_sizes({})["gufo-ornith"] == 60 * 1024 ** 3   # no file: estimate
    f.write_text('{"gufo-ornith": 50, "bad": "x", "neg": -1}')
    sizes = swap_config._model_sizes({})
    assert sizes["gufo-ornith"] == 50 * 1024 ** 3
    assert sizes["other"] == 60 * 1024 ** 3
    f.write_text("not json")
    assert swap_config._model_sizes({})["gufo-ornith"] == 60 * 1024 ** 3


def test_sync_npu_models_serves_each_role_with_its_flag(tmp_path: Path, monkeypatch) -> None:
    """Embedding, decision and speech models need -e/-d/-a; chat models none.

    An existing block keeps its port and only has its cmd rewritten.
    """
    from app import npu

    path = tmp_path / "config.yaml"
    path.write_text(NPU_YAML)
    catalog = [
        {"model": "qwen3:1.7b", "installed": True, "label": ["reasoning"]},
        {"model": "whisper-v3:turbo", "installed": True, "asr": True,
         "label": ["audio", "transcription"]},
        {"model": "embed-gemma:300m", "installed": True, "label": ["embeddings"]},
        {"model": "d3:lite", "installed": True, "label": ["decision"]},
        {"model": "gemma4-it:e2b", "installed": True, "asr": True,
         "label": ["audio", "chat-transcription"]},
        {"model": "d3:ultra", "installed": False, "label": ["decision"]},
    ]
    monkeypatch.setattr(npu, "available", lambda: True)
    monkeypatch.setattr(npu, "list_models", lambda: catalog)
    monkeypatch.setattr(swap_config, "_model_sizes", lambda *a, **k: {})

    synced = swap_config.sync_npu_models(path)
    models = swap_config.load(path)["models"]

    assert synced == sorted(f"npu/{m['model']}" for m in catalog if m["installed"])
    assert models["npu/qwen3:1.7b"]["cmd"] == "flm serve qwen3:1.7b --port 9201 --host 127.0.0.1"
    assert models["npu/whisper-v3:turbo"]["cmd"] == (
        "flm serve -a whisper-v3:turbo --port 9205 --host 127.0.0.1")
    assert models["npu/embed-gemma:300m"]["cmd"].startswith("flm serve -e embed-gemma:300m --port ")
    assert models["npu/d3:lite"]["cmd"].startswith("flm serve -d d3:lite --port ")
    assert models["npu/gemma4-it:e2b"]["cmd"].startswith("flm serve gemma4-it:e2b --port ")
    assert "npu/d3:ultra" not in models
    ports = [swap_config._PORT_RE.search(models[m]["cmd"]).group(1) for m in synced]
    assert len(set(ports)) == len(ports)


def test_sync_npu_models_avoids_ports_of_other_models(tmp_path: Path, monkeypatch) -> None:
    """A new NPU model must not take a port another (GPU) model listens on,
    and an existing NPU block that collides is moved to a free port."""
    from app import npu

    path = tmp_path / "config.yaml"
    path.write_text(NPU_YAML + """\
  whisper-gpu:
    cmd: whisper-server --port 9200
    proxy: http://127.0.0.1:9200
  other-gpu:
    cmd: llama-server --port 9201
    proxy: http://127.0.0.1:9201
""")
    catalog = [
        {"model": "qwen3:1.7b", "installed": True, "label": []},
        {"model": "embed-gemma:300m", "installed": True, "label": ["embeddings"]},
    ]
    monkeypatch.setattr(npu, "available", lambda: True)
    monkeypatch.setattr(npu, "list_models", lambda: catalog)
    monkeypatch.setattr(swap_config, "_model_sizes", lambda *a, **k: {})

    swap_config.sync_npu_models(path)
    models = swap_config.load(path)["models"]
    ports = {m: int(swap_config._PORT_RE.search(models[m]["cmd"]).group(1)) for m in models}
    assert ports["npu/embed-gemma:300m"] not in (9200, 9201)
    assert ports["npu/qwen3:1.7b"] not in (9200, 9201)  # was 9201, collided
    assert models["npu/qwen3:1.7b"]["proxy"] == f"http://127.0.0.1:{ports['npu/qwen3:1.7b']}"
    assert len(set(ports.values())) == len(ports)
