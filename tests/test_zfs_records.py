"""Small-ZFS-records rewrite: which files qualify, and what is sent to the host."""
from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from app import zfs_records


@pytest.fixture
def models(tmp_path, monkeypatch):
    d = tmp_path / "models"
    (d / "m").mkdir(parents=True)
    monkeypatch.setattr(zfs_records, "settings", replace(
        zfs_records.settings, models_dir=d, zfs_rewrite_host="root@zfs-host",
        zfs_dataset="tank/models", zfs_small_recordsize="16K"))
    return d


def _names(mapping):
    return lambda p: mapping.get(Path(p).name, [])


def test_only_shards_with_row_read_tensor(models, monkeypatch):
    a, b, mm = models / "m/a-00001-of-00002.gguf", models / "m/a-00002-of-00002.gguf", models / "m/mmproj.gguf"
    monkeypatch.setattr(zfs_records, "read_tensor_names", _names({
        a.name: ["token_embd.weight", "blk.0.attn_q.weight"],
        b.name: ["per_layer_token_embd.weight"],
        mm.name: ["v.patch_embd.weight"],
    }))
    assert zfs_records.select_files([a, b, mm]) == [b]


def test_similar_names_do_not_qualify(models, monkeypatch):
    f = models / "m/x.gguf"
    monkeypatch.setattr(zfs_records, "read_tensor_names", _names({
        f.name: ["blk.0.per_layer_token_embd_proj.weight", "token_embd.weight"]}))
    assert zfs_records.select_files([f]) == []
    assert zfs_records.select_files([models / "m/readme.md"]) == []


def test_disabled_is_skipped(models, monkeypatch):
    monkeypatch.setattr(zfs_records, "settings", replace(zfs_records.settings, zfs_rewrite_host=""))
    called = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(a))
    res = zfs_records.rewrite([models / "m/x.gguf"])
    assert res.status == "skipped" and not called


def test_command_and_parsing(models, monkeypatch):
    seen = {}

    def fake_run(cmd, input, **kw):
        seen["cmd"], seen["input"] = cmd, input
        return subprocess.CompletedProcess(cmd, 0, "RECORDS-OK m/x.gguf 16K\n", "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    res = zfs_records.rewrite([models / "m/x.gguf"])
    assert res.status == "done" and res.files == ["m/x.gguf"]
    assert seen["cmd"][-3:] == ["tank/models", "16K", "m/x.gguf"]
    assert "root@zfs-host" in seen["cmd"] and "BatchMode=yes" in seen["cmd"]
    assert seen["input"].startswith("#!/bin/bash")


def test_failure_reported(models, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 1, "RECORDS-FAIL m/x.gguf in use\n", ""))
    res = zfs_records.rewrite([models / "m/x.gguf"])
    assert res.status == "failed" and "in use" in res.detail


def test_path_outside_models_dir_refused(models, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not run"))
    res = zfs_records.rewrite([tmp_path / "elsewhere.gguf"])
    assert res.status == "failed"
