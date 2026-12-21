"""Whole-repo fetch: pinned revision, repo layout kept, paths checked, parts freed while assembling."""
from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from unittest import mock

import pytest

from app import ConfigError, downloader, hf_client
from app.validation import valid_repo_path, valid_revision

REV = "9183eaaeb6f08dff6ee5b6e34b852911cf6733c9"


def test_revision_must_be_a_full_commit():
    assert valid_revision(REV) == REV
    for bad in ("main", REV[:8], REV.upper(), REV + "0"):
        with pytest.raises(ConfigError):
            valid_revision(bad)


@pytest.mark.parametrize("bad", ["/etc/passwd", "../x", "a/../../b", "a//b", "a\\b", ""])
def test_repo_paths_cannot_escape(bad):
    with pytest.raises(ConfigError):
        valid_repo_path(bad)


def test_repo_paths_allowed():
    for ok in ("config.json", "EXL3-2.25/model-00001-of-00026.safetensors", "sub.dir/x_y-1.bin"):
        assert valid_repo_path(ok) == ok


def _fake_download(written):
    def fake(repo_id, filename, dest_dir, progress_cb=None, cancel_check=None,
             revision=None, keep_path=False):
        assert revision == REV and keep_path
        path = Path(dest_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * len(filename))
        written.append(filename)
        return path
    return fake


def _run_fetch(tmp_path, files, free_gb=1000):
    written: list[str] = []
    job = downloader._new_job("fetch", "ds", params={})
    with mock.patch.object(downloader, "settings", dataclasses.replace(downloader.settings, models_dir=tmp_path)), \
         mock.patch.object(hf_client, "list_repo_all_files", return_value=files), \
         mock.patch.object(hf_client, "download_file", side_effect=_fake_download(written)), \
         mock.patch.object(downloader.system, "disk_free_gb", return_value=(free_gb, 2000)):
        asyncio.run(downloader._do_fetch(job, "org/repo", REV, "ds"))
    return downloader.get_status(job), written


def test_fetch_keeps_layout_and_orders_small_first(tmp_path):
    files = [("big/model.safetensors", len("big/model.safetensors")), ("config.json", len("config.json"))]
    status, written = _run_fetch(tmp_path, files)
    assert status["status"] == "done", status
    assert written == ["config.json", "big/model.safetensors"]
    assert (tmp_path / "ds" / "big" / "model.safetensors").is_file()


def test_fetch_refuses_escaping_paths(tmp_path):
    status, written = _run_fetch(tmp_path, [("../evil", 5)])
    assert status["status"] == "error" and written == []


def test_fetch_keeps_disk_headroom(tmp_path):
    status, written = _run_fetch(tmp_path, [("m.bin", 50 * 1024 ** 3)], free_gb=100)
    assert status["status"] == "error" and "headroom" in status["error"] and written == []


def test_parallel_assembly_frees_parts_as_it_goes(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_client, "_PART_BYTES", 4)
    seen_parts = []

    def fake_part(url, headers, part, start, end, cancel_check):
        part.write_bytes(bytes(range(start, end + 1)))

    real_unlink = Path.unlink

    def tracking_unlink(self, *a, **kw):
        # When a part is freed, the parts after it must still be there, and the
        # assembled file must already hold everything up to it.
        seen_parts.append((self.name, sorted(p.name for p in self.parent.iterdir())))
        return real_unlink(self, *a, **kw)

    monkeypatch.setattr(hf_client, "_fetch_part", fake_part)
    monkeypatch.setattr(Path, "unlink", tracking_unlink)
    dest = tmp_path / "f.bin"
    hf_client._download_parallel("u", {}, dest, 10, None)
    assert dest.read_bytes() == bytes(range(10))
    assert [n for n, _ in seen_parts] == ["00000", "00001", "00002"]
    assert seen_parts[0][1] == ["00000", "00001", "00002"]
    assert seen_parts[2][1] == ["00002"]
    assert not (tmp_path / ".parts-f.bin").exists()


def test_headroom_counts_parts_already_on_disk(tmp_path):
    from app import downloader
    dest = tmp_path / "big.safetensors"
    parts = tmp_path / ".parts-big.safetensors"
    parts.mkdir()
    (parts / "00000").write_bytes(b"x" * 10)
    (parts / "00001").write_bytes(b"y" * 7)
    assert downloader._parts_bytes(dest) == 17
    assert downloader._parts_bytes(tmp_path / "other") == 0


def test_assembly_resumes_after_interrupted_copy(tmp_path, monkeypatch):
    from app import hf_client
    monkeypatch.setattr(hf_client, "_PART_BYTES", 4)
    monkeypatch.setattr(hf_client, "_ASSEMBLE_SECONDS_PER_PART", 0)
    data = b"abcdefghij"  # parts: abcd efgh ij
    dest = tmp_path / "f.bin"
    parts = tmp_path / ".parts-f.bin"
    parts.mkdir()
    # part 0 was copied and deleted; part 1 was half copied when the host died
    (tmp_path / "f.bin.incomplete").write_bytes(b"abcdef")
    (parts / "00001").write_bytes(b"efgh")
    (parts / "00002").write_bytes(b"ij")
    fetched = []
    monkeypatch.setattr(hf_client, "_fetch_part", lambda url, h, p, a, b, c: fetched.append(p.name))
    out = hf_client._download_parallel("u", {}, dest, len(data), None)
    assert out.read_bytes() == data
    assert fetched == ["00001", "00002"]
    assert not parts.exists()
