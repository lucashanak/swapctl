"""Updates replace weight files only: the llama-swap entry and the registry record survive anything."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app import (ConfigError, DownloadError, auto, auto_update, background, downloader, hf_client,
                 model_updates, registry, swap_config, system, tester)

REV = "a" * 40
OLD, NEW = b"old weights", b"new weights, longer"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class World:
    """A models dir, a llama-swap config, a registry and a fake Hugging Face."""

    def __init__(self, root: Path):
        self.models = root / "models"
        self.cfg = root / "config.yaml"
        self.hf: dict[str, dict[str, bytes]] = {}
        self.downloads: list[str] = []
        self.entries: dict[str, str] = {}
        self.on_download = None

    def add(self, mid, cmd, files=None, repo="org/repo", filename="m.gguf", **rec):
        for name, data in (files or {}).items():
            p = self.models / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        self.entries[mid] = cmd.replace("/models", str(self.models))
        text = "# tuned by hand\nmodels:\n"
        for k, c in self.entries.items():
            text += f"  {k}:\n    cmd: {c}\n    proxy: http://127.0.0.1:9000\n    ttl: 77  # keep\n"
        self.cfg.write_text(text)
        registry.upsert(registry.ModelRecord(
            model_id=mid, repo_id=repo, filename=filename, mmproj=None, installed_at="2026-01-01",
            hf_last_modified="2026-01-01T00:00:00+00:00", size_bytes=len(OLD), ctx_size=4096,
            test_results={"iq3": {"score": 62.4}}, reasoning_format="deepseek", architecture="qwen4",
            sampling_temp=0.0, speed_history=[{"c1": 85}], **rec))

    def hashes(self, repo):
        if repo not in self.hf:
            raise DownloadError("no such repo")
        return REV, {n: (len(b), sha(b)) for n, b in self.hf[repo].items()}

    def download(self, repo, filename, dest, progress_cb=None, cancel_check=None, revision=None, keep_path=False):
        assert revision == REV and keep_path
        self.downloads.append(filename)
        if self.on_download:
            self.on_download(filename, cancel_check)
        p = Path(dest) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.hf[repo][filename])
        return p

    def read(self, name):
        return (self.models / name).read_bytes()

    def leftovers(self):
        d = self.models / model_updates.STAGING_DIR
        return [p for p in d.rglob("*") if p.is_file()] if d.exists() else []


@pytest.fixture
def w(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.models.mkdir()
    for mod in (downloader, model_updates, registry, swap_config, system):
        monkeypatch.setattr(mod, "settings", replace(
            mod.settings, models_dir=world.models, swap_config_path=world.cfg,
            registry_path=tmp_path / "registry.json", swap_xtx_config_path=tmp_path / "xtx.yaml"))
    # Other test modules leave registry._path replaced behind.
    monkeypatch.setattr(registry, "_path", lambda: tmp_path / "registry.json")
    monkeypatch.setattr(downloader, "_JOBS_FILE", tmp_path / "jobs.json")
    monkeypatch.setattr(downloader, "_JOBS", {})
    monkeypatch.setattr(downloader, "_ACTIVE_MODELS", set())
    monkeypatch.setattr(downloader, "_CANCEL_FLAGS", {})
    monkeypatch.setattr(downloader, "_INSTALL_SEMAPHORE", asyncio.Semaphore(1))
    monkeypatch.setattr(model_updates, "_HASHES_FILE", tmp_path / "hashes.json")
    monkeypatch.setattr(auto_update, "_SETTINGS_FILE", tmp_path / "auto.json")
    monkeypatch.setattr(auto_update, "_CHECK_TASK", None)
    monkeypatch.setattr(swap_config, "_DISABLED_PATH", tmp_path / "disabled.json")
    monkeypatch.setattr(auto_update, "_STOPPING", threading.Event())
    monkeypatch.setattr(system, "disk_free_gb", lambda p: (1000, 2000))
    monkeypatch.setattr(tester, "active_jobs", lambda: ([], []))
    monkeypatch.setattr(auto, "WINDOW_FILE", tmp_path / "gpu-window")
    monkeypatch.setattr(auto, "TESTS_FILE", tmp_path / "tests.json")
    monkeypatch.setattr(auto.nightly, "lock_taken", lambda p: False)
    monkeypatch.setattr(auto, "missing", lambda: {})
    monkeypatch.setattr(background, "invalidate_now", lambda: None)
    monkeypatch.setattr(hf_client, "repo_file_hashes", world.hashes)
    monkeypatch.setattr(hf_client, "download_file", world.download)
    monkeypatch.setattr(hf_client, "repo_last_modified", lambda r: datetime(2026, 12, 26, tzinfo=timezone.utc))
    world.restarts = []
    monkeypatch.setattr(system, "restart_swap", lambda *a, **k: world.restarts.append(k))

    def forbidden(*a, **k):
        raise AssertionError("an update must not touch this")
    world.forbid = lambda: [monkeypatch.setattr(swap_config, n, forbidden) for n in ("add_model", "save", "backup")] \
        + [monkeypatch.setattr(registry, "delete", forbidden)]
    return world


LLAMA = "/usr/local/bin/llama-server-vulkan --model /models/m1/m.gguf --port 9100 --custom-flag 7"


def plain(w, **kw):
    w.add("m1", LLAMA, {"m1/m.gguf": OLD}, **kw)
    w.hf["org/repo"] = {"m.gguf": NEW, "README.md": b"hi"}
    w.forbid()


async def _wait(job):
    task = downloader._TASKS.get(job)
    if task:
        await asyncio.wait({task})
    await asyncio.sleep(0)
    return downloader.get_status(job)


def update(mid="m1"):
    async def go():
        return await _wait(downloader.start_update(mid))
    return asyncio.run(go())


def state(w, mid="m1"):
    return w.cfg.read_bytes(), json.loads((w.cfg.parent / "registry.json").read_text())["models"].get(mid)


# ── The update itself ────────────────────────────────────────────────


def test_update_replaces_the_file_and_keeps_entry_and_record(w):
    plain(w)
    cfg, before = state(w)
    st = update()
    assert st["status"] == "done", st
    assert w.read("m1/m.gguf") == NEW
    cfg2, after = state(w)
    assert cfg2 == cfg and not w.restarts
    changed = {k for k in before if before[k] != after[k]}
    assert changed == {"size_bytes", "hf_last_modified"}
    assert after["size_bytes"] == len(NEW)
    assert not w.leftovers()
    assert update()["message"] == "up-to-date"
    assert w.downloads == ["m.gguf"]


def test_same_size_but_other_content_is_an_update(w):
    plain(w)
    w.hf["org/repo"]["m.gguf"] = b"OLD WEIGHTS"
    assert len(b"OLD WEIGHTS") == len(OLD)
    assert update()["status"] == "done"
    assert w.read("m1/m.gguf") == b"OLD WEIGHTS"


def test_only_changed_shards_are_downloaded(w):
    names = [f"m-0000{i}-of-00002.gguf" for i in (1, 2)]
    w.add("m1", f"llama-server --model /models/m1/{names[0]}",
          {f"m1/{names[0]}": OLD, f"m1/{names[1]}": OLD}, filename=f"Q4/{names[0]}")
    w.hf["org/repo"] = {f"Q4/{names[0]}": OLD, f"Q4/{names[1]}": NEW, f"Q8/{names[1]}": b"other quant"}
    assert update()["status"] == "done"
    assert w.downloads == [f"Q4/{names[1]}"]
    assert w.read(f"m1/{names[1]}") == NEW and w.read(f"m1/{names[0]}") == OLD


@pytest.mark.parametrize("fault", ["download", "sha", "registry", "disk"])
def test_errors_leave_everything_as_it_was(w, monkeypatch, fault):
    plain(w)
    before = state(w)

    def boom(*a, **k):
        raise DownloadError("boom")
    if fault == "download":
        w.on_download = boom
    elif fault == "sha":
        real = w.hashes
        monkeypatch.setattr(hf_client, "repo_file_hashes",
                            lambda r: (REV, {"m.gguf": (real(r)[1]["m.gguf"][0], "0" * 64)}))
    elif fault == "registry":
        monkeypatch.setattr(registry, "upsert", boom)
    else:
        monkeypatch.setattr(system, "disk_free_gb", lambda p: (1, 2000))
    st = update()
    assert st["status"] == "error" and "not changed" in st["error"]
    assert w.read("m1/m.gguf") == OLD
    assert state(w) == before
    assert not (model_updates.staging_dir("m1") / "old").exists()


def test_failure_between_two_files_puts_both_back(w, monkeypatch):
    names = [f"m-0000{i}-of-00002.gguf" for i in (1, 2)]
    w.add("m1", f"llama-server --model /models/m1/{names[0]}",
          {f"m1/{n}": OLD for n in names}, filename=names[0])
    w.hf["org/repo"] = {n: NEW for n in names}
    real, calls = model_updates.os.replace, []

    def flaky(a, b):
        if str(b).endswith(f"m1/{names[1]}") and "new-" in str(a):
            calls.append(b)
            raise OSError("disk trouble")
        return real(a, b)
    monkeypatch.setattr(model_updates.os, "replace", flaky)
    assert update()["status"] == "error" and calls
    assert [w.read(f"m1/{n}") for n in names] == [OLD, OLD]


@pytest.mark.parametrize("how", ["cancel", "pause"])
def test_cancel_and_pause_leave_the_model_alone(w, how):
    plain(w)
    before = state(w)

    async def go():
        job = downloader.start_update("m1")

        def block(name, cancel_check):
            loop.call_soon_threadsafe(downloader.cancel_job if how == "cancel" else downloader.pause_job, job)
            for _ in range(500):
                if cancel_check():
                    raise hf_client.DownloadCancelled(cancel_check())
                time.sleep(0.01)
            raise AssertionError("the download thread was never told to stop")
        loop = asyncio.get_running_loop()
        w.on_download = block
        st = await _wait(job)
        w.on_download = None
        if how == "pause":
            assert st["status"] == "interrupted"
            downloader.resume_job(job)
            assert (await _wait(job))["status"] == "done"
        return st
    st = asyncio.run(go())
    if how == "cancel":
        assert st["status"] == "error" and "cancelled" in st["error"]
        assert w.read("m1/m.gguf") == OLD and state(w) == before and not w.leftovers()
    else:
        assert w.read("m1/m.gguf") == NEW and state(w)[0] == before[0]


def test_crash_during_the_swap_is_undone_at_startup(w):
    plain(w)
    old = model_updates.staging_dir("m1") / "old"
    old.mkdir(parents=True)
    (w.models / "m1/m.gguf").rename(old / "m.gguf")
    model_updates.recover()
    assert w.read("m1/m.gguf") == OLD and not old.exists()


def test_results_saved_during_the_download_survive(w):
    plain(w)

    def test_finishes(name, cancel_check):
        rec = registry.get("m1")
        rec.test_results["speed"] = 1
        registry.upsert(rec)
    w.on_download = test_finishes
    assert update()["status"] == "done"
    assert registry.get("m1").test_results == {"iq3": {"score": 62.4}, "speed": 1}


def test_entry_edited_during_the_download_stops_the_update(w):
    plain(w)
    w.on_download = lambda *a: w.cfg.write_text(w.cfg.read_text().replace("llama-server-vulkan", "gufo"))
    assert update()["status"] == "error"
    assert w.read("m1/m.gguf") == OLD


# ── Models that cannot be updated ────────────────────────────────────


@pytest.mark.parametrize("cmd,kw,files,why", [
    ("env X=1 /root/gufo/bin/gufo serve --model /models/m1/m.gguf", {}, {"m1/m.gguf": OLD}, "own engine"),
    ("/opt/crucible/serve.sh 9146", {"filename": ""}, {}, "own engine"),
    ("llama-server --model /models/m1/m.gguf", {"filename": ""}, {"m1/m.gguf": OLD}, "no file name"),
    ("llama-server --model /models/other/m.gguf", {}, {"other/m.gguf": OLD}, "not in its own folder"),
    ("llama-server --model /models/m1/m.gguf", {"filename": "z.gguf"}, {"m1/m.gguf": OLD}, "registry says"),
])
def test_blocked_models_say_why_and_queue_nothing(w, cmd, kw, files, why):
    w.add("m1", cmd, files, **kw)
    w.hf["org/repo"] = {"m.gguf": NEW}
    w.forbid()
    before = state(w)
    with pytest.raises(ConfigError, match=why):
        update()
    assert not downloader._JOBS and not w.downloads and state(w) == before


def test_shared_folder_is_blocked(w):
    w.add("m1", LLAMA, {"m1/m.gguf": OLD})
    w.add("m2", "gufo serve --model /models/m1/m.gguf")
    assert "m2" in model_updates.blocked_reason(registry.get("m1"), model_updates.current_cmds())


@pytest.mark.parametrize("prefix", ["env SWAPCTL_DEVICE=dgpu", "/usr/local/bin/small-model 9000"])
def test_llama_server_behind_a_launcher_is_recognised(w, prefix):
    w.add("m1", f"{prefix} /usr/local/bin/llama-server-b9946 --model /models/m1/m.gguf", {"m1/m.gguf": OLD})
    assert model_updates.blocked_reason(registry.get("m1"), model_updates.current_cmds()) == ""


# ── The check ────────────────────────────────────────────────────────


def by_id(rows):
    return {r["model_id"]: r for r in rows}


def test_readme_change_is_not_an_update(w):
    plain(w)
    w.hf["org/repo"] = {"m.gguf": OLD, "README.md": b"Buy me a coffee"}
    rows = asyncio.run(auto_update.run_check())
    assert by_id(rows)["m1"]["status"] == "current"
    assert auto_update.available_updates() == set()


def test_check_reports_and_downloads_nothing(w):
    plain(w)
    before = state(w)
    asyncio.run(auto_update.run_check())
    assert auto_update.available_updates() == {"m1"}
    assert not w.downloads and not downloader._JOBS and state(w) == before
    update()
    assert auto_update.available_updates() == set()


def test_check_compares_blocked_models_where_their_files_really_are(w):
    w.add("m1", "gufo serve --model /models/shared/m.gguf --mtp-model /models/shared/MTP/draft.gguf --x /models/d/mmproj.gguf",
          {"shared/m.gguf": OLD, "shared/MTP/draft.gguf": OLD, "d/mmproj.gguf": OLD}, filename="")
    w.add("m2", "/opt/x/serve.sh", repo="org/repo", filename="")
    w.add("m3", "gufo serve --model /models/q/custom.gguf", {"q/custom.gguf": OLD}, filename="m.gguf")
    w.add("m4", LLAMA.replace("m1", "m4"), {"m4/m.gguf": OLD}, repo="org/gone")
    # mmproj.gguf in a third folder comes from another repo, so its difference must not count.
    w.hf["org/repo"] = {"m.gguf": NEW, "mmproj.gguf": NEW}
    rows = by_id(asyncio.run(auto_update.run_check()))
    assert rows["m1"]["status"] == "update" and "own engine" in rows["m1"]["blocked"]
    assert rows["m1"]["bytes"] == len(NEW)
    assert rows["m2"]["status"] == "skipped" and rows["m2"]["detail"]
    assert rows["m3"]["status"] == "skipped" and "no file named custom.gguf" in rows["m3"]["detail"]
    assert rows["m4"]["status"] == "error"


def test_hash_is_computed_once_and_again_after_a_change(w, monkeypatch):
    plain(w)
    calls = []
    real = model_updates.sha256_file
    monkeypatch.setattr(model_updates, "sha256_file", lambda p, s=None: calls.append(p) or real(p, s))
    p = w.models / "m1/m.gguf"
    assert model_updates.local_sha256(p) == model_updates.local_sha256(p) == sha(OLD)
    assert len(calls) == 1
    p.write_bytes(NEW)
    assert model_updates.local_sha256(p) == sha(NEW)


@pytest.mark.parametrize("night", [True, False])
def test_running_test_postpones_hashing(w, monkeypatch, night):
    plain(w)
    w.hf["org/repo"]["m.gguf"] = b"OLD WEIGHTS"
    job = [{"status": "running"}]
    monkeypatch.setattr(tester, "active_jobs", lambda: (job, []) if night else ([], job))
    monkeypatch.setattr(model_updates, "sha256_file", lambda *a: pytest.fail("hashed during a test"))
    assert asyncio.run(auto_update.run_check())[0]["status"] == "postponed"


def _run_scheduler(monkeypatch, last_check, enabled=True):
    ran = []

    async def fake():
        ran.append(1)
        auto_update._record_run([])
        return []
    monkeypatch.setattr(auto_update, "run_check", fake)
    auto_update.set_settings(enabled, 72)
    if last_check:
        cur = auto_update.get_settings()
        cur["last_check"] = last_check.isoformat()
        auto_update._save(cur)

    async def go():
        t = asyncio.create_task(auto_update._scheduler_loop())
        await asyncio.sleep(0.1)
        t.cancel()
        monkeypatch.setattr(auto_update, "_WAKE_EVENT", None)
    asyncio.run(go())
    return len(ran)


def test_restart_does_not_trigger_a_check_before_the_interval(w, monkeypatch):
    now = datetime.now(timezone.utc)
    assert _run_scheduler(monkeypatch, now - timedelta(hours=1)) == 0
    assert _run_scheduler(monkeypatch, now - timedelta(hours=73)) == 1
    assert _run_scheduler(monkeypatch, None, enabled=False) == 0


# ── Installing over an existing model ────────────────────────────────


def test_install_refuses_an_existing_name(w):
    plain(w)
    before = state(w)
    with pytest.raises(ConfigError, match="already installed"):
        downloader.start_install("org/repo", "m.gguf", None, "m1", 4096)
    job = downloader._new_job("install", "m1")  # a job resumed from before the fix
    asyncio.run(downloader._do_install(job, "org/repo", "m.gguf", None, "m1", 4096))
    assert "already installed" in downloader.get_status(job)["error"]
    assert state(w) == before and not w.downloads


def test_shutdown_stops_the_download_and_resumes_at_next_start(w):
    plain(w)

    async def go():
        job = downloader.start_update("m1")
        started = asyncio.Event()
        loop = asyncio.get_running_loop()

        def block(name, cancel_check):
            loop.call_soon_threadsafe(started.set)
            for _ in range(300):
                if cancel_check():
                    raise hf_client.DownloadCancelled(cancel_check())
                time.sleep(0.01)
            raise AssertionError("the download thread was never told to stop")
        w.on_download = block
        await started.wait()
        t0 = time.monotonic()
        downloader._TASKS[job].cancel()  # no cancel flag: the server is going down
        st = await _wait(job)
        assert time.monotonic() - t0 < 1.5
        return st
    st = asyncio.run(go())
    assert st["status"] == "interrupted" and st["error"].startswith("swapctl restarted")
    assert w.read("m1/m.gguf") == OLD


# ── Found by review ──────────────────────────────────────────────────


def _two_shards(w):
    names = [f"m-0000{i}-of-00002.gguf" for i in (1, 2)]
    w.add("m1", f"llama-server --model /models/m1/{names[0]}",
          {f"m1/{n}": OLD for n in names}, filename=names[0])
    w.hf["org/repo"] = {n: NEW for n in names}
    return names


def test_crash_while_deleting_old_files_never_mixes_shards(w, monkeypatch):
    names = _two_shards(w)
    real = model_updates.shutil.rmtree

    def dies(path, **kw):
        files = sorted(p for p in Path(path).rglob("*") if p.is_file()) if Path(path).exists() else []
        if files and "new-" not in str(path):
            files[0].unlink()
            raise KeyboardInterrupt
        return real(path, **kw)
    monkeypatch.setattr(model_updates.shutil, "rmtree", dies)
    staged = {}
    for n in names:
        p = w.models / "new" / n
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(NEW)
        staged[w.models / "m1" / n] = p
    with pytest.raises(KeyboardInterrupt):
        model_updates.swap_in("m1", staged, lambda: None)
    monkeypatch.setattr(model_updates.shutil, "rmtree", real)
    model_updates.recover()
    assert [w.read(f"m1/{n}") for n in names] == [NEW, NEW]


def test_size_is_the_repo_size_of_all_parts(w):
    _two_shards(w)
    assert update()["status"] == "done"
    assert registry.get("m1").size_bytes == 2 * len(NEW)


def test_second_cancel_does_not_interrupt_the_cleanup(w):
    plain(w)

    async def go():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def deaf(name, cancel_check):  # like file assembly, which never looks at the flag
            loop.call_soon_threadsafe(started.set)
            time.sleep(0.3)
        w.on_download = deaf
        job = downloader.start_update("m1")
        await started.wait()
        for _ in range(3):
            assert downloader.cancel_job(job)
            await asyncio.sleep(0.05)
        assert "m1" in downloader._ACTIVE_MODELS
        return await _wait(job)
    assert "cancelled" in asyncio.run(go())["error"]
    assert not w.leftovers() and w.read("m1/m.gguf") == OLD


@pytest.mark.parametrize("how", ["clear", "clear_all", "remove"])
def test_partial_download_goes_with_its_job_or_model(w, monkeypatch, how):
    w.add("m1", LLAMA, {"m1/m.gguf": OLD})
    w.hf["org/repo"] = {"m.gguf": NEW}
    part = model_updates.staging_dir("m1") / "new-aaaaaaaaaaaa" / ".parts-m.gguf"

    def fails(*a):
        part.mkdir(parents=True)
        (part / "00001").write_bytes(b"x")
        raise DownloadError("boom")
    w.on_download = fails
    job = update()
    assert w.leftovers()
    if how == "clear":
        downloader.clear_job(job["job_id"])
    elif how == "clear_all":
        downloader.clear_terminal_jobs()
    else:
        downloader.remove_model("m1")
    assert not w.leftovers()


def test_same_named_file_of_unknown_origin_is_left_alone(w):
    w.add("m1", LLAMA + " --mmproj /models/m1/mmproj-BF16.gguf", {"m1/m.gguf": OLD, "m1/mmproj-BF16.gguf": b"mine"})
    w.hf["org/repo"] = {"m.gguf": NEW, "mmproj-BF16.gguf": b"theirs"}
    assert asyncio.run(auto_update.run_check())[0]["unpaired"] == ["mmproj-BF16.gguf"]
    assert update()["status"] == "done"
    assert w.read("m1/mmproj-BF16.gguf") == b"mine"


def test_recorded_mmproj_is_updated(w):
    w.add("m1", LLAMA + " --mmproj /models/m1/mm.gguf", {"m1/m.gguf": OLD, "m1/mm.gguf": OLD})
    rec = registry.get("m1")
    rec.mmproj = "mm.gguf"
    registry.upsert(rec)
    w.hf["org/repo"] = {"m.gguf": OLD, "mm.gguf": NEW}
    assert update()["status"] == "done"
    assert w.read("m1/mm.gguf") == NEW and registry.get("m1").size_bytes == len(OLD)


def test_postponed_check_keeps_known_updates_and_stays_due(w, monkeypatch):
    plain(w)
    w.hf["org/repo"]["m.gguf"] = b"OLD WEIGHTS"
    asyncio.run(auto_update.run_check())
    first = auto_update.get_settings()["last_check"]
    (w.models / "m1/m.gguf").write_bytes(b"old_weights")
    monkeypatch.setattr(tester, "active_jobs", lambda: ([], [{"status": "running"}]))
    asyncio.run(auto_update.run_check())
    assert auto_update.available_updates() == {"m1"}
    assert auto_update.get_settings()["last_check"] == first


def test_update_finished_during_a_check_is_not_reported_again(w):
    plain(w)
    row = {"model_id": "m1", "status": "update"}
    auto_update._UPDATED.clear()
    auto_update.forget("m1")
    auto_update._record_run([row])
    assert auto_update.available_updates() == set()


def test_late_pause_flag_does_not_stop_the_next_resume(w):
    plain(w)

    async def go():
        def fails(*a):
            downloader.pause_job(job)
            raise DownloadError("boom")
        w.on_download = fails
        job = downloader.start_update("m1")
        assert (await _wait(job))["status"] == "error"
        w.on_download = None
        downloader.resume_job(job)
        return await _wait(job)
    assert asyncio.run(go())["status"] == "done"


def test_shutdown_ends_hashing(w, monkeypatch):
    plain(w)
    w.hf["org/repo"]["m.gguf"] = b"OLD WEIGHTS"
    auto_update.stop_scheduler()
    try:
        assert asyncio.run(auto_update.run_check())[0]["status"] == "postponed"
    finally:
        auto_update._STOPPING.clear()


def test_folder_shared_with_a_disabled_model_is_blocked(w, monkeypatch):
    plain(w)
    path = w.cfg.parent / "disabled.json"
    path.write_text(json.dumps({"hidden": {"cmd": f"gufo --model {w.models}/m1/m.gguf"}}))
    monkeypatch.setattr(swap_config, "_DISABLED_PATH", path)
    assert "hidden" in model_updates.blocked_reason(registry.get("m1"), model_updates.current_cmds())


def test_model_with_an_active_job_cannot_be_removed(w):
    plain(w)
    downloader._ACTIVE_MODELS.add("m1")
    before = state(w)
    with pytest.raises(ConfigError, match="cancel it first"):
        downloader.remove_model("m1")
    assert state(w) == before and w.read("m1/m.gguf") == OLD


def test_clearing_an_old_job_keeps_the_paused_ones_files(w):
    plain(w)
    a, b = (downloader._new_job("update", "m1", {"model_id": "m1"}) for _ in range(2))
    downloader._set(a, status="error")
    downloader._set(b, status="interrupted")
    part = model_updates.staging_dir("m1") / "new-x" / "part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"x")
    downloader.clear_job(a)
    assert part.exists()
    downloader.clear_job(b)
    assert not part.exists()


def test_startup_deletes_replaced_files_a_crash_left(w):
    plain(w)
    done = model_updates.staging_dir("m1") / "done"
    done.mkdir(parents=True)
    (done / "m.gguf").write_bytes(b"replaced")
    model_updates.recover()
    assert not done.exists() and w.read("m1/m.gguf") == OLD


def test_pause_does_not_replace_a_cancel(w):
    plain(w)
    job = downloader._new_job("update", "m1")
    downloader._CANCEL_FLAGS[job] = "cancel"
    assert not downloader.pause_job(job)
    assert downloader._CANCEL_FLAGS[job] == "cancel"


def test_cancel_ends_the_retries_of_a_failing_part(tmp_path, monkeypatch):
    import requests
    calls, t0 = [], time.monotonic()

    def offline(*a, **k):
        calls.append(1)
        raise requests.ConnectionError("offline")
    monkeypatch.setattr(requests, "get", offline)
    with pytest.raises(hf_client.DownloadCancelled):
        hf_client._fetch_part("u", {}, tmp_path / "p", 0, 9, lambda: "cancel" if calls else None)
    assert len(calls) == 1 and time.monotonic() - t0 < 1


def _check_status(w):
    w.hf["org/repo"]["m.gguf"] = b"OLD WEIGHTS"  # same size, so only the hash can tell
    return asyncio.run(auto_update.run_check())[0]


@pytest.mark.parametrize("window", ["both", "igpu", "dgpu", None])
def test_gpu_window_postpones_hashing(w, monkeypatch, window):
    plain(w)
    monkeypatch.setattr(auto.nightly, "lock_taken", lambda p: True)
    if window:
        auto.WINDOW_FILE.write_text(f"{window} {os.getpid()} m5flash-tune10")
    monkeypatch.setattr(model_updates, "sha256_file", lambda *a: pytest.fail("hashed during a window"))
    row = _check_status(w)
    assert row["status"] == "postponed" and "window" in row["detail"]
    assert auto_update.get_settings()["last_check"] is None


def test_window_that_starts_while_hashing_stops_it(w, monkeypatch):
    plain(w)
    def hashing(path, stop):
        monkeypatch.setattr(auto.nightly, "lock_taken", lambda p: True)
        stop()
        pytest.fail("went on hashing")
    monkeypatch.setattr(model_updates, "sha256_file", hashing)
    assert _check_status(w)["status"] == "postponed"


def test_ended_window_and_unplugged_card_do_not_postpone(w, monkeypatch):
    plain(w)
    auto.WINDOW_FILE.write_text(f"both {os.getpid()} left-behind")  # the lock is free
    monkeypatch.setattr(auto, "missing", lambda: {"dgpu": "the discrete GPU is not connected"})
    assert _check_status(w)["status"] == "update"
