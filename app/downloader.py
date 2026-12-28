"""Async install/update/remove lifecycle with in-memory + on-disk job tracking."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import ConfigError, DownloadError, SwapctlError
from . import auto_update, hf_client, model_updates, registry, swap_config, system
from .bootstrap import _extract_quant
from .config import settings
from .validation import (
    max_install_bytes,
    safe_child_dir,
    valid_filename,
    valid_model_id,
    valid_repo_id,
    valid_repo_path,
    valid_revision,
)

log = logging.getLogger("swapctl.downloader")

_LARGE_FILE_BYTES = 30 * 1024 ** 3
_JOBS_FILE = settings.registry_path.parent / "jobs.json"
_MAX_JOBS_PERSISTED = 50
_TERMINAL_STATUSES = {"done", "error", "interrupted"}

_JOBS: dict[str, dict[str, Any]] = {}
_TASKS: dict[str, asyncio.Task] = {}
_ACTIVE_MODELS: set[str] = set()
_INSTALL_SEMAPHORE = asyncio.Semaphore(1)
_CANCEL_FLAGS: dict[str, str] = {}  # job_id -> "cancel" | "pause"


def _persist() -> None:
    """Atomic dump of _JOBS to disk (keeps newest _MAX_JOBS_PERSISTED)."""
    try:
        _JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
        jobs_sorted = sorted(
            _JOBS.values(),
            key=lambda j: j.get("started_at", ""),
            reverse=True,
        )[:_MAX_JOBS_PERSISTED]
        fd, tmp = tempfile.mkstemp(prefix="jobs.", suffix=".tmp", dir=str(_JOBS_FILE.parent))
        try:
            with os.fdopen(fd, "w") as f:
                json.dump({"jobs": jobs_sorted}, f, indent=2)
            os.replace(tmp, _JOBS_FILE)
        except OSError:
            try:
                Path(tmp).unlink()
            except OSError:
                pass
    except OSError as exc:
        log.warning("job persist failed: %s", exc)


def load_persisted() -> int:
    """Load jobs from disk; mark any active ones as 'interrupted'. Call from app startup."""
    if not _JOBS_FILE.exists():
        return 0
    try:
        with open(_JOBS_FILE) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("jobs.json read failed: %s", exc)
        return 0
    count = 0
    for j in data.get("jobs", []):
        jid = j.get("job_id")
        if not jid:
            continue
        if j.get("status") in ("running", "queued"):
            j["status"] = "interrupted"
            j["error"] = "swapctl restarted while job was active"
            j["message"] = None
        _JOBS[jid] = j
        count += 1
    _persist()
    return count


def _new_job(kind: str, model_id: str, params: dict | None = None) -> str:
    job_id = uuid4().hex
    _JOBS[job_id] = {
        "job_id": job_id,
        "kind": kind,
        "status": "queued",
        "model_id": model_id,
        "bytes_done": 0,
        "bytes_total": 0,
        "error": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "params": params or {},
    }
    _persist()
    return job_id


def _set(job_id: str, **fields: Any) -> None:
    job = _JOBS.get(job_id)
    if job is None:
        return
    prev_status = job.get("status")
    job.update(fields)
    if "status" in fields and fields["status"] != prev_status:
        _persist()


def get_status(job_id: str) -> dict:
    """Return a copy of the job status dict."""
    job = _JOBS.get(job_id)
    if job is None:
        return {"status": "error", "error": "unknown job"}
    return dict(job)


def list_jobs() -> list[dict]:
    return [dict(j) for j in _JOBS.values()]


def _discard_update_files(job: dict) -> None:
    """A cleared update cannot be resumed, so its partial download would only take space."""
    model_id = job.get("model_id")
    if job.get("kind") != "update" or model_id in _ACTIVE_MODELS:
        return
    # Another update of this model that can still be resumed owns the same files.
    if any(j.get("kind") == "update" and j.get("model_id") == model_id
           and j.get("status") in ("interrupted", "error") for j in _JOBS.values()):
        return
    model_updates.discard_staging(model_id)


def clear_job(job_id: str) -> bool:
    """Remove a terminal job from history. Returns True if removed."""
    job = _JOBS.get(job_id)
    if job is None:
        return False
    if job.get("status") not in _TERMINAL_STATUSES:
        raise ConfigError(f"job {job_id} is not terminal (status={job.get('status')})")
    _JOBS.pop(job_id, None)
    _discard_update_files(job)
    _persist()
    return True


def clear_terminal_jobs() -> int:
    """Drop all done/error/interrupted jobs. Returns count removed."""
    to_drop = [jid for jid, j in _JOBS.items() if j.get("status") in _TERMINAL_STATUSES]
    for jid in to_drop:
        _discard_update_files(_JOBS.pop(jid))
    if to_drop:
        _persist()
    return len(to_drop)


async def _download_part(
    job_id: str,
    repo_id: str,
    filename: str,
    dest_dir: Path,
) -> Path:
    """Download one file from HF. Progress is owned by a parent _poll_dir task."""
    def _cancel_check() -> str | None:
        return _CANCEL_FLAGS.get(job_id)

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, lambda: hf_client.download_file(repo_id, filename, dest_dir, None, _cancel_check)
    )


def _dir_total_bytes(path: Path) -> int:
    """Sum of all file sizes anywhere under path (incl .cache/.../*.incomplete)."""
    total = 0
    if not path.exists():
        return 0
    for entry in path.rglob("*"):
        try:
            if entry.is_file():
                total += entry.stat().st_size
        except OSError:
            continue
    return total


async def _poll_dir(job_id: str, dest_dir: Path) -> None:
    """Polling task: bytes_done = total bytes on disk in dest_dir (incl. HF download cache)."""
    while True:
        try:
            _set(job_id, bytes_done=_dir_total_bytes(dest_dir))
        except OSError:
            pass
        await asyncio.sleep(1.0)


def _preflight(
    repo_id: str, filenames: list[str], mmproj_filename: str | None
) -> int:
    """Fetch expected total size for all files and verify disk headroom."""
    files = {f.filename: f for f in hf_client.list_repo_files(repo_id)}
    total = 0
    for fn in filenames:
        target = files.get(fn)
        if target is None:
            raise DownloadError(f"{repo_id} has no file named {fn}")
        total += target.size
    if mmproj_filename:
        mmp = files.get(mmproj_filename)
        if mmp is None:
            raise DownloadError(f"{repo_id} has no file named {mmproj_filename}")
        total += mmp.size
    cap = max_install_bytes()
    if total > cap:
        raise DownloadError(f"install exceeds cap: {total} > {cap} bytes")
    free_gb, _ = system.disk_free_gb(settings.models_dir)
    free_bytes = free_gb * (1024 ** 3)
    if total > free_bytes * 0.9:
        raise DownloadError(
            f"insufficient disk: need {total // 1024**3} GB, have {free_gb} GB free"
        )
    return total


async def _small_records(job_id: str, part_paths: list[Path]) -> str | None:
    """Rewrite shards read row by row at decode time into small ZFS records.

    Runs before the model enters the llama-swap config, so nothing has the files
    open. A failure leaves the model working, only slower; it is reported on the
    job instead of failing the install.
    """
    from . import zfs_records
    loop = asyncio.get_running_loop()
    try:
        files = await loop.run_in_executor(None, zfs_records.select_files, part_paths)
    except Exception as exc:  # header read problems must not break an install
        log.warning("small records: cannot inspect %s: %s", part_paths, exc)
        return None
    if not files:
        return None
    if not zfs_records.enabled():
        msg = (f"{', '.join(p.name for p in files)} is read row by row at decode time; "
               "set SWAPCTL_ZFS_REWRITE_HOST/SWAPCTL_ZFS_DATASET to move it into small ZFS records")
        log.warning("small records: %s", msg)
        return msg
    _set(job_id, message=f"rewriting {len(files)} file(s) into {settings.zfs_small_recordsize} ZFS records")
    res = await loop.run_in_executor(None, zfs_records.rewrite, files)
    if res.status == "done":
        return None
    return f"small ZFS records {res.status}: {res.detail}"


def _refuse_existing(model_id: str) -> None:
    """An install writes a fresh entry and record, which would wipe a tuned one."""
    if (registry.get(model_id) is not None or model_id in swap_config.all_models()
            or model_id in swap_config.list_disabled_ids()):
        raise ConfigError(
            f"{model_id!r} is already installed; pick another name, use Update, or remove it first")


async def _do_install(
    job_id: str,
    repo_id: str,
    filename: str,
    mmproj_filename: str | None,
    model_id: str,
    ctx_size: int,
    device: str = "",
) -> None:
    _set(job_id, status="running")
    try:
        model_dir = safe_child_dir(settings.models_dir, model_id)
    except ConfigError as exc:
        _set(job_id, status="error", error=str(exc))
        return
    bak_path: Path | None = None
    cfg: Path | None = None
    config_written = False
    registry_written = False
    dir_created = False
    poll_task: asyncio.Task | None = None
    records_warning: str | None = None
    try:
        _refuse_existing(model_id)
        part_filenames = hf_client.expand_split(repo_id, filename)
        total_expected = _preflight(repo_id, part_filenames, mmproj_filename)
        _set(job_id, status="queued", bytes_total=total_expected, bytes_done=0)
        async with _INSTALL_SEMAPHORE:
            signal = _CANCEL_FLAGS.pop(job_id, None)
            if signal:
                status = "error" if signal == "cancel" else "interrupted"
                error = "cancelled by user" if signal == "cancel" else "paused by user"
                _set(job_id, status=status, error=error)
                return
            _set(job_id, status="running")
            if not model_dir.exists():
                model_dir.mkdir(parents=True)
                dir_created = True
            poll_task = asyncio.create_task(_poll_dir(job_id, model_dir))
            gguf_path: Path | None = None
            total_weight_bytes = 0
            part_paths: list[Path] = []
            for idx, part in enumerate(part_filenames, start=1):
                _set(
                    job_id,
                    message=f"downloading part {idx}/{len(part_filenames)}",
                )
                path = await _download_part(job_id, repo_id, part, model_dir)
                total_weight_bytes += path.stat().st_size
                part_paths.append(path)
                if part == filename:
                    gguf_path = path
            if gguf_path is None:
                gguf_path = Path(model_dir) / Path(filename).name
            mmproj_path: Path | None = None
            if mmproj_filename:
                _set(job_id, message="downloading mmproj")
                mmproj_path = await _download_part(
                    job_id, repo_id, mmproj_filename, model_dir
                )
            records_warning = await _small_records(job_id, part_paths)
            final_size = _dir_total_bytes(model_dir)
            _set(job_id, bytes_done=final_size, bytes_total=max(final_size, total_expected))
            size_bytes = total_weight_bytes
            no_mmap = size_bytes > _LARGE_FILE_BYTES
            port = swap_config.next_free_port(settings.port_base)
            # A discrete-card model goes into that instance's config, so the
            # install does not reload the iGPU fleet.
            cfg = swap_config.xtx_path() if device == "dgpu" else None
            if device == "dgpu" and cfg is None:
                raise ConfigError("device=dgpu but there is no discrete-card config")
            _refuse_existing(model_id)  # it may have been added during the download
            bak_path = swap_config.backup(cfg)
            swap_config.add_model(
                model_id=model_id,
                gguf_path=gguf_path,
                mmproj_path=mmproj_path,
                port=port,
                ctx_size=ctx_size,
                no_mmap=no_mmap,
                device=device,
                path=cfg,
            )
            config_written = True
            try:
                hf_lm = hf_client.repo_last_modified(repo_id).isoformat()
            except DownloadError:
                hf_lm = None
            try:
                from .gguf_meta import read_model_tags as _read_tags
                _tags = _read_tags(gguf_path)
            except Exception:
                _tags = []
            record = registry.ModelRecord(
                model_id=model_id,
                repo_id=repo_id,
                filename=filename,
                mmproj=mmproj_filename,
                installed_at=datetime.now(timezone.utc).isoformat(),
                hf_last_modified=hf_lm,
                size_bytes=size_bytes,
                ctx_size=ctx_size,
                quant=_extract_quant(filename),
                model_tags=_tags,
            )
            registry.upsert(record)
            registry_written = True
            system.restart_swap(config_path=cfg)
            try:
                from . import background
                background.invalidate_now()
            except Exception:
                pass
        if records_warning:
            _set(job_id, status="done", message=records_warning)
        else:
            _set(job_id, status="done")
    except hf_client.DownloadCancelled as exc:
        signal = str(exc)
        _CANCEL_FLAGS.pop(job_id, None)
        if signal == "cancel":
            if dir_created and not registry_written:
                shutil.rmtree(model_dir, ignore_errors=True)
            _set(job_id, status="error", error="cancelled by user")
        else:
            _set(job_id, status="interrupted", error="paused by user")
    except Exception as exc:
        message = str(exc) or exc.__class__.__name__
        if config_written and bak_path is not None:
            try:
                swap_config.restore_backup(cfg)
                system.restart_swap(config_path=cfg)
            except SwapctlError:
                pass
        if registry_written:
            try:
                registry.delete(model_id)
            except SwapctlError:
                pass
        # Keep downloaded data: a re-run of the same install resumes from the
        # finished parts instead of starting a 100 GB download from zero.
        _set(job_id, status="error", error=message + " (partial download kept; re-run the install to resume)")
    finally:
        if poll_task is not None:
            poll_task.cancel()
            try:
                await poll_task
            except asyncio.CancelledError:
                pass


async def _in_thread(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(None, lambda: fn(*args))


async def _do_update(job_id: str, model_id: str) -> None:
    """Replace the weight files that changed on HF; the llama-swap entry stays as it is.

    New files are downloaded beside the model and verified first, so an error or
    a cancel before the swap leaves the model untouched.
    """
    _set(job_id, status="running", error=None, message="comparing files with Hugging Face")
    stop: dict[str, str] = {}
    work: asyncio.Future | None = None
    poll_task: asyncio.Task | None = None
    staging = model_updates.staging_dir(model_id)

    def _signal() -> str | None:
        return stop.get("signal") or _CANCEL_FLAGS.get(job_id)

    def _raise_if_stopped() -> None:
        signal = _signal()
        if signal:
            raise hf_client.DownloadCancelled(signal)

    def _check() -> model_updates.Check:
        record = registry.get(model_id)
        if record is None:
            raise DownloadError(f"unknown model_id: {model_id}")
        cmds = model_updates.current_cmds()
        reason = model_updates.blocked_reason(record, cmds)
        if reason:
            raise DownloadError(f"cannot update {model_id}: {reason}")
        result = model_updates.check(record, cmds, hf_client.repo_file_hashes, _raise_if_stopped)
        if result.status == "skipped":
            raise DownloadError(f"cannot update {model_id}: {result.detail}")
        return result

    try:
        found = await _in_thread(_check)
        if not found.changed:
            auto_update.forget(model_id)
            _set(job_id, status="done", message="up-to-date")
            return
        last_modified = (await _in_thread(hf_client.repo_last_modified, found.repo_id)).isoformat()
        total = sum(f.size for f in found.changed)
        if total > max_install_bytes():
            raise DownloadError(f"update exceeds cap: {total} > {max_install_bytes()} bytes")
        _set(job_id, status="queued", bytes_total=total, bytes_done=0, message=found.detail)
        async with _INSTALL_SEMAPHORE:
            _raise_if_stopped()
            _set(job_id, status="running")
            new_dir = staging / f"new-{found.revision[:12]}"
            if staging.is_dir():
                for other in staging.glob("new-*"):
                    if other != new_dir:
                        shutil.rmtree(other, ignore_errors=True)
            free_gb, _ = system.disk_free_gb(settings.models_dir)
            need = total - _dir_total_bytes(new_dir)
            if need + _FETCH_HEADROOM_BYTES > free_gb * 1024 ** 3:
                raise DownloadError(
                    f"insufficient disk: need {need // 1024**3} GB + "
                    f"{_FETCH_HEADROOM_BYTES // 1024**3} GB headroom, have {free_gb} GB free")
            new_dir.mkdir(parents=True, exist_ok=True)
            poll_task = asyncio.create_task(_poll_dir(job_id, new_dir))
            staged: dict[Path, Path] = {}
            for idx, f in enumerate(found.changed, start=1):
                _set(job_id, message=f"file {idx}/{len(found.changed)}: {f.remote}")

                def _fetch(f=f) -> Path:
                    path = hf_client.download_file(
                        found.repo_id, f.remote, new_dir, None, _signal,
                        revision=found.revision, keep_path=True)
                    if path.stat().st_size != f.size or model_updates.sha256_file(path, _raise_if_stopped) != f.sha256:
                        path.unlink()
                        raise DownloadError(f"{f.remote}: downloaded file does not match its sha256 on HF")
                    return path

                work = asyncio.ensure_future(_in_thread(_fetch))
                staged[f.local] = await asyncio.shield(work)
            work = asyncio.ensure_future(_small_records(job_id, list(staged.values())))
            records_warning = await asyncio.shield(work)
            for f in found.changed:
                if staged[f.local].stat().st_size != f.size:
                    raise DownloadError(f"{f.remote}: size changed while preparing the file")
            # No await from here on: a cancel cannot land between the renames.
            _raise_if_stopped()
            before = registry.get(model_id)
            if before is None or model_updates.blocked_reason(before, model_updates.current_cmds()):
                raise DownloadError("the model's entry changed during the download, nothing was replaced")

            def _commit() -> None:
                record = registry.get(model_id)
                record.size_bytes = found.weight_bytes
                record.hf_last_modified = last_modified
                registry.upsert(record)

            model_updates.swap_in(model_id, staged, _commit)
            for f in found.changed:
                try:
                    model_updates.remember_hash(f.local, f.sha256)
                except OSError as exc:
                    log.warning("hash of %s not stored: %s", f.local, exc)
            shutil.rmtree(staging, ignore_errors=True)
        auto_update.forget(model_id)
        try:
            from . import background
            background.invalidate_now()
        except Exception:
            pass
        done = f"{len(found.changed)} file(s) replaced; a loaded model uses them after its next load"
        _set(job_id, status="done", bytes_done=total,
             message=f"{done}. {records_warning}" if records_warning else done)
    except (hf_client.DownloadCancelled, asyncio.CancelledError) as exc:
        signal = str(exc) or _CANCEL_FLAGS.get(job_id) or "shutdown"
        stop["signal"] = signal
        if work is not None and not work.done():
            # The thread outlives the cancelled task; wait or it writes into a deleted folder.
            await asyncio.wait({work})
        if work is not None and not work.cancelled():
            work.exception()
        _CANCEL_FLAGS.pop(job_id, None)
        if signal == "pause":
            _set(job_id, status="interrupted", error="paused by user", message=None)
        elif signal == "shutdown":  # this wording makes the next start resume it
            _set(job_id, status="interrupted", error="swapctl restarted while job was active", message=None)
        else:
            shutil.rmtree(staging, ignore_errors=True)
            _set(job_id, status="error", error="cancelled by user", message=None)
    except Exception as exc:
        _CANCEL_FLAGS.pop(job_id, None)  # a late pause must not stop the next resume
        _set(job_id, status="error", message=None,
             error=(str(exc) or exc.__class__.__name__) + " (the installed model was not changed)")
    finally:
        if poll_task is not None:
            poll_task.cancel()
            try:
                await poll_task
            except asyncio.CancelledError:
                pass


# Disk left free after a whole-repo fetch: models, builds and snapshots share the pool.
_FETCH_HEADROOM_BYTES = 60 * 1024 ** 3


def _parts_bytes(dest_path: Path) -> int:
    """Bytes held in the .parts-<name>/ folder of an unfinished parallel download."""
    parts_dir = dest_path.parent / f".parts-{dest_path.name}"
    if not parts_dir.is_dir():
        return 0
    return sum(p.stat().st_size for p in parts_dir.iterdir() if p.is_file())


async def _do_fetch(job_id: str, repo_id: str, revision: str, dest: str) -> None:
    """Download every file of a repo at a pinned revision into models_dir/dest.

    For engines that read a whole repo (EXL3 safetensors and the like): the
    files land as the repo lays them out, and nothing is registered or added
    to llama-swap. Finished files are skipped, so a re-run resumes.
    """
    _set(job_id, status="running")
    poll_task: asyncio.Task | None = None
    try:
        dest_dir = safe_child_dir(settings.models_dir, dest)
        files = hf_client.list_repo_all_files(repo_id, revision)
        if not files:
            raise DownloadError(f"{repo_id}@{revision[:8]} lists no files")
        for name, _ in files:
            valid_repo_path(name)
        total = sum(size for _, size in files)
        have = sum((dest_dir / name).stat().st_size for name, _ in files
                   if (dest_dir / name).is_file())
        # Parts of an unfinished parallel download are already on disk, and the
        # assembly deletes each one as it copies it, so they need no new space.
        have += sum(_parts_bytes(dest_dir / name) for name, _ in files
                    if not (dest_dir / name).is_file())
        free_gb, _ = system.disk_free_gb(settings.models_dir)
        if total - have + _FETCH_HEADROOM_BYTES > free_gb * 1024 ** 3:
            raise DownloadError(
                f"insufficient disk: need {(total - have) // 1024**3} GB "
                f"+ {_FETCH_HEADROOM_BYTES // 1024**3} GB headroom, have {free_gb} GB free")
        _set(job_id, status="queued", bytes_total=total, bytes_done=have)
        async with _INSTALL_SEMAPHORE:
            signal = _CANCEL_FLAGS.pop(job_id, None)
            if signal:
                _set(job_id, status="error" if signal == "cancel" else "interrupted",
                     error="cancelled by user" if signal == "cancel" else "paused by user")
                return
            _set(job_id, status="running")
            dest_dir.mkdir(parents=True, exist_ok=True)
            poll_task = asyncio.create_task(_poll_dir(job_id, dest_dir))
            loop = asyncio.get_running_loop()
            # Small files first: config and index are there early to inspect.
            ordered = sorted(files, key=lambda f: f[1])
            for idx, (name, size) in enumerate(ordered, start=1):
                _set(job_id, message=f"file {idx}/{len(ordered)}: {name}")
                path = await loop.run_in_executor(
                    None, lambda n=name: hf_client.download_file(
                        repo_id, n, dest_dir, None, lambda: _CANCEL_FLAGS.get(job_id),
                        revision=revision, keep_path=True))
                if size and path.stat().st_size != size:
                    raise DownloadError(f"{name}: {path.stat().st_size} != {size} bytes")
        _set(job_id, status="done", bytes_done=total, message=f"{len(files)} files in {dest_dir}")
    except hf_client.DownloadCancelled as exc:
        _CANCEL_FLAGS.pop(job_id, None)
        if str(exc) == "cancel":
            _set(job_id, status="error", error="cancelled by user (files kept)")
        else:
            _set(job_id, status="interrupted", error="paused by user")
    except Exception as exc:
        _set(job_id, status="error",
             error=(str(exc) or exc.__class__.__name__) + " (finished files kept; resume to continue)")
    finally:
        if poll_task is not None:
            poll_task.cancel()
            try:
                await poll_task
            except asyncio.CancelledError:
                pass


def start_fetch(repo_id: str, revision: str, dest: str) -> str:
    """Schedule a whole-repo fetch and return the job id."""
    valid_repo_id(repo_id)
    valid_revision(revision)
    valid_model_id(dest)
    if dest in _ACTIVE_MODELS:
        raise ConfigError(f"{dest!r} already has an active job")
    _ACTIVE_MODELS.add(dest)
    job_id = _new_job("fetch", dest, params={"repo_id": repo_id, "revision": revision, "dest": dest})
    task = asyncio.create_task(_do_fetch(job_id, repo_id, revision, dest))
    task.add_done_callback(_release(dest, job_id))
    _TASKS[job_id] = task
    return job_id


def _release(model_id: str, job_id: str):
    def _done(task: asyncio.Task) -> None:
        _ACTIVE_MODELS.discard(model_id)
        _TASKS.pop(job_id, None)
        # task.cancel() raises CancelledError, which the job's own handlers do not
        # catch, so a job cancelled while waiting for the install slot stayed
        # "queued" forever. Close out any job still marked active.
        job = _JOBS.get(job_id)
        if job is not None and job.get("status") in ("running", "queued"):
            signal = _CANCEL_FLAGS.pop(job_id, None)
            if signal == "pause":
                _set(job_id, status="interrupted", error="paused by user")
            elif task.cancelled() or signal == "cancel":
                _set(job_id, status="error", error="cancelled by user")
            else:
                exc = task.exception()
                _set(job_id, status="error", error=str(exc) if exc else "job ended without a final status")
    return _done


def start_install(
    repo_id: str,
    filename: str,
    mmproj_filename: str | None,
    model_id: str,
    ctx_size: int,
    device: str = "",
) -> str:
    """Schedule an install coroutine and return the job id."""
    valid_repo_id(repo_id)
    valid_filename(filename)
    if mmproj_filename:
        valid_filename(mmproj_filename)
    valid_model_id(model_id)
    if model_id in _ACTIVE_MODELS:
        raise ConfigError(f"model_id {model_id!r} already has an active job")
    _refuse_existing(model_id)
    _ACTIVE_MODELS.add(model_id)
    params = {
        "repo_id": repo_id,
        "filename": filename,
        "mmproj_filename": mmproj_filename,
        "model_id": model_id,
        "ctx_size": int(ctx_size),
        "device": device,
    }
    job_id = _new_job("install", model_id, params=params)
    task = asyncio.create_task(
        _do_install(job_id, repo_id, filename, mmproj_filename, model_id, ctx_size, device)
    )
    task.add_done_callback(_release(model_id, job_id))
    _TASKS[job_id] = task
    return job_id


def resume_job(job_id: str) -> str:
    """Resume an interrupted/error job in-place; returns same job_id."""
    job = _JOBS.get(job_id)
    if job is None:
        raise ConfigError(f"unknown job: {job_id}")
    if job.get("status") not in ("interrupted", "error"):
        raise ConfigError(f"job {job_id} is not resumable (status={job.get('status')})")
    params = job.get("params") or {}
    model_id = job.get("model_id", "")

    if model_id in _ACTIVE_MODELS:
        raise ConfigError(f"model_id {model_id!r} already has an active job")

    if job.get("kind") == "install" and all(k in params for k in ("repo_id", "filename", "model_id", "ctx_size")):
        _ACTIVE_MODELS.add(model_id)
        _set(job_id, status="queued", error=None, message="resuming")
        task = asyncio.create_task(
            _do_install(
                job_id, params["repo_id"], params["filename"],
                params.get("mmproj_filename"), params["model_id"],
                int(params["ctx_size"]), params.get("device") or "",
            )
        )
        task.add_done_callback(_release(model_id, job_id))
        _TASKS[job_id] = task
        return job_id

    if job.get("kind") == "fetch" and all(k in params for k in ("repo_id", "revision", "dest")):
        _ACTIVE_MODELS.add(model_id)
        _set(job_id, status="queued", error=None, message="resuming")
        task = asyncio.create_task(
            _do_fetch(job_id, params["repo_id"], params["revision"], params["dest"]))
        task.add_done_callback(_release(model_id, job_id))
        _TASKS[job_id] = task
        return job_id

    if job.get("kind") == "update" and params.get("model_id"):
        _ACTIVE_MODELS.add(model_id)
        _set(job_id, status="queued", error=None, message="resuming")
        task = asyncio.create_task(_do_update(job_id, model_id))
        task.add_done_callback(_release(model_id, job_id))
        _TASKS[job_id] = task
        return job_id

    raise ConfigError(f"job {job_id} has no resumable params")


def start_update(model_id: str) -> str:
    """Schedule an update coroutine and return the job id."""
    valid_model_id(model_id)
    if model_id in _ACTIVE_MODELS:
        raise ConfigError(f"model_id {model_id!r} already has an active job")
    record = registry.get(model_id)
    if record is None:
        raise ConfigError(f"unknown model_id: {model_id}")
    reason = model_updates.blocked_reason(record, model_updates.current_cmds())
    if reason:
        raise ConfigError(f"cannot update {model_id}: {reason}")
    _ACTIVE_MODELS.add(model_id)
    job_id = _new_job("update", model_id, params={"model_id": model_id})
    task = asyncio.create_task(_do_update(job_id, model_id))
    task.add_done_callback(_release(model_id, job_id))
    _TASKS[job_id] = task
    return job_id


def cancel_job(job_id: str) -> bool:
    """Signal a running job to cancel. Returns True if signal was set."""
    job = _JOBS.get(job_id)
    if job is None or job.get("status") not in ("running", "queued"):
        return False
    if _CANCEL_FLAGS.get(job_id) == "cancel":
        return True  # already stopping; a second cancel would interrupt the cleanup
    _CANCEL_FLAGS[job_id] = "cancel"
    task = _TASKS.get(job_id)
    if task and not task.done():
        task.cancel()
    return True


def pause_job(job_id: str) -> bool:
    """Signal a running job to pause (keeps partial files for resume). Returns True if signal was set."""
    job = _JOBS.get(job_id)
    if job is None or job.get("status") not in ("running", "queued"):
        return False
    if _CANCEL_FLAGS.get(job_id) == "cancel":
        return False
    _CANCEL_FLAGS[job_id] = "pause"
    return True


def remove_model(model_id: str) -> None:
    """Synchronous remove: backup config, drop block, restart, delete files+registry."""
    valid_model_id(model_id)
    if model_id in _ACTIVE_MODELS:
        raise ConfigError(f"{model_id!r} has a running or queued download; cancel it first")
    model_dir = safe_child_dir(settings.models_dir, model_id)
    cfg = swap_config.path_for(model_id)
    bak_path = swap_config.backup(cfg)
    swap_config.remove_model(model_id, path=cfg)
    try:
        system.restart_swap(config_path=cfg)
    except SwapctlError as exc:
        if bak_path is not None:
            try:
                swap_config.restore_backup(cfg)
            except SwapctlError:
                pass
        raise exc
    if model_dir.exists():
        shutil.rmtree(model_dir, ignore_errors=True)
    model_updates.discard_staging(model_id)
    registry.delete(model_id)


__all__ = [
    "start_install",
    "start_update",
    "get_status",
    "list_jobs",
    "remove_model",
]
