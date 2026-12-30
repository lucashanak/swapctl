"""Periodic check for new model files on Hugging Face. It only reports: new
weights change test results, so downloading them is the user's click."""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

from . import SwapctlError

log = logging.getLogger("swapctl.auto_update")

_SETTINGS_FILE = Path("/var/lib/swapctl/auto_update.json")
_DEFAULTS = {"enabled": False, "interval_hours": 24, "last_check": None, "last_run_results": []}
_RETRY_S = 1800.0  # after a check that had to wait for a test
_TASK: asyncio.Task | None = None
_CHECK_TASK: asyncio.Task | None = None
_WAKE_EVENT: asyncio.Event | None = None
_STOPPING = threading.Event()  # tells the hashing thread to end at shutdown
_UPDATED: set[str] = set()  # updated while a check was running, its result is outdated


def get_settings() -> dict:
    try:
        data = json.loads(_SETTINGS_FILE.read_text())
        out = dict(_DEFAULTS)
        out.update({k: v for k, v in data.items() if k in _DEFAULTS})
        return out
    except (OSError, json.JSONDecodeError):
        return dict(_DEFAULTS)


def _save(current: dict) -> None:
    _SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    _SETTINGS_FILE.write_text(json.dumps(current, indent=2))


def set_settings(enabled: bool, interval_hours: int) -> dict:
    current = get_settings()
    current["enabled"] = bool(enabled)
    current["interval_hours"] = max(1, int(interval_hours))
    _save(current)
    if _WAKE_EVENT is not None:
        _WAKE_EVENT.set()
    return current


def _record_run(results: list[dict]) -> None:
    current = get_settings()
    known = {r.get("model_id"): r for r in current["last_run_results"] if r.get("status") == "update"}
    # A postponed model keeps the update found earlier, and the check stays due.
    current["last_run_results"] = [
        known.get(r["model_id"], r) if r["status"] == "postponed" else r
        for r in results if not (r["status"] == "update" and r["model_id"] in _UPDATED)]
    if not any(r["status"] == "postponed" for r in results):
        current["last_check"] = datetime.now(timezone.utc).isoformat()
    _save(current)


def forget(model_id: str) -> None:
    """Drop a model from the last results once its files were updated."""
    _UPDATED.add(model_id)
    current = get_settings()
    kept = [r for r in current["last_run_results"] if r.get("model_id") != model_id]
    if len(kept) != len(current["last_run_results"]):
        current["last_run_results"] = kept
        _save(current)


def available_updates() -> set[str]:
    """Models whose files differed from their repo at the last check."""
    return {r.get("model_id") for r in get_settings()["last_run_results"] if r.get("status") == "update"}


def _stop_for_tests() -> None:
    """Raise when reading model files would disturb a test or a GPU window."""
    from . import auto, model_updates, tester
    if _STOPPING.is_set():
        raise model_updates.Postponed("swapctl is stopping")
    if any(j.get("status") == "running" for group in tester.active_jobs() for j in group):
        raise model_updates.Postponed("a test is running")
    unplugged = auto.missing()
    held = [why for card, why in auto.taken().items() if why != unplugged.get(card)]
    if held:
        raise model_updates.Postponed(f"{held[0]} is running" if "window" in held[0] else held[0])


def check_updates() -> list[dict]:
    """Compare every model with a repo against Hugging Face. Changes nothing."""
    from . import hf_client, model_updates, registry
    cmds = model_updates.current_cmds()
    repos: dict[str, tuple[str, dict]] = {}

    def remote(repo_id: str) -> tuple[str, dict]:
        if repo_id not in repos:
            repos[repo_id] = hf_client.repo_file_hashes(repo_id)
        return repos[repo_id]

    out: list[dict] = []
    for rec in registry.list_all():
        if not rec.repo_id:
            continue
        row = {"model_id": rec.model_id, "repo_id": rec.repo_id, "blocked": "", "bytes": 0}
        try:
            c = model_updates.check(rec, cmds, remote, _stop_for_tests)
            row.update(status=c.status, detail=c.detail, blocked=c.blocked, unpaired=c.unpaired,
                       bytes=sum(f.size for f in c.changed))
        except model_updates.Postponed as exc:
            row.update(status="postponed", detail=str(exc))
        except (SwapctlError, OSError) as exc:
            log.warning("update check failed for %s: %s", rec.model_id, exc)
            row.update(status="error", detail=str(exc))
        out.append(row)
    return out


async def run_check() -> list[dict]:
    """Check all models and store the result for the UI. Downloads nothing."""
    _UPDATED.clear()
    results = await asyncio.get_running_loop().run_in_executor(None, check_updates)
    _record_run(results)
    found = [r["model_id"] for r in results if r["status"] == "update"]
    log.info("update check: %d model(s), new files for: %s", len(results), ", ".join(found) or "none")
    return results


def checking() -> bool:
    return _CHECK_TASK is not None and not _CHECK_TASK.done()


def start_check() -> asyncio.Task:
    """Start a check in the background, or join the running one: the first one hashes for minutes."""
    global _CHECK_TASK
    if not checking():
        _CHECK_TASK = asyncio.create_task(run_check())
        _CHECK_TASK.add_done_callback(
            lambda t: t.cancelled() or t.exception() is None
            or log.error("update check failed", exc_info=t.exception()))
    return _CHECK_TASK


def _seconds_until_due(s: dict) -> float:
    """A restart must not trigger a check: count from the last one."""
    try:
        last = datetime.fromisoformat(s["last_check"])
    except (TypeError, ValueError):
        return 0.0
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - last).total_seconds()
    return max(0.0, s["interval_hours"] * 3600 - age)


async def _sleep_or_wake(seconds: float) -> None:
    try:
        await asyncio.wait_for(_WAKE_EVENT.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        pass
    _WAKE_EVENT.clear()


async def _scheduler_loop() -> None:
    global _WAKE_EVENT
    _WAKE_EVENT = asyncio.Event()
    log.info("update check scheduler started")
    while True:
        s = get_settings()
        if not s["enabled"]:
            await _sleep_or_wake(60.0)
            continue
        due = _seconds_until_due(s)
        if due > 0:
            await _sleep_or_wake(due)
            continue
        try:
            results = await asyncio.shield(start_check())
            while get_settings()["enabled"] and any(r["status"] == "postponed" for r in results):
                await _sleep_or_wake(_RETRY_S)
                results = await asyncio.shield(start_check())
        except Exception:
            log.exception("update check failed")
            await _sleep_or_wake(_RETRY_S)


def start_scheduler() -> None:
    global _TASK
    if _TASK is not None and not _TASK.done():
        return
    _STOPPING.clear()
    _TASK = asyncio.create_task(_scheduler_loop())


def stop_scheduler() -> None:
    global _TASK
    _STOPPING.set()
    if _TASK is not None and not _TASK.done():
        _TASK.cancel()
    _TASK = None
