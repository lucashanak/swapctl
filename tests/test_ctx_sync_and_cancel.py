"""Registry ctx_size follows config.yaml; a cancelled queued job does not stay queued."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app import downloader, registry, swap_config

CFG = """models:
  gufo-a:
    cmd: /opt/gufo serve llm --model /m/a.gguf --sessions 8 --context 262144 --max-pending-per-client 16
    proxy: http://127.0.0.1:9001
  llama-b:
    cmd: /usr/local/bin/llama-server -m /m/b.gguf --ctx-size 65536 -np 1
    proxy: http://127.0.0.1:9002
  gufo-c:
    cmd: /opt/gufo serve llm -m /m/c.gguf -c 131072 --cache-ram-bytes 4294967296
    proxy: http://127.0.0.1:9003
  noctx:
    cmd: /opt/gufo serve llm -m /m/d.gguf --max-pending-per-client 16
    proxy: http://127.0.0.1:9004
"""


def _rec(mid: str, ctx: int) -> registry.ModelRecord:
    return registry.ModelRecord(model_id=mid, repo_id=None, filename="x.gguf", mmproj=None,
                                installed_at="2026-11-01T00:00:00+00:00", hf_last_modified=None,
                                size_bytes=0, ctx_size=ctx)


def test_config_ctx_sizes_reads_every_spelling(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CFG)
    assert swap_config.config_ctx_sizes(cfg) == {"gufo-a": 262144, "llama-b": 65536, "gufo-c": 131072}


def test_sync_registry_ctx_follows_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CFG)
    reg = tmp_path / "registry.json"
    monkeypatch.setattr(registry, "_path", lambda: reg)
    for mid, ctx in (("gufo-a", 65536), ("llama-b", 65536), ("noctx", 4096)):
        registry.upsert(_rec(mid, ctx))
    assert swap_config.sync_registry_ctx(cfg) == ["gufo-a"]
    assert registry.get("gufo-a").ctx_size == 262144
    assert registry.get("noctx").ctx_size == 4096  # no flag in cmd -> untouched
    assert swap_config.sync_registry_ctx(cfg) == []  # idempotent


def test_update_ctx_size_rewrites_gufo_context_flag(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CFG)
    swap_config.update_ctx_size("gufo-a", 131072, cfg)
    cmd = swap_config.load(cfg)["models"]["gufo-a"]["cmd"]
    assert "--context 131072" in cmd and "--max-pending-per-client 16" in cmd


def test_cancelled_queued_job_is_closed_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(downloader, "_JOBS_FILE", tmp_path / "jobs.json")
    async def scenario() -> dict:
        downloader._ACTIVE_MODELS.add("m1")
        job_id = downloader._new_job("install", "m1")
        gate = asyncio.Event()

        async def waits_for_slot() -> None:
            await gate.wait()  # stands in for `async with _INSTALL_SEMAPHORE`

        task = asyncio.create_task(waits_for_slot())
        task.add_done_callback(downloader._release("m1", job_id))
        downloader._TASKS[job_id] = task
        await asyncio.sleep(0)
        assert downloader.cancel_job(job_id)
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)
        return downloader._JOBS[job_id]

    job = asyncio.run(scenario())
    assert job["status"] == "error" and job["error"] == "cancelled by user"
    assert "m1" not in downloader._ACTIVE_MODELS
