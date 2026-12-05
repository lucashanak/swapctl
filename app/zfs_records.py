"""Small ZFS records for model files read row by row at decode time.

The models dataset keeps large records so whole-weight loads stay fast. A few
runtimes instead read one tensor a row at a time while decoding, with O_DIRECT,
so every small read pulls a whole record: the qwen4exp family (Qwen3.8-Flash-Next,
Qwen4) does this with its per-layer token embedding table. Measured on Qwen4-35B
with 1M records vs 16K: MTP decode 71.5 -> 80.9 tok/s, and Flash-Next 23 -> 41.

Only the shards that contain such a tensor are rewritten (the table sits alone in
its own shard in the files seen so far), so the other shards keep large records.
The rewrite itself runs on the ZFS host via `zfs_rewrite_records.sh`, piped over
ssh, because the container that runs swapctl cannot change dataset properties.

Off unless SWAPCTL_ZFS_REWRITE_HOST and SWAPCTL_ZFS_DATASET are set.
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import settings
from .gguf_meta import read_tensor_names

log = logging.getLogger("swapctl.zfs_records")

# Tensors that runtimes read row by row from disk during decode.
RANDOM_READ_TENSORS = ("per_layer_token_embd",)

_SCRIPT = Path(__file__).with_name("zfs_rewrite_records.sh")
_TIMEOUT_S = 4 * 3600


@dataclass
class RewriteResult:
    status: str  # "done", "skipped", "partial", "failed"
    detail: str = ""
    files: list[str] = field(default_factory=list)


def enabled() -> bool:
    return bool(settings.zfs_rewrite_host and settings.zfs_dataset)


def needs_small_records(path: Path) -> bool:
    """True when this GGUF file holds a tensor that is read row by row."""
    if path.suffix != ".gguf":
        return False
    return any(
        name.split(".")[0] in RANDOM_READ_TENSORS for name in read_tensor_names(path)
    )


def select_files(paths: list[Path]) -> list[Path]:
    return [p for p in paths if needs_small_records(p)]


def _relative(path: Path) -> str:
    rel = Path(path).resolve().relative_to(settings.models_dir.resolve())
    if ".." in rel.parts or rel.is_absolute():
        raise ValueError(f"{path} is outside {settings.models_dir}")
    return rel.as_posix()


def rewrite(paths: list[Path]) -> RewriteResult:
    """Rewrite the given files (relative to models_dir) into small records.

    Blocking; callers in async code run it in an executor. The files must not
    be open: call it before the model is added to the llama-swap config.
    """
    if not paths:
        return RewriteResult("skipped", "no file holds a row-read tensor")
    if not enabled():
        return RewriteResult("skipped", "SWAPCTL_ZFS_REWRITE_HOST / SWAPCTL_ZFS_DATASET not set")
    try:
        rels = [_relative(p) for p in paths]
    except ValueError as exc:
        return RewriteResult("failed", str(exc))
    cmd = [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        settings.zfs_rewrite_host, "bash", "-s", "--",
        settings.zfs_dataset, settings.zfs_small_recordsize, *rels,
    ]
    log.info("rewriting into %s records: %s", settings.zfs_small_recordsize, rels)
    try:
        proc = subprocess.run(
            cmd, input=_SCRIPT.read_text(), capture_output=True, text=True,
            timeout=_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return RewriteResult("failed", f"{exc.__class__.__name__}: {exc}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RECORDS-")]
    ok = [ln.split()[1] for ln in lines if ln.startswith(("RECORDS-OK", "RECORDS-SKIP"))]
    failed = [ln for ln in lines if ln.startswith("RECORDS-FAIL")]
    detail = "; ".join(lines) or (proc.stderr.strip()[-500:] or f"exit {proc.returncode}")
    if proc.returncode == 0 and not failed:
        log.info("small records done: %s", detail)
        return RewriteResult("done", detail, ok)
    log.warning("small records rewrite failed (exit %s): %s", proc.returncode, detail)
    return RewriteResult("partial" if ok else "failed", detail, ok)


def main(argv: list[str] | None = None) -> int:
    """`python -m app.zfs_records MODEL_DIR_OR_FILE...` for already installed models.

    Stop the model in llama-swap first; open files are refused.
    """
    import sys
    args = sys.argv[1:] if argv is None else argv
    paths: list[Path] = []
    for a in args:
        p = Path(a)
        if not p.is_absolute():
            p = settings.models_dir / p
        paths.extend(sorted(p.glob("*.gguf")) if p.is_dir() else [p])
    res = rewrite(select_files(paths))
    print(res.status, res.detail)
    return 0 if res.status in ("done", "skipped") else 1


if __name__ == "__main__":
    raise SystemExit(main())
