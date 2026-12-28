"""What an update of an installed model means: which files, whether they differ, how they are swapped.

An update replaces weight files and nothing else. The llama-swap entry is tuned
by hand and the registry record carries the test results, so neither is ever
regenerated here.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import SwapctlError
from .config import settings

log = logging.getLogger("swapctl.model_updates")

# Outside every model folder: size and header readers walk /models/<id> for *.gguf.
STAGING_DIR = ".updates"
_HASHES_FILE = settings.registry_path.parent / "file_hashes.json"
_HASH_LOCK = threading.Lock()
_CHUNK = 8 << 20
_SHARD_RE = re.compile(r"-\d{5}-of-(\d{5}\.gguf)$")
_MODEL_ARGS = ("--model", "-m")


class Postponed(Exception):
    """A test is running; hashing would disturb its timing."""


@dataclass
class UsedFile:
    local: Path
    remote: str
    size: int
    sha256: str


@dataclass
class Check:
    model_id: str
    status: str  # update | current | skipped
    detail: str = ""
    blocked: str = ""  # why the update button must refuse; empty = may update
    repo_id: str = ""
    revision: str = ""
    changed: list[UsedFile] = field(default_factory=list)
    files: list[UsedFile] = field(default_factory=list)
    unpaired: list[str] = field(default_factory=list)  # read beside the main file, origin unknown
    weight_bytes: int = 0  # main GGUF with all its parts, as it is in the repo


def _tokens(cmd: str) -> list[str]:
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def _binary(tokens: list[str]) -> str:
    """The executable, past `env`, VAR=value and the card launcher."""
    skip_next = False
    for tok in tokens:
        if skip_next:
            skip_next = False
        elif tok.rsplit("/", 1)[-1] == "small-model":
            skip_next = True  # picks the card, then runs the rest: small-model NEED_MIB CMD...
        elif tok != "env" and not re.match(r"^[A-Za-z_]\w*=", tok):
            return tok
    return ""


def _main_file(tokens: list[str]) -> Path | None:
    for i, tok in enumerate(tokens[:-1]):
        if tok in _MODEL_ARGS:
            return Path(tokens[i + 1])
    return None


def files_read_by(cmd: str) -> list[Path]:
    """Files under models_dir that a command names, with all parts of split GGUFs."""
    root = str(settings.models_dir).rstrip("/") + "/"
    out: dict[Path, None] = {}
    for tok in _tokens(cmd):
        at = tok.find(root)
        if at < 0:
            continue
        # "VAR=/models/x.gguf" and "/models/x.gguf:1.5" both name the file.
        path = Path(re.sub(r"(\.gguf):.*$", r"\1", tok[at:]))
        if not path.is_file():
            continue
        out[path] = None
        shard = _SHARD_RE.search(path.name)
        if shard:
            stem = path.name[:shard.start()]
            for sib in sorted(path.parent.iterdir()):
                m = _SHARD_RE.search(sib.name)
                if m and m.group(1) == shard.group(1) and sib.name[:m.start()] == stem:
                    out[sib] = None
    return list(out)


def blocked_reason(rec, cmds: dict[str, str]) -> str:
    """Why this model cannot be updated in place, or "". Local checks only."""
    if not rec.repo_id:
        return "no Hugging Face repo is set"
    cmd = cmds.get(rec.model_id)
    if not cmd:
        return "it has no active llama-swap entry"
    tokens = _tokens(cmd)
    binary = _binary(tokens).rsplit("/", 1)[-1]
    if not binary.startswith("llama-server"):
        return "it runs on its own engine or script, update it by hand"
    if not rec.filename:
        return "the registry has no file name for it"
    main = _main_file(tokens)
    if main is None or not main.is_file():
        return "its llama-swap entry does not name an existing model file"
    if main.name != Path(rec.filename).name:
        return f"its entry reads {main.name}, the registry says {Path(rec.filename).name}"
    own = settings.models_dir / rec.model_id
    if main.parent != own:
        return f"its files are in {main.parent}, not in its own folder {own}"
    if own.is_symlink() or any(p.is_symlink() for p in files_read_by(cmd) if own in p.parents):
        return "its files are links to another place"
    for other, other_cmd in {**_disabled_cmds(), **cmds}.items():
        if other != rec.model_id and f"{own}/" in other_cmd:
            return f"its folder is also used by {other}"
    return ""


def _disabled_cmds() -> dict[str, str]:
    from . import swap_config
    return {mid: str(e.get("cmd") or "") if isinstance(e, dict) else ""
            for mid, e in swap_config._load_disabled().items()}


def current_cmds() -> dict[str, str]:
    from . import swap_config
    return {mid: str((blk or {}).get("cmd") or "") for mid, blk in swap_config.all_models().items()}


def is_part_of(path: Path, main: Path) -> bool:
    """Whether path is main or another part of the same split GGUF."""
    if path == main:
        return True
    a, b = _SHARD_RE.search(path.name), _SHARD_RE.search(main.name)
    return bool(a and b and path.parent == main.parent and a.group(1) == b.group(1)
                and path.name[:a.start()] == main.name[:b.start()])


def _match(local: list[Path], main: Path, rec, remote: dict) -> list[UsedFile]:
    """Pair the main GGUF, its parts and the recorded mmproj with repo files.

    Nothing else is paired by name: a draft model or an mmproj-BF16.gguf in the
    same folder may come from another repo that uses the same file name."""
    by_name: dict[str, list[str]] = {}
    for name in remote:
        by_name.setdefault(Path(name).name, []).append(name)

    def pick(name: str, folder: str | None) -> str | None:
        cands = by_name.get(name, [])
        if len(cands) == 1:
            return cands[0]
        for want in (folder, "."):
            for c in cands:
                if want is not None and str(Path(c).parent) == want:
                    return c
        return None

    recorded = rec.filename if Path(rec.filename or "").name == main.name else ""
    main_remote = recorded if recorded in remote else pick(main.name, None)
    if main_remote is None:
        return []
    folder = str(Path(main_remote).parent)
    out = []
    for path in local:
        if path == main:
            name = main_remote
        elif is_part_of(path, main):
            name = pick(path.name, folder)
        elif rec.mmproj and path.parent == main.parent and path.name == Path(rec.mmproj).name:
            name = rec.mmproj if rec.mmproj in remote else pick(path.name, folder)
        else:
            continue
        if name is None or not remote[name][1]:
            continue
        out.append(UsedFile(path, name, *remote[name]))
    return out if any(f.local == main for f in out) else []


def sha256_file(path: Path, stop: Callable[[], None] | None = None) -> str:
    """sha256 of a file, without leaving it in the page cache. `stop` may raise."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        done = 0
        while chunk := f.read(_CHUNK):
            h.update(chunk)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), done, len(chunk), os.POSIX_FADV_DONTNEED)
            done += len(chunk)
            if stop is not None and done % (_CHUNK * 64) == 0:
                stop()
    return h.hexdigest()


def _load_hashes() -> dict:
    try:
        data = json.loads(_HASHES_FILE.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def remember_hash(path: Path, sha: str) -> None:
    st = path.stat()
    with _HASH_LOCK:
        data = {p: v for p, v in _load_hashes().items() if os.path.exists(p)}
        data[str(path)] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha}
        _HASHES_FILE.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix="file_hashes.", dir=str(_HASHES_FILE.parent))
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, _HASHES_FILE)


def local_sha256(path: Path, stop: Callable[[], None] | None = None) -> str:
    """sha256 of a local file, computed once per size and modification time."""
    st = path.stat()
    known = _load_hashes().get(str(path))
    if known and known.get("size") == st.st_size and known.get("mtime_ns") == st.st_mtime_ns:
        return known["sha256"]
    if stop is not None:
        stop()
    sha = sha256_file(path, stop)
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) == (st.st_size, st.st_mtime_ns):
        remember_hash(path, sha)
    return sha


def check(rec, cmds: dict[str, str], remote_files: Callable[[str], tuple[str, dict]],
          stop: Callable[[], None] | None = None) -> Check:
    """Compare the files this model reads with its repo."""
    out = Check(rec.model_id, "skipped", repo_id=rec.repo_id or "", blocked=blocked_reason(rec, cmds))
    cmd = cmds.get(rec.model_id, "")
    main = _main_file(_tokens(cmd)) if cmd else None
    if not rec.repo_id or main is None or not main.is_file():
        out.detail = out.blocked or "its llama-swap entry does not name an existing model file"
        out.blocked = out.blocked or out.detail
        return out
    out.revision, remote = remote_files(rec.repo_id)
    local = files_read_by(cmd)
    out.files = _match(local, main, rec, remote)
    if not out.files:
        out.detail = f"{rec.repo_id} has no file named {main.name}"
        out.blocked = out.blocked or out.detail
        return out
    paired = {f.local for f in out.files}
    lost = [p.name for p in local if is_part_of(p, main) and p not in paired]
    if lost:
        out.detail = f"{rec.repo_id} has no file matching {', '.join(lost)}"
        out.blocked = out.blocked or out.detail
        return out
    out.unpaired = [p.name for p in local if p not in paired and main.parent in p.parents]
    out.weight_bytes = sum(f.size for f in out.files if is_part_of(f.local, main))
    for f in out.files:
        if f.local.stat().st_size != f.size or local_sha256(f.local, stop) != f.sha256:
            out.changed.append(f)
    out.status = "update" if out.changed else "current"
    if out.changed:
        out.detail = f"{len(out.changed)} of {len(out.files)} files differ"
    return out


# ── Swapping files in ────────────────────────────────────────────────


def staging_dir(model_id: str) -> Path:
    return settings.models_dir / STAGING_DIR / model_id


def swap_in(model_id: str, staged: dict[Path, Path], commit: Callable[[], None]) -> None:
    """Replace each {live: new} file, then call commit(). Any failure puts the old files back.

    Renames only, so a running server keeps the files it has open, and the old
    ones stay in staging/old until commit() went through.
    """
    old_dir = staging_dir(model_id) / "old"
    model_dir = settings.models_dir / model_id
    old_dir.mkdir(parents=True, exist_ok=True)
    try:
        for live in staged:
            keep = old_dir / live.relative_to(model_dir)
            keep.parent.mkdir(parents=True, exist_ok=True)
            os.replace(live, keep)
            os.replace(staged[live], live)
        commit()
    except BaseException:
        restore_old(model_id)
        raise
    # One rename ends the swap. Deleting in place could stop halfway, and
    # recover() would then mix the remaining old parts with the new ones.
    done = old_dir.with_name("done")
    shutil.rmtree(done, ignore_errors=True)
    os.replace(old_dir, done)
    shutil.rmtree(done, ignore_errors=True)


def restore_old(model_id: str) -> int:
    """Put back files a swap moved aside. Returns how many."""
    old_dir = staging_dir(model_id) / "old"
    if not old_dir.is_dir():
        return 0
    n = 0
    for f in sorted(p for p in old_dir.rglob("*") if p.is_file()):
        os.replace(f, settings.models_dir / model_id / f.relative_to(old_dir))
        n += 1
    shutil.rmtree(old_dir, ignore_errors=True)
    return n


def discard_staging(model_id: str) -> None:
    """Delete what an unfinished update downloaded."""
    if staging_dir(model_id).is_dir():
        restore_old(model_id)
        shutil.rmtree(staging_dir(model_id), ignore_errors=True)


def recover() -> None:
    """At startup: undo swaps that a crash left half done."""
    root = settings.models_dir / STAGING_DIR
    if not root.is_dir():
        return
    for d in root.iterdir():
        try:
            shutil.rmtree(d / "done", ignore_errors=True)
            n = restore_old(d.name)
            if n:
                log.warning("restored %d file(s) of %s after an interrupted update", n, d.name)
        except (OSError, SwapctlError) as exc:
            log.error("could not restore files of %s: %s", d.name, exc)
