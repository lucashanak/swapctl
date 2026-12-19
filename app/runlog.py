"""Per-run record of every answer, plus the machinery to compare two runs.

A score says how a build did; it cannot say whether a new build behaves exactly
like the one in production. Greedy output is deterministic, so identical builds
give byte-identical answers — and checking that used to mean re-running the whole
suite and reading two scores. A run file keeps every answer, so a later run can
be compared to it question by question, and stopped at the first difference.

File layout (gzip, one JSON object per line):
    {"type": "header", ...}      environment fingerprint, settings, question-set hash
    {"type": "question", ...}    one per question, in completion order
    {"type": "footer", ...}      status, summary, GPU power/clock series
"""
from __future__ import annotations

import difflib
import glob
import gzip
import hashlib
import json
import logging
import re
import shlex
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import SwapctlError

log = logging.getLogger("swapctl.runlog")

RUNS_DIR = Path("/var/lib/swapctl/runs")
_APP_DIR = Path(__file__).resolve().parent
_SUFFIX = ".jsonl.gz"


class RunDiff(SwapctlError):
    """Raised to end a run at the first answer that differs from the reference."""

    def __init__(self, info: dict):
        super().__init__(f"first difference at {info.get('first_diff', {}).get('id')}")
        self.info = info


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def answer_hash(reasoning: str, content: str) -> str:
    """Hash of the raw model output. Reasoning is part of it: two builds that
    reason differently and land on the same final line are NOT identical."""
    return sha256_text((reasoning or "") + "\x1e" + (content or ""))


def make_run_id(model_id: str, job_id: str, now: datetime | None = None) -> str:
    ts = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_id)
    return f"{ts}-{safe}-{job_id or 'nojob'}"


def run_path(run_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id or ""):
        raise SwapctlError(f"invalid run id: {run_id!r}")
    return RUNS_DIR / (run_id + _SUFFIX)


def question_set_hash(questions: list[dict]) -> str:
    """Identifies the exact prompts asked, so two runs are only compared when
    they asked the same thing."""
    return sha256_text("\n".join(f"{q['id']}:{sha256_text(q['prompt'])}" for q in questions))


# ---------------------------------------------------------------- writing

class RunWriter:
    """Accumulates a run and writes it as one gzip file at the end (or on abort)."""

    def __init__(self, run_id: str, header: dict):
        self.run_id = run_id
        self.header = {"type": "header", "run_id": run_id, **header}
        self.questions: list[dict] = []
        self._lock = threading.Lock()

    def add_question(self, rec: dict) -> None:
        with self._lock:
            self.questions.append({"type": "question", **rec})

    def update_question(self, qid: str, **fields) -> None:
        with self._lock:
            for r in self.questions:
                if r["id"] == qid:
                    r.update(fields)

    def write(self, footer: dict) -> Path:
        path = run_path(self.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with self._lock:
            lines = [self.header, *self.questions, {"type": "footer", **footer}]
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for ln in lines:
                f.write(json.dumps(ln, ensure_ascii=False) + "\n")
        tmp.replace(path)
        prune_runs()
        return path


def load_run(run_id: str) -> dict:
    """-> {"header": {...}, "questions": {id: rec}, "footer": {...}}"""
    path = run_path(run_id)
    if not path.exists():
        raise SwapctlError(f"reference run not found: {run_id}")
    out: dict = {"header": {}, "questions": {}, "footer": {}}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            t = o.get("type")
            if t == "question":
                out["questions"][o["id"]] = o
            elif t in ("header", "footer"):
                out[t] = o
    return out


def prune_runs(cap: int | None = None) -> int:
    """Delete oldest run files while the directory exceeds the configured cap.
    0 (default) keeps everything."""
    if cap is None:
        from .config import settings
        cap = int(getattr(settings, "run_log_max_bytes", 0) or 0)
    if cap <= 0 or not RUNS_DIR.exists():
        return 0
    files = sorted((p for p in RUNS_DIR.glob("*" + _SUFFIX)), key=lambda p: p.name)
    total = sum(p.stat().st_size for p in files)
    removed = 0
    while total > cap and len(files) > 1:   # never delete the newest file
        p = files.pop(0)
        total -= p.stat().st_size
        p.unlink(missing_ok=True)
        removed += 1
    return removed


# ---------------------------------------------------------------- compare

def find_reference(ref: str, model_id: str, test_type: str, history_path: Path) -> str:
    """Resolve `latest` or an explicit run id to a run id, checking it belongs to
    the same model and test type."""
    if ref and ref != "latest":
        header = load_run(ref)["header"]
        if header.get("model_id") != model_id or header.get("test_type") != test_type:
            raise SwapctlError(
                f"reference run {ref} is for {header.get('model_id')}/{header.get('test_type')}, "
                f"not {model_id}/{test_type}")
        return ref
    latest = None
    try:
        with history_path.open() as f:
            for line in f:
                try:
                    e = json.loads(line)
                except Exception:
                    continue
                if (e.get("model_id") == model_id and e.get("test_type") == test_type
                        and e.get("run_id")):
                    latest = e["run_id"]
    except OSError:
        pass
    if not latest:
        raise SwapctlError(f"no recorded run to compare against for {model_id}/{test_type}")
    return latest


def check_settings(ref_header: dict, settings_now: dict, qset_now: str | None = None) -> None:
    """Refuse a comparison between runs that were not asked the same way."""
    ref_settings = ref_header.get("settings") or {}
    diffs = sorted(k for k in set(ref_settings) | set(settings_now)
                   if ref_settings.get(k) != settings_now.get(k))
    if diffs:
        detail = ", ".join(f"{k}: {ref_settings.get(k)!r} -> {settings_now.get(k)!r}" for k in diffs)
        raise SwapctlError(
            f"settings differ from reference run {ref_header.get('run_id')}: {detail}")
    if qset_now and ref_header.get("question_set") and ref_header["question_set"] != qset_now:
        raise SwapctlError(
            f"question set differs from reference run {ref_header.get('run_id')}")


def short_diff(a: str, b: str, max_lines: int = 40) -> str:
    out = list(difflib.unified_diff(
        (a or "").splitlines(), (b or "").splitlines(),
        "reference", "this run", lineterm="", n=1))
    if len(out) > max_lines:
        out = out[:max_lines] + [f"... ({len(out) - max_lines} more diff lines)"]
    return "\n".join(out)


class Comparer:
    """Compares answers to a reference run as they complete."""

    def __init__(self, ref_id: str, ref: dict, stop_on_diff: bool = False):
        self.ref_id = ref_id
        self.ref_q = ref["questions"]
        self.stop_on_diff = stop_on_diff
        self.identical = 0
        self.different = 0
        self.missing = 0
        self.first_diff: dict | None = None
        self._lock = threading.Lock()

    def check(self, qid: str, sha: str, reasoning: str, content: str) -> bool:
        """Record one answer. Returns True if it matches the reference."""
        r = self.ref_q.get(qid)
        with self._lock:
            if r is None:
                self.missing += 1
                return False
            if r.get("answer_sha256") == sha:
                self.identical += 1
                return True
            self.different += 1
            if self.first_diff is None:
                self.first_diff = {
                    "id": qid,
                    "reference_sha256": r.get("answer_sha256"),
                    "sha256": sha,
                    "reference_tokens": r.get("completion_tokens"),
                    "diff": short_diff(
                        (r.get("reasoning") or "") + "\n---\n" + (r.get("content") or ""),
                        (reasoning or "") + "\n---\n" + (content or "")),
                }
            return False

    def summary(self) -> dict:
        return {
            "reference_run": self.ref_id,
            "identical_count": self.identical,
            "different_count": self.different,
            "missing_in_reference": self.missing,
            "identical_to": self.ref_id if self.different == 0 and self.missing == 0 and self.identical else None,
            "first_diff": self.first_diff,
        }


# ---------------------------------------------------------------- fingerprint

_BIN_SHA_CACHE: dict[tuple, str] = {}


def _binary_sha(path: str) -> str | None:
    try:
        st = Path(path).stat()
    except OSError:
        return None
    key = (path, st.st_size, int(st.st_mtime))
    if key not in _BIN_SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        _BIN_SHA_CACHE[key] = h.hexdigest()
    return _BIN_SHA_CACHE[key]


def _run_short(argv: list[str], env: dict | None = None, timeout: float = 10.0) -> str:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
        return ((p.stdout or "") + (p.stderr or "")).strip()[:2000]
    except Exception as exc:
        return f"unavailable: {type(exc).__name__}"


def git_commit() -> str:
    """Commit of the deployed swapctl. The rsync deploy has no .git, so
    deploy.sh writes app/GIT_COMMIT; fall back to git for a dev checkout."""
    f = _APP_DIR / "GIT_COMMIT"
    try:
        if f.exists():
            return f.read_text().strip() or "unknown"
    except OSError:
        pass
    out = _run_short(["git", "-C", str(_APP_DIR), "rev-parse", "HEAD"], timeout=5)
    return out if re.fullmatch(r"[0-9a-f]{40}", out) else "unknown"


def parse_cmd(cmd: str) -> dict:
    """Pull the facts worth fingerprinting out of a llama-swap cmd line."""
    try:
        toks = shlex.split(cmd.replace("\\\n", " "))
    except ValueError:
        toks = cmd.split()
    env = {}
    i = 0
    while i < len(toks) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", toks[i]):
        k, _, v = toks[i].partition("=")
        env[k] = v
        i += 1
    binary = toks[i] if i < len(toks) else ""
    models = [t for t in toks if t.lower().endswith(".gguf")]
    nix = sorted(set(re.findall(r"/nix/store/[a-z0-9]{32}-[^\s:/'\"]+", cmd)))
    return {
        "binary": binary,
        "env": env,
        "ld_library_path": env.get("LD_LIBRARY_PATH"),
        "nix_store_paths": nix,
        "model_files": models,
    }


def fingerprint(model_id: str) -> dict:
    """Environment fingerprint. Every field degrades to 'unknown'/None rather than
    failing: a missing detail must never cost a finished run."""
    fp: dict = {"swapctl_commit": git_commit(), "ryzenadj": ryzenadj_limits()}
    try:
        from . import swap_config
        entry = (swap_config.load().get("models") or {}).get(model_id) or {}
        cmd = str(entry.get("cmd") or "")
        fp["cmd"] = cmd
        extra_env = entry.get("env") or []
        fp["config_env"] = [str(e) for e in extra_env]
        info = parse_cmd(cmd)
        env_all = dict(info["env"])
        for e in extra_env:
            k, _, v = str(e).partition("=")
            env_all.setdefault(k, v)
        info["ld_library_path"] = env_all.get("LD_LIBRARY_PATH")
        fp["ld_library_path"] = info["ld_library_path"]
        fp["nix_store_paths"] = info["nix_store_paths"]
        b = info["binary"]
        bin_info: dict = {"path": b}
        if b and Path(b).is_file():
            bin_info["sha256"] = _binary_sha(b)
            import os
            run_env = {**os.environ, **env_all}
            bin_info["version"] = _run_short([b, "--version"], env=run_env)
        fp["binary"] = bin_info
        files = []
        for m in info["model_files"]:
            try:
                files.append({"path": m, "size": Path(m).stat().st_size})
            except OSError:
                files.append({"path": m, "size": None})
        fp["model_files"] = files
    except Exception as exc:
        fp["fingerprint_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return fp


def ryzenadj_limits() -> str:
    """Power limits, readable only where ryzenadj can reach the SMU (the pve2
    host). Anywhere else this is 'unknown' — no SSH, no new trust."""
    out = _run_short(["ryzenadj", "-i"], timeout=8)
    lines = [l for l in out.splitlines() if "LIMIT" in l or "limit" in l]
    return "\n".join(lines[:12]) if lines else "unknown"


# ---------------------------------------------------------------- GPU sampler

def _find_gpu_sysfs() -> dict | None:
    """The production GPU's sysfs (the iGPU, not an attached eGPU)."""
    from . import gpus

    card = gpus.primary()
    if card and card["hwmon"] and (card["dev"] / "pp_dpm_sclk").exists():
        return {"dev": str(card["dev"]), "hwmon": str(card["hwmon"])}
    for dev in sorted(glob.glob("/sys/class/drm/card*/device")):
        hw = glob.glob(dev + "/hwmon/hwmon*")
        if hw and Path(dev, "pp_dpm_sclk").exists():
            return {"dev": dev, "hwmon": hw[0]}
    return None


def read_gpu_sample(paths: dict) -> dict:
    s: dict = {"t": round(time.time(), 1)}
    try:
        for hf in ("power1_average", "power1_input"):
            p = Path(paths["hwmon"], hf)
            if p.exists():
                s["power_w"] = round(int(p.read_text()) / 1e6, 1)
                break
    except Exception:
        pass
    try:
        for ln in Path(paths["dev"], "pp_dpm_sclk").read_text().splitlines():
            if ln.rstrip().endswith("*"):
                s["sclk_mhz"] = int(re.search(r":\s*(\d+)", ln).group(1))
    except Exception:
        pass
    return s


class GpuSampler:
    """Background ~2 s sampler of GPU power and shader clock. A no-op when amdgpu
    sysfs is not readable."""

    def __init__(self, interval: float = 2.0):
        self.interval = interval
        self.samples: list[dict] = []
        self._paths = _find_gpu_sysfs()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def available(self) -> bool:
        return self._paths is not None

    def start(self) -> None:
        if not self._paths:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.samples.append(read_gpu_sample(self._paths))
            self._stop.wait(self.interval)

    def stop(self) -> list[dict]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        return self.samples


def compact_series(samples: list[dict]) -> dict:
    """Column form keeps a 16-minute run well under a few KB."""
    if not samples:
        return {"available": False}
    t0 = samples[0]["t"]
    return {
        "available": True,
        "t0": t0,
        "dt_s": [round(s["t"] - t0, 1) for s in samples],
        "power_w": [s.get("power_w") for s in samples],
        "sclk_mhz": [s.get("sclk_mhz") for s in samples],
    }


# ---------------------------------------------------------------- profile slice

_PROFILE_PROMPT = "Write a long, detailed essay about the history of computing."


def profile_slice(endpoint: str, model_id: str, run_id: str, chat, seconds: float = 15.0,
                  concurrencies: tuple[int, ...] = (1, 8)) -> Path:
    """~15 s of decode at each concurrency, with the GPU power/clock series.

    Per-kernel profiling needs rocprofv3 wrapped around the server process at
    launch; it cannot attach to a server llama-swap already started, so this
    records what can be measured from outside: decode rate and power/clock
    under C1 and C8. Run only after the scored part."""
    results = []
    for c in concurrencies:
        sampler = GpuSampler(interval=1.0)
        sampler.start()
        deadline = time.time() + seconds
        tokens: list[int] = []
        tps: list[float] = []
        lock = threading.Lock()

        def worker():
            while time.time() < deadline:
                try:
                    d = chat(endpoint, model_id, _PROFILE_PROMPT, 256, timeout=120.0,
                             enable_thinking=False, thinking_budget=0)
                except Exception:
                    return
                with lock:
                    tokens.append((d.get("usage") or {}).get("completion_tokens") or 0)
                    v = (d.get("timings") or {}).get("predicted_per_second")
                    if v:
                        tps.append(v)

        t0 = time.time()
        threads = [threading.Thread(target=worker) for _ in range(c)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.time() - t0
        samples = sampler.stop()
        pw = [s["power_w"] for s in samples if s.get("power_w") is not None]
        cl = [s["sclk_mhz"] for s in samples if s.get("sclk_mhz") is not None]
        results.append({
            "concurrency": c, "wall_s": round(wall, 1), "requests": len(tokens),
            "total_tokens": sum(tokens),
            "aggregate_tok_s": round(sum(tokens) / wall, 1) if wall else None,
            "mean_request_tok_s": round(sum(tps) / len(tps), 1) if tps else None,
            "power_w_avg": round(sum(pw) / len(pw), 1) if pw else None,
            "power_w_max": max(pw) if pw else None,
            "sclk_mhz_avg": round(sum(cl) / len(cl)) if cl else None,
            "gpu": compact_series(samples),
        })
    path = RUNS_DIR / f"{run_id}.profile.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_id": run_id, "model_id": model_id, "slices": results}, indent=1))
    return path
