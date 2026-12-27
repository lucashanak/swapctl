"""Runtime configuration for swapctl."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_path(name: str, default: str) -> Path:
    return Path(_env(name, default))


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        return


_load_env_file(Path("/etc/swapctl.env"))


def _load_or_create_secret(path: Path) -> str:
    try:
        if path.exists():
            return path.read_text().strip()
    except OSError:
        pass
    import secrets as _secrets
    value = _secrets.token_hex(32)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value + "\n")
        path.chmod(0o600)
    except OSError:
        return value
    return value


def _resolve_secret_key() -> str:
    explicit = _env("SWAPCTL_SECRET_KEY", "")
    if explicit:
        return explicit
    return _load_or_create_secret(Path("/var/lib/swapctl/.secret"))


@dataclass(frozen=True)
class Settings:
    models_dir: Path = field(default_factory=lambda: _env_path("SWAPCTL_MODELS_DIR", "/models"))
    swap_config_path: Path = field(default_factory=lambda: _env_path("SWAPCTL_CONFIG_PATH", "/etc/llama-swap/config.yaml"))
    registry_path: Path = field(default_factory=lambda: _env_path("SWAPCTL_REGISTRY_PATH", "/var/lib/swapctl/registry.json"))
    swap_service: str = field(default_factory=lambda: _env("SWAPCTL_SERVICE", "llama-swap"))
    # llama-swap started with -watch-config reloads the config itself; restarting it would drop running models.
    swap_watch_config: bool = field(
        default_factory=lambda: _env("SWAPCTL_SWAP_WATCH_CONFIG", "0") not in ("0", "", "false", "False"))
    swap_endpoint: str = field(default_factory=lambda: _env("SWAPCTL_ENDPOINT", "http://127.0.0.1:8080"))
    # A second llama-swap for models on a discrete card (eGPU), with its own
    # config, endpoint and unit; the main one reaches it as a peer. Editing its
    # config reloads only that instance, never the iGPU fleet. When the file
    # does not exist there is no second instance and everything uses the main one.
    swap_xtx_config_path: Path = field(default_factory=lambda: _env_path("SWAPCTL_XTX_CONFIG_PATH", "/etc/llama-swap/xtx.yaml"))
    swap_xtx_endpoint: str = field(default_factory=lambda: _env("SWAPCTL_XTX_ENDPOINT", "http://127.0.0.1:8081"))
    swap_xtx_service: str = field(default_factory=lambda: _env("SWAPCTL_XTX_SERVICE", "llama-swap-xtx"))
    port_base: int = field(default_factory=lambda: _env_int("SWAPCTL_PORT_BASE", 9100))
    ctx_default: int = field(default_factory=lambda: _env_int("SWAPCTL_CTX_DEFAULT", 65536))
    # Questions per intelligence request. 1 disables batching. Only questions with a
    # short canonical answer are grouped; the rest still go one at a time.
    iq_batch_size: int = field(default_factory=lambda: _env_int("SWAPCTL_IQ_BATCH_SIZE", 1))
    # Cap on the total size of /var/lib/swapctl/runs (bytes); 0 = keep everything.
    run_log_max_bytes: int = field(default_factory=lambda: _env_int("SWAPCTL_RUNLOG_MAX_BYTES", 0))
    # Include the "sanity" tier — questions every model in the fleet answers
    # correctly, so they cost time without affecting any ranking. Off by default;
    # worth running occasionally to catch a regression in basic ability.
    iq_include_sanity: bool = field(
        default_factory=lambda: _env("SWAPCTL_IQ_INCLUDE_SANITY", "0") not in ("0", "", "false", "False"))
    # LIVE co-residency budget in GiB: sum of (weights + KV reserve) across
    # co-resident models must stay under this. Sized to leave host headroom
    # under the 112 GiB amdgpu GTT cap / 124 GiB RAM (guard #5 is the backstop).
    gpu_budget_gb: int = field(default_factory=lambda: _env_int("SWAPCTL_GPU_BUDGET_GB", 85))
    bind_host: str = field(default_factory=lambda: _env("SWAPCTL_BIND_HOST", "0.0.0.0"))
    bind_port: int = field(default_factory=lambda: _env_int("SWAPCTL_BIND_PORT", 8090))
    password: str = field(default_factory=lambda: _env("SWAPCTL_PASSWORD", ""))
    secret_key: str = field(default_factory=_resolve_secret_key)
    session_hours: int = field(default_factory=lambda: _env_int("SWAPCTL_SESSION_HOURS", 720))
    cookie_secure: bool = field(default_factory=lambda: _env("SWAPCTL_COOKIE_SECURE", "1") not in ("0", "false", "False", ""))
    root_path: str = field(default_factory=lambda: _env("SWAPCTL_ROOT_PATH", "").rstrip("/"))
    # Origins allowed to send state-changing requests. The request's own host
    # always counts; this covers setups where a proxy rewrites Host.
    allowed_origins: str = field(default_factory=lambda: _env("SWAPCTL_ALLOWED_ORIGINS", ""))
    public_base: str = field(default_factory=lambda: _env("SWAPCTL_PUBLIC_BASE", "https://ai.hanaktech.org").rstrip("/"))
    llm_public_prefix: str = field(default_factory=lambda: "/" + _env("SWAPCTL_LLM_PUBLIC_PREFIX", "llm").strip("/"))
    image_endpoint: str = field(default_factory=lambda: _env("SWAPCTL_IMAGE_ENDPOINT", "http://127.0.0.1:8190").rstrip("/"))
    image_public_prefix: str = field(default_factory=lambda: "/" + _env("SWAPCTL_IMAGE_PUBLIC_PREFIX", "image").strip("/"))
    # halogen-flash-server serves the NPU models (decisions, embeddings) on its own
    # port: llama-swap routes by model name and does not know them. npu_endpoint is
    # what swapctl probes; npu_lan_base is what the docs tell clients to call.
    npu_endpoint: str = field(default_factory=lambda: _env("SWAPCTL_NPU_ENDPOINT", "http://127.0.0.1:9135").rstrip("/"))
    npu_lan_base: str = field(default_factory=lambda: _env("SWAPCTL_NPU_LAN_BASE", "http://192.168.1.94:9135").rstrip("/"))
    # Small ZFS records for files read row by row at decode time (see zfs_records).
    # The host is an ssh target that can run `zfs` on the dataset mounted at
    # models_dir; empty disables the rewrite.
    zfs_rewrite_host: str = field(default_factory=lambda: _env("SWAPCTL_ZFS_REWRITE_HOST", ""))
    zfs_dataset: str = field(default_factory=lambda: _env("SWAPCTL_ZFS_DATASET", ""))
    zfs_small_recordsize: str = field(default_factory=lambda: _env("SWAPCTL_ZFS_SMALL_RECORDSIZE", "16K"))
    # Speed test coordination with other GPU tooling on the same host (flock(1)
    # compatible). The GPU lock is held exclusively for the whole run and the
    # build lock shared, so a run never overlaps another measurement window or a
    # build. Empty = no locking.
    # An integrated-GPU model above this size never loads while a test runs on the discrete card.
    test_share_max_gb: float = field(default_factory=lambda: float(_env("SWAPCTL_TEST_SHARE_MAX_GB", "70")))
    auto_port: int = field(default_factory=lambda: int(_env("SWAPCTL_AUTO_PORT", "8085")))
    speed_gpu_lock: str = field(default_factory=lambda: _env("SWAPCTL_SPEED_GPU_LOCK", ""))
    speed_build_lock: str = field(default_factory=lambda: _env("SWAPCTL_SPEED_BUILD_LOCK", ""))
    speed_lock_timeout_s: int = field(default_factory=lambda: _env_int("SWAPCTL_SPEED_LOCK_TIMEOUT", 14400))
    # Colon-separated directories with <case>.txt prompt files (and optionally a
    # manifest.json of token counts) that replace the built-in speed-test prompts.
    speed_prompt_dirs: str = field(default_factory=lambda: _env("SWAPCTL_SPEED_PROMPT_DIRS", ""))


_DL_SPEED_FILE = Path("/var/lib/swapctl/dl_speed_limit")


def get_dl_speed_limit() -> int:
    """Return download speed limit in MB/s. 0 = unlimited."""
    try:
        val = _DL_SPEED_FILE.read_text().strip()
        return max(0, int(val))
    except (OSError, ValueError):
        return 0


def set_dl_speed_limit(mb_per_sec: int) -> None:
    """Set download speed limit in MB/s. 0 = unlimited."""
    _DL_SPEED_FILE.parent.mkdir(parents=True, exist_ok=True)
    _DL_SPEED_FILE.write_text(str(max(0, int(mb_per_sec))) + "\n")


_BACKEND_FILE = Path("/var/lib/swapctl/llama_backend")
_VALID_BACKENDS = ("hip", "vulkan", "rock")
_BACKEND_BINARIES = {
    "hip": "/usr/local/bin/llama-server-hip",
    "vulkan": "/usr/local/bin/llama-server-vulkan",
    "rock": "/usr/local/bin/llama-server-rock",
}


def get_llama_backend() -> str:
    try:
        val = _BACKEND_FILE.read_text().strip()
        if val in _VALID_BACKENDS:
            return val
    except OSError:
        pass
    return _env("SWAPCTL_LLAMA_BACKEND", "vulkan")


def set_llama_backend(backend: str) -> None:
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"invalid backend: {backend!r}, must be one of {_VALID_BACKENDS}")
    _BACKEND_FILE.parent.mkdir(parents=True, exist_ok=True)
    _BACKEND_FILE.write_text(backend + "\n")


def llama_server_binary(backend_id: str | None = None) -> str:
    """Return the binary path for a backend.

    If backend_id is None, uses the currently configured default backend.
    Looks up the registry first so custom backends (e.g. vulkan-mtp) are resolved.
    Falls back to _BACKEND_BINARIES for the three built-in ids.
    """
    bid = backend_id if backend_id is not None else get_llama_backend()
    # Try registry lookup for non-standard backends
    if bid not in _BACKEND_BINARIES:
        try:
            from .backends_registry import BackendsRegistry
            b = BackendsRegistry().get(bid)
            if b is not None:
                return b.binary_path
        except Exception:
            pass
    return _BACKEND_BINARIES.get(bid, _BACKEND_BINARIES[get_llama_backend()])


_PARALLEL_FILE = Path("/var/lib/swapctl/parallel_slots")


def get_parallel_slots() -> int:
    """Return number of parallel slots per model (continuous batching)."""
    try:
        val = _PARALLEL_FILE.read_text().strip()
        return max(1, min(8, int(val)))
    except (OSError, ValueError):
        return 2


def set_parallel_slots(n: int) -> None:
    _PARALLEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    _PARALLEL_FILE.write_text(str(max(1, min(8, int(n)))) + "\n")


_IQ_PARALLEL_FILE = Path("/var/lib/swapctl/iq_parallel")


def get_iq_parallel() -> bool:
    """If True, IQ test sends questions concurrently (workers = parallel_slots)."""
    try:
        return _IQ_PARALLEL_FILE.read_text().strip() == "1"
    except OSError:
        return False



def get_iq_batch_size() -> int:
    """Questions per intelligence request (1 = one at a time)."""
    return max(1, int(settings.iq_batch_size))


def get_iq_include_sanity() -> bool:
    """Whether to ask the always-passed tier as well as the discriminating one."""
    return bool(settings.iq_include_sanity)


def set_iq_parallel(enabled: bool) -> None:
    _IQ_PARALLEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    _IQ_PARALLEL_FILE.write_text("1" if enabled else "0")


_JUDGE_MODEL_FILE = Path("/var/lib/swapctl/judge_model")


# The judge grades a failed answer against the expected one, so what it needs
# is strict instruction-following, not the highest overall score: it has to
# answer in the demanded shape every time. qwen3.8-27b is at 100 on that axis;
# since 2026-09-29 it is served by gufo (the llama.cpp copy was deleted). A
# deleted default no longer breaks the suite silently: tester.resolve_judge
# falls through to a servable candidate and the result records which one.
DEFAULT_JUDGE_MODEL = "gufo-qwen3.8-27b"


def get_judge_model() -> str:
    """Return model_id used by IQ test LLM judge for failed-answer review."""
    try:
        val = _JUDGE_MODEL_FILE.read_text().strip()
        if val:
            return val
    except OSError:
        pass
    return DEFAULT_JUDGE_MODEL


# Used when the model being tested is itself the judge. Grading is a
# single-shot PASS/FAIL classification, so flash-next's weak spot (multi-turn
# tool loops) does not apply. It was the llama.cpp copy (qwen3.8-flash-next)
# until 2026-10-08, then halogen-flash-next until that was deleted on
# 2026-12-19; the gufo build serves the same model (IQ 97.3).
FALLBACK_JUDGE_MODEL = "gufo-flash-next"


def judge_model_for(under_test: str | None) -> str:
    """Judge for a run, never the model being graded.

    A model that judges its own failed answers reviews its own work: it is
    asked whether a response it just produced deserves to pass. That is the
    one comparison in the suite where the grader has a stake in the verdict,
    and it lands on whichever model is good enough to have been made judge —
    exactly the top of the ranking, where the margins are smallest.
    """
    judge = get_judge_model()
    if under_test and under_test == judge:
        return FALLBACK_JUDGE_MODEL if FALLBACK_JUDGE_MODEL != judge else DEFAULT_JUDGE_MODEL
    return judge


def set_judge_model(model_id: str) -> None:
    _JUDGE_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    _JUDGE_MODEL_FILE.write_text(model_id.strip() + "\n")


settings = Settings()

__all__ = ["Settings", "settings"]
