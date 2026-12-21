"""Power management via sysfs: GPU DPM, GPU clocks, CPU governor, CPU boost.

Socket TDP (STAPM/PPT) lives on the bare-metal PVE host and is reached over
SSH via the `pve2-host` alias, which invokes `tdpctl` (ryzenadj wrapper).
"""
from __future__ import annotations

import json
import re
import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger("swapctl.power")

_TDP_SSH_HOST = "pve2-host"
_TDP_SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=4"]
_TDP_KEYS = ("stapm", "fast", "slow", "apu")

_NO_GPU = Path("/nonexistent/amdgpu")


def _igpu_file(name: str) -> Path:
    """A sysfs file of the production iGPU. Never card0 by number: with an eGPU
    attached over OCuLink the discrete card probes first and becomes card0."""
    from . import gpus

    card = gpus.primary()
    return card["dev"] / name if card else _NO_GPU / name


def _GPU_DPM_PATH_f() -> Path:
    return _igpu_file("power_dpm_force_performance_level")


def _GPU_OD_PATH_f() -> Path:
    return _igpu_file("pp_od_clk_voltage")
_CPU_BOOST_PATH = Path("/sys/devices/system/cpu/cpufreq/boost")

DPM_LEVELS = ["auto", "low", "manual", "profile_standard",
              "profile_min_sclk", "profile_min_mclk"]
GOVERNORS = ["performance", "powersave"]


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _write(path: Path, value: str) -> str | None:
    try:
        path.write_text(value)
        return None
    except OSError as exc:
        return str(exc)


def get_gpu_dpm() -> str | None:
    return _read(_GPU_DPM_PATH_f())


def set_gpu_dpm(level: str) -> str | None:
    if level not in DPM_LEVELS:
        return f"invalid level: {level}"
    return _write(_GPU_DPM_PATH_f(), level)


def get_gpu_clocks() -> dict | None:
    text = _read(_GPU_OD_PATH_f())
    if not text:
        return None
    out: dict = {"current_min": None, "current_max": None, "range_min": None, "range_max": None}
    section = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("OD_SCLK"):
            section = "sclk"
        elif line.startswith("OD_RANGE"):
            section = "range"
        elif section == "sclk" and ":" in line:
            idx, mhz = line.split(":", 1)
            mhz_val = int(mhz.strip().replace("Mhz", "").replace("MHz", ""))
            idx = int(idx.strip())
            if idx == 0:
                out["current_min"] = mhz_val
            else:
                out["current_max"] = mhz_val
        elif section == "range" and "SCLK" in line:
            parts = line.split()
            for p in parts:
                p = p.replace("Mhz", "").replace("MHz", "")
                try:
                    val = int(p)
                    if out["range_min"] is None:
                        out["range_min"] = val
                    else:
                        out["range_max"] = val
                except ValueError:
                    continue
    return out


def set_gpu_clocks(min_mhz: int, max_mhz: int) -> str | None:
    clocks = get_gpu_clocks()
    if not clocks:
        return "cannot read current clocks"
    rmin = clocks.get("range_min", 600)
    rmax = clocks.get("range_max", 2900)
    if min_mhz < rmin or min_mhz > rmax:
        return f"min_mhz {min_mhz} out of range [{rmin}-{rmax}]"
    if max_mhz < rmin or max_mhz > rmax:
        return f"max_mhz {max_mhz} out of range [{rmin}-{rmax}]"
    if min_mhz > max_mhz:
        return "min_mhz cannot exceed max_mhz"
    err = _write(_GPU_OD_PATH_f(), f"s 0 {min_mhz}")
    if err:
        return err
    err = _write(_GPU_OD_PATH_f(), f"s 1 {max_mhz}")
    if err:
        return err
    return _write(_GPU_OD_PATH_f(), "c")


def reset_gpu_clocks() -> str | None:
    return _write(_GPU_OD_PATH_f(), "r")


def get_cpu_governor() -> str | None:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return _read(p)


def _cpufreqctl(*args: str) -> dict:
    if not shutil.which("ssh"):
        return {"ok": False, "error": "ssh client not installed"}
    try:
        p = subprocess.run(
            ["ssh", *_TDP_SSH_OPTS, _TDP_SSH_HOST, "cpufreqctl", *args],
            capture_output=True, text=True, timeout=6,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"ssh {_TDP_SSH_HOST} timeout"}
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "error": f"bad json from cpufreqctl: {p.stdout[:120]}"}


def set_cpu_governor(gov: str) -> str | None:
    if gov not in GOVERNORS:
        return f"invalid governor: {gov}"
    result = _cpufreqctl("set-governor", gov)
    return None if result.get("ok") else (result.get("error") or str(result.get("errors") or "cpufreqctl failed"))


def get_cpu_boost() -> bool | None:
    val = _read(_CPU_BOOST_PATH)
    if val is None:
        return None
    return val == "1"


def set_cpu_boost(enabled: bool) -> str | None:
    result = _cpufreqctl("set-boost", "1" if enabled else "0")
    return None if result.get("ok") else (result.get("error") or "cpufreqctl failed")


def set_cpu_max_freq(mhz: int) -> str | None:
    """Set scaling_max_freq across all host cpufreq policies via cpufreqctl SSH.

    LXC AppArmor blocks /sys/devices/system/cpu/cpufreq writes from inside
    the container, so we hop to the bare-metal pve2 host.
    """
    result = _cpufreqctl("set-max-mhz", str(mhz))
    return None if result.get("ok") else (result.get("error") or str(result.get("errors") or "cpufreqctl failed"))


def get_cpu_freq() -> dict | None:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq")
    hw_max_file = p / "amd_pstate_max_freq"
    if not hw_max_file.exists():
        hw_max_file = p / "cpuinfo_max_freq"
    try:
        return {
            "min_mhz": int(_read(p / "scaling_min_freq") or 0) // 1000,
            "max_mhz": int(_read(p / "scaling_max_freq") or 0) // 1000,
            "hw_min_mhz": int(_read(p / "cpuinfo_min_freq") or 0) // 1000,
            "hw_max_mhz": int(_read(hw_max_file) or 0) // 1000,
        }
    except (ValueError, TypeError):
        return None


def _tdpctl(*args: str, timeout: float = 6.0) -> dict:
    if not shutil.which("ssh"):
        return {"available": False, "error": "ssh client not installed"}
    try:
        p = subprocess.run(
            ["ssh", *_TDP_SSH_OPTS, _TDP_SSH_HOST, "tdpctl", *args],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"available": False, "error": f"ssh {_TDP_SSH_HOST} timeout"}
    except OSError as exc:
        return {"available": False, "error": str(exc)}
    if p.returncode != 0 and not p.stdout.strip():
        return {"available": False, "error": (p.stderr or "ssh failed").strip()}
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"available": False, "error": f"bad json from tdpctl: {p.stdout[:120]}"}


def get_socket_tdp() -> dict:
    """Read current STAPM/PPT limits from the pve2 host via tdpctl over SSH."""
    return _tdpctl("get")


def set_socket_tdp(
    stapm_mw: int, fast_mw: int, slow_mw: int, apu_mw: int,
    stapm_time_s: int | None = None,
) -> dict:
    """Apply STAPM/PPT limits on the pve2 host. Values in milliwatts.

    Optional stapm_time_s sets the STAPM filter time constant in seconds.
    Strix Halo doesn't reflect it back in ryzenadj -i, but the SMU
    accepts the write.
    """
    args = ["set", str(stapm_mw), str(fast_mw), str(slow_mw), str(apu_mw)]
    if stapm_time_s is not None:
        args.append(str(int(stapm_time_s)))
    return _tdpctl(*args)


# ------------------------------------------------------------ discrete GPU

# Same whitelist as the iGPU: never "high" (forcing max pstate once burned out a
# mini PC); "auto" is what the card runs at by default. "manual" only unlocks the
# clock masks, and dgpuctl refuses to pin sclk to its top level.
DGPU_DPM_LEVELS = ["auto", "low", "profile_standard", "profile_min_sclk", "profile_min_mclk", "manual"]
DGPU_CLOCK_KINDS = ("sclk", "mclk", "fclk", "socclk")
DGPU_RUNTIME_PM = ("on", "auto")
# dgpuctl runs through ssh, which hands its arguments to a remote shell: every
# argument must match one of these before it leaves.
_PCI_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_PROFILE_RE = re.compile(r"^[A-Z0-9_]{1,32}$")
_MASK_RE = re.compile(r"^(auto|\d{1,2}(,\d{1,2}){0,15})$")


def _dgpuctl(*args: str, timeout: float = 6.0) -> dict:
    """Discrete-card settings live on the bare-metal host: inside the LXC the
    eGPU's sysfs is read-only, and its path changes with the wiring."""
    if not shutil.which("ssh"):
        return {"available": False, "error": "ssh client not installed"}
    try:
        p = subprocess.run(
            ["ssh", *_TDP_SSH_OPTS, _TDP_SSH_HOST, "dgpuctl", *args],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"available": False, "error": f"ssh {_TDP_SSH_HOST} timeout"}
    except OSError as exc:
        return {"available": False, "error": str(exc)}
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"available": False, "error": (p.stderr or p.stdout or "dgpuctl failed").strip()[:200]}


def get_dgpu() -> dict:
    """Settings of the discrete card(s) from the host; {} without a dGPU."""
    from . import gpus

    if not any(not c["integrated"] for c in gpus.cards()):
        return {}
    return _dgpuctl("get")


def _bad_pci(pci: str) -> dict | None:
    return None if _PCI_RE.match(pci or "") else {"ok": False, "error": f"invalid PCI address: {pci!r}"}


def set_dgpu_power_cap(pci: str, watts: int) -> dict:
    return _bad_pci(pci) or _dgpuctl("set-power-cap", pci, str(int(watts)))


def set_dgpu_dpm(pci: str, level: str) -> dict:
    if level not in DGPU_DPM_LEVELS:
        return {"ok": False, "error": f"invalid level: {level}"}
    return _bad_pci(pci) or _dgpuctl("set-dpm", pci, level)


def set_dgpu_profile(pci: str, profile: str) -> dict:
    if not _PROFILE_RE.match(profile or ""):
        return {"ok": False, "error": f"invalid profile: {profile!r}"}
    return _bad_pci(pci) or _dgpuctl("set-profile", pci, profile)


def set_dgpu_clocks(pci: str, kind: str, levels: str) -> dict:
    if kind not in DGPU_CLOCK_KINDS:
        return {"ok": False, "error": f"invalid clock kind: {kind!r}"}
    if not _MASK_RE.match(levels or ""):
        return {"ok": False, "error": f"invalid level list: {levels!r}"}
    return _bad_pci(pci) or _dgpuctl("set-clocks", pci, kind, levels)


def set_dgpu_runtime_pm(pci: str, mode: str) -> dict:
    if mode not in DGPU_RUNTIME_PM:
        return {"ok": False, "error": f"invalid runtime pm: {mode!r}"}
    return _bad_pci(pci) or _dgpuctl("set-runtime-pm", pci, mode)


# OverDrive keys dgpuctl accepts; the values are checked there against the
# card's live OD_RANGE (out of range is refused, not clamped).
DGPU_OD_KEYS = ("sclk_max", "mclk_max", "vddgfx_offset")


def set_dgpu_od(pci: str, values: dict) -> dict:
    """values: any of sclk_max / mclk_max (MHz), vddgfx_offset (mV), as ints."""
    if not values:
        return {"ok": False, "error": "no overdrive setting given"}
    args = []
    for key, v in values.items():
        if key not in DGPU_OD_KEYS:
            return {"ok": False, "error": f"invalid overdrive setting: {key!r}"}
        if isinstance(v, bool) or not isinstance(v, int) or not -100_000 < v < 100_000:
            return {"ok": False, "error": f"invalid {key}: {v!r}"}
        args.append(f"{key}={v}")
    return _bad_pci(pci) or _dgpuctl("set-od", pci, *args)


def reset_dgpu_od(pci: str) -> dict:
    return _bad_pci(pci) or _dgpuctl("reset-od", pci)


# Fan-control keys dgpuctl accepts (the gpu_od/fan_ctrl file names); checked
# there against the card's live OD_RANGE too. fan_curve is [[temp C, speed %], ..].
DGPU_FAN_KEYS = ("acoustic_limit_rpm_threshold", "acoustic_target_rpm_threshold",
                 "fan_target_temperature", "fan_minimum_pwm",
                 "fan_zero_rpm_enable", "fan_zero_rpm_stop_temperature", "fan_curve")


def _small_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and -100_000 < v < 100_000


def set_dgpu_fan(pci: str, values: dict) -> dict:
    """values: any of DGPU_FAN_KEYS as ints; fan_curve as a list of [temp, pct]."""
    if not values:
        return {"ok": False, "error": "no fan setting given"}
    args = []
    for key, v in values.items():
        if key not in DGPU_FAN_KEYS:
            return {"ok": False, "error": f"invalid fan setting: {key!r}"}
        if key == "fan_curve":
            if (not isinstance(v, (list, tuple)) or not 0 < len(v) <= 16
                    or not all(isinstance(pt, (list, tuple)) and len(pt) == 2
                               and all(map(_small_int, pt)) for pt in v)):
                return {"ok": False, "error": f"invalid fan_curve: {v!r}"}
            args.append("fan_curve=" + ",".join(f"{t}:{p}" for t, p in v))
        elif not _small_int(v):
            return {"ok": False, "error": f"invalid {key}: {v!r}"}
        else:
            args.append(f"{key}={v}")
    return _bad_pci(pci) or _dgpuctl("set-fan", pci, *args)


def reset_dgpu_fan(pci: str) -> dict:
    return _bad_pci(pci) or _dgpuctl("reset-fan", pci)


def reset_dgpu(pci: str) -> dict:
    return _bad_pci(pci) or _dgpuctl("reset", pci)


def get_state() -> dict:
    return {
        "dgpu": get_dgpu(),
        "gpu_dpm": get_gpu_dpm(),
        "gpu_clocks": get_gpu_clocks(),
        "cpu_governor": get_cpu_governor(),
        "cpu_boost": get_cpu_boost(),
        "cpu_freq": get_cpu_freq(),
        "socket_tdp": get_socket_tdp(),
    }
