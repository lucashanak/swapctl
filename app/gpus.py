"""Which amdgpu card is which, and what a discrete card is doing.

With an eGPU attached, card numbers and PCI addresses change with the wiring
(USB4 vs OCuLink probe in a different order), so nothing here may assume
card0 is the iGPU. Cards are told apart by PCI device ID, with a VRAM-size
fallback for APUs not in the list: the integrated GPU serves the production
models from the GTT pool; discrete cards are monitored separately.
"""
from __future__ import annotations

import re
from pathlib import Path

DRM_ROOT = Path("/sys/class/drm")

# PCI device IDs of AMD APU graphics (integrated, weights live in GTT).
_APU_IDS = {
    "0x1586",  # Strix Halo (Radeon 8050S/8060S)
    "0x150e",  # Strix Point (890M/880M)
    "0x15bf", "0x15c8",  # Phoenix / Hawk Point
    "0x1681",  # Rembrandt
    "0x164e",  # Raphael iGPU
    "0x1900", "0x1114",  # Krackan, Phoenix2
}
# Friendly names for discrete cards we know; anything else shows its ID.
_DGPU_NAMES = {
    "0x744c": "RX 7900 XTX/XT",
    "0x7448": "Radeon PRO W7900",
    "0x747e": "RX 7800 XT",
    "0x73bf": "RX 6900/6800 XT",
    "0x7550": "RX 9070 XT",
}
_APU_VRAM_MAX = 8 << 30  # a carve-out larger than this is a real VRAM card


def _read(p: Path) -> str | None:
    try:
        return p.read_text().strip()
    except OSError:
        return None


def _read_int(p: Path) -> int | None:
    v = _read(p)
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def cards(root: Path | None = None) -> list[dict]:
    """Every amdgpu card: {card, dev, pci, device_id, integrated, hwmon}."""
    root = root or DRM_ROOT
    out = []
    if not root.exists():
        return out
    for card in sorted(root.glob("card*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        dev = card / "device"
        if _read(dev / "vendor") != "0x1002" or not (dev / "mem_info_vram_total").exists():
            continue
        did = _read(dev / "device") or ""
        vram = _read_int(dev / "mem_info_vram_total") or 0
        integrated = did in _APU_IDS or (did not in _DGPU_NAMES and vram <= _APU_VRAM_MAX)
        hw = sorted((dev / "hwmon").glob("hwmon*")) if (dev / "hwmon").exists() else []
        try:
            pci = dev.resolve().name
        except OSError:
            pci = ""
        out.append({"card": card.name, "dev": dev, "pci": pci, "device_id": did,
                    "integrated": integrated, "hwmon": hw[0] if hw else None})
    return out


def igpu(root: Path | None = None) -> dict | None:
    """The integrated GPU; None when there is none (a dGPU-only host)."""
    return next((c for c in cards(root) if c["integrated"]), None)


def primary(root: Path | None = None) -> dict | None:
    """The card production runs on: the iGPU, else the first card."""
    cs = cards(root)
    return next((c for c in cs if c["integrated"]), cs[0] if cs else None)


_SPEED_RE = re.compile(r"([\d.]+)\s*GT/s")
# usable GB/s per lane after encoding: Gen1/2 8b/10b, Gen3+ 128b/130b
_LANE_GBPS = {2.5: 0.25, 5.0: 0.5, 8.0: 0.985, 16.0: 1.969, 32.0: 3.938}


def _link_chain(dev: Path) -> list[dict]:
    """PCIe links from the device up to the root port, each {pci, gts, width, removable}."""
    out = []
    try:
        real = dev.resolve()
    except OSError:
        return out
    node = real
    while node.name and re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.\d", node.name):
        m = _SPEED_RE.search(_read(node / "current_link_speed") or "")
        w = _read_int(node / "current_link_width")
        if m and w:
            out.append({"pci": node.name, "gts": float(m.group(1)), "width": w,
                        "removable": _read(node / "removable") == "removable"})
        node = node.parent
    return out


def bottleneck_link(dev: Path) -> dict | None:
    """The slowest real link between the card and the CPU, plus how it is attached.

    Behind USB4/Thunderbolt the tunnel's virtual PCIe ports report a fixed
    2.5 GT/s x1 that says nothing about the real rate, so those are skipped and
    the link is marked via=usb4 (the dock controller's own link is then the
    figure that matters).
    """
    chain = _link_chain(dev)
    tunnel = any(ln["removable"] for ln in chain)
    best = None
    for ln in chain:
        if tunnel and ln["gts"] == 2.5 and ln["width"] == 1:
            continue
        gbs = _LANE_GBPS.get(ln["gts"], ln["gts"] / 8) * ln["width"]
        if best is None or gbs < best["gb_s"]:
            best = {"pci": ln["pci"], "gts": ln["gts"], "width": ln["width"], "gb_s": round(gbs, 2)}
    if best is not None:
        best["via"] = "usb4" if tunnel else "pcie"
    return best


def _hwmon_labeled(hw: Path, kind: str) -> dict[str, int]:
    """{label: raw value} for temp*/freq* inputs of an hwmon dir."""
    out = {}
    for f in sorted(hw.glob(f"{kind}*_input")):
        n = f.name[len(kind):-len("_input")]
        label = _read(hw / f"{kind}{n}_label") or f"{kind}{n}"
        v = _read_int(f)
        if v is not None:
            out[label] = v
    return out


def dgpu_status(root: Path | None = None) -> list[dict]:
    """Live state of every discrete card, for the dashboard. Read-only sysfs."""
    res = []
    for c in cards(root):
        if c["integrated"]:
            continue
        dev = c["dev"]
        mb = 1 << 20
        s: dict = {
            "card": c["card"], "pci": c["pci"], "device_id": c["device_id"],
            "name": _DGPU_NAMES.get(c["device_id"], f"AMD {c['device_id']}"),
            "vram_used_mb": (_read_int(dev / "mem_info_vram_used") or 0) // mb,
            "vram_total_mb": (_read_int(dev / "mem_info_vram_total") or 0) // mb,
            "busy_pct": _read_int(dev / "gpu_busy_percent"),
            "dpm": _read(dev / "power_dpm_force_performance_level"),
            "link": bottleneck_link(dev),
        }
        hw = c["hwmon"]
        if hw:
            temps = _hwmon_labeled(hw, "temp")
            s["temp_edge"] = round(temps["edge"] / 1000, 1) if "edge" in temps else None
            s["temp_hotspot"] = round(temps["junction"] / 1000, 1) if "junction" in temps else None
            s["temp_mem"] = round(temps["mem"] / 1000, 1) if "mem" in temps else None
            freqs = _hwmon_labeled(hw, "freq")
            s["sclk_mhz"] = freqs["sclk"] // 1_000_000 if "sclk" in freqs else None
            s["mclk_mhz"] = freqs["mclk"] // 1_000_000 if "mclk" in freqs else None
            pw = _read_int(hw / "power1_average") or _read_int(hw / "power1_input")
            s["power_w"] = round(pw / 1e6, 1) if pw is not None else None
            cap = _read_int(hw / "power1_cap")
            s["power_cap_w"] = round(cap / 1e6) if cap else None
            cmax = _read_int(hw / "power1_cap_max")
            s["power_cap_max_w"] = round(cmax / 1e6) if cmax else None
            s["fan_rpm"] = _read_int(hw / "fan1_input")
        res.append(s)
    return res
