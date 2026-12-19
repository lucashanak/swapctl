"""iGPU vs eGPU selection on a fake sysfs laid out like the real box.

USB4: iGPU probes first (card0), the XTX hot-adds as card1 behind the tunnel.
OCuLink: the XTX sits on a root port and probes first (card0), iGPU is card1.
Both layouts must give the same answers.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app import gpus, power, system

GiB = 1 << 30
IGPU_PATH = "pci0000:00/0000:00:08.1/0000:66:00.0"
XTX_USB4 = "pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:00.0/0000:04:00.0/0000:05:00.0"
XTX_OCU = "pci0000:00/0000:00:02.2/0000:62:00.0/0000:63:00.0/0000:64:00.0"


def _w(p: Path, v) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"{v}\n")


def _link(devroot: Path, rel: str, speeds: dict[str, tuple[str, int, bool]]) -> None:
    node = devroot
    for part in rel.split("/"):
        node = node / part
        node.mkdir(parents=True, exist_ok=True)
        if part in speeds:
            gts, width, removable = speeds[part]
            _w(node / "current_link_speed", f"{gts} GT/s PCIe")
            _w(node / "current_link_width", width)
            if removable:
                _w(node / "removable", "removable")


def _card(drm: Path, devroot: Path, name: str, rel: str, did: str, vram: int, gtt: int,
          busy: int, hw: dict[str, str]) -> Path:
    dev = devroot / rel
    dev.mkdir(parents=True, exist_ok=True)
    for f, v in {"vendor": "0x1002", "device": did, "mem_info_vram_total": vram,
                 "mem_info_vram_used": vram // 4, "mem_info_gtt_total": gtt,
                 "mem_info_gtt_used": gtt // 8, "gpu_busy_percent": busy,
                 "power_dpm_force_performance_level": "auto",
                 "pp_dpm_sclk": "0: 600Mhz\n1: 2900Mhz *"}.items():
        _w(dev / f, v)
    for f, v in hw.items():
        _w(dev / "hwmon" / f"hwmon{did[-1]}" / f, v)
    (drm / name).mkdir(parents=True)
    (drm / name / "device").symlink_to(dev)
    return dev


IGPU_HW = {"name": "amdgpu", "temp1_input": 45000, "power1_input": 30000000,
           "freq1_input": 2900000000}
XTX_HW = {"name": "amdgpu", "temp1_input": 55000, "temp1_label": "edge",
          "temp2_input": 70000, "temp2_label": "junction", "temp3_input": 60000,
          "temp3_label": "mem", "freq1_input": 2500000000, "freq1_label": "sclk",
          "freq2_input": 1250000000, "freq2_label": "mclk", "power1_average": 324000000,
          "power1_cap": 327000000, "power1_cap_max": 350000000, "fan1_input": 1500}


def _box(tmp: Path, layout: str) -> Path:
    drm, devroot = tmp / "drm", tmp / "devices"
    if layout == "usb4":
        _link(devroot, XTX_USB4, {
            "0000:00:01.1": ("2.5", 1, False), "0000:01:00.0": ("2.5", 1, True),
            "0000:02:00.0": ("16.0", 2, True), "0000:03:00.0": ("16.0", 2, True),
            "0000:04:00.0": ("16.0", 16, True), "0000:05:00.0": ("16.0", 16, True)})
        _card(drm, devroot, "card0", IGPU_PATH, "0x1586", 1 * GiB, 124 * GiB, 30, IGPU_HW)
        _card(drm, devroot, "card1", XTX_USB4, "0x744c", 24 * GiB, 124 * GiB, 90, XTX_HW)
    else:
        _link(devroot, XTX_OCU, {
            "0000:00:02.2": ("2.5", 4, False), "0000:62:00.0": ("2.5", 4, False),
            "0000:63:00.0": ("16.0", 16, False), "0000:64:00.0": ("16.0", 16, False)})
        _card(drm, devroot, "card0", XTX_OCU, "0x744c", 24 * GiB, 124 * GiB, 90, XTX_HW)
        _card(drm, devroot, "card1", IGPU_PATH, "0x1586", 1 * GiB, 124 * GiB, 30, IGPU_HW)
    return drm


@pytest.fixture(params=["usb4", "oculink"])
def box(tmp_path, monkeypatch, request):
    drm = _box(tmp_path, request.param)
    monkeypatch.setattr(gpus, "DRM_ROOT", drm)
    return request.param


def test_igpu_found_by_id_whatever_the_card_number(box):
    ig = gpus.igpu()
    assert ig["device_id"] == "0x1586" and ig["pci"] == "0000:66:00.0"
    assert gpus.primary() == ig
    assert [c["integrated"] for c in gpus.cards()].count(False) == 1


def test_memory_pool_is_the_igpu_only(box):
    # GTT 124 GiB + UMA 1 GiB of the iGPU; the XTX's 24 GiB VRAM and its
    # GTT (the same host RAM again) must not be added.
    used, total = system._read_amdgpu_sysfs()
    assert total == (124 + 1) * 1024
    assert used == (124 * 1024) // 8 + 1024 // 4


def test_busy_and_power_paths_follow_the_igpu(box):
    assert system.gpu_busy_percent() == 30
    assert power._GPU_DPM_PATH_f().parent.resolve().name == "0000:66:00.0"
    assert power._GPU_OD_PATH_f().parent.resolve().name == "0000:66:00.0"


def test_dgpu_status(box):
    (d,) = gpus.dgpu_status()
    assert d["name"].startswith("RX 7900 XTX")
    assert d["vram_total_mb"] == 24 * 1024 and d["busy_pct"] == 90
    assert (d["temp_edge"], d["temp_hotspot"], d["temp_mem"]) == (55.0, 70.0, 60.0)
    assert (d["sclk_mhz"], d["mclk_mhz"]) == (2500, 1250)
    assert (d["power_w"], d["power_cap_w"], d["power_cap_max_w"]) == (324.0, 327, 350)
    link = d["link"]
    if box == "usb4":
        # tunnel ports report a fake 2.5 GT/s x1 and must not win
        assert (link["via"], link["gts"], link["width"]) == ("usb4", 16.0, 2)
    else:
        assert (link["via"], link["gts"], link["width"]) == ("pcie", 2.5, 4)


def test_no_dgpu_means_empty_status(tmp_path, monkeypatch):
    drm, devroot = tmp_path / "drm", tmp_path / "devices"
    _card(drm, devroot, "card0", IGPU_PATH, "0x1586", 1 * GiB, 124 * GiB, 5, IGPU_HW)
    monkeypatch.setattr(gpus, "DRM_ROOT", drm)
    assert gpus.dgpu_status() == []
    assert gpus.igpu()["card"] == "card0"
    assert power.get_dgpu() == {}


def test_unknown_big_vram_card_is_discrete(tmp_path, monkeypatch):
    drm, devroot = tmp_path / "drm", tmp_path / "devices"
    _card(drm, devroot, "card0", "pci0000:00/0000:00:03.1/0000:09:00.0", "0x9999",
          16 * GiB, 64 * GiB, 0, {"name": "amdgpu"})
    monkeypatch.setattr(gpus, "DRM_ROOT", drm)
    (c,) = gpus.cards()
    assert c["integrated"] is False
    assert gpus.igpu() is None and gpus.primary()["card"] == "card0"
