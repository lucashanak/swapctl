"""host/dgpuctl against a fake sysfs, and swapctl's argument checks before ssh."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
from pathlib import Path

import pytest

from app import power

_SRC = Path(__file__).resolve().parent.parent / "host" / "dgpuctl"
PCI = "0000:05:00.0"
PROFILES = """PROFILE_INDEX(NAME) CLOCK_TYPE(NAME) FPS
 0 BOOTUP_DEFAULT*:
                    0(       GFXCLK)       0       1
 5        COMPUTE :
                    0(       GFXCLK)       0       2
 6         CUSTOM :
                    0(       GFXCLK)       0       0
"""


def _load():
    loader = importlib.machinery.SourceFileLoader("dgpuctl_mod", str(_SRC))
    spec = importlib.util.spec_from_loader("dgpuctl_mod", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@pytest.fixture()
def ctl(tmp_path, monkeypatch):
    mod = _load()
    dev = tmp_path / "pci" / PCI
    hw = dev / "hwmon" / "hwmon3"
    hw.mkdir(parents=True)
    (dev / "drm").mkdir()
    (dev / "power").mkdir()
    files = {
        "vendor": "0x1002", "device": "0x744c", "unique_id": "a3588802edbbabbe",
        "mem_info_vram_total": str(24 << 30), "power_dpm_force_performance_level": "auto",
        "pp_power_profile_mode": PROFILES,
        "pp_dpm_sclk": "S: 0Mhz *\n1: 500Mhz \n2: 2482Mhz \n",
        "pp_dpm_mclk": "0: 96Mhz *\n1: 456Mhz \n2: 772Mhz \n3: 1249Mhz \n",
        "power/control": "on", "power/runtime_status": "active",
    }
    for name, text in files.items():
        (dev / name).write_text(text)
    for name, val in {"power1_cap": 327, "power1_cap_min": 294, "power1_cap_max": 350,
                      "power1_cap_default": 327}.items():
        (hw / name).write_text(str(val * 1_000_000))
    (hw / "pwm1_enable").write_text("2")
    monkeypatch.setattr(mod, "PCI", tmp_path / "pci")
    monkeypatch.setattr(mod, "STATE", tmp_path / "dgpuctl.json")
    monkeypatch.setattr(mod.fcntl, "flock", lambda *a: None)
    monkeypatch.setattr("builtins.open", _open_redirect(tmp_path))
    return mod, dev, hw


def _open_redirect(tmp_path):
    real = open

    def fake(path, *a, **kw):
        if str(path) == "/run/dgpuctl.lock":
            path = tmp_path / "lock"
        return real(path, *a, **kw)
    return fake


def run(mod, capsys, *args):
    rc = mod.main(["dgpuctl", *args])
    return rc, json.loads(capsys.readouterr().out)


def test_parse_levels_renumbers_fine_grained_sclk(ctl):
    mod, dev, _ = ctl
    assert mod.parse_levels((dev / "pp_dpm_sclk").read_text()) == [
        {"idx": 0, "mhz": 500, "active": False}, {"idx": 1, "mhz": 2482, "active": False}]
    assert [lv["idx"] for lv in mod.parse_levels((dev / "pp_dpm_mclk").read_text())] == [0, 1, 2, 3]


def test_get(ctl, capsys):
    mod, _, _ = ctl
    rc, out = run(mod, capsys, "get")
    c = out["cards"][0]
    assert rc == 0 and c["profile"] == "BOOTUP_DEFAULT" and c["profiles"] == ["BOOTUP_DEFAULT", "COMPUTE"]
    assert c["power_cap_w"] == 327 and c["fan_mode"] == "auto" and not c["overdrive"]
    assert set(c["clocks"]) == {"sclk", "mclk"}


def test_refusals(ctl, capsys):
    mod, dev, _ = ctl
    assert run(mod, capsys, "set-dpm", PCI, "high")[0] == 1
    assert run(mod, capsys, "set-profile", PCI, "CUSTOM")[0] == 1
    assert run(mod, capsys, "set-clocks", PCI, "sclk", "1")[0] == 1  # top-only sclk
    assert run(mod, capsys, "set-clocks", PCI, "mclk", "9")[0] == 1
    assert run(mod, capsys, "set-power-cap", PCI, "999")[0] == 1
    assert (dev / "power_dpm_force_performance_level").read_text() == "auto"
    assert not mod.STATE.exists()


def test_set_saves_and_apply_restores(ctl, capsys):
    mod, dev, hw = ctl
    assert run(mod, capsys, "set-profile", PCI, "COMPUTE")[0] == 0
    assert (dev / "pp_power_profile_mode").read_text() == "5"
    (dev / "pp_power_profile_mode").write_text(PROFILES)
    assert run(mod, capsys, "set-clocks", PCI, "mclk", "2,3")[0] == 0
    assert (dev / "power_dpm_force_performance_level").read_text() == "manual"
    assert (dev / "pp_dpm_mclk").read_text() == "2 3"
    assert run(mod, capsys, "set-power-cap", PCI, "300")[0] == 0
    saved = json.loads(mod.STATE.read_text())["a3588802edbbabbe"]
    assert saved == {"profile": "COMPUTE", "clocks": {"mclk": [2, 3]}, "power_cap_w": 300}
    # the card re-attaches with defaults
    (dev / "power_dpm_force_performance_level").write_text("auto")
    (dev / "pp_dpm_mclk").write_text("0: 96Mhz *\n1: 456Mhz \n2: 772Mhz \n3: 1249Mhz \n")
    (hw / "power1_cap").write_text(str(327_000_000))
    rc, out = run(mod, capsys, "apply")
    assert rc == 0 and out["applied"] == {PCI: []}
    assert (dev / "power_dpm_force_performance_level").read_text() == "manual"
    assert (dev / "pp_dpm_mclk").read_text() == "2 3"
    assert (hw / "power1_cap").read_text() == str(300_000_000)


def test_clock_auto_and_reset_forget(ctl, capsys):
    mod, dev, _ = ctl
    run(mod, capsys, "set-clocks", PCI, "mclk", "3")
    (dev / "pp_dpm_mclk").write_text("0: 96Mhz \n1: 456Mhz \n2: 772Mhz \n3: 1249Mhz *\n")
    assert run(mod, capsys, "set-clocks", PCI, "mclk", "auto")[0] == 0
    assert (dev / "power_dpm_force_performance_level").read_text() == "auto"
    assert json.loads(mod.STATE.read_text()) == {}
    run(mod, capsys, "set-runtime-pm", PCI, "auto")
    assert (dev / "power" / "control").read_text() == "auto"
    assert run(mod, capsys, "reset", PCI)[0] == 0
    assert (dev / "power" / "control").read_text() == "on"
    assert json.loads(mod.STATE.read_text()) == {}


@pytest.mark.parametrize("call", [
    lambda: power.set_dgpu_power_cap("0000:05:00.0; reboot", 300),
    lambda: power.set_dgpu_dpm("$(id)", "auto"),
    lambda: power.set_dgpu_profile(PCI, "COMPUTE; reboot"),
    lambda: power.set_dgpu_clocks(PCI, "mclk", "1 2;id"),
    lambda: power.set_dgpu_clocks(PCI, "vclk", "1"),
    lambda: power.set_dgpu_runtime_pm(PCI, "off"),
    lambda: power.reset_dgpu("../../x"),
])
def test_swapctl_never_sends_unchecked_args(monkeypatch, call):
    sent = []
    monkeypatch.setattr(power, "_dgpuctl", lambda *a, **k: sent.append(a) or {"ok": True})
    assert call()["ok"] is False and sent == []


def test_swapctl_sends_checked_args(monkeypatch):
    sent = []
    monkeypatch.setattr(power, "_dgpuctl", lambda *a, **k: sent.append(a) or {"ok": True})
    assert power.set_dgpu_clocks(PCI, "mclk", "2,3")["ok"]
    assert power.set_dgpu_profile(PCI, "COMPUTE")["ok"]
    assert sent == [("set-clocks", PCI, "mclk", "2,3"), ("set-profile", PCI, "COMPUTE")]
