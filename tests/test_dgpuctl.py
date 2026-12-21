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


# ------------------------------------------------------------ OverDrive

OD_TEXT = """OD_SCLK:
0: 500Mhz
1: 2895Mhz
OD_MCLK:
0: 97Mhz
1: 1250MHz
OD_RANGE:
SCLK:     500Mhz       5000Mhz
MCLK:      97Mhz       1500Mhz
VDDGFX_OFFSET:    -450mv          0mv
OD_VDDGFX_OFFSET:
0mV
"""


@pytest.fixture()
def od(ctl, monkeypatch):
    """A fake pp_od_clk_voltage that keeps its text; every write is recorded
    instead of reaching the file, like the kernel's command interface."""
    mod, dev, hw = ctl
    (dev / mod.OD_FILE).write_text(OD_TEXT)
    sent, real = [], mod.write

    def rec(p, v):
        if p.name == mod.OD_FILE:
            sent.append(v)
            return None
        return real(p, v)
    monkeypatch.setattr(mod, "write", rec)
    return mod, dev, hw, sent


def test_parse_od_real_7900xtx():
    mod = _load()
    assert mod.parse_od(OD_TEXT) == {
        "sclk_min": 500, "sclk_max": 2895, "mclk_min": 97, "mclk_max": 1250, "vddgfx_offset": 0,
        "range": {"sclk_max": [500, 5000], "mclk_max": [97, 1500], "vddgfx_offset": [-450, 0]}}
    # an APU's table: sclk only, no voltage offset
    igpu = mod.parse_od("OD_SCLK:\n0:        600Mhz\n1:       2900Mhz\nOD_RANGE:\nSCLK:     600Mhz       2900Mhz\n")
    assert igpu == {"sclk_min": 600, "sclk_max": 2900, "range": {"sclk_max": [600, 2900]}}


def test_get_reports_od(od, capsys):
    mod, _, _, _ = od
    c = run(mod, capsys, "get")[1]["cards"][0]
    assert c["overdrive"] and c["od"]["vddgfx_offset"] == 0 and c["od"]["range"]["mclk_max"] == [97, 1500]


@pytest.mark.parametrize("args", [
    ["sclk_max=5001"], ["mclk_max=1501"], ["vddgfx_offset=-451"], ["vddgfx_offset=10"],
    ["sclk_max=499"], ["mclk_max=96"], ["fclk_max=2000"], ["sclk_max=2.8e3"], ["sclk_max"],
    ["sclk_max=2800", "sclk_max=2900"], ["mclk_max=1300", "vddgfx_offset=-500"],
])
def test_od_out_of_range_refused_nothing_written(od, capsys, args):
    mod, _, _, sent = od
    rc, out = run(mod, capsys, "set-od", PCI, *args)
    assert rc == 1 and not out["ok"] and sent == [] and not mod.STATE.exists()


def test_od_below_current_min_refused(od, capsys):
    mod, dev, _, sent = od
    (dev / mod.OD_FILE).write_text(OD_TEXT.replace("0: 97Mhz", "0: 800Mhz"))
    assert run(mod, capsys, "set-od", PCI, "mclk_max=700")[0] == 1 and sent == []


def test_od_set_saves_and_apply_restores(od, capsys):
    mod, _, _, sent = od
    rc, out = run(mod, capsys, "set-od", PCI, "vddgfx_offset=-80", "mclk_max=1300")
    assert rc == 0 and out["ok"]
    assert sent == ["m 1 1300\n", "vo -80\n", "c\n"]
    rc, _ = run(mod, capsys, "set-od", PCI, "sclk_max=2800")
    assert rc == 0 and sent[3:] == ["s 1 2800\n", "c\n"]
    saved = json.loads(mod.STATE.read_text())["a3588802edbbabbe"]
    assert saved == {"od": {"vddgfx_offset": -80, "mclk_max": 1300, "sclk_max": 2800}}
    sent.clear()
    rc, out = run(mod, capsys, "apply")
    assert rc == 0 and out["applied"] == {PCI: []}
    assert sent == ["s 1 2800\n", "m 1 1300\n", "vo -80\n", "c\n"]


def test_od_apply_refuses_saved_value_now_out_of_range(od, capsys):
    mod, dev, _, sent = od
    mod.STATE.write_text(json.dumps({"a3588802edbbabbe": {"od": {"vddgfx_offset": -600}}}))
    rc, out = run(mod, capsys, "apply")
    assert rc == 1 and "outside" in out["applied"][PCI][0] and sent == []


def test_od_failed_write_restages_current_values(od, capsys, monkeypatch):
    mod, _, _, sent = od
    rec = mod.write

    def failing(p, v):
        if v.startswith("m "):
            sent.append(v)
            return "pp_od_clk_voltage: [Errno 22] Invalid argument"
        return rec(p, v)
    monkeypatch.setattr(mod, "write", failing)
    rc, out = run(mod, capsys, "set-od", PCI, "vddgfx_offset=-50", "mclk_max=1400")
    assert rc == 1 and "Invalid argument" in out["error"]
    # mclk is staged first and fails: both are staged back, nothing committed
    assert sent == ["m 1 1400\n", "m 1 1250\n", "vo 0\n"]
    assert not mod.STATE.exists()


def test_od_reset(od, capsys):
    mod, _, _, sent = od
    run(mod, capsys, "set-od", PCI, "vddgfx_offset=-50")
    run(mod, capsys, "set-profile", PCI, "COMPUTE")
    sent.clear()
    assert run(mod, capsys, "reset-od", PCI)[0] == 0
    assert sent == ["r\n", "c\n"]
    assert json.loads(mod.STATE.read_text()) == {"a3588802edbbabbe": {"profile": "COMPUTE"}}


def test_od_without_overdrive(ctl, capsys):
    mod, _, _ = ctl
    assert run(mod, capsys, "set-od", PCI, "vddgfx_offset=-50")[0] == 1
    assert run(mod, capsys, "reset-od", PCI)[0] == 1


@pytest.mark.parametrize("values", [
    {}, {"sclk_max; reboot": 1}, {"vddgfx_offset": "-50; id"}, {"vddgfx_offset": True},
    {"mclk_max": 1.5}, {"sclk_max": 10**9},
])
def test_swapctl_od_never_sends_unchecked_args(monkeypatch, values):
    sent = []
    monkeypatch.setattr(power, "_dgpuctl", lambda *a, **k: sent.append(a) or {"ok": True})
    assert power.set_dgpu_od(PCI, values)["ok"] is False and sent == []
    assert power.reset_dgpu_od("$(id)")["ok"] is False and sent == []


def test_swapctl_od_sends_checked_args(monkeypatch):
    sent = []
    monkeypatch.setattr(power, "_dgpuctl", lambda *a, **k: sent.append(a) or {"ok": True})
    assert power.set_dgpu_od(PCI, {"sclk_max": 2800, "vddgfx_offset": -50})["ok"]
    assert power.reset_dgpu_od(PCI)["ok"]
    assert sent == [("set-od", PCI, "sclk_max=2800", "vddgfx_offset=-50"), ("reset-od", PCI)]


@pytest.fixture()
def authed_client(monkeypatch):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    import app.main as main_mod
    import app.routers.auth as auth_mod
    from app.config import settings

    patched = replace(settings, password="test-pw")
    monkeypatch.setattr(main_mod, "settings", patched)
    monkeypatch.setattr(auth_mod, "settings", patched)
    with TestClient(main_mod.app, base_url="https://testserver") as c:
        resp = c.post(f"{settings.root_path}/login", data={"password": "test-pw"},
                      follow_redirects=False)
        assert resp.status_code in (302, 303)
        yield c


def test_od_endpoints(monkeypatch, authed_client):
    from app.config import settings
    sent = []
    monkeypatch.setattr(power, "_dgpuctl", lambda *a, **k: sent.append(a) or {"ok": True})
    base = f"{settings.root_path}/api/power"
    r = authed_client.post(f"{base}/dgpu-od", data={"pci": PCI, "sclk_max": "", "mclk_max": "1300",
                                                    "vddgfx_offset": " -60 "})
    assert r.status_code == 200 and sent == [("set-od", PCI, "mclk_max=1300", "vddgfx_offset=-60")]
    assert authed_client.post(f"{base}/dgpu-od", data={"pci": PCI, "vddgfx_offset": "-6x"}).status_code == 400
    assert authed_client.post(f"{base}/dgpu-od", data={"pci": PCI}).status_code == 400
    assert authed_client.post(f"{base}/dgpu-od-reset", data={"pci": PCI}).status_code == 200
    assert sent[-1] == ("reset-od", PCI) and len(sent) == 2
