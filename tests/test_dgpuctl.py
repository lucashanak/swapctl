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


# ------------------------------------------------------------ fan control

FAN_FILES = {
    "acoustic_limit_rpm_threshold": "OD_ACOUSTIC_LIMIT:\n2300\nOD_RANGE:\nACOUSTIC_LIMIT: 500 3000\n",
    "acoustic_target_rpm_threshold": "OD_ACOUSTIC_TARGET:\n1400\nOD_RANGE:\nACOUSTIC_TARGET: 500 3000\n",
    "fan_curve": "OD_FAN_CURVE:\n" + "".join(f"{i}: 0C 0%\n" for i in range(5))
                 + "OD_RANGE:\nFAN_CURVE(hotspot temp): 25C 100C\nFAN_CURVE(fan speed): 20% 100%\n",
    "fan_minimum_pwm": "FAN_MINIMUM_PWM:\n20\nOD_RANGE:\nMINIMUM_PWM: 20 100\n",
    "fan_target_temperature": "FAN_TARGET_TEMPERATURE:\n80\nOD_RANGE:\nTARGET_TEMPERATURE: 25 105\n",
    "fan_zero_rpm_enable": "FAN_ZERO_RPM_ENABLE:\n1\nOD_RANGE:\nZERO_RPM_ENABLE: 0 1\n",
    "fan_zero_rpm_stop_temperature":
        "FAN_ZERO_RPM_STOP_TEMPERATURE:\n55\nOD_RANGE:\nZERO_RPM_STOP_TEMPERATURE: 25 100\n",
}
CURVE = "fan_curve=40:30,55:40,70:55,85:75,95:100"
CURVE_PTS = [[40, 30], [55, 40], [70, 55], [85, 75], [95, 100]]


@pytest.fixture()
def fan(od, monkeypatch):
    """The real 7900 XTX fan_ctrl files (live text 2026-12-21); writes to them and
    to pp_od_clk_voltage are recorded as (file, text) instead of reaching them."""
    mod, dev, hw, _ = od
    fd = dev / "gpu_od" / "fan_ctrl"
    fd.mkdir(parents=True)
    for name, text in FAN_FILES.items():
        (fd / name).write_text(text)
    sent, real = [], mod.write

    def rec(p, v):
        if p.name in FAN_FILES or p.name == mod.OD_FILE:
            sent.append((p.name, v))
            return None
        return real(p, v)
    monkeypatch.setattr(mod, "write", rec)
    return mod, dev, hw, sent


def test_parse_fan_real_7900xtx(fan):
    mod, dev, _, _ = fan
    assert mod.parse_fan(dev) == {
        "fan_zero_rpm_enable": 1, "fan_zero_rpm_stop_temperature": 55,
        "acoustic_limit_rpm_threshold": 2300, "acoustic_target_rpm_threshold": 1400,
        "fan_target_temperature": 80, "fan_minimum_pwm": 20, "fan_curve": [[0, 0]] * 5,
        "range": {"fan_zero_rpm_enable": [0, 1], "fan_zero_rpm_stop_temperature": [25, 100],
                  "acoustic_limit_rpm_threshold": [500, 3000], "acoustic_target_rpm_threshold": [500, 3000],
                  "fan_target_temperature": [25, 105], "fan_minimum_pwm": [20, 100],
                  "fan_curve": {"temp": [25, 100], "pct": [20, 100]}}}


def test_get_reports_fan(fan, capsys):
    mod, _, _, _ = fan
    c = run(mod, capsys, "get")[1]["cards"][0]
    assert c["fan"]["acoustic_limit_rpm_threshold"] == 2300 and len(c["fan"]["fan_curve"]) == 5


def test_no_fan_dir_reports_none(ctl, capsys):
    mod, _, _ = ctl
    assert run(mod, capsys, "get")[1]["cards"][0]["fan"] is None
    assert run(mod, capsys, "set-fan", PCI, "fan_minimum_pwm=30")[0] == 1
    assert run(mod, capsys, "reset-fan", PCI)[0] == 1


@pytest.mark.parametrize("args", [
    ["acoustic_limit_rpm_threshold=3001"], ["acoustic_limit_rpm_threshold=499"],
    ["acoustic_target_rpm_threshold=4000"], ["fan_minimum_pwm=19"], ["fan_minimum_pwm=101"],
    ["fan_target_temperature=106"], ["fan_zero_rpm_enable=2"], ["fan_zero_rpm_stop_temperature=24"],
    ["fan_speed=50"], ["fan_minimum_pwm=3e1"], ["fan_minimum_pwm"], ["fan_minimum_pwm=30", "fan_minimum_pwm=40"],
    ["fan_curve=40:30,55:40,70:55,85:75"],                 # a point missing
    ["fan_curve=40:30,55:40,70:55,85:75,95:100,99:100"],    # one too many
    ["fan_curve=24:30,55:40,70:55,85:75,95:100"],           # temp below range
    ["fan_curve=40:30,55:40,70:55,85:75,101:100"],          # temp above range
    ["fan_curve=40:19,55:40,70:55,85:75,95:100"],           # speed below range
    ["fan_curve=40:30,55:40,70:55,85:75,95:101"],           # speed above range
    ["fan_curve=40:30,40:40,70:55,85:75,95:100"],           # temperature not rising
    ["fan_curve=40:30,55:40,70:35,85:75,95:100"],           # speed falling
    ["fan_curve=40-30,55:40,70:55,85:75,95:100"], ["fan_curve="],
    [CURVE, "acoustic_limit_rpm_threshold=2800"],           # manual and auto mode at once
    ["acoustic_limit_rpm_threshold=2800", "fan_minimum_pwm=10"],
])
def test_fan_out_of_range_refused_nothing_written(fan, capsys, args):
    mod, _, _, sent = fan
    rc, out = run(mod, capsys, "set-fan", PCI, *args)
    assert rc == 1 and not out["ok"] and sent == [] and not mod.STATE.exists()


def test_fan_set_saves_and_apply_restores(fan, capsys):
    mod, _, _, sent = fan
    rc, out = run(mod, capsys, "set-fan", PCI, "fan_minimum_pwm=25", "acoustic_limit_rpm_threshold=2800")
    assert rc == 0 and out["ok"]
    assert sent == [("acoustic_limit_rpm_threshold", "2800\n"), ("fan_minimum_pwm", "25\n"),
                    ("fan_curve", "c\n")]
    sent.clear()
    assert run(mod, capsys, "set-fan", PCI, "fan_zero_rpm_enable=0", CURVE)[0] == 0
    assert sent == [("fan_zero_rpm_enable", "0\n")] + [
        ("fan_curve", f"{i} {t} {p}\n") for i, (t, p) in enumerate(CURVE_PTS)] + [("fan_curve", "c\n")]
    saved = json.loads(mod.STATE.read_text())["a3588802edbbabbe"]
    assert saved == {"fan": {"fan_minimum_pwm": 25, "acoustic_limit_rpm_threshold": 2800,
                             "fan_zero_rpm_enable": 0, "fan_curve": CURVE_PTS}}
    sent.clear()
    rc, out = run(mod, capsys, "apply")
    assert rc == 0 and out["applied"] == {PCI: []}
    # fixed order, the curve last so it decides the fan mode, one commit
    assert sent == [("fan_zero_rpm_enable", "0\n"), ("acoustic_limit_rpm_threshold", "2800\n"),
                    ("fan_minimum_pwm", "25\n")] + [
        ("fan_curve", f"{i} {t} {p}\n") for i, (t, p) in enumerate(CURVE_PTS)] + [("fan_curve", "c\n")]


def test_fan_auto_setting_forgets_saved_curve(fan, capsys):
    mod, _, _, _ = fan
    run(mod, capsys, "set-fan", PCI, CURVE)
    assert run(mod, capsys, "set-fan", PCI, "fan_target_temperature=75")[0] == 0
    saved = json.loads(mod.STATE.read_text())["a3588802edbbabbe"]
    assert saved == {"fan": {"fan_target_temperature": 75}}


def test_fan_and_od_saved_side_by_side_and_applied(fan, capsys):
    mod, _, _, sent = fan
    assert run(mod, capsys, "set-od", PCI, "vddgfx_offset=-100")[0] == 0
    assert run(mod, capsys, "set-fan", PCI, "acoustic_limit_rpm_threshold=2800")[0] == 0
    saved = json.loads(mod.STATE.read_text())["a3588802edbbabbe"]
    assert saved == {"od": {"vddgfx_offset": -100}, "fan": {"acoustic_limit_rpm_threshold": 2800}}
    sent.clear()
    assert run(mod, capsys, "apply")[0] == 0
    assert sent == [(mod.OD_FILE, "vo -100\n"), (mod.OD_FILE, "c\n"),
                    ("acoustic_limit_rpm_threshold", "2800\n"), ("fan_curve", "c\n")]


def test_fan_apply_refuses_saved_value_now_out_of_range(fan, capsys):
    mod, _, _, sent = fan
    mod.STATE.write_text(json.dumps({"a3588802edbbabbe": {"fan": {"fan_minimum_pwm": 5}}}))
    rc, out = run(mod, capsys, "apply")
    assert rc == 1 and "outside" in out["applied"][PCI][0] and sent == []


def test_fan_failed_write_restages_current_values(fan, capsys, monkeypatch):
    mod, _, _, sent = fan
    rec = mod.write

    def failing(p, v):
        if p.name == "fan_minimum_pwm" and v == "30\n":
            sent.append((p.name, v))
            return "fan_minimum_pwm: [Errno 22] Invalid argument"
        return rec(p, v)
    monkeypatch.setattr(mod, "write", failing)
    rc, out = run(mod, capsys, "set-fan", PCI, "acoustic_limit_rpm_threshold=2800", "fan_minimum_pwm=30")
    assert rc == 1 and "Invalid argument" in out["error"]
    assert sent == [("acoustic_limit_rpm_threshold", "2800\n"), ("fan_minimum_pwm", "30\n"),
                    ("acoustic_limit_rpm_threshold", "2300\n"), ("fan_minimum_pwm", "20\n")]
    assert not mod.STATE.exists()


def test_fan_failed_curve_restores_saved_or_boot_curve(fan, capsys, monkeypatch):
    mod, _, _, sent = fan
    rec = mod.write

    def failing(p, v):
        if v.startswith("2 "):
            sent.append((p.name, v))
            return "fan_curve: [Errno 22] Invalid argument"
        return rec(p, v)
    monkeypatch.setattr(mod, "write", failing)
    assert run(mod, capsys, "set-fan", PCI, CURVE)[0] == 1
    # no curve saved: the staged points go back to the boot curve
    assert sent[-1] == ("fan_curve", "r\n") and ("fan_curve", "c\n") not in sent
    sent.clear()
    mod.STATE.write_text(json.dumps({"a3588802edbbabbe": {"fan": {"fan_curve": [[30, 20]] + CURVE_PTS[1:]}}}))
    assert run(mod, capsys, "set-fan", PCI, CURVE)[0] == 1
    # the saved curve is staged back (this fake refuses every point 2, so it stops there too)
    assert sent[3:] == [("fan_curve", "0 30 20\n"), ("fan_curve", "1 55 40\n"), ("fan_curve", "2 70 55\n")]


def test_fan_reset(fan, capsys):
    mod, _, _, sent = fan
    run(mod, capsys, "set-fan", PCI, "acoustic_limit_rpm_threshold=2800")
    run(mod, capsys, "set-od", PCI, "vddgfx_offset=-100")
    sent.clear()
    assert run(mod, capsys, "reset-fan", PCI)[0] == 0
    assert sent == [(k, "r\n") for k in mod.FAN_KEYS] + [("fan_curve", "c\n")]
    # the OverDrive table and the power limit stay as they are
    assert json.loads(mod.STATE.read_text()) == {"a3588802edbbabbe": {"od": {"vddgfx_offset": -100}}}


def test_od_reset_reapplies_saved_fans(fan, capsys):
    mod, _, _, sent = fan
    run(mod, capsys, "set-fan", PCI, "acoustic_limit_rpm_threshold=2800")
    run(mod, capsys, "set-od", PCI, "vddgfx_offset=-100")
    sent.clear()
    assert run(mod, capsys, "reset-od", PCI)[0] == 0
    assert sent == [(mod.OD_FILE, "r\n"), (mod.OD_FILE, "c\n"),
                    ("acoustic_limit_rpm_threshold", "2800\n"), ("fan_curve", "c\n")]
    assert json.loads(mod.STATE.read_text()) == {
        "a3588802edbbabbe": {"fan": {"acoustic_limit_rpm_threshold": 2800}}}


def test_full_reset_resets_fans(fan, capsys):
    mod, _, _, sent = fan
    run(mod, capsys, "set-fan", PCI, "acoustic_limit_rpm_threshold=2800")
    sent.clear()
    assert run(mod, capsys, "reset", PCI)[0] == 0
    assert ("acoustic_limit_rpm_threshold", "r\n") in sent and not mod.STATE.read_text().count("fan")


@pytest.mark.parametrize("values", [
    {}, {"fan_speed": 50}, {"fan_minimum_pwm; reboot": 1}, {"fan_minimum_pwm": "30; id"},
    {"fan_minimum_pwm": True}, {"fan_minimum_pwm": 1.5}, {"acoustic_limit_rpm_threshold": 10**9},
    {"fan_curve": "40:30"}, {"fan_curve": [[40, 30, 1]]}, {"fan_curve": [["40", 30]]},
    {"fan_curve": []}, {"fan_curve": [[40, True]]},
])
def test_swapctl_fan_never_sends_unchecked_args(monkeypatch, values):
    sent = []
    monkeypatch.setattr(power, "_dgpuctl", lambda *a, **k: sent.append(a) or {"ok": True})
    assert power.set_dgpu_fan(PCI, values)["ok"] is False and sent == []
    assert power.reset_dgpu_fan("$(id)")["ok"] is False and sent == []


def test_swapctl_fan_sends_checked_args(monkeypatch):
    sent = []
    monkeypatch.setattr(power, "_dgpuctl", lambda *a, **k: sent.append(a) or {"ok": True})
    assert power.set_dgpu_fan(PCI, {"acoustic_limit_rpm_threshold": 2800, "fan_curve": [[40, 30], [60, 50]]})["ok"]
    assert power.reset_dgpu_fan(PCI)["ok"]
    assert sent == [("set-fan", PCI, "acoustic_limit_rpm_threshold=2800", "fan_curve=40:30,60:50"),
                    ("reset-fan", PCI)]


def test_fan_endpoints(monkeypatch, authed_client):
    from app.config import settings
    sent = []
    monkeypatch.setattr(power, "_dgpuctl", lambda *a, **k: sent.append(a) or {"ok": True})
    base = f"{settings.root_path}/api/power"
    r = authed_client.post(f"{base}/dgpu-fan", data={"pci": PCI, "acoustic_limit_rpm_threshold": " 2800 ",
                                                     "fan_minimum_pwm": "", "fan_curve": ""})
    assert r.status_code == 200 and sent == [("set-fan", PCI, "acoustic_limit_rpm_threshold=2800")]
    r = authed_client.post(f"{base}/dgpu-fan", data={"pci": PCI, "fan_curve": "40:30, 60:50"})
    assert r.status_code == 200 and sent[-1] == ("set-fan", PCI, "fan_curve=40:30,60:50")
    assert authed_client.post(f"{base}/dgpu-fan", data={"pci": PCI, "fan_minimum_pwm": "3x"}).status_code == 400
    assert authed_client.post(f"{base}/dgpu-fan", data={"pci": PCI, "fan_curve": "40:30:1"}).status_code == 400
    assert authed_client.post(f"{base}/dgpu-fan", data={"pci": PCI}).status_code == 400
    assert authed_client.post(f"{base}/dgpu-fan-reset", data={"pci": PCI}).status_code == 200
    assert sent[-1] == ("reset-fan", PCI) and len(sent) == 3
