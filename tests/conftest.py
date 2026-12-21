"""Keep run records out of /var/lib/swapctl and stop tests probing the real host."""
from dataclasses import replace

import pytest

from app import runlog, swap_config, system


@pytest.fixture(autouse=True)
def _isolated_runlog(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(runlog, "fingerprint", lambda model_id: {"stub": True})
    monkeypatch.setattr(runlog, "_find_gpu_sysfs", lambda: None)


@pytest.fixture(autouse=True)
def _no_xtx_instance(tmp_path, monkeypatch):
    """No discrete-card config unless a test makes one: on the node the real
    /etc/llama-swap/xtx.yaml exists and would leak into every test."""
    for mod in (swap_config, system):
        monkeypatch.setattr(mod, "settings", replace(
            mod.settings, swap_xtx_config_path=tmp_path / "absent-xtx.yaml"))
