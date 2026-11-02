"""Keep run records out of /var/lib/swapctl and stop tests probing the real host."""
import pytest

from app import runlog


@pytest.fixture(autouse=True)
def _isolated_runlog(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(runlog, "fingerprint", lambda model_id: {"stub": True})
    monkeypatch.setattr(runlog, "_find_gpu_sysfs", lambda: None)
