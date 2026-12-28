from app.routers.views import _memory


def test_measured_memory_wins_over_the_estimate():
    assert _memory({"ram_gib": 43.9, "vram_gib": 22.2}, 99999, "igpu") == {"ram": 43.9, "vram": 22.2, "total": 66.1, "measured": True}
    assert _memory(None, 10240, "igpu") == {"ram": 10.0, "vram": 0, "total": 10.0, "measured": False}
    assert _memory({}, 10240, "dgpu")["vram"] == 10.0
    assert _memory(None, None, "igpu")["total"] == 0
