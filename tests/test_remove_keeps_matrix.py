"""Removing a model must not replace hand-written matrix sets."""
from app import swap_config


def test_only_the_removed_model_leaves_the_matrix(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("""matrix:
  vars: {a: big-split, b: gone, c: small}
  evict_costs: {a: 15, b: 15, c: 5}
  sets:
    solo_a: a
    solo_b: b
    combo_b_c: b & c
    solo_c: c
models:
  big-split: {cmd: x, proxy: 'http://127.0.0.1:1'}
  gone: {cmd: x, proxy: 'http://127.0.0.1:2'}
  small: {cmd: x, proxy: 'http://127.0.0.1:3'}
""")
    swap_config.remove_model("gone", path=p)
    d = swap_config.load(p)
    assert list(d["models"]) == ["big-split", "small"]
    assert dict(d["matrix"]["vars"]) == {"a": "big-split", "c": "small"}
    assert dict(d["matrix"]["sets"]) == {"solo_a": "a", "solo_c": "c"}
