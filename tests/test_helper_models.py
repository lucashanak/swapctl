from app.routers.views import _is_helper


def test_only_models_that_are_not_for_chat_are_helpers():
    for m in ("qwen3-embedding-4b", "bge-m3", "qwen3-asr-1.7b", "glm-ocr", "xtts-v2", "whisper-large-v3-turbo-q4-1"):
        assert _is_helper(m, [], {}), m
    assert _is_helper("qwen-image-2.1-turbo", ["image"], {}) and _is_helper("x", [], {"cmd": "llama-server --embeddings -c 1"})
    for m in ("gufo-flash-next", "crucible-mistral-5-nano-split", "inkling-2-mini", "gufo-ornith-1.5-q6dense"):
        assert not _is_helper(m, ["moe"], {"cmd": "gufo serve"}), m
