"""Background model testing: intelligence, agentic and speed runs from one queue.

One job runs per graphics card: an IQ or agent test on the discrete card may run
beside one on the integrated GPU. Everything that measures speed runs alone."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import httpx

from . import SwapctlError, runlog
from .config import settings, get_iq_batch_size, get_iq_include_sanity

log = logging.getLogger("swapctl.tester")

BENCHMARK_PATH = Path(__file__).resolve().parent / "benchmarks" / "intelligence.json"
HISTORY_PATH = Path("/var/lib/swapctl/test_history.jsonl")

_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_queue: list[dict] = []
_cancelled: set[str] = set()
# job_id -> eta.Eta of the running test; read on every status request, so the
# time left moves between two answers.
_trackers: dict = {}
_running: dict[str, dict] = {}      # job_id -> job with a live worker thread
_registry_lock = threading.Lock()
# Tests whose result does not depend on what the other card is doing.
SHAREABLE = ("iq3", "agent3")
FINISHED = ("done", "error", "cancelled", "diff", "paused")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_benchmark() -> dict:
    with open(BENCHMARK_PATH) as f:
        return json.load(f)


# Thinking budgets calibrated to gpt-oss reasoning_effort tier token consumption,
# so IQ test duration is comparable across thinking models regardless of backend.
# MEDIUM = 1024: empirical sweet spot for qwen3.6 from A/B on qwen3.6-35b-a3b-mtp-iq4xs.
#   2048: score 88.5, 1173s (non-binding, model overthought past it)
#   1024: score 89.0,  983s, math 100 / reasoning 90  <- best speed/quality
#    512: score 84.5,  814s, math 70 / reasoning 70    <- gpt-oss token level (~324/101)
#         was too aggressive; qwen3.6 needs more thinking room than gpt-oss-120b.
_TIER_LOW = 512
_TIER_MEDIUM = 1024
_TIER_HIGH = 8192
# No cap on thinking. Capping hurts Qwen-family reasoners, which are built to
# think their way to an answer and get truncated mid-derivation. Distinct from
# None, which _chat reads as "no preference" and which drops gpt-oss to effort
# "low" — that would just re-create this morning's asymmetry pointing the other way.
_TIER_UNCAPPED = -1

# A budget of 0 disables thinking outright for most models, but gpt-oss has no
# off-switch — _chat() floors it at reasoning_effort "low". That made five of the
# ten categories a handicap match: measured on `instruction`, thinking is worth
# +25 points to BOTH qwen3.8-27b (70 -> 95) and gpt-oss-120b (70 -> 95), and the
# whole gpt-oss lead in the fleet ranking came from that category alone.
# So the floor is _TIER_LOW everywhere: every model now gets the same small
# allowance that gpt-oss cannot switch off.
_THINKING_BUDGET_BY_CATEGORY = {
    # Every category runs uncapped. Nothing here is a question where cutting the
    # model off mid-thought measures anything useful, and on Qwen-family models a
    # cap actively costs marks.
    "reasoning": _TIER_UNCAPPED,
    "math": _TIER_UNCAPPED,
    "code": _TIER_UNCAPPED,
    "sysadmin": _TIER_UNCAPPED,
    "knowledge": _TIER_UNCAPPED,
    "coding": _TIER_UNCAPPED,
    "instruction": _TIER_UNCAPPED,
    "structured": _TIER_UNCAPPED,
    "czech": _TIER_UNCAPPED,
    "summarization": _TIER_UNCAPPED,
    "longctx": _TIER_UNCAPPED,
    "longctx_agg": _TIER_UNCAPPED,
    "exec": _TIER_UNCAPPED,
}



def _chat(
    endpoint: str, model: str, prompt: str, max_tokens: int,
    timeout: float = 300.0, reasoning_effort: str = "",
    sampling: dict | None = None,
    system_prompt: str = "",
    enable_thinking: bool = False,
    thinking_budget: int | None = None,
) -> dict:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if sampling:
        if "temp" in sampling:
            body["temperature"] = sampling["temp"]
        if "top_k" in sampling:
            body["top_k"] = sampling["top_k"]
        if "top_p" in sampling:
            body["top_p"] = sampling["top_p"]
        if "min_p" in sampling:
            body["min_p"] = sampling["min_p"]
        if "repeat_penalty" in sampling:
            body["repeat_penalty"] = sampling["repeat_penalty"]
    # gpt-oss uses Harmony format — only supports reasoning_effort tier (low/medium/high),
    # ignores thinking_budget_tokens. Map per-category budget to effort tier.
    is_gpt_oss = "gpt-oss" in (model or "").lower()
    if thinking_budget is not None and thinking_budget < 0:
        # uncapped: give each family its maximum. gpt-oss cannot be told a token
        # budget, so it gets its top effort tier; everything else simply gets no
        # thinking_budget_tokens and stops when it is done.
        if is_gpt_oss:
            body["chat_template_kwargs"] = {"reasoning_effort": "high"}
            body["reasoning_effort"] = "high"
        else:
            body["chat_template_kwargs"] = {"enable_thinking": True}
    elif is_gpt_oss:
        # gpt-oss has no off-switch; budget=0 falls back to "low" (~200 token overhead).
        if thinking_budget is None or thinking_budget <= _TIER_LOW:
            effort = "low"
        elif thinking_budget <= _TIER_MEDIUM:
            effort = "medium"
        else:
            effort = "high"
        body["chat_template_kwargs"] = {"reasoning_effort": effort}
        body["reasoning_effort"] = effort
    else:
        if reasoning_effort and reasoning_effort != "auto":
            body["reasoning_effort"] = reasoning_effort
        if thinking_budget == 0:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        elif enable_thinking and thinking_budget is None:
            # auto mode: do not override, let server decide
            pass
        elif enable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": True}
            if thinking_budget > 0:
                body["thinking_budget_tokens"] = thinking_budget
        elif not reasoning_effort:
            body["chat_template_kwargs"] = {"enable_thinking": False}
    with httpx.Client(timeout=timeout) as client:
        for attempt in range(3):
            resp = client.post(f"{endpoint}/v1/chat/completions", json=body)
            if resp.status_code in (502, 503) and attempt < 2:
                time.sleep(5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_HARMONY_FINAL_RE = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|end\|>|$)", re.DOTALL)
_FINAL_ANSWER_RE = re.compile(
    r'(?:So (?:the )?(?:answer|response|reply|output) (?:is|would be|should be)[:\s]*["\']?)(.+?)["\']?\s*$',
    re.DOTALL | re.IGNORECASE,
)


def _strip_think_tags(text: str) -> str:
    """Strip thinking blocks, Harmony channel markers, and inline reasoning from model output."""
    # 1) Harmony format: extract <|channel|>final content
    m = _HARMONY_FINAL_RE.search(text)
    if m:
        return m.group(1).strip()

    # 2) <think>...</think> tags
    cleaned = _THINK_RE.sub("", text)
    if cleaned.strip():
        text = cleaned

    start = text.rfind("</think>")
    if start != -1:
        after = text[start + len("</think>"):].strip()
        if after:
            return after

    # 3) Inline reasoning with "So the answer is: X" pattern
    m = _FINAL_ANSWER_RE.search(text)
    if m:
        candidate = m.group(1).strip()
        if candidate:
            return candidate

    return text


def _normalize_whitespace(s: str) -> str:
    return re.sub(r"[  -​  　]", " ", s)


_ANSWER_DELIMITERS = re.compile(
    r"(?:^|\n)\s*(?:(?:so |thus |therefore |hence |the answer(?: is)?|answer:|result:|output:)\s*)",
    re.IGNORECASE,
)


_CODE_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def _extract_code(text: str) -> str:
    """Pull the model's code out of prose. Longest fenced block wins — models often
    emit a short usage example after the real implementation."""
    blocks = _CODE_FENCE.findall(text or "")
    if blocks:
        return max(blocks, key=len)
    return text or ""


def _run_python_tests(code: str, tests: str, timeout: float = 20.0) -> bool:
    """Execute the model's code against the question's asserts in a throwaway dir.

    Isolated interpreter (-I), no inherited env, hard timeout: the code is written by
    a language model, so it gets no network helpers, no cwd of ours, and no chance to
    hang the run. Any non-zero exit — assertion, syntax error, timeout — is a fail.
    """
    if not code.strip() or not tests.strip():
        return False
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "check.py")
        with open(path, "w") as fh:
            fh.write(code + "\n\n" + tests + "\n")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", path],
                capture_output=True, timeout=timeout, cwd=td,
                env={"PATH": "/usr/bin:/bin", "HOME": td, "TMPDIR": td},
            )
            return proc.returncode == 0
        except (subprocess.TimeoutExpired, OSError, ValueError):
            return False


# "3) 42", "3. 42", "3: 42" — models vary, so accept the common separators.
# Every occurrence of an index is a candidate and any correct one counts: models
# routinely restate the list before answering or add a numbered recap afterwards,
# and penalising that would measure layout habits rather than whether all five
# questions were actually answered.
_BATCH_LINE = re.compile(r"^[ \t]*(\d{1,2})[.):\]]?[ \t]+(.+?)[ \t]*$", re.MULTILINE)


def _score_batch(question: dict, text: str) -> bool:
    """All sub-answers must be right. Partial credit would hide the failure mode
    this category exists to catch: dropping or mis-numbering an item when several
    are asked at once."""
    subs = question.get("subs") or []
    if not subs:
        return False
    found: dict[int, list[str]] = {}
    for m in _BATCH_LINE.finditer(text or ""):
        found.setdefault(int(m.group(1)), []).append(m.group(2))
    for i, sub in enumerate(subs, 1):
        cands = found.get(i)
        if not cands:
            return False
        mt, exp = sub.get("match", "regex"), sub.get("expected", "")
        if not any(_score_one(mt, exp, sub, c) for c in cands):
            return False
    return True


# Batched execution: ask several questions in one request instead of one each.
# This is a speed optimisation, not a category — each question is still graded
# and counted individually. Only questions with a short canonical answer qualify;
# anything whose answer spans lines, or whose prompt carries its own numbered
# list, would collide with the batch's numbering.
_BATCH_EXEC_CATS = {"math", "reasoning", "code", "knowledge", "czech",
                    "sysadmin", "instruction"}
_BATCH_EXEC_MATCH = {"regex", "mcq", "contains_ci", "exact_ci"}


def _batch_eligible(q: dict) -> bool:
    if q.get("category") not in _BATCH_EXEC_CATS:
        return False
    if q.get("match") not in _BATCH_EXEC_MATCH:
        return False
    exp = str(q.get("expected", "")).strip()
    if not exp or "\n" in exp or len(exp) > 40:
        return False
    if q.get("max_tokens", 150) > 300 or len(q.get("prompt", "")) > 600:
        return False
    if re.search(r"^\s*\d+[.)]\s", q.get("prompt", ""), re.M):
        return False
    low = q.get("prompt", "").lower()
    return not any(t in low for t in ("json", "grid", "three lines", "each line",
                                      "lines of output", "one per line", "row 1",
                                      "newline", "sentences", "paragraph", "bullet"))


def _split_batch_reply(text: str, n: int) -> list[str]:
    """Map a numbered reply back to per-question answers. An index may appear more
    than once (models restate the list, or add a recap); keep every candidate and
    let the grader decide, joined so any of them can satisfy the match."""
    found: dict[int, list[str]] = {}
    for m in _BATCH_LINE.finditer(text or ""):
        found.setdefault(int(m.group(1)), []).append(m.group(2))
    return ["\n".join(found.get(i, [])) for i in range(1, n + 1)]


def _extract_answer(text: str) -> str:
    """Try to extract the core answer from a response that may contain reasoning."""
    parts = _ANSWER_DELIMITERS.split(text)
    if len(parts) > 1:
        candidate = parts[-1].strip()
        if candidate:
            return candidate
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) > 1:
        return lines[-1]
    # Single-line: try to extract after common inline delimiters
    for sep in [":", "→", "=>", "is "]:
        idx = text.rfind(sep)
        if idx != -1:
            tail = text[idx + len(sep):].strip().rstrip(".")
            if tail and len(tail) < len(text) * 0.6:
                return tail
    return text


_MCQ_RE = re.compile(
    r"(?:ANSWER|answer|Answer|the answer is)\s*[:=]?\s*\(?([A-Ja-j])\)?|"
    r"\*\*([A-J])\*\*|"
    r"^([A-J])\b|"
    r"\b([A-J])\)?\s*$",
    re.MULTILINE
)


def _score_one(match_type: str, expected: str, question: dict, text: str) -> bool:
    if match_type == "contains":
        return expected in text
    if match_type == "contains_ci":
        return expected.lower() in text.lower()
    if match_type == "exact_ci":
        cleaned = re.sub(r"[^\w]", "", text.lower())
        exp_cleaned = re.sub(r"[^\w]", "", expected.lower())
        return cleaned == exp_cleaned
    if match_type == "batch":
        return _score_batch(question, text)
    if match_type == "python_exec":
        return _run_python_tests(_extract_code(text), question.get("tests", ""))
    if match_type == "regex":
        pattern = question.get("regex", "")
        return bool(re.search(pattern, text, re.DOTALL))
    if match_type == "word_count":
        bounds = question.get("word_count", [1, 100])
        wc = len(text.split())
        return bounds[0] <= wc <= bounds[1]
    if match_type == "mcq":
        for m in _MCQ_RE.finditer(text):
            letter = (m.group(1) or m.group(2) or m.group(3) or m.group(4)).upper()
            if letter == expected.upper():
                return True
        return expected.upper() in text.upper().replace(" ", "")
    if match_type == "json_valid":
        cleaned = re.sub(r'```(?:json)?\s*', '', text).strip().rstrip('`')
        for start_char, end_char in [('{', '}'), ('[', ']')]:
            search_from = 0
            while True:
                start = cleaned.find(start_char, search_from)
                if start == -1:
                    break
                depth = 0
                found_end = -1
                for i, c in enumerate(cleaned[start:], start):
                    if c == start_char:
                        depth += 1
                    elif c == end_char:
                        depth -= 1
                        if depth == 0:
                            found_end = i
                            break
                if found_end == -1:
                    break
                try:
                    parsed = json.loads(cleaned[start:found_end+1])
                    if not expected:
                        return True
                    if isinstance(parsed, dict):
                        keys = [k.strip().strip('"\'') for k in expected.split(",")]
                        if all(k in parsed for k in keys):
                            return True
                    else:
                        return True
                except json.JSONDecodeError:
                    pass
                search_from = found_end + 1
        return False
    if match_type == "contains_all":
        parts = [p.strip() for p in expected.split("|")]
        text_lower = text.lower()
        return all(p.lower() in text_lower for p in parts)
    if match_type == "lines_count":
        lines = [l for l in text.strip().splitlines() if l.strip()]
        expected_count = int(expected)
        return len(lines) == expected_count
    return expected.lower() in text.lower()


def _score_answer(question: dict, response: str) -> bool:
    match_type = question.get("match", "contains")
    expected = question.get("expected", "")
    text = _normalize_whitespace(response.strip())

    if _score_one(match_type, expected, question, text):
        return True

    extracted = _extract_answer(text)
    if extracted != text and _score_one(match_type, expected, question, extracted):
        return True

    return False


def JUDGE_MODEL(under_test: str | None = None) -> str:
    from .config import judge_model_for
    return judge_model_for(under_test)


def _servable_names() -> set[str] | None:
    """Every name llama-swap will route: model ids plus their aliases.

    Aliases matter — a judge may be configured by its alias (e.g. `halogen`),
    and a registry-only check would call it missing. None when the config cannot be
    read, which callers treat as "cannot tell".
    """
    from . import swap_config
    try:
        # The discrete-card instance's models too: the main llama-swap routes
        # their plain ids to its peer.
        models = swap_config.all_models()
    except Exception:
        return None
    names: set[str] = set()
    for mid, blk in models.items():
        names.add(str(mid))
        for alias in ((blk or {}).get("aliases") or []):
            names.add(str(alias))
    return names


def resolve_judge(under_test: str | None) -> str | None:
    """The judge a run should use, or None when no judge can be served.

    The configured judge has now been deleted out from under the suite twice
    (gpt-oss-120b, then qwen3.8-27b). The warm-up then failed and judging was
    skipped with nothing but a log line, so the stored score was judge-free
    and looked like any other. This picks the first candidate llama-swap can
    actually serve and that is not the model under test.
    """
    from .config import DEFAULT_JUDGE_MODEL, FALLBACK_JUDGE_MODEL, judge_model_for
    names = _servable_names()
    first = judge_model_for(under_test)
    if names is None:
        return first
    for cand in dict.fromkeys((first, FALLBACK_JUDGE_MODEL, DEFAULT_JUDGE_MODEL)):
        if cand and cand != under_test and cand in names:
            return cand
    return None

_JUDGE_PROMPT = """You are a strict exam grader. Evaluate if the student's response correctly answers the question.

Question: {question}
Expected answer: {expected}
Student's response: {response}

Rules:
- The student may include reasoning, explanations, code formatting (```), or chain-of-thought. Ignore all that — focus ONLY on whether the core answer is correct.
- For code questions: the code must be functionally correct, even if style differs.
- For math: the final numerical answer must be correct.
- For translations: meaning must be preserved, exact wording not required.
- Be strict on factual correctness but lenient on formatting.

Reply with exactly one word: PASS or FAIL"""


def _llm_judge(endpoint: str, question: dict, response: str, under_test: str | None = None,
               judge: str | None = None) -> bool:
    extracted = _extract_answer(response)
    judge_response = extracted[:500] if extracted != response else response[-800:]
    prompt = _JUDGE_PROMPT.format(
        question=question["prompt"],
        expected=question.get("expected", "see question"),
        response=judge_response,
    )
    try:
        data = _chat(endpoint, judge or JUDGE_MODEL(under_test), prompt, 10, timeout=60.0)
        msg = data["choices"][0]["message"]
        verdict = (msg.get("content") or "").strip().upper()
        return "PASS" in verdict
    except Exception:
        return False


def _get_model_sampling(rec) -> dict | None:
    if rec is None:
        return None
    s = {}
    if hasattr(rec, "sampling_temp") and rec.sampling_temp != 0.8:
        s["temp"] = rec.sampling_temp
    if hasattr(rec, "sampling_top_k") and rec.sampling_top_k != 40:
        s["top_k"] = rec.sampling_top_k
    if hasattr(rec, "sampling_top_p") and rec.sampling_top_p != 0.95:
        s["top_p"] = rec.sampling_top_p
    if hasattr(rec, "sampling_min_p") and rec.sampling_min_p != 0.05:
        s["min_p"] = rec.sampling_min_p
    if hasattr(rec, "sampling_repeat_penalty") and rec.sampling_repeat_penalty != 1.1:
        s["repeat_penalty"] = rec.sampling_repeat_penalty
    return s or None


def _detect_thinking_support(endpoint: str, model_id: str) -> bool | None:
    """Probe whether a model emits reasoning content by default.

    Sends a minimal chat request (no chat_template_kwargs to avoid triggering
    segfaults in chat templates that don't define `enable_thinking`) and checks
    if the response carries reasoning_content or <think>/Harmony markers.

    Returns True/False on a successful probe, or None on transport error
    (so the caller can leave the registry flag unset for re-probe next time).
    """
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": "2+2?"}],
        "max_tokens": 50,
        "temperature": 0,
    }
    try:
        with httpx.Client(timeout=300.0) as client:
            resp = client.post(f"{endpoint}/v1/chat/completions", json=body)
            if resp.status_code != 200:
                return None
            msg = resp.json()["choices"][0]["message"]
            if (msg.get("reasoning_content") or "").strip():
                return True
            content = msg.get("content") or ""
            return "<think>" in content or "<|channel|>analysis" in content
    except Exception:
        return None


def _is_context_error(err: str) -> bool:
    """Did the request fail because the prompt does not fit the deployed context?

    That is the model as configured being unable to take the question, which the
    suite exists to measure. Anything else — a timeout, a reset, a busy server —
    is the harness's problem and the question is excluded instead.
    """
    low = (err or "").lower()
    if not low.startswith("http_4"):
        return False
    return any(m in low for m in (
        "context", "exceed", "too long", "n_ctx", "kv cache", "prompt is too"))


def answer_question(q: dict, endpoint: str, model_id: str, *, effort: str = "",
                    sampling: dict | None = None, sys_prompt: str = "",
                    thinking: bool = True,
                    meta: dict | None = None) -> tuple[str, float, int, str | None]:
    """Ask one benchmark question exactly the way a scored run asks it.

    Calibration probes MUST go through here rather than calling _chat directly.
    A probe that picked its own thinking budget measured longctx_agg at 75% while
    the shipped configuration scored 95% on the same questions and model — the
    difficulty I had calibrated for was not the difficulty that shipped.

    Returns (content, tokens_per_second, completion_tokens, error_or_None).

    If `meta` is given it is filled with the raw reply of the request that
    produced the answer (reasoning, content, usage, server timings, wall time)
    for the run record; it never changes what is returned.
    """
    max_tok = q.get("max_tokens", 100)
    budget = _THINKING_BUDGET_BY_CATEGORY.get(q.get("category", ""), 128) if thinking else None
    err: str | None = None
    if budget == _TIER_UNCAPPED:
        # no thinking cap, but the server still needs a response ceiling; make it
        # roomy enough that a long derivation is not what ends the answer
        max_tok = max(max_tok + 4096, 2048)
    elif thinking and budget and budget > 0:
        max_tok = max(max_tok + budget + 100, 512)
    q_sys_prompt = sys_prompt
    if budget == 0 and "<|think|>" in q_sys_prompt:
        q_sys_prompt = q_sys_prompt.replace("<|think|>", "").strip()
    # Uncapping thinking raised max_tok to 4096+, which at bonsai's 9.7 tok/s needs
    # ~420s — well past the fixed 300s default. 79 of its 149 answers came back
    # empty and were scored as wrong, producing a "37.6" that measured the timeout
    # rather than the model. Allow for a slow model plus a long prefill.
    timeout_s = min(1800.0, max(300.0, max_tok / 4.0 + 180.0))
    content, tg, tokens = "", 0.0, 0
    t_req = time.time()
    last_data: dict | None = None
    try:
        data = _chat(endpoint, model_id, q["prompt"], max_tok, timeout=timeout_s,
                     reasoning_effort=effort,
                     sampling=sampling, system_prompt=q_sys_prompt, enable_thinking=thinking,
                     thinking_budget=budget)
        last_data = data
        tg = (data.get("timings") or {}).get("predicted_per_second", 0) or 0
        tokens = (data.get("usage") or {}).get("completion_tokens", 0) or 0
        msg = data["choices"][0]["message"]
        content = _strip_think_tags(msg.get("content") or "")
        if not content.strip() and msg.get("reasoning_content"):
            content = _strip_think_tags(msg["reasoning_content"])
        finish = data["choices"][0].get("finish_reason", "")
        if (not content.strip() or finish == "length") and not _score_answer(q, content):
            data2 = _chat(endpoint, model_id, q["prompt"], max_tok * 2, timeout=timeout_s * 2,
                          reasoning_effort=effort,
                          sampling=sampling, system_prompt=q_sys_prompt, enable_thinking=thinking,
                          thinking_budget=budget)
            msg2 = data2["choices"][0]["message"]
            content2 = _strip_think_tags(msg2.get("content") or "")
            if not content2.strip() and msg2.get("reasoning_content"):
                content2 = _strip_think_tags(msg2["reasoning_content"])
            if content2.strip():
                content = content2
                tokens = (data2.get("usage") or {}).get("completion_tokens", 0) or tokens
                last_data = data2
    except httpx.HTTPStatusError as exc:
        # Keep the status and body: a 400 "exceeds context" is the model's limit,
        # a 503 is the server swapping. They must not be scored the same way.
        err = f"http_{exc.response.status_code}: {exc.response.text[:200]}"
    except Exception as exc:
        # Never let a failed request masquerade as a wrong answer. The caller
        # decides whether it is the model's fault (an empty but successful reply)
        # or the harness's (a timeout, a reset, a 5xx).
        err = f"{type(exc).__name__}: {str(exc)[:200]}"
    if meta is not None:
        meta.clear()
        meta.update(_reply_meta(last_data, time.time() - t_req))
    return content, tg, tokens, err


def _reply_meta(data: dict | None, wall_s: float) -> dict:
    """The parts of a chat reply a run record keeps."""
    out: dict = {"wall_s": round(wall_s, 3), "reasoning": "", "content_raw": "",
                 "prompt_tokens": None, "completion_tokens": None,
                 "ttft_s": None, "decode_tps": None, "timings": None,
                 "finish_reason": None}
    if not data:
        return out
    try:
        msg = data["choices"][0]["message"]
        out["content_raw"] = msg.get("content") or ""
        out["reasoning"] = msg.get("reasoning_content") or ""
        out["finish_reason"] = data["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError):
        pass
    usage = data.get("usage") or {}
    out["prompt_tokens"] = usage.get("prompt_tokens")
    out["completion_tokens"] = usage.get("completion_tokens")
    tm = data.get("timings") or {}
    if tm:
        out["timings"] = {k: v for k, v in tm.items() if isinstance(v, (int, float))}
        if tm.get("prompt_ms") is not None:
            out["ttft_s"] = round(tm["prompt_ms"] / 1000.0, 3)
        out["decode_tps"] = tm.get("predicted_per_second")
    return out


def _safe_write(writer: "runlog.RunWriter", footer: dict):
    """The record is evidence, not the measurement: failing to save it must not
    cost a finished run."""
    try:
        return writer.write(footer)
    except Exception:
        log.exception("could not write run record %s", writer.run_id)
        return None


def _iq_run_settings(rec, thinking: bool) -> dict:
    """What a run's answers depend on besides the model build. Two runs are only
    comparable when this is equal."""
    from .config import get_iq_parallel, get_parallel_slots
    snap = _settings_snapshot(rec)
    snap.update({
        "thinking": thinking,
        "batch_size": get_iq_batch_size(),
        "include_sanity": bool(get_iq_include_sanity()),
        "parallel": get_parallel_slots() if get_iq_parallel() else 1,
    })
    return snap


def _run_intelligence_test(model_id: str, job_id: str = "", only_failed: bool = False,
                           reference_run: str = "", stop_on_diff: bool = False) -> dict:
    sampler = runlog.GpuSampler()
    sampler.start()
    try:
        return _iq_body(model_id, job_id, only_failed, reference_run, stop_on_diff, sampler)
    finally:
        sampler.stop()


def _iq_body(model_id: str, job_id: str, only_failed: bool, reference_run: str,
             stop_on_diff: bool, sampler: "runlog.GpuSampler") -> dict:
    from . import registry as _reg
    endpoint = settings.swap_endpoint.rstrip("/")
    bench = _load_benchmark()
    all_questions = bench["questions"]
    # Drop the "sanity" tier unless asked for: 111 of the 240 questions are answered
    # correctly by every one of the 20 models measured so far, so they consume time
    # without moving any ranking. They stay in the file, and a run with
    # SWAPCTL_IQ_INCLUDE_SANITY=1 still asks them — useful for catching a regression
    # in basic ability, which the trimmed run by construction cannot see.
    if not get_iq_include_sanity():
        all_questions = [q for q in all_questions if q.get("tier") != "sanity"]

    rec = _reg.get(model_id)
    effort = rec.reasoning_effort if rec else ""
    sampling = _get_model_sampling(rec)
    sys_prompt = (rec.system_prompt if rec and rec.system_prompt else "")

    # Auto-detect thinking support when reasoning_format is unset.
    # gpt-oss is always thinking-capable; skip probe.
    if rec and (rec.reasoning_format or "") == "" and "gpt-oss" not in model_id.lower():
        detected = _detect_thinking_support(endpoint, model_id)
        if detected is None:
            raise SwapctlError(
                f"{model_id}: model failed to respond to probe — likely won't load. "
                f"Check llama-swap logs and fix the backend before retrying."
            )
        rec.reasoning_format = "deepseek" if detected else "off"
        _reg.upsert(rec)
        log.info("%s: auto-detected thinking=%s -> reasoning_format=%s",
                 model_id, detected, rec.reasoning_format)

    thinking = bool(rec and rec.reasoning_format and rec.reasoning_format != "off")

    prev_details = []
    failed_ids: set = set()
    if only_failed and rec:
        prev = (rec.test_results or {}).get("intelligence") or {}
        prev_details = prev.get("details") or []
        failed_ids = {d["id"] for d in prev_details if not d.get("passed") and not d.get("void")}
    if only_failed and failed_ids:
        questions = [q for q in all_questions if q["id"] in failed_ids]
    else:
        questions = all_questions
        only_failed = False

    run_settings = _iq_run_settings(rec, thinking)
    qset = runlog.question_set_hash(questions)
    comparer = None
    if reference_run:
        ref_id = runlog.find_reference(reference_run, model_id, "intelligence", HISTORY_PATH)
        ref = runlog.load_run(ref_id)
        runlog.check_settings(ref["header"], run_settings,
                              None if only_failed else qset)
        comparer = runlog.Comparer(ref_id, ref, stop_on_diff=stop_on_diff)

    if job_id:
        with _lock:
            if job_id in _jobs:
                _jobs[job_id]["progress"] = {"step": "loading model", "current": 0, "total": len(questions)}
    _chat(endpoint, model_id, "Say OK", 5, enable_thinking=thinking)
    run_id = runlog.make_run_id(model_id, job_id)
    writer = runlog.RunWriter(run_id, {
        "model_id": model_id, "test_type": "intelligence", "started_at": _now(),
        "settings": run_settings, "question_set": qset, "n_questions": len(questions),
        "only_failed": only_failed, "reference_run": comparer.ref_id if comparer else None,
        "environment": runlog.fingerprint(model_id),
    })
    metas: dict[str, dict] = {}
    t_start = time.time()

    from .config import get_parallel_slots, get_iq_parallel
    total_q = len(questions)
    workers = max(1, min(get_parallel_slots(), total_q)) if get_iq_parallel() else 1

    def _answer_one(q: dict) -> tuple[dict, str, float, int, str | None]:
        meta: dict = {}
        content, tg, tokens, err = answer_question(
            q, endpoint, model_id, effort=effort, sampling=sampling,
            sys_prompt=sys_prompt, thinking=thinking, meta=meta)
        if err and not content.strip():
            # One retry: a timeout or a reset is usually transient, and the
            # alternative is scoring a question the model never got to answer.
            content, tg, tokens, err = answer_question(
                q, endpoint, model_id, effort=effort, sampling=sampling,
                sys_prompt=sys_prompt, thinking=thinking, meta=meta)
        metas[q["id"]] = meta
        return (q, content, tg, tokens, err)

    def _answer_batch(qs: list[dict]) -> list[tuple[dict, str, float, int, str | None]]:
        """One request for several questions; each is still graded on its own.

        Falls back to answering them individually if the reply cannot be split —
        a model that ignores the numbering should lose the speed-up, not the marks.
        """
        n = len(qs)
        budget = max((_THINKING_BUDGET_BY_CATEGORY.get(q.get("category", ""), 128) or 0)
                     for q in qs) if thinking else None
        max_tok = sum(q.get("max_tokens", 150) for q in qs) + 120 * n
        if thinking and budget:
            max_tok = max(max_tok + budget + 100, 512)
        header = (f"Answer all {n} questions below. Reply with exactly {n} lines, each "
                  f"starting with the question number, a full stop, and then only the "
                  f"answer — no working, no explanation, no repetition of the question.\n\n")
        prompt = header + "\n\n".join(f"{i}. {q['prompt']}" for i, q in enumerate(qs, 1))
        t_req = time.time()
        try:
            data = _chat(endpoint, model_id, prompt, max_tok, reasoning_effort=effort,
                         sampling=sampling, system_prompt=sys_prompt,
                         enable_thinking=thinking, thinking_budget=budget)
            msg = data["choices"][0]["message"]
            content = _strip_think_tags(msg.get("content") or "")
            if not content.strip() and msg.get("reasoning_content"):
                content = _strip_think_tags(msg["reasoning_content"])
            tg = (data.get("timings") or {}).get("predicted_per_second", 0) or 0
            tokens = (data.get("usage") or {}).get("completion_tokens", 0) or 0
        except Exception:
            return [_answer_one(q) for q in qs]

        parts = _split_batch_reply(content, n)
        if sum(1 for x in parts if x.strip()) < n:
            return [_answer_one(q) for q in qs]
        share = tokens // n if n else 0
        bm = _reply_meta(data, time.time() - t_req)
        for i, q in enumerate(qs):
            metas[q["id"]] = {**bm, "reasoning": "", "content_raw": parts[i],
                              "completion_tokens": share, "batched": n}
        return [(q, parts[i], tg, share, None) for i, q in enumerate(qs)]

    responses_by_idx: dict[int, tuple[dict, str, int, str | None]] = {}
    tg_by_idx: dict[int, float] = {}
    tg_speeds: list[float] = []
    completed = 0

    # Group eligible questions so several ride in one request. Ineligible ones
    # (long answers, own numbering, structured output) still go singly.
    bsize = get_iq_batch_size()
    units: list[tuple[list[int], list[dict]]] = []
    if bsize > 1:
        pend_i: list[int] = []
        pend_q: list[dict] = []
        for i, q in enumerate(questions):
            if _batch_eligible(q):
                pend_i.append(i); pend_q.append(q)
                if len(pend_q) == bsize:
                    units.append((pend_i, pend_q)); pend_i, pend_q = [], []
            else:
                units.append(([i], [q]))
        if pend_q:
            units.append((pend_i, pend_q))
    else:
        units = [([i], [q]) for i, q in enumerate(questions)]

    from . import eta as _eta
    q_weights, own_history = _eta.history_weights(runlog.RUNS_DIR, model_id, [q["id"] for q in questions])
    tracker = _eta.Eta([sum(q_weights[i] for i in idxs) for idxs, _ in units], workers,
                       own_history=own_history)
    if job_id:
        with _lock:
            _trackers[job_id] = tracker
            if job_id in _jobs:
                _jobs[job_id]["progress"] = {"step": "answering", "current": 0, "total": total_q}

    def _run_unit(n: int, qs: list[dict]) -> list[tuple[dict, str, float, int, str | None]]:
        tracker.begin(n)
        try:
            return _answer_batch(qs) if len(qs) > 1 else [_answer_one(qs[0])]
        finally:
            tracker.end(n)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run_unit, n, qs): idxs for n, (idxs, qs) in enumerate(units)}
        for fut in as_completed(futures):
            if job_id and job_id in _cancelled:
                for f in futures:
                    f.cancel()
                raise SwapctlError("cancelled")
            idxs = futures[fut]
            for idx, (q, content, tg, tokens, err) in zip(idxs, fut.result()):
                responses_by_idx[idx] = (q, content, tokens, err)
                m = metas.get(q["id"]) or {}
                sha = runlog.answer_hash(m.get("reasoning", ""), m.get("content_raw") or content)
                m["answer_sha256"] = sha
                same = comparer.check(q["id"], sha, m.get("reasoning", ""),
                                      m.get("content_raw") or content) if comparer else None
                writer.add_question({
                    "id": q["id"], "category": q.get("category"),
                    "difficulty": q.get("difficulty", "medium"),
                    "prompt_sha256": runlog.sha256_text(q["prompt"]),
                    "reasoning": m.get("reasoning", ""), "content": m.get("content_raw") or content,
                    "answer_sha256": sha, "completion_tokens": m.get("completion_tokens", tokens),
                    "prompt_tokens": m.get("prompt_tokens"), "wall_s": m.get("wall_s"),
                    "ttft_s": m.get("ttft_s"), "decode_tps": m.get("decode_tps") or (tg or None),
                    "timings": m.get("timings"), "finish_reason": m.get("finish_reason"),
                    "batched": m.get("batched"), "error": err, "same_as_reference": same,
                })
                if tg > 0:
                    tg_speeds.append(tg)
                    tg_by_idx[idx] = tg
            completed += len(idxs)
            if comparer and comparer.stop_on_diff and comparer.first_diff:
                for f in futures:
                    f.cancel()
                info = comparer.summary()
                info["aborted_after_questions"] = completed
                sampler.stop()
                _safe_write(writer, {"status": "aborted_diff", "finished_at": _now(),
                              "compare": info,
                              "gpu": runlog.compact_series(sampler.samples)})
                info["run_id"] = run_id
                raise runlog.RunDiff(info)
            if job_id:
                avg_tg = round(sum(tg_speeds) / len(tg_speeds), 1) if tg_speeds else 0
                with _lock:
                    j = _jobs.get(job_id)
                    if j is not None:
                        j["progress"] = {
                            "step": "answering",
                            "current": completed,
                            "total": total_q,
                            "tg_speed": avg_tg,
                        }

    responses: list[tuple[dict, str, int, str | None]] = [
        responses_by_idx[i] for i in range(total_q)]

    empty_count = sum(1 for _, c, _, _ in responses if not c.strip())
    if empty_count > len(responses) * 0.2:
        log.warning("%s: %d/%d responses empty — model may not be working", model_id, empty_count, len(responses))

    categories: dict[str, dict] = {}
    difficulties: dict[str, dict] = {}
    details: list[dict] = []
    failed_indices: list[int] = []

    for i, (q, content, tokens, err) in enumerate(responses):
        cat = q["category"]
        diff = q.get("difficulty", "medium")
        if cat not in categories:
            categories[cat] = {"total": 0, "passed": 0, "tokens": 0}
        if diff not in difficulties:
            difficulties[diff] = {"total": 0, "passed": 0}

        # A question the model never got to answer is not a question it got
        # wrong. bonsai timed out on 79 of 149 and scored 37.6 — a number that
        # measured the 300s ceiling, not the model. Errored questions leave the
        # denominator entirely rather than counting against it.
        #
        # But a 400 "exceeds context" is NOT the harness failing: qwen3-next-80b
        # is deployed at 16K and the 10 long-context prompts above that were all
        # dropped, quietly excusing the exact questions it cannot do. Those count
        # as failures and are reported separately so the cause stays visible.
        failed_req = bool(err) and not content.strip()
        ctx_limited = failed_req and _is_context_error(err)
        errored = failed_req and not ctx_limited
        passed = False if errored else _score_answer(q, content)
        # A voided question (its key turned out to be wrong and its prompt must
        # stay unchanged so runs remain comparable) is still asked and logged,
        # but scores for nobody.
        void = bool(q.get("void"))
        if void:
            passed = False
        if not errored and not void:
            categories[cat]["total"] += 1
            categories[cat]["tokens"] += tokens
            difficulties[diff]["total"] += 1
            if passed:
                categories[cat]["passed"] += 1
                difficulties[diff]["passed"] += 1
        elif errored:
            categories[cat].setdefault("errored", 0)
            categories[cat]["errored"] += 1

        details.append({
            "id": q["id"],
            "category": cat,
            "difficulty": diff,
            "passed": passed,
            "errored": errored,
            "void": void,
            "context_limited": ctx_limited,
            "error": err if failed_req else None,
            "judge": None,
            "tokens": tokens,
            "tps": round(tg_by_idx.get(i, 0.0), 2),
            "response": content[:300],
        })

        if not passed and not errored and not void and content.strip():
            failed_indices.append(i)

    # Recorded in the result so a score always says who graded it, and a
    # judge-free score can never pass for a judged one.
    judge_used: str | None = None
    # Generation ends here: everything below is the judge's work, including
    # llama-swap loading it (and later swapping the tested model back), which
    # says nothing about the model under test.
    t_judge0 = time.time()
    judged_count = 0
    if failed_indices:
        judge_used = resolve_judge(model_id)
        if judge_used is None:
            log.warning("LLM judge: no servable judge for %s; %d failed answers left unreviewed",
                        model_id, len(failed_indices))
            failed_indices = []
        else:
            log.info("LLM judge: %s reviewing %d failed answers for %s",
                     judge_used, len(failed_indices), model_id)
            try:
                _chat(endpoint, judge_used, "Say OK", 5, timeout=120.0)
            except Exception:
                log.warning("could not load judge model %s", judge_used)
                judge_used = None
                failed_indices = []

        n_failed = len(failed_indices)
        judged_count = n_failed
        t_judge = time.time()
        with _lock:
            _trackers.pop(job_id, None)
        for ji, i in enumerate(failed_indices):
            if job_id and job_id in _cancelled:
                raise SwapctlError("cancelled")
            if job_id:
                with _lock:
                    j = _jobs.get(job_id)
                    if j is not None:
                        j["progress"] = {
                            "step": "judging", "current": ji, "total": n_failed,
                            "percent": round(ji / n_failed * 100, 1),
                            "eta_sec": round((time.time() - t_judge) / ji * (n_failed - ji)) if ji else None}
            q, content, _, _ = responses[i]
            verdict = _llm_judge(endpoint, q, content, under_test=model_id, judge=judge_used)
            details[i]["judge"] = "pass" if verdict else "fail"
            writer.update_question(q["id"], judge="pass" if verdict else "fail",
                                   judge_model=judge_used)
            if verdict:
                details[i]["passed"] = True
                cat = q["category"]
                diff = q.get("difficulty", "medium")
                categories[cat]["passed"] += 1
                difficulties[diff]["passed"] += 1

    if only_failed and prev_details:
        # merge: keep previously-passing answers, override re-tested ones
        new_by_id = {d["id"]: d for d in details}
        merged_details = []
        categories = {}
        difficulties = {}
        for old in prev_details:
            qid = old["id"]
            d = new_by_id.get(qid, old)
            merged_details.append(d)
            if d.get("void") or d.get("errored"):
                continue
            cat = d["category"]
            diff = d.get("difficulty", "medium")
            categories.setdefault(cat, {"total": 0, "passed": 0, "tokens": 0})
            difficulties.setdefault(diff, {"total": 0, "passed": 0})
            categories[cat]["total"] += 1
            categories[cat]["tokens"] += d.get("tokens", 0) or 0
            difficulties[diff]["total"] += 1
            if d.get("passed"):
                categories[cat]["passed"] += 1
                difficulties[diff]["passed"] += 1
        details = merged_details

    total = sum(c["total"] for c in categories.values())
    total_passed = sum(c["passed"] for c in categories.values())
    total_errored = sum(c.get("errored", 0) for c in categories.values())
    total_ctx_limited = sum(1 for d in details if d.get("context_limited"))
    total_tokens = sum(c.get("tokens", 0) for c in categories.values())
    score = round((total_passed / total) * 100, 1) if total > 0 else 0

    cat_scores = {}
    for cat, vals in categories.items():
        toks = vals.get("tokens", 0)
        cat_scores[cat] = {
            "score": round((vals["passed"] / vals["total"]) * 100, 1) if vals["total"] > 0 else 0,
            "passed": vals["passed"],
            "total": vals["total"],
            "tokens": toks,
            "avg_tokens": round(toks / vals["total"], 1) if vals["total"] > 0 else 0,
        }

    # The benchmark declares a per-category `weight` that nothing has ever read, so
    # every category counted equally in `score` — including knowledge and structured,
    # which every model in the fleet answers perfectly and which therefore contribute
    # no ranking information at all. Report a weighted score alongside the raw one so
    # saturated or use-case-irrelevant categories can be discounted without changing
    # what `score` has always meant.
    weights = {c: float((v or {}).get("weight", 1.0))
               for c, v in (bench.get("categories") or {}).items()}
    num = sum(cat_scores[c]["score"] * weights.get(c, 1.0) for c in cat_scores)
    den = sum(weights.get(c, 1.0) for c in cat_scores)
    weighted_score = round(num / den, 1) if den else score

    diff_scores = {}
    for diff, vals in difficulties.items():
        diff_scores[diff] = {
            "score": round((vals["passed"] / vals["total"]) * 100, 1) if vals["total"] > 0 else 0,
            "passed": vals["passed"],
            "total": vals["total"],
        }

    t_end = time.time()
    new_wall = round(t_end - t_start)
    new_gen = round(t_judge0 - t_start)
    new_judge = round(t_end - t_judge0)
    if only_failed and prev_details and rec:
        prev = (rec.test_results or {}).get("intelligence") or {}
        prev_wall = prev.get("wall_duration") or prev.get("duration")
        wall_duration = prev_wall if prev_wall else new_wall
        if prev_wall and "gen_duration" in prev:
            gen_duration, judge_duration = prev.get("gen_duration"), prev.get("judge_duration")
        elif prev_wall:
            gen_duration, judge_duration = None, None  # legacy run: split unknown
        else:
            gen_duration, judge_duration = new_gen, new_judge
    else:
        wall_duration, gen_duration, judge_duration = new_wall, new_gen, new_judge
    # `duration` is the generation-only time (None-safe fallback to wall for
    # a partial re-run of a legacy result whose split is unknown).
    duration = gen_duration if gen_duration is not None else wall_duration

    sampler.stop()
    for d in details:
        writer.update_question(d["id"], passed=d["passed"], errored=d["errored"])
    compare_info = comparer.summary() if comparer else None
    run_file = _safe_write(writer, {
        "status": "complete", "finished_at": _now(), "duration": duration,
        "gen_duration": gen_duration, "judge_duration": judge_duration,
        "judged_count": judged_count, "wall_duration": wall_duration,
        "score": score, "passed": total_passed, "total": total,
        "judge_model": judge_used, "compare": compare_info,
        "gpu": runlog.compact_series(sampler.samples),
    })

    return {
        "run_id": run_id if run_file else None,
        "compare": compare_info,
        "score": score,
        # A run that lost a chunk of its questions to timeouts is not a
        # measurement. Report it loudly rather than letting the score stand alone.
        "errored_questions": total_errored,
        # counted as failures, but reported so a too-small --ctx-size is visible
        # rather than being read as the model being bad at long context
        "context_limited_questions": total_ctx_limited,
        "degraded": total_errored > 0.1 * (total + total_errored),
        "weighted_score": weighted_score,
        "category_weights": weights,
        "passed": total_passed,
        "total": total,
        "duration": duration,
        "gen_duration": gen_duration,
        "judge_duration": judge_duration,
        "judged_count": judged_count,
        "wall_duration": wall_duration,
        "total_tokens": total_tokens,
        "avg_tokens": round(total_tokens / total, 1) if total > 0 else 0,
        # Decode speed was already being measured on every question and thrown
        # away at the response tuple; only the progress bar ever saw it. A
        # ranking with intelligence but no speed cannot be acted on, since the
        # whole fleet trades one against the other.
        #
        # Median, not mean: single-run decode on this hardware scatters wildly
        # (flash-next spanned 25.8-39.2 t/s across three identical runs), and one
        # slow question with a long prefill drags a mean where it does not drag a
        # median.
        **_speed_summary(tg_speeds),
        "judge_model": judge_used,
        "tested_at": _now(),
        "categories": cat_scores,
        "difficulties": diff_scores,
        "details": details,
    }


def iq_duration(iq: dict | None) -> float | None:
    """Generation-only IQ time: the tested model's answers, judge work excluded.

    A result stamped by the split carries `gen_duration` (None = could not be
    reconstructed, never guessed). A result predating the split has no such key
    and only the old wall-clock `duration`, judge included, which is returned
    as the best available number.
    """
    if not isinstance(iq, dict):
        return None
    if "gen_duration" in iq:
        return iq["gen_duration"]
    return iq.get("duration")


def suite_throughput(iq_res: dict) -> float | None:
    """Tokens generated per second of suite wall clock.

    The per-request decode median answers "how fast is one answer", and it is
    the wrong number for a server that batches: the suite sends
    `parallel_slots` questions at once, so a batching engine answers four
    together and each request sees its share of the batch. halogen measured
    14.4 t/s that way while doing 2.4x the work of a flash-next measured at
    38.5 — the median had it backwards. A llama-server at `--parallel 1`
    queues the same four and answers them one by one at full speed, so its
    median is unaffected, which is why the gap went unnoticed.

    Total tokens over elapsed time cannot be distorted by concurrency. It does
    include prefill, so it understates pure decode, but equally for every
    model, which is what a comparison needs. None when there is nothing to
    divide.
    """
    dur = iq_duration(iq_res) or 0
    if "outcomes" in iq_res and dur > 0:       # IQ v3 stores the average, not every answer
        return round(iq_res["avg_tokens"] * iq_res["total"] / dur, 1)
    det = iq_res.get("details") or []
    if not det or not dur or dur <= 0:
        return None
    tokens = sum(d.get("tokens") or 0 for d in det)
    if tokens <= 0:
        return None
    return round(tokens / dur, 1)


def batched_speed(iq_res: dict) -> bool:
    """Whether the per-request median understates what the server delivered.

    Throughput above the per-request speed is only possible when several
    requests were served at once. Every llama-server in the fleet shows the
    opposite — throughput below per-request, because it answers one at a time
    and throughput includes prefill — so this singles out a batching engine.
    """
    per_req = iq_res.get("decode_tps") or 0
    thr = suite_throughput(iq_res)
    return bool(per_req and thr and thr > per_req)


def _speed_summary(tg_speeds: list[float]) -> dict:
    """Decode-speed summary over every question in a run."""
    if not tg_speeds:
        return {"decode_tps": 0.0, "decode_tps_mean": 0.0, "decode_samples": 0}
    s = sorted(tg_speeds)
    n = len(s)
    median = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    return {
        "decode_tps": round(median, 1),
        "decode_tps_mean": round(sum(s) / n, 1),
        "decode_samples": n,
    }


def _settings_snapshot(rec) -> dict:
    if not rec:
        return {}
    return {
        "reasoning_format": rec.reasoning_format,
        "reasoning_effort": rec.reasoning_effort,
        "system_prompt": (rec.system_prompt or "")[:80],
        "temp": getattr(rec, "sampling_temp", None),
        "top_k": getattr(rec, "sampling_top_k", None),
        "top_p": getattr(rec, "sampling_top_p", None),
        "min_p": getattr(rec, "sampling_min_p", None),
        "repeat_penalty": getattr(rec, "sampling_repeat_penalty", None),
    }


def _append_history(model_id: str, test_type: str, result: dict, backend: str | None = None) -> None:
    from . import registry as _reg
    rec = _reg.get(model_id)
    settings_snapshot = _settings_snapshot(rec)
    entry = {
        "ts": _now(),
        "model_id": model_id,
        "test_type": test_type,
        "backend": backend,
        "score": result.get("score"),
        "passed": result.get("passed"),
        "total": result.get("total"),
        "tg_speed": result.get("tg_speed"),
        "pp_speed": result.get("pp_speed"),
        "duration": result.get("duration"),
        "categories": {k: v.get("score") for k, v in (result.get("categories") or {}).items()},
        "settings": settings_snapshot,
    }
    if test_type == "intelligence" and "gen_duration" in result:
        for k in ("gen_duration", "judge_duration", "judged_count", "wall_duration"):
            entry[k] = result.get(k)
    # Pointer to the full answer record; absent on old lines and on runs that
    # produced none, which the UI treats as before.
    if result.get("run_id"):
        entry["run_id"] = result["run_id"]
        cmp_ = result.get("compare") or {}
        if cmp_:
            entry["identical_to"] = cmp_.get("identical_to")
            entry["compared_to"] = cmp_.get("reference_run")
            entry["first_diff"] = (cmp_.get("first_diff") or {}).get("id")
            entry["identical_count"] = cmp_.get("identical_count")
            entry["different_count"] = cmp_.get("different_count")
    try:
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with HISTORY_PATH.open("a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        log.exception("failed to append test history")


def _update_registry(model_id: str, test_type: str, result: dict, backend: str | None = None) -> None:
    with _registry_lock:            # two tests may end at the same moment
        _store_result(model_id, test_type, result, backend)


def _store_result(model_id: str, test_type: str, result: dict, backend: str | None = None) -> None:
    from . import registry

    rec = registry.get(model_id)
    if rec is None:
        return

    if test_type == "speed":
        # The run goes onto speed_history (raw requests into a run file); the
        # job keeps the stored entry only, not the per-request records.
        from . import speedtest
        entry = speedtest.store(model_id, result, result.pop("_run_id", ""))
        result.clear()
        result.update(entry)
        head = entry.get("headline") or {}
        _append_history(model_id, "speed", {"tg_speed": head.get("c1_decode"),
                                            "duration": entry.get("duration_s"),
                                            "run_id": entry.get("run_id")}, entry.get("preset"))
        return

    tr = rec.test_results or {}

    if test_type == "agentic":
        tr["agentic"] = result
    elif test_type in ("iq3", "agent3"):
        if not result.get("quick") or not tr.get("iq3") or tr["iq3"].get("quick"):    # an estimate never replaces a full score
            tr[test_type] = result
    elif test_type == "intelligence":
        tr["intelligence"] = result

    rec.test_results = tr
    registry.upsert(rec)
    _append_history(model_id, test_type, result, backend)


def _process_job(job: dict) -> None:
    model_id = job["model_id"]
    test_type = job["test_type"]
    backend = job.get("backend")

    with _lock:
        job["status"] = "running"
        job["started_at"] = _now()

    try:
        if test_type != "speed":  # the speed test does this itself, once it holds the GPU lock
            from . import speedtest
            speedtest.free_discrete_card(model_id)
        if test_type == "speed":
            result = _run_speed(job)
            _update_registry(model_id, "speed", result)
        elif test_type == "agentic":
            result = _run_agentic_test(model_id, job_id=job.get("job_id", ""))
            _update_registry(model_id, "agentic", result)
        elif test_type in ("iq3", "agent3"):
            result = job.pop("partial", None) or {}
            if test_type == "iq3" and not result:
                result = _run_iq3(job, "iq3")
                _update_registry(model_id, "iq3", result)     # kept even if the agent tasks then fail
            from . import iq3
            if test_type == "agent3" or (iq3.agent_available() and not result.get("quick")):
                job["partial"] = result          # a repeat then needs only the agent tasks
                agent = _run_iq3(job, "agent3")
                del job["partial"]
                _update_registry(model_id, "agent3", agent)
                result = {**result, "agent": agent}
        elif test_type == "intelligence":
            result = _run_intelligence_test(
                model_id, job_id=job.get("job_id", ""), only_failed=job.get("only_failed", False),
                reference_run=job.get("reference_run", ""),
                stop_on_diff=job.get("stop_on_diff", False))
            _update_registry(model_id, "intelligence", result)
            if result.get("compare"):
                with _lock:
                    job["compare"] = result["compare"]
            if job.get("profile") and result.get("run_id"):
                _profile_after(model_id, result["run_id"], job)
        else:
            raise SwapctlError(f"unknown test type: {test_type}")

        with _lock:
            if job["job_id"] in _cancelled:
                _cancelled.discard(job["job_id"])
            else:
                job["status"] = "done"
                job["result"] = result
                job["finished_at"] = _now()

    except runlog.RunDiff as exc:
        # Not a failure: the run did its job and found the builds differ.
        with _lock:
            _cancelled.discard(job.get("job_id", ""))
            job["status"] = "diff"
            job["compare"] = exc.info
            job["run_id"] = exc.info.get("run_id")
            job["finished_at"] = _now()
    except Exception as exc:
        log.exception("test failed for %s", model_id)
        with _lock:
            _cancelled.discard(job.get("job_id", ""))
            if job["status"] not in FINISHED and job.get("shared") and not job.get("alone"):
                # Memory is common to both cards, so the neighbour may be the cause.
                job.update(status="queued", alone=True, shared=False, loaded=False, started_at=None,
                           progress=None, note=f"repeating alone after: {exc}"[:300])
                _queue.insert(0, job)
            elif job["status"] not in FINISHED:
                job["status"] = "error"
                job["error"] = str(exc)
                job["finished_at"] = _now()
    finally:
        with _lock:
            _trackers.pop(job.get("job_id", ""), None)


def _run_speed(job: dict) -> dict:
    """Speed test (app.speedtest) with its progress shown on the job."""
    from . import speedtest

    job_id = job["job_id"]
    model_id = job["model_id"]

    def progress(p: dict) -> None:
        with _lock:
            job["progress"] = p

    result = speedtest.run(model_id, job.get("preset") or "quick", progress=progress,
                           cancelled=lambda: job_id in _cancelled)
    result["_run_id"] = runlog.make_run_id(model_id, job_id)
    return result


def _run_iq3(job: dict, part: str) -> dict:
    """The IQ questions ("iq3") or the tool-use tasks ("agent3") of app.iq3; both are private to the node."""
    from . import iq3
    from .config import get_iq_parallel, get_parallel_slots

    job_id, model_id = job["job_id"], job["model_id"]

    def progress(tracker, step: str, done: int, total: int) -> None:
        with _lock:
            if tracker is not None:
                _trackers[job_id] = tracker
            job["progress"] = {"step": step, "current": done, "total": total}
            first = not job.get("loaded") and (step == "answering" or done > 0)
            if first:
                job["loaded"] = True
        if first:
            _ensure_worker()            # the other card may have waited for this model to load

    workers = max(1, get_parallel_slots()) if get_iq_parallel() else 1
    more = {}
    if part == "iq3" and job.get("quick"):
        from . import registry
        old = (getattr(registry.get(model_id), "test_results", None) or {}).get("iq3")
        more = {"quick": True, "fresh": bool(old)}     # asked for again: new answers
    try:
        res = (iq3.run if part == "iq3" else iq3.run_agent)(
                      settings.swap_endpoint, model_id, runlog.make_run_id(model_id, job_id),
                      min(workers, _sessions(model_id) or workers),
                      progress=progress, cancelled=lambda: job_id in _cancelled, engine=weights_of(model_id), **more)
    except iq3.Stopped:
        raise SwapctlError("cancelled") from None
    return {**res, "tested_at": _now(), "engine": engine_sig(model_id)}


def _cmd(model_id: str) -> str:
    from . import swap_config

    try:
        return str((swap_config.all_models().get(model_id) or {}).get("cmd") or "")
    except Exception:
        return ""


def _sessions(model_id: str) -> int:
    """Requests the server answers at once, 0 if its command does not say. More would only wait in its queue."""
    m = re.search(r"\s(?:--sessions|--parallel|-np)[ =](\d+)", _cmd(model_id))
    return int(m[1]) if m else 0


def cmd_sig(cmd: str) -> str:
    """Identity of an engine and its settings; ports, names and cache places do not change an answer."""
    cmd = re.sub(r"\s--?(?:port|host|alias|served-model-name|cache-disk\S*)[ =]\S+", "", " ".join(cmd.replace("\\\n", " ").split()))
    cmd = re.sub(r"\S+-ram-gate \d+ ", "", cmd)                    # start-up check, not part of the engine
    cmd = re.sub(r"\S*/([^/\s]+\.(?:gguf|safetensors))", r"\1", cmd)   # a moved file is the same file
    return hashlib.sha256(cmd.encode()).hexdigest()[:16]


def weights_of(model_id: str) -> str:
    """The model files a server loads. Saved answers stay good for them, whatever the engine version."""
    return " ".join(sorted(set(re.findall(r"([^/\s=]+\.(?:gguf|safetensors))", _cmd(model_id)))))


def engine_sig(model_id: str) -> str:
    return cmd_sig(_cmd(model_id))


def _with_eta(job: dict) -> dict:
    """The job as shown: percent and time left computed now. Call with _lock held."""
    job = dict(job)
    tracker = _trackers.get(job.get("job_id", ""))
    if tracker is not None and job.get("status") == "running" and isinstance(job.get("progress"), dict):
        job["progress"] = {**job["progress"], **tracker.snapshot()}
    return job


def placement(model_id: str) -> tuple[str, float]:
    """(card, size in GB) of a model; card is "igpu", "dgpu" or "both"."""
    from . import registry, swap_config

    try:
        rec = registry.get(model_id)
        size = (getattr(rec, "size_bytes", 0) or 0) / 2**30
        return swap_config.device_of(swap_config.all_models().get(model_id) or {}), size
    except Exception:
        log.exception("cannot place %s, its test runs alone", model_id)
        return "both", 0.0


def _may_start(job: dict, running: list[dict]) -> bool:
    """Whether a queued job may start beside the running ones."""
    if not running:
        return True
    if len(running) > 1:
        return False
    other = running[0]
    if any(j["test_type"] not in SHAREABLE or j.get("alone") for j in (job, other)):
        return False
    if {job.get("device"), other.get("device")} != {"igpu", "dgpu"}:
        return False
    if job["device"] == "igpu":
        # The discrete card's model already holds host memory; a big model loading now could take the rest.
        return 0 < job.get("size_gb", 0) <= settings.test_share_max_gb
    # The other way round the start-up check of the discrete card sees what is really free, once the big one is in.
    return bool(other.get("loaded"))


def _next_job() -> dict | None:
    """The next job to start, or None. Call with _lock held.

    Queue order is kept per card: a job may pass only those that wait for a card it does not use."""
    running = list(_running.values())
    waiting: set[str] = set()
    for job in _queue:
        dev = job.get("device", "both")
        if dev in waiting or "both" in waiting:
            continue
        if _may_start(job, running):
            return job
        busy = {j.get("device") for j in running}
        if job["test_type"] not in SHAREABLE or job.get("alone") or dev == "both" or dev not in busy:
            return None                 # it waits for the whole machine or for memory: nobody passes it
        waiting.add(dev)
    return None


def _publish() -> None:
    """Tell the virtual model "auto" which cards the tests use."""
    from . import auto
    auto.publish_tests(list(_running.values()))


def _work(job: dict) -> None:
    try:
        _process_job(job)
    finally:
        with _lock:
            _running.pop(job["job_id"], None)
            _publish()
        _ensure_worker()


def _ensure_worker() -> None:
    """Start every queued job that may run now."""
    while True:
        with _lock:
            job = _next_job()
            if job is None:
                return
            _queue.remove(job)
            for j in _running.values():
                j["shared"] = True
            job["shared"] = bool(_running)
            _running[job["job_id"]] = job
            _publish()
        threading.Thread(target=_work, args=(job,), daemon=True).start()


def _run_agentic_test(model_id: str, scenario: str = "s2", job_id: str = "") -> dict:
    """Three episodes of the tool-driven repair task, scored on EFFICIENCY.

    Solving is a gate, not the measure: both models tested solve every episode of
    both scenarios, so a pass/fail score is a ceiling. What separates them is how
    many turns it takes — 9 vs 14 on the harder scenario — which is exactly what
    the fleet's earlier agentic comparison found (8 turns against 14 on a buggy
    pytest suite, where static coding scores had been identical).

    score = solve rate x (reference turns / turns actually used), capped at 100,
    where the reference is the fewest turns a correct solve needs: read the tests,
    read the sources, write the fixes, run them.
    """
    from .agentic import run_agentic

    run_id = runlog.make_run_id(model_id, job_id)
    writer = runlog.RunWriter(run_id, {
        "model_id": model_id, "test_type": "agentic", "started_at": _now(),
        "settings": {"scenario": scenario, **_settings_snapshot(_agentic_rec(model_id))},
        "environment": runlog.fingerprint(model_id),
    })
    sampler = runlog.GpuSampler()
    sampler.start()
    episodes = []
    try:
        for n in range(3):
            ep = run_agentic(settings.swap_endpoint, model_id, scenario=scenario)
            episodes.append(ep)
            writer.add_question({
                "id": f"episode{n + 1}", "episode": ep,
                "answer_sha256": runlog.sha256_text(json.dumps(ep, sort_keys=True, default=str)),
            })
    finally:
        sampler.stop()
        run_file = _safe_write(writer, {
            "status": "complete" if len(episodes) == 3 else "aborted",
            "finished_at": _now(), "gpu": runlog.compact_series(sampler.samples)})
    res = _score_agentic(episodes, scenario=scenario)
    res["run_id"] = run_id if run_file else None
    return res


def _agentic_rec(model_id: str):
    from . import registry as _reg
    return _reg.get(model_id)


def _profile_after(model_id: str, run_id: str, job: dict) -> None:
    """Opt-in decode slice, run after the scored part so it cannot perturb timing."""
    try:
        path = runlog.profile_slice(settings.swap_endpoint.rstrip("/"), model_id, run_id,
                                    chat=_chat)
        with _lock:
            job["profile"] = str(path)
    except Exception as exc:
        log.exception("profile slice failed for %s", model_id)
        with _lock:
            job["profile_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"


def _score_agentic(episodes: list[dict], scenario: str = "s2") -> dict:
    """Turn episode records into a score. Kept separate from running them so the
    scoring rules can be tested without a model behind them."""
    # The reference must stay BELOW what models actually achieve, or everyone at
    # or under it scores 100 and the efficiency signal disappears. With the token
    # cap lifted qwen3.8-27b solves s2 in 4 turns, so 5 was already inside the
    # dead zone. 3 is the floor a correct solve needs: read, fix, verify.
    reference = {"s1": 2, "s2": 3}.get(scenario, 3)
    # Episodes that died on a transport error measure the infrastructure, not the
    # model — ornith once scored 33.3 because two of three runs hit an HTTP error
    # mid-episode and were counted as failures to solve. Exclude them; if every
    # episode errored there is nothing to report.
    usable = [e for e in episodes if not e.get("errored")]
    solved = [e for e in usable if e["solved"]]
    rate = (len(solved) / len(usable)) if usable else 0.0
    avg_turns = (sum(e["turns"] for e in solved) / len(solved)) if solved else None
    efficiency = min(1.0, reference / avg_turns) if avg_turns else 0.0
    return {
        "score": round(100.0 * rate * efficiency, 1),
        "solve_rate": round(100.0 * rate, 1),
        "avg_turns": round(avg_turns, 1) if avg_turns else None,
        "reference_turns": reference,
        "scenario": scenario,
        "solved": len(solved),
        "episodes": len(episodes),
        "errored_episodes": len(episodes) - len(usable),
        "malformed_episodes": sum(
            1 for e in episodes
            if str(e.get("stop_reason", "")).startswith("malformed_output")),
        "avg_tool_calls": round(sum(e.get("tool_calls", 0) for e in solved) / len(solved), 1) if solved else None,
        "duration": round(sum(e.get("duration", 0) for e in episodes)),
        "detail": episodes,
    }


def _validate_reference(model_id: str, reference_run: str, only_failed: bool) -> None:
    """Refuse a bad comparison now, at the API, rather than after a model load."""
    from . import registry as _reg
    ref_id = runlog.find_reference(reference_run, model_id, "intelligence", HISTORY_PATH)
    ref = runlog.load_run(ref_id)
    rec = _reg.get(model_id)
    thinking = bool(rec and rec.reasoning_format and rec.reasoning_format != "off")
    runlog.check_settings(ref["header"], _iq_run_settings(rec, thinking), None)


def enqueue(
    model_id: str,
    test_type: str = "speed",
    backend: str | None = None,
    only_failed: bool = False,
    reference_run: str = "",
    stop_on_diff: bool = False,
    profile: bool = False,
    preset: str = "",
    night: bool = False,
    quick: bool = False,
) -> str:
    if test_type == "speed":
        from . import speedtest
        speedtest.plan(preset or "quick")  # unknown preset -> SwapctlError now, not in the worker
    if test_type in ("iq3", "agent3"):
        from . import iq3
        if not (iq3.available() if test_type == "iq3" else iq3.agent_available()):
            raise SwapctlError(f"the IQ v3 questions are not installed in {iq3.SUITE}")
    if reference_run:
        if test_type != "intelligence":
            raise SwapctlError("reference_run is only supported for intelligence runs")
        _validate_reference(model_id, reference_run, only_failed)
    job_id = uuid.uuid4().hex[:12]
    device, size_gb = placement(model_id)
    job = {
        "job_id": job_id,
        "model_id": model_id,
        "device": device,
        "night": night,
        "quick": quick,
        "size_gb": round(size_gb, 1),
        "test_type": test_type,
        "backend": backend,
        "only_failed": only_failed,
        "reference_run": reference_run,
        "stop_on_diff": stop_on_diff,
        "profile": profile,
        "preset": (preset or "quick") if test_type == "speed" else "",
        "status": "queued",
        "queued_at": _now(),
        "started_at": None,
        "finished_at": None,
        "result": None,
        "error": None,
    }
    with _lock:
        _jobs[job_id] = job
        _queue.append(job)
    _ensure_worker()
    return job_id


def enqueue_batch(
    model_ids: list[str],
    test_type: str = "speed",
    backend: str | None = None,
) -> str:
    batch_id = uuid.uuid4().hex[:12]
    job_ids = []
    for mid in model_ids:
        jid = enqueue(mid, test_type, backend)
        with _lock:
            _jobs[jid]["batch_id"] = batch_id
        job_ids.append(jid)

    batch = {
        "job_id": batch_id,
        "model_ids": model_ids,
        "test_type": test_type,
        "backend": backend,
        "status": "running",
        "queued_at": _now(),
        "child_jobs": job_ids,
    }
    with _lock:
        _jobs[batch_id] = batch
    return batch_id


def get_status(job_id: str) -> dict | None:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        job = _with_eta(job)
    if "child_jobs" in job:
        children = [get_status(jid) for jid in job["child_jobs"]]
        done = sum(1 for c in children if c and c.get("status") in ("done", "error", "diff"))
        total = len(children)
        job["progress"] = f"{done}/{total}"
        if done == total:
            job["status"] = "done"
        job["children"] = children
    return job


def list_jobs() -> list[dict]:
    with _lock:
        return [_with_eta(j) for j in _jobs.values() if "batch_id" not in j]


def queue_length() -> int:
    with _lock:
        return len(_queue)


def cancel_job(job_id: str) -> bool:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return False
        if job.get("status") == "queued":
            if job in _queue:
                _queue.remove(job)
            job["status"] = "cancelled"
            job["finished_at"] = _now()
            return True
        if job.get("status") == "running":
            _cancelled.add(job_id)
            job["status"] = "cancelled"
            job["finished_at"] = _now()
            return True
        if "child_jobs" in job:
            for cid in job["child_jobs"]:
                child = _jobs.get(cid)
                if child and child.get("status") in ("queued", "running"):
                    if child in _queue:
                        _queue.remove(child)
                    if child.get("status") == "running":
                        _cancelled.add(cid)
                    child["status"] = "cancelled"
                    child["finished_at"] = _now()
            job["status"] = "cancelled"
            return True
    return False


def active_jobs() -> tuple[list[dict], list[dict]]:
    """(night jobs, other jobs) that run or wait."""
    with _lock:
        act = [dict(j) for j in _jobs.values() if "child_jobs" not in j and j.get("status") in ("running", "queued")]
    return [j for j in act if j.get("night")], [j for j in act if not j.get("night")]


def take_finished_night_jobs() -> list[dict]:
    """Night jobs that ended since the last call."""
    with _lock:
        out = [j for jid, j in _jobs.items() if j.get("night") and j.get("status") in FINISHED
               and jid not in _running and not j.get("reported")]
        for j in out:
            j["reported"] = True
        return [dict(j) for j in out]


def pause_job(job_id: str, why: str) -> None:
    """Break a job off for somebody else; the next test of this model goes on from the saved answers."""
    with _lock:
        job = _jobs.get(job_id)
        if job is None or job.get("status") not in ("running", "queued"):
            return
        if job in _queue:
            _queue.remove(job)
        else:
            _cancelled.add(job_id)
        job.update(status="paused", note=f"paused: {why}", finished_at=_now())
    _ensure_worker()


def cancel_all() -> int:
    with _lock:
        count = 0
        for job in list(_queue):
            job["status"] = "cancelled"
            job["finished_at"] = _now()
            count += 1
        _queue.clear()
        for job in _jobs.values():
            if job.get("status") == "running":
                _cancelled.add(job["job_id"])
                job["status"] = "cancelled"
                job["finished_at"] = _now()
                count += 1
            elif "child_jobs" in job and job.get("status") not in FINISHED:
                job["status"] = "cancelled"
        return count


def clear_finished() -> int:
    with _lock:
        to_remove = [jid for jid, j in _jobs.items() if j.get("status") in FINISHED]
        for jid in to_remove:
            del _jobs[jid]
        return len(to_remove)
