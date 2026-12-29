"""Service for the virtual model "auto" (see app.auto): an OpenAI/Anthropic compatible proxy
in front of llama-swap. Real model names pass through unless development holds their card."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from . import auto, pool
from .config import settings

log = logging.getLogger("uvicorn.error")
chooser = auto.Chooser()
HOP = {"host", "content-length", "connection", "transfer-encoding", "keep-alive", "upgrade", "te", "trailer",
       "proxy-authorization", "proxy-authenticate"}
LOAD_ERRORS = {500, 502, 503, 504}
WATCH_S = 3.0
FULL_WAIT_S = 300.0      # llama-swap refuses more than 10 requests at once for one model (429); wait this long for room
FULL_STEP_S = 1.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0),
                                       limits=httpx.Limits(max_connections=None))
    yield
    await app.state.http.aclose()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "server_error" if status >= 500 else "invalid_request_error"}},
                        status_code=status)


def _members(name: str, s: dict) -> set[str]:
    """The real models that may answer for "auto" or "pool"."""
    picked = {s[k] for k in auto.SLOTS} if name == auto.NAME else {auto.POOL}
    if auto.POOL in picked:
        picked |= {s["pool_first"], s["pool_second"]}
    return picked - {"", auto.POOL}


def _sees_images(model: str, entries: dict) -> bool:
    """llama-swap says it for its own models; one on the peer shows it by its --mmproj."""
    if "image" in ((entries.get(model) or {}).get("architecture") or {}).get("input_modalities", []):
        return True
    return "--mmproj" in str((auto.models().get(model) or {}).get("cmd") or "").split()


@app.get("/v1/models")
async def list_models(request: Request):
    r = await request.app.state.http.get(settings.swap_endpoint.rstrip("/") + "/v1/models")
    data = r.json()
    s = auto.get_settings()
    entries = {str(x.get("id")): x for x in data.get("data") or []}
    names = [auto.NAME] * any(s[k] for k in auto.SLOTS) + [auto.POOL] * bool(s["pool_first"] or s["pool_second"])
    own = []
    for n in names:
        sees = all(_sees_images(m, entries) for m in _members(n, s))
        own.append({"id": n, "object": "model", "created": 0, "owned_by": "swapctl",
                    "architecture": {"input_modalities": ["text", "image"] if sees else ["text"],
                                     "modality": "text+image->text" if sees else "text->text",
                                     "output_modalities": ["text"]},
                    "capabilities": {"vision": sees}})
    data["data"] = own + (data.get("data") or [])
    return data


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/back")
@app.post("/back")
async def back(request: Request):
    """For the Options page: go to the best free model now (POST), how that goes (GET)."""
    if not request.client or request.client.host not in ("127.0.0.1", "::1", "testclient"):
        return error(403, "only from this machine")
    return await run_in_threadpool(chooser.go_back) if request.method == "POST" else chooser.back


async def _send(request: Request, model: str, body: bytes) -> httpx.Response:
    http = request.app.state.http
    headers = [(k, v) for k, v in request.headers.items() if k.lower() not in HOP]
    url = auto.endpoint(model) + request.url.path + (f"?{request.url.query}" if request.url.query else "")
    return await http.send(http.build_request(request.method, url, headers=headers, content=body), stream=True)


class _Relay(StreamingResponse):
    """Always closes the upstream answer, also when the client left before the first byte."""
    closing = None

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.closing()


async def _send_watched(request: Request, model: str, body: bytes) -> httpx.Response:
    """Like _send, but gives up when the card disappears: its server then hangs instead of failing."""
    task = asyncio.create_task(_send(request, model, body))
    cards = auto._split(auto.device(model))
    try:
        while not (await asyncio.wait({task}, timeout=WATCH_S))[0]:
            if cards & set(await run_in_threadpool(auto.missing)):
                raise httpx.ConnectError("the card is not connected any more")
        return task.result()
    finally:
        if not task.done():
            task.cancel()


def _reply(r: httpx.Response, model: str, finish) -> StreamingResponse:
    """finish(first and last part of the answer) runs when it has ended."""
    head, tail = b"", b""

    async def body():
        nonlocal head, tail
        async for part in r.aiter_raw():
            if len(head) < 4096:
                head += part[:4096]
            tail = (tail + part)[-4096:]
            yield part

    async def closing():
        finish(head + b"\n" + tail)
        with anyio.CancelScope(shield=True):
            await r.aclose()
    headers = {k: v for k, v in r.headers.items() if k.lower() not in HOP}
    out = _Relay(body(), status_code=r.status_code, headers=headers | {"x-auto-model": model})
    out.closing = closing
    return out


@app.post("/v1/{path:path}")
async def proxy(request: Request, path: str):
    raw = await request.body()
    try:
        data = json.loads(raw)
        name = data["model"]
        assert isinstance(name, str)
    except (ValueError, KeyError, TypeError, AssertionError):
        return error(400, "the request needs a JSON body with a model name")

    if name not in (auto.NAME, auto.POOL):
        model = auto.resolve(name)
        if model not in auto.models():
            return error(404, f"unknown model: {name}")
        held = await run_in_threadpool(auto.taken)
        hit = [f"{c}: {held[c]}" for c in sorted(auto._split(auto.device(model))) if c in held]
        if hit:
            return error(503, f"{name} is not available now ({', '.join(hit)})")
        if name.startswith("xtx/"):
            raw = json.dumps({**data, "model": model}).encode()
        try:
            return _reply(await _send(request, model, raw), model, lambda text: None)
        except httpx.HTTPError as exc:
            return error(502, f"{model}: {exc or type(exc).__name__}")

    tried: tuple[str, ...] = ()
    full: tuple[str, ...] = ()   # pool models that refused with "too many requests"
    waited = 0.0
    while True:
        cid = ""
        model, why = (auto.POOL, {}) if name == auto.POOL or full else await run_in_threadpool(chooser.pick, tried)
        if model == auto.POOL:
            cid = pool.conversation(request.headers, data)
            model, reason = await run_in_threadpool(chooser.pick_pool, cid, len(raw) // 4, tried)
            why = {auto.POOL: reason}
            if reason.startswith("moved"):
                log.info("pool: %s -> %s, %s", cid[:8], model, reason)
        if not model and full and waited < FULL_WAIT_S:
            await asyncio.sleep(FULL_STEP_S)
            waited += FULL_STEP_S
            tried = tuple(m for m in tried if m not in full)
            full = ()
            if await request.is_disconnected():
                return error(499, "the client left")
            continue
        if not model and full:
            return error(429, f"all models of \"{name}\" are full")
        if not model:
            text = "; ".join(f"{m}: {w}" for m, w in why.items()) or "no model is chosen on the Options page"
            return error(503, f"no model for \"{name}\" is available now ({text})")
        began = time.monotonic()
        try:
            r = await _send_watched(request, model, json.dumps({**data, "model": model}).encode())
        except BaseException as exc:
            chooser.done(model, auto.RESTART_S if isinstance(exc, httpx.HTTPError) else 0, cid)
            if not isinstance(exc, httpx.HTTPError):
                raise
            log.warning("auto: %s did not answer: %r", model, exc)
        else:
            if r.status_code == 429:
                await r.aclose()
                chooser.done(model, cid=cid)
                if cid:          # the pool: the other card takes it, or it waits when both are full
                    full += (model,)
                    tried += (model,)
                    continue
                # A single model: wait. Another one would push it off the card while it answers.
                if waited >= FULL_WAIT_S:
                    return error(429, f"{model} is full")
                await asyncio.sleep(FULL_STEP_S)
                waited += FULL_STEP_S
                if await request.is_disconnected():
                    return error(499, "the client left")
                continue
            if r.status_code not in LOAD_ERRORS:
                chooser.answered(model)
                log.info("%s -> %s%s", name, model, f" ({cid[:8]})" if cid else "")

                def finish(text: bytes) -> None:
                    try:
                        said = chooser.learn(model, cid, time.monotonic() - began, text) if cid else ""
                        if said:
                            log.info("pool: %s on %s: %s", cid[:8], model, said)
                    finally:
                        chooser.done(model, cid=cid)
                return _reply(r, model, finish)
            text = (await r.aread())[:300]
            await r.aclose()
            chooser.done(model, await run_in_threadpool(auto.cooldown, model, text), cid)
            log.warning("auto: %s answered %s: %r", model, r.status_code, text)
        tried += (model,)
