"""What nginx cannot do: merge replies from every engine, and dispatch on the
request body's `model` field. Speech output lives in speech.py. docs/gateway.md
"""

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

import speech

# What prometheus_client emits, and what a scraper expects back.
PROMETHEUS_CONTENT_TYPE = "text/plain; version=1.0.0; charset=utf-8"

# Not "engine": stt's vLLM already uses that label.
UPSTREAM_LABEL = "upstream"


def _parse_upstreams(raw: str) -> list[tuple[str, str]]:
    """"name=url,name=url" -> [(name, url)], order preserved."""
    upstreams = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, url = item.partition("=")
        upstreams.append((name.strip(), url.strip().rstrip("/")))
    return upstreams


UPSTREAMS = _parse_upstreams(os.environ["ROUTER_UPSTREAMS"])

# Metadata calls: slower than this means wedged.
TIMEOUT_S = 10.0
# Inference: matches nginx's proxy_read_timeout, since the shorter would decide.
INFERENCE_TIMEOUT_S = 900.0
INFERENCE_TIMEOUT = httpx.Timeout(INFERENCE_TIMEOUT_S, connect=10.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

# nginx sends every speech request here, whatever `model` says.
speech.TTS_URL = dict(UPSTREAMS)["tts"]
speech.INFERENCE_TIMEOUT = INFERENCE_TIMEOUT
app.include_router(speech.router)


# --------------------------------------------------------------------------
# Talking to the engines
# --------------------------------------------------------------------------

def _forwarded_headers(request: Request) -> dict:
    """The engines enforce VLLM_API_KEY; this only carries the header."""
    if authorization := request.headers.get("authorization"):
        return {"authorization": authorization}
    return {}


async def _fetch(client: httpx.AsyncClient, url: str, headers: dict) -> httpx.Response | Exception:
    try:
        return await client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        return exc


async def _fan_out(request: Request, path: str) -> list[httpx.Response | Exception]:
    """Ask every engine for `path`, in parallel. Never raises."""
    client: httpx.AsyncClient = request.app.state.client
    headers = _forwarded_headers(request)
    return await asyncio.gather(*(_fetch(client, f"{url}{path}", headers) for _, url in UPSTREAMS))


def _ok(reply: httpx.Response | Exception) -> bool:
    return isinstance(reply, httpx.Response) and reply.is_success


def _json(response: httpx.Response) -> dict:
    """The JSON body, or a synthesised one if the engine didn't send JSON."""
    try:
        body = response.json()
    except ValueError:
        return {"error": {"message": response.text[:500] or response.reason_phrase}}
    return body if isinstance(body, dict) else {"data": body}


def _unavailable(names: list[str]) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": f"no model server reachable: {', '.join(names)}",
                   "type": "service_unavailable"}},
        status_code=503,
    )


# --------------------------------------------------------------------------
# The merged endpoints
# --------------------------------------------------------------------------

@app.get("/v1/models")
async def list_models(request: Request):
    replies = await _fan_out(request, "/v1/models")

    # One shared key: an auth failure anywhere is an auth failure everywhere.
    for reply in replies:
        if isinstance(reply, httpx.Response) and reply.status_code in (401, 403):
            return JSONResponse(_json(reply), status_code=reply.status_code)

    data: list[dict] = []
    seen: set[str] = set()
    unreachable: list[str] = []

    for (name, _), reply in zip(UPSTREAMS, replies):
        if not _ok(reply):
            unreachable.append(name)
            continue
        for model in _json(reply).get("data", []):
            if (model_id := model.get("id")) not in seen:
                seen.add(model_id)
                data.append(model)

    # Nothing answering is a broken stack, not an empty list.
    if unreachable and not data:
        return _unavailable(unreachable)

    return {"object": "list", "data": data}


@app.get("/health")
async def health(request: Request):
    """503 if any engine is failing; the body says which."""
    replies = await _fan_out(request, "/health")

    engines = {}
    for (name, _), reply in zip(UPSTREAMS, replies):
        if _ok(reply):
            engines[name] = "ok"
        elif isinstance(reply, httpx.Response):
            engines[name] = f"http {reply.status_code}"
        else:
            engines[name] = "unreachable"

    healthy = all(status == "ok" for status in engines.values())
    return JSONResponse(
        {"status": "ok" if healthy else "degraded", "engines": engines},
        status_code=200 if healthy else 503,
    )


@app.get("/healthz")
async def healthz():
    """This process only; the container healthcheck polls it."""
    return {"status": "ok"}


@app.get("/version")
async def version(request: Request):
    """Per engine: they run different builds, and the LLM reports none."""
    replies = await _fan_out(request, "/version")

    engines = {}
    for (name, _), reply in zip(UPSTREAMS, replies):
        engines[name] = _json(reply) if _ok(reply) else None

    if all(value is None for value in engines.values()):
        return _unavailable(list(engines))

    return {"engines": engines}


@app.get("/load")
async def load(request: Request):
    """Summed `server_load`, plus the split."""
    replies = await _fan_out(request, "/load")

    engines: dict[str, dict | None] = {}
    total = 0
    reached = False
    for (name, _), reply in zip(UPSTREAMS, replies):
        if not _ok(reply):
            engines[name] = None
            continue
        reached = True
        body = _json(reply)
        engines[name] = body
        value = body.get("server_load")
        if isinstance(value, (int, float)):
            total += value

    if not reached:
        return _unavailable(list(engines))

    return {"server_load": total, "engines": engines}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def _label_sample(line: str, engine: str) -> str:
    """Add upstream="<name>" to one sample line's label set."""
    # An OpenMetrics exemplar hangs off the end after " # "; leave it alone.
    body, separator, exemplar = line.partition(" # ")

    brace = body.find("{")
    if brace == -1:
        name, space, rest = body.partition(" ")
        body = f'{name}{{{UPSTREAM_LABEL}="{engine}"}}{space}{rest}'
    else:
        inside = body[brace + 1:]
        # No comma when the label set was empty, so we never emit `{x="y",}`.
        comma = "" if inside.startswith("}") else ","
        body = f'{body[:brace + 1]}{UPSTREAM_LABEL}="{engine}"{comma}{inside}'

    return body + separator + exemplar


def _merge_metrics(scrapes: list[tuple[str, str]]) -> str:
    """Fold several exposition documents into one valid document: each family
    declared once, with every engine's samples grouped under it."""
    order: list[str] = []                      # families, first-seen order
    meta: dict[str, dict[str, str]] = {}       # family -> {"HELP": line, "TYPE": line}
    samples: dict[str, list[str]] = {}         # family -> samples from every engine
    loose: list[str] = []                      # samples before any declaration

    for engine, text in scrapes:
        family: str | None = None
        for line in text.splitlines():
            if not line:
                continue
            if line.startswith("# HELP ") or line.startswith("# TYPE "):
                kind, _, rest = line[2:].partition(" ")
                name = rest.split(" ", 1)[0]
                if name not in samples:
                    order.append(name)
                    meta[name] = {}
                    samples[name] = []
                # First engine to declare a family defines its wording.
                meta[name].setdefault(kind, line)
                # Samples that follow belong to this family, whatever their own
                # suffix (_bucket, _sum, _count, _created).
                family = name
            elif line.startswith("#"):
                continue  # "# EOF" and any other stray comment
            else:
                target = loose if family is None else samples[family]
                target.append(_label_sample(line, engine))

    out: list[str] = []
    for name in order:
        out.extend(line for kind in ("HELP", "TYPE") if (line := meta[name].get(kind)))
        out.extend(samples[name])
    out.extend(loose)
    return "\n".join(out)


@app.get("/metrics")
async def metrics(request: Request):
    """Every engine's series in one scrape. A dead engine shows as
    voxtral_router_upstream_up 0 instead of failing the scrape."""
    replies = await _fan_out(request, "/metrics")

    scrapes: list[tuple[str, str]] = []
    up_samples: list[str] = []
    for (name, _), reply in zip(UPSTREAMS, replies):
        reachable = _ok(reply)
        up_samples.append(
            f'voxtral_router_upstream_up{{{UPSTREAM_LABEL}="{name}"}} {1 if reachable else 0}')
        if reachable:
            scrapes.append((name, reply.text))

    body = "\n".join([
        "# HELP voxtral_router_upstream_up Whether the router could scrape this engine.",
        "# TYPE voxtral_router_upstream_up gauge",
        *up_samples,
        _merge_metrics(scrapes),
    ]) + "\n"

    return Response(body, media_type=PROMETHEUS_CONTENT_TYPE)


# --------------------------------------------------------------------------
# Dispatch: the endpoints that name their engine in the body
# --------------------------------------------------------------------------

# model id -> (upstream name, base url), discovered from each engine's
# /v1/models and rebuilt on a miss.
_routes: dict[str, tuple[str, str]] = {}

# Ids more than one engine claims: refused rather than guessed.
_clashes: dict[str, list[str]] = {}

_routes_lock = asyncio.Lock()
_routes_built_at = 0.0

# Floor between rediscoveries, so a client looping on a typo cannot fan out.
REDISCOVER_MIN_INTERVAL_S = 5.0

# Not content-length: the body is re-framed here.
RELAYED_RESPONSE_HEADERS = ("x-request-id",)


def _error(message: str, status: int, kind: str) -> JSONResponse:
    """An error in the shape OpenAI-protocol clients already parse."""
    return JSONResponse({"error": {"message": message, "type": kind}},
                        status_code=status)


async def _rebuild_routes(request: Request) -> JSONResponse | None:
    """Ask every engine what it serves. Returns a response only to refuse."""
    global _routes_built_at
    replies = await _fan_out(request, "/v1/models")

    # One shared key: hand an auth failure back rather than "unknown model".
    for reply in replies:
        if isinstance(reply, httpx.Response) and reply.status_code in (401, 403):
            return JSONResponse(_json(reply), status_code=reply.status_code)

    routes: dict[str, tuple[str, str]] = {}
    clashes: dict[str, list[str]] = {}
    for (name, url), reply in zip(UPSTREAMS, replies):
        if not _ok(reply):
            continue
        for model in _json(reply).get("data", []):
            if not isinstance(model, dict):
                continue
            model_id = model.get("id")
            if not isinstance(model_id, str) or not model_id:
                continue
            if model_id in routes:
                clashes.setdefault(model_id, [routes[model_id][0]]).append(name)
            else:
                routes[model_id] = (name, url)

    # Replaced wholesale, so a model no longer served drops out.
    _routes.clear()
    _routes.update({k: v for k, v in routes.items() if k not in clashes})
    _clashes.clear()
    _clashes.update(clashes)
    _routes_built_at = time.monotonic()
    return None


async def _resolve(request: Request, model: str) -> tuple[str, str] | JSONResponse:
    """Which engine serves `model`, rediscovering once if it is unknown."""
    if route := _routes.get(model):
        return route

    async with _routes_lock:
        # Another request may have rebuilt the map while this one waited.
        if route := _routes.get(model):
            return route
        if time.monotonic() - _routes_built_at >= REDISCOVER_MIN_INTERVAL_S:
            if (refused := await _rebuild_routes(request)) is not None:
                return refused
            if route := _routes.get(model):
                return route

    if model in _clashes:
        return _error(
            f"'{model}' is served by more than one engine "
            f"({', '.join(_clashes[model])}), so this gateway will not guess "
            "which one you meant. Give them distinct --served-model-name values.",
            503, "service_unavailable")

    known = ", ".join(sorted(_routes)) or "none -- no engine is answering"
    return _error(f"model '{model}' is not served here. Available: {known}.",
                  404, "invalid_request_error")


def _dispatch_headers(request: Request) -> dict:
    """No accept-encoding (raw bytes are relayed), host or content-length."""
    headers = _forwarded_headers(request)
    headers["content-type"] = request.headers.get("content-type", "application/json")
    if accept := request.headers.get("accept"):
        headers["accept"] = accept
    return headers


def _relayed(reply: httpx.Response) -> dict:
    return {name: reply.headers[name]
            for name in RELAYED_RESPONSE_HEADERS if name in reply.headers}


async def _relay_stream(client: httpx.AsyncClient, url: str, body: bytes,
                        headers: dict) -> Response:
    """Proxy a streaming request, passing cancellation back to the engine."""
    upstream = await client.send(
        client.build_request("POST", url, content=body, headers=headers,
                             timeout=INFERENCE_TIMEOUT),
        stream=True,
    )

    # An error is a short JSON body, not a stream.
    if upstream.status_code >= 400:
        try:
            content = await upstream.aread()
        finally:
            await upstream.aclose()
        return Response(content, status_code=upstream.status_code,
                        media_type=upstream.headers.get("content-type"),
                        headers=_relayed(upstream))

    async def relay():
        # Raw bytes: SSE framing belongs to the engine.
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            # Also runs on client disconnect: closing upstream makes the
            # engine abort the generation and free its slot. `make check-cancel` verifies it.
            await upstream.aclose()

    return StreamingResponse(relay(), status_code=upstream.status_code,
                             media_type=upstream.headers.get("content-type"),
                             headers=_relayed(upstream))


async def _relay_once(client: httpx.AsyncClient, url: str, body: bytes,
                      headers: dict) -> Response:
    """Proxy a non-streaming request: one body out, one body back."""
    reply = await client.post(url, content=body, headers=headers,
                              timeout=INFERENCE_TIMEOUT)
    return Response(reply.content, status_code=reply.status_code,
                    media_type=reply.headers.get("content-type"),
                    headers=_relayed(reply))


async def _dispatch(request: Request, path: str) -> Response:
    """Read the model field, find its engine, hand the request over."""
    body = await request.body()
    try:
        parsed = json.loads(body)
    except ValueError:
        return _error(f"{path} expects a JSON body.", 400, "invalid_request_error")
    if not isinstance(parsed, dict):
        return _error(f"{path} expects a JSON object.", 400, "invalid_request_error")

    model = parsed.get("model")
    if not isinstance(model, str) or not model:
        return _error(
            f"'model' is required on {path}: this gateway fronts several "
            "engines and dispatches on it.", 400, "invalid_request_error")

    resolved = await _resolve(request, model)
    if isinstance(resolved, JSONResponse):
        return resolved
    name, url = resolved

    client: httpx.AsyncClient = request.app.state.client
    headers = _dispatch_headers(request)
    try:
        if parsed.get("stream"):
            return await _relay_stream(client, f"{url}{path}", body, headers)
        return await _relay_once(client, f"{url}{path}", body, headers)
    except httpx.HTTPError as exc:
        return _error(f"{name} did not answer: {exc}", 503, "service_unavailable")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    return await _dispatch(request, "/v1/chat/completions")


@app.post("/tokenize")
async def tokenize(request: Request):
    return await _dispatch(request, "/tokenize")


@app.post("/detokenize")
async def detokenize(request: Request):
    return await _dispatch(request, "/detokenize")
