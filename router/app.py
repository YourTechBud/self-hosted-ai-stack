"""The composition layer behind the gateway.

nginx can route a request, but it cannot fan one out and merge the replies, and
it cannot read a JSON body to decide where a request should go. Those two gaps
are the entire reason this service exists.

The engines are all general vLLM servers with a large overlapping API surface,
and nginx can only hand any given path to one of them -- so everything the
others know goes unreported. `/v1/models` listed one model of three; `/health`
went green while part of the stack was dead; `/metrics` hid most of the series.
So one half of this file asks every engine and merges the answers.

The other half dispatches. `/v1/chat/completions`, `/tokenize` and
`/detokenize` exist on every engine and name their target in the request body,
so routing them by path sent every one to whichever engine owned the path --
text generation included, which went to a speech model. These read the `model`
field and proxy to the engine that actually serves it.

Audio going IN (speech-to-text uploads) still stays in nginx. The 900 s
timeouts, the 256 MB uploads and the unbuffered streaming are the hard parts
and nginx already does them correctly. Text is a different trade: an SSE token
stream is small and one-directional, and a body has to be parsed here anyway
to know where it goes.

Synthesised speech coming OUT is the exception, and it lives in speech.py: it
has to be loudness-levelled, which nginx cannot do. It is 48 KB/s per stream.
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

# The label stamped on every merged sample to say which engine it came from.
# NOT "engine": stt's vLLM already uses that for the engine-core index
# (engine="0"), and a repeated label name makes the sample unparseable. Every
# engine was checked for this one; if a future engine claims it too, the
# symptom is a scrape that fails to parse, so change it here.
UPSTREAM_LABEL = "upstream"


def _parse_upstreams(raw: str) -> list[tuple[str, str]]:
    """"name=url,name=url" -> [(name, url)], order preserved.

    Order is the order things appear in a merged response, so it is worth
    keeping stable: clients that just take data[0] shouldn't see it move
    around between restarts.
    """
    upstreams = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, url = item.partition("=")
        upstreams.append((name.strip(), url.strip().rstrip("/")))
    return upstreams


UPSTREAMS = _parse_upstreams(os.environ["ROUTER_UPSTREAMS"])

# These are metadata calls against containers on the same bridge network. If an
# engine can't answer in a few seconds it is busy or wedged, and either way the
# right move is to report it unreachable rather than hold the client open.
TIMEOUT_S = float(os.environ.get("ROUTER_TIMEOUT_S", "10"))

# Inference is the opposite case and needs its own budget, which is why there
# are two numbers here rather than one compromise. On a NON-streaming request
# not a single byte arrives until the whole generation is finished, so this has
# to cover prefill plus decode of a full-context request. On a streaming one it
# applies per read instead, and the engine's SSE keep-alive (every 30 s) resets
# it through a long prefill. Matched to nginx's proxy_read_timeout, since both
# sit in this path and the shorter value would be the one that decided.
INFERENCE_TIMEOUT_S = float(os.environ.get("ROUTER_INFERENCE_TIMEOUT_S", "900"))
INFERENCE_TIMEOUT = httpx.Timeout(INFERENCE_TIMEOUT_S, connect=10.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One client for the process, so connections to the engines are pooled
    # rather than re-established on every poll.
    async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
        app.state.client = client
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

# /v1/audio/speech, /v1/audio/speech/batch, and the WebSocket. Needs the tts
# entry in ROUTER_UPSTREAMS; addressed by name because nginx sends every
# speech request here, whatever `model` says.
speech.TTS_URL = dict(UPSTREAMS)["tts"]
speech.INFERENCE_TIMEOUT = INFERENCE_TIMEOUT
app.include_router(speech.router)


# --------------------------------------------------------------------------
# Talking to the engines
# --------------------------------------------------------------------------

def _forwarded_headers(request: Request) -> dict:
    """The engines enforce VLLM_API_KEY themselves; this service doesn't check
    it, it just carries the header through, exactly as nginx does elsewhere.
    /health and /metrics are unauthenticated upstream, so a scraper that sends
    no key still works.
    """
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

    # The engines share one key, so an auth failure on one is an auth failure
    # everywhere. Pass it straight back: answering 200 with an empty list would
    # be an empty list for the wrong reason.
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
            # Two engines serving the same --served-model-name would make the
            # list ambiguous; first one configured wins.
            if (model_id := model.get("id")) not in seen:
                seen.add(model_id)
                data.append(model)

    # A model that is down is a model that is not serving, so it is simply
    # absent from the list -- that is the honest answer, and it is why this
    # isn't a hardcoded response. But nothing answering at all is a broken
    # stack rather than an empty one, and it should not look like success.
    if unreachable and not data:
        return _unavailable(unreachable)

    return {"object": "list", "data": data}


@app.get("/health")
async def health(request: Request):
    """The health of the stack, not of one engine.

    This used to reach stt alone, so it stayed green with tts dead -- a check
    that reports success while half the service is down is worse than no check.
    503 if any engine is failing, so a dumb monitor that only reads the status
    code still gets the right answer; the body says which one.
    """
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
    """This process's own liveness, and nothing else.

    Kept separate from /health on purpose: the container healthcheck polls this
    one. If it polled the merged /health, a dead engine would mark the *router*
    unhealthy and restart it, which helps nobody and would take the gateway
    down with it.
    """
    return {"status": "ok"}


@app.get("/version")
async def version(request: Request):
    """Per engine, because there is no single answer.

    stt runs vllm/vllm-openai and tts runs vllm/vllm-omni, which are pinned
    separately and genuinely differ. Reporting one number for the stack meant
    reporting the wrong one for one of the two.
    """
    replies = await _fan_out(request, "/version")

    engines = {}
    for (name, _), reply in zip(UPSTREAMS, replies):
        engines[name] = _json(reply) if _ok(reply) else None

    if all(value is None for value in engines.values()):
        return _unavailable(list(engines))

    return {"engines": engines}


@app.get("/load")
async def load(request: Request):
    """Total in-flight work across the stack, and the split.

    The top-level key is the same `server_load` the engines use, so a client
    that already reads that field keeps working and just gets the whole number.
    """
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
    """Add upstream="<name>" to one sample line's label set.

    vLLM's own series carry model_name and so are already distinguishable, but
    the http_request_* families don't carry anything that differs between the
    two engines -- and two identical series in one scrape is a malformed
    exposition. Labelling every sample is simpler than deciding family by
    family, and it makes {upstream="tts"} a selector you can actually use.
    """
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
    """Fold several exposition documents into one valid document.

    Two things make this more than concatenation. 85 of the metric names exist
    on both engines, and a repeated HELP or TYPE line for the same name makes
    the scrape invalid -- so only the first engine's declaration is kept. And
    every sample of a family has to sit in one group under that declaration,
    so the samples are collected per family across all engines rather than
    emitted engine by engine. Appending one document to another parses, but
    yields each shared family twice.
    """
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
    """Every engine's series in one scrape.

    This used to reach stt alone, which meant two thirds of the series on this
    box were invisible to any scraper. A failing engine does NOT fail the
    scrape -- it is reported as voxtral_router_upstream_up 0, which is the
    thing worth alerting on and is lost if the endpoint just errors.
    """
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

# model id -> (upstream name, base url). DISCOVERED from each engine's own
# /v1/models rather than configured here, so it cannot drift from the
# *_SERVED_MODEL_NAME values in .env, and a fourth engine needs nothing but its
# ROUTER_UPSTREAMS entry. Rebuilt on a miss, so a model that appears when a slow
# engine finally finishes booting is picked up without restarting this process.
_routes: dict[str, tuple[str, str]] = {}

# Model ids that more than one engine claims. Kept apart from _routes on
# purpose: /v1/models resolves a clash by listing the first one, which is
# cosmetic, but dispatching to a guess would silently run a request on the wrong
# model. So a clashing name is served by neither.
_clashes: dict[str, list[str]] = {}

_routes_lock = asyncio.Lock()
_routes_built_at = 0.0

# A miss rediscovers, but no more often than this. Without a floor, a client
# looping on a misspelled model name turns every 404 into a fan-out across every
# engine in the stack.
REDISCOVER_MIN_INTERVAL_S = float(os.environ.get("ROUTER_REDISCOVER_S", "5"))

# Carried back from the engine so a request can be followed across the hop.
# content-length and transfer-encoding are deliberately absent: the body is
# re-framed here, so those are this process's to set, and a stale
# content-length is exactly how a proxy truncates a response.
RELAYED_RESPONSE_HEADERS = ("x-request-id",)


def _error(message: str, status: int, kind: str) -> JSONResponse:
    """An error in the shape OpenAI-protocol clients already parse."""
    return JSONResponse({"error": {"message": message, "type": kind}},
                        status_code=status)


async def _rebuild_routes(request: Request) -> JSONResponse | None:
    """Ask every engine what it serves. Returns a response only to refuse."""
    global _routes_built_at
    replies = await _fan_out(request, "/v1/models")

    # Every engine shares one key, so an auth failure is an auth failure
    # everywhere. Hand it back rather than reporting the model as unknown --
    # "not served here" would be true only in the most misleading sense.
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

    # Replaced wholesale, not merged: a model an engine has stopped serving
    # should vanish from the map, rather than linger and 502 every request.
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
            "which one you meant. Give them distinct *_SERVED_MODEL_NAME values.",
            503, "service_unavailable")

    known = ", ".join(sorted(_routes)) or "none -- no engine is answering"
    return _error(f"model '{model}' is not served here. Available: {known}.",
                  404, "invalid_request_error")


def _dispatch_headers(request: Request) -> dict:
    """What travels upstream on a dispatched request.

    `accept-encoding` is deliberately dropped: the streaming path relays raw
    bytes, so a gzipped response would have to be decoded here only to be
    re-encoded. `host` and `content-length` are dropped because httpx sets
    both, and a carried-over content-length is how a proxy truncates a body.
    """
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

    # An error is a short JSON body, not a stream. Read it here, so the client
    # sees the engine's own message instead of a 200 that yields nothing.
    if upstream.status_code >= 400:
        try:
            content = await upstream.aread()
        finally:
            await upstream.aclose()
        return Response(content, status_code=upstream.status_code,
                        media_type=upstream.headers.get("content-type"),
                        headers=_relayed(upstream))

    async def relay():
        # aiter_raw, not aiter_lines or aiter_text: SSE framing belongs to the
        # engine, and reassembling it here would buffer whole events onto the
        # one path that cannot afford the latency.
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            # This also runs when the CLIENT goes away: Starlette cancels the
            # generator, closing tears down the upstream connection, and vLLM
            # aborts the generation it was running. That is what makes barge-in
            # hand a slot back. Without it the engine keeps decoding an answer
            # nobody will hear, holding one of LLM_MAX_NUM_SEQS and its
            # recurrent-state pages until the stop token -- which looks like
            # mysterious queueing, not like a leak. See docs/gateway.md.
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
        # Before this service owned the path, an absent model still reached an
        # engine, because nginx picked one. Now there is nothing to pick.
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
