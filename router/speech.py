"""Speed and loudness for everything tts produces, on the way out.

The engine refuses `speed` on a stream, so with TTS_ROUTER_SPEED on it is taken
off the request here and applied by stretch.py instead, on every route.

The engine's output is quiet and drifts within and between requests. Speech
must keep streaming, so instead of two-pass normalisation each stream gets a
Leveller: a slow gain rider toward a target RMS, then a peak limiter. Both look
only backwards, so each chunk leaves as soon as it arrives.
"""

import asyncio
import base64
import io
import json
import math
import os
import struct

import httpx
import numpy as np
import soundfile as sf
from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed

from stretch import Stretcher

SAMPLE_RATE = 24000  # Voxtral is always mono 24 kHz.

# Speech RMS to hold, in dBFS.
TARGET_DB = float(os.environ.get("TTS_LEVEL_TARGET_DB", "-20"))

# Where the level estimate starts, so the first chunk already gets the right
# gain instead of fading in. Measured on the raw engine output.
INITIAL_DB = -36.0

# The rider never cuts, and never boosts beyond this: a request that really is
# near-silent should stay near-silent, not have its noise floor pulled up.
MAX_GAIN_DB = 24.0

# Off: `speed` is left for the engine, for a model that paces itself.
ROUTER_SPEED = os.environ.get("TTS_ROUTER_SPEED", "true").lower() == "true"

# How fast the rider follows the speech level. Slow on purpose: fast enough to
# even out a sag or a flush-to-flush jump over a few seconds, too slow to
# flatten the natural rise and fall within a phrase.
RIDE_TAU_S = 3.0

# 10 ms blocks without speech in them (pauses, breaths) do not move the
# estimate, or every pause would read as "too quiet" and pump the gain up.
GATE_DB = -55.0
GATE_BELOW_ESTIMATE_DB = 20.0

# Limiter: nothing above -1 dBFS leaves. Instant attack, 200 ms release.
CEILING = 10 ** (-1.0 / 20)
LIMITER_RELEASE_S = 0.2

BLOCK = SAMPLE_RATE // 100  # 10 ms


def _alpha(tau_s: float) -> float:
    """Per-block weight of a one-pole smoother with time constant tau_s."""
    return 1.0 - math.exp(-(BLOCK / SAMPLE_RATE) / tau_s)


RIDE_ALPHA = _alpha(RIDE_TAU_S)
RELEASE_ALPHA = _alpha(LIMITER_RELEASE_S)


class Leveller:
    """Causal levelling for one stream of s16le mono PCM.

    Keep one per stream, not per chunk: the level estimate and limiter state
    carry over, which is what makes the second flush of a WebSocket session
    come out at the same level as the first.
    """

    def __init__(self):
        self.level_pow = 10 ** (INITIAL_DB / 10)  # smoothed speech power
        self.limiter = 1.0
        self.gain = self._ride_gain()
        self.odd_byte = b""  # chunks can split a sample in half

    def _ride_gain(self) -> float:
        level_db = 10 * math.log10(self.level_pow)
        gain_db = min(max(TARGET_DB - level_db, 0.0), MAX_GAIN_DB)
        return 10 ** (gain_db / 20)

    def process(self, pcm: bytes) -> bytes:
        """Level one chunk of s16le, all of it: nothing is held back, so there
        is never a tail to flush. A chunk that ends mid-block just makes that
        last block short; the state carries on regardless."""
        pcm = self.odd_byte + pcm
        cut = len(pcm) - len(pcm) % 2
        pcm, self.odd_byte = pcm[:cut], pcm[cut:]

        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        out = np.empty_like(x)
        for start in range(0, len(x), BLOCK):
            out[start:start + BLOCK] = self._block(x[start:start + BLOCK])
        return (np.clip(out, -1.0, 32767 / 32768) * 32768).astype("<i2").tobytes()

    def _block(self, block: np.ndarray) -> np.ndarray:
        power = float(np.mean(block * block)) + 1e-12
        power_db = 10 * math.log10(power)
        level_db = 10 * math.log10(self.level_pow)
        if power_db > GATE_DB and power_db > level_db - GATE_BELOW_ESTIMATE_DB:
            self.level_pow += RIDE_ALPHA * (power - self.level_pow)
        ride = self._ride_gain()

        # Limiter: jump down at once if this block would cross the ceiling,
        # otherwise ease back toward no reduction.
        peak = float(np.max(np.abs(block))) * ride
        needed = CEILING / peak if peak > CEILING else 1.0
        released = self.limiter + RELEASE_ALPHA * (1.0 - self.limiter)
        self.limiter = min(needed, released)

        target = ride * self.limiter
        if target >= self.gain:
            # Rising: ramp across the block, so there is no step to hear. Every
            # point of the ramp is below `target`, which this block's peak allows.
            gains = np.linspace(self.gain, target, len(block), endpoint=False,
                                dtype=np.float32)
            out = block * gains
        else:
            # Falling: apply at once. Ramping down would let the start of the
            # block through at the old, higher gain -- over the ceiling.
            out = block * target
        self.gain = target
        return out


class Shaper:
    """Speed, then level, for one utterance. flush() once its audio has ended."""

    def __init__(self, speed: float = 1.0, leveller: Leveller | None = None):
        self.stretcher = Stretcher(speed) if speed != 1.0 else None
        self.leveller = leveller or Leveller()

    def process(self, pcm: bytes) -> bytes:
        if self.stretcher:
            pcm = self.stretcher.process(pcm)
        return self.leveller.process(pcm)

    def flush(self) -> bytes:
        return self.leveller.process(self.stretcher.flush()) if self.stretcher else b""


def _take_speed(body: dict) -> float:
    """Remove `speed` from a request and return it. One the engine should reject
    is left for it to reject; so is one alongside word timestamps, which would
    no longer match the audio."""
    speed = body.get("speed")
    if (not ROUTER_SPEED or isinstance(speed, bool) or not isinstance(speed, (int, float))
            or not 0.25 <= speed <= 4.0 or body.get("word_timestamps")):
        return 1.0
    del body["speed"]
    return float(speed)


# --------------------------------------------------------------------------
# Whole files: non-streaming responses, batch items, WebSocket flushes that
# arrive as one encoded file each.
# --------------------------------------------------------------------------

# The same soundfile settings the engine encodes with (vllm_omni
# audio_utils_mixin.create_audio), so a levelled file differs from the raw one
# in loudness only.
FORMATS = {
    "wav": ("WAV", "audio/wav", {"subtype": "PCM_16"}),
    "flac": ("FLAC", "audio/flac", {}),
    "mp3": ("MP3", "audio/mpeg", {}),
    "opus": ("OGG", "audio/ogg", {"subtype": "OPUS"}),
}


def _decode(data: bytes, fmt: str) -> tuple[bytes, int]:
    """Any response format -> (s16le PCM, sample rate)."""
    if fmt == "pcm":
        return data, SAMPLE_RATE
    samples, rate = sf.read(io.BytesIO(data), dtype="int16")
    if samples.ndim > 1:
        samples = samples.mean(axis=1).astype(np.int16)
    return samples.astype("<i2").tobytes(), rate


def _encode(pcm: bytes, rate: int, fmt: str) -> bytes:
    if fmt == "pcm":
        return pcm
    container, _, kwargs = FORMATS[fmt]
    buf = io.BytesIO()
    sf.write(buf, np.frombuffer(pcm, dtype="<i2"), rate, format=container, **kwargs)
    return buf.getvalue()


def level_file(data: bytes, fmt: str, out_fmt: str | None = None,
               leveller: Leveller | None = None, speed: float = 1.0) -> bytes:
    """Shape a complete encoded file, optionally continuing a stream's level,
    and optionally re-encoding it as another format."""
    out_fmt = out_fmt or fmt
    pcm, rate = _decode(data, fmt)
    shaper = Shaper(speed, leveller)
    return _encode(shaper.process(pcm) + shaper.flush(), rate, out_fmt)


def media_type(fmt: str) -> str:
    return "audio/pcm" if fmt == "pcm" else FORMATS[fmt][1]


# --------------------------------------------------------------------------
# HTTP: /v1/audio/speech and /v1/audio/speech/batch
# --------------------------------------------------------------------------

router = APIRouter()

# Set by app.py: where tts lives and the shared inference timeout.
TTS_URL = ""
INFERENCE_TIMEOUT: httpx.Timeout | None = None


def _headers(request: Request) -> dict:
    headers = {"content-type": "application/json"}
    if authorization := request.headers.get("authorization"):
        headers["authorization"] = authorization
    return headers


def _relayed(reply: httpx.Response) -> dict:
    """x-request-id, X-Word-Timestamps, usage headers: the engine's x- headers."""
    return {k: v for k, v in reply.headers.items() if k.lower().startswith("x-")}


def _error(message: str, status: int, kind: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


async def _parse(request: Request) -> dict | JSONResponse:
    try:
        body = json.loads(await request.body())
    except ValueError:
        return _error("expected a JSON body", 400, "invalid_request_error")
    if not isinstance(body, dict):
        return _error("expected a JSON object", 400, "invalid_request_error")
    return body


@router.post("/v1/audio/speech")
async def speech(request: Request):
    body = await _parse(request)
    if isinstance(body, JSONResponse):
        return body
    client: httpx.AsyncClient = request.app.state.client
    speed = _take_speed(body)
    try:
        if body.get("stream") or body.get("stream_format") in ("sse", "audio"):
            return await _speech_stream(client, request, body, speed)
        return await _speech_once(client, request, body, speed)
    except httpx.HTTPError as exc:
        return _error(f"tts did not answer: {exc}", 503, "service_unavailable")


async def _speech_once(client, request, body, speed) -> Response:
    """Ask for lossless wav, shape it, encode what the client asked for.

    Asking for wav rather than levelling the client's mp3/opus avoids decoding
    and re-encoding a lossy file, which would stack two generations of loss.
    """
    fmt = body.get("response_format") or "wav"
    if fmt not in FORMATS and fmt != "pcm":
        fmt = "wav"  # the engine does the same with an unknown format
    upstream = {**body, "response_format": "wav"}
    reply = await client.post(f"{TTS_URL}/v1/audio/speech", json=upstream,
                              headers=_headers(request), timeout=INFERENCE_TIMEOUT)
    if reply.status_code >= 400:
        return Response(reply.content, status_code=reply.status_code,
                        media_type=reply.headers.get("content-type"), headers=_relayed(reply))
    return Response(level_file(reply.content, "wav", fmt, speed=speed),
                    media_type=media_type(fmt), headers=_relayed(reply))


async def _speech_stream(client, request, body, speed) -> Response:
    """Stream pcm or wav, shaped chunk by chunk.

    wav is always fetched as pcm and given its header here: the engine's own wav
    streaming asserts on this model (its first chunk carries no sample rate), and
    fails after the 200 has gone out, so a raw stream just comes back empty.
    """
    fmt = body.get("response_format") or "wav"
    if fmt == "wav":
        body = {**body, "response_format": "pcm"}
    upstream = await client.send(
        client.build_request("POST", f"{TTS_URL}/v1/audio/speech", json=body,
                             headers=_headers(request), timeout=INFERENCE_TIMEOUT),
        stream=True)
    if upstream.status_code >= 400:
        try:
            content = await upstream.aread()
        finally:
            await upstream.aclose()
        return Response(content, status_code=upstream.status_code,
                        media_type=upstream.headers.get("content-type"), headers=_relayed(upstream))

    content_type = upstream.headers.get("content-type", "")
    shaper = Shaper(speed)

    if content_type.startswith("text/event-stream"):
        chunks = _shape_sse(upstream.aiter_raw(), shaper, fmt)
    elif fmt == "wav":
        chunks = _with_wav_header(_shape_raw(upstream.aiter_raw(), shaper))
        content_type = "audio/wav"
    else:
        chunks = _shape_raw(upstream.aiter_raw(), shaper)

    async def relay():
        # As in app.py: closing the upstream when the client leaves is what
        # makes the engine abort the generation and free its slot.
        try:
            async for chunk in chunks:
                if chunk:
                    yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(relay(), status_code=upstream.status_code,
                             media_type=content_type or None, headers=_relayed(upstream))


def _wav_header() -> bytes:
    """The header the engine's _create_wav_header writes for a stream: both sizes
    0xFFFFFFFF, since the length is not known yet (OpenAI streams wav the same way)."""
    unknown = 0xFFFFFFFF
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", unknown, b"WAVE", b"fmt ", 16,
                       1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16, b"data", unknown)


async def _with_wav_header(chunks):
    """Header on the first audio, not before it, as the engine does: a request
    that fails before any audio stays an empty body, the same as pcm."""
    header = _wav_header()
    async for chunk in chunks:
        if chunk:
            yield header + chunk
            break
    async for chunk in chunks:
        yield chunk


async def _shape_raw(chunks, shaper: Shaper):
    async for chunk in chunks:
        yield shaper.process(chunk)
    yield shaper.flush()


async def _shape_sse(chunks, shaper: Shaper, fmt: str):
    """Rewrite the base64 audio inside speech.audio.delta events.

    For wav the engine was asked for pcm, so every delta is relabelled, and the
    header goes out as a delta of its own ahead of the first one, which is where
    the engine would put it.

    Events are buffered only up to their blank-line terminator, and the engine
    writes each one in a single piece, so this holds nothing back in practice.
    """
    header = _wav_header() if fmt == "wav" else b""
    buffer = b""
    async for chunk in chunks:
        buffer += chunk
        while b"\n\n" in buffer:
            event, buffer = buffer.split(b"\n\n", 1)
            event, kind = _shape_sse_event(event, shaper, fmt)
            if kind == "speech.audio.delta" and header:
                yield _sse_delta(header, fmt)
                header = b""
            if kind == "speech.audio.done" and (tail := shaper.flush()):
                yield _sse_delta(tail, fmt)
            yield event + b"\n\n"
    if buffer:
        yield buffer


def _sse_delta(audio: bytes, fmt: str) -> bytes:
    payload = {"type": "speech.audio.delta", "audio": base64.b64encode(audio).decode("ascii"),
               "response_format": fmt}
    return b"event: speech.audio.delta\ndata: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


def _shape_sse_event(event: bytes, shaper: Shaper, fmt: str) -> tuple[bytes, str | None]:
    """(the event, shaped if it carries audio; its type)."""
    lines = event.split(b"\n")
    for i, line in enumerate(lines):
        if not line.startswith(b"data:"):
            continue
        try:
            payload = json.loads(line[5:])
        except ValueError:
            return event, None
        kind = payload.get("type")
        if kind == "speech.audio.delta" and payload.get("response_format", "pcm") == "pcm":
            audio = base64.b64decode(payload.get("audio") or "")
            payload["audio"] = base64.b64encode(shaper.process(audio)).decode("ascii")
            payload["response_format"] = fmt
            lines[i] = b"data: " + json.dumps(payload, separators=(",", ":")).encode()
            return b"\n".join(lines), kind
        return event, kind
    return event, None


@router.post("/v1/audio/speech/batch")
async def speech_batch(request: Request):
    """Every item shaped on its own, each asked for as wav for the same reason
    as _speech_once."""
    body = await _parse(request)
    if isinstance(body, JSONResponse):
        return body
    items = body.get("items")
    wanted: list[str] = []
    speeds: list[float] = []
    if isinstance(items, list):
        default = body.get("response_format") or "wav"
        items = [dict(item) if isinstance(item, dict) else item for item in items]
        default_speed = _take_speed(body)
        speeds = [_take_speed(item) if isinstance(item, dict) and item.get("speed") is not None
                  else default_speed for item in items]
        body = {**body, "response_format": "wav",
                "items": [{**item, "response_format": "wav"} if isinstance(item, dict) else item
                          for item in items]}
        wanted = [(item.get("response_format") if isinstance(item, dict) else None) or default
                  for item in items]

    client: httpx.AsyncClient = request.app.state.client
    try:
        reply = await client.post(f"{TTS_URL}/v1/audio/speech/batch", json=body,
                                  headers=_headers(request), timeout=INFERENCE_TIMEOUT)
    except httpx.HTTPError as exc:
        return _error(f"tts did not answer: {exc}", 503, "service_unavailable")
    if reply.status_code >= 400 or not wanted:
        return Response(reply.content, status_code=reply.status_code,
                        media_type=reply.headers.get("content-type"), headers=_relayed(reply))

    result = reply.json()
    for item in result.get("results", []):
        if item.get("status") != "success" or not item.get("audio_data"):
            continue
        known = 0 <= item.get("index", -1) < len(wanted)
        fmt = wanted[item["index"]] if known else "wav"
        speed = speeds[item["index"]] if known else 1.0
        wav = base64.b64decode(item["audio_data"])
        item["audio_data"] = base64.b64encode(level_file(wav, "wav", fmt, speed=speed)).decode("ascii")
        item["media_type"] = media_type(fmt)
    return JSONResponse(result, headers=_relayed(reply))


# --------------------------------------------------------------------------
# WebSocket: /v1/audio/speech/stream
# --------------------------------------------------------------------------

@router.websocket("/v1/audio/speech/stream")
async def speech_ws(websocket: WebSocket):
    """Relay the session both ways, shaping audio on the way out.

    One Leveller for the whole connection, not one per flush: the engine
    synthesises every input.done as a separate request, and carrying the level
    estimate across them is what narrows the jump at each boundary.
    """
    headers = {}
    if authorization := websocket.headers.get("authorization"):
        headers["authorization"] = authorization
    url = TTS_URL.replace("http://", "ws://", 1).replace("https://", "wss://", 1)
    query = f"?{websocket.url.query}" if websocket.url.query else ""

    try:
        upstream = await ws_connect(f"{url}/v1/audio/speech/stream{query}",
                                    additional_headers=headers, max_size=None,
                                    open_timeout=10)
    except Exception as exc:  # refused handshake (bad key) or tts down
        await websocket.close(code=1011, reason=f"tts: {exc}"[:120])
        return
    await websocket.accept()

    leveller = Leveller()
    # speed is the session's, from its latest config; shaper is the utterance's.
    state = {"format": "wav", "sent": 0, "speed": 1.0, "shaper": Shaper(leveller=leveller)}

    def take_config_speed(text: str) -> str:
        try:
            message = json.loads(text)
        except ValueError:
            return text
        if not isinstance(message, dict) or message.get("type") != "session.config":
            return text
        state["speed"] = _take_speed(message)
        return json.dumps(message)

    async def client_to_engine():
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            if (text := message.get("text")) is not None:
                await upstream.send(take_config_speed(text))
            elif (data := message.get("bytes")) is not None:
                await upstream.send(data)

    async def engine_to_client():
        async for message in upstream:
            if isinstance(message, bytes):
                if state["format"] == "pcm":
                    message = state["shaper"].process(message)
                else:
                    message = level_file(message, state["format"], leveller=leveller,
                                         speed=state["speed"])
                state["sent"] += len(message)
                await websocket.send_bytes(message)
                continue

            try:
                event = json.loads(message)
            except ValueError:
                await websocket.send_text(message)
                continue
            kind = event.get("type")
            if kind == "audio.start":
                state["format"] = event.get("format") or "wav"
                state["sent"] = 0
                state["shaper"] = Shaper(state["speed"], leveller)
            elif kind == "audio.chunk" and event.get("audio_b64"):
                audio = leveller.process(base64.b64decode(event["audio_b64"]))
                event["audio_b64"] = base64.b64encode(audio).decode("ascii")
                state["sent"] += len(audio)
                message = json.dumps(event)
            elif kind == "audio.done" and "total_bytes" in event:
                if tail := state["shaper"].flush():
                    state["sent"] += len(tail)
                    await websocket.send_bytes(tail)
                # Re-encoding changes file sizes, so report what was sent.
                event["total_bytes"] = state["sent"]
                message = json.dumps(event)
            await websocket.send_text(message)

    tasks = [asyncio.create_task(client_to_engine()), asyncio.create_task(engine_to_client())]
    try:
        # Either side finishing ends the session: the client left, or the
        # engine closed (session.close, idle timeout, error).
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    except (WebSocketDisconnect, ConnectionClosed):
        pass
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Closing upstream is what aborts an in-flight generation in the engine.
        await upstream.close()
        code = upstream.close_code or 1000
        try:
            await websocket.close(code=code if code != 1005 else 1000)
        except RuntimeError:
            pass  # already closed by the client
