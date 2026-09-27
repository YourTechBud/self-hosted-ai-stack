"""Loudness levelling for everything tts produces.

Voxtral comes out quiet (about -36 dBFS RMS on speech), sags 1-2 dB over a long
clip, and lands up to +-3 dB apart from one request to the next -- which on the
WebSocket means every flush, since each input.done is synthesised as its own
request and clients piping an LLM flush per sentence. No engine setting fixes
any of that, so it is fixed here, on the way out. docs/tts.md has the measurements.

Everything must keep streaming, so the usual two-pass loudness normalisation
(measure the whole clip, then scale it) is out: the end of the clip does not
exist yet when the first chunk has to leave. Instead each stream gets a
Leveller: a slow gain rider that keeps speech near a target RMS, followed by a
peak limiter so the extra gain never clips. Both look only backwards, so they
add no latency; each chunk leaves as soon as it arrives.

This is the one place audio passes through Python. It is cheap: 24 kHz mono
s16 is 48 KB/s per stream, a few hundred numpy calls per second of audio.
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

SAMPLE_RATE = 24000  # Voxtral is always mono 24 kHz.

# Off = byte-for-byte passthrough, for comparing against the raw engine.
LEVELLING = os.environ.get("TTS_LEVELLING", "1") not in ("0", "false", "")

# Speech RMS to hold, in dBFS. -20 sits near the -19 LUFS usually asked of
# mono spoken word; the engine's own output is around -36.
TARGET_DB = float(os.environ.get("TTS_LEVEL_TARGET_DB", "-20"))

# Where the level estimate starts, so the first chunk already gets the right
# gain instead of fading in. Measured on the raw engine output.
INITIAL_DB = -36.0

# The rider never cuts, and never boosts beyond this: a request that really is
# near-silent should stay near-silent, not have its noise floor pulled up.
MAX_GAIN_DB = 24.0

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
        self.gain = self._ride_gain() if LEVELLING else 1.0
        self.odd_byte = b""  # chunks can split a sample in half

    def _ride_gain(self) -> float:
        level_db = 10 * math.log10(self.level_pow)
        gain_db = min(max(TARGET_DB - level_db, 0.0), MAX_GAIN_DB)
        return 10 ** (gain_db / 20)

    def process(self, pcm: bytes) -> bytes:
        """Level one chunk of s16le, all of it: nothing is held back, so there
        is never a tail to flush. A chunk that ends mid-block just makes that
        last block short; the state carries on regardless."""
        if not LEVELLING:
            return pcm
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
               leveller: Leveller | None = None) -> bytes:
    """Level a complete encoded file, optionally continuing a stream's state,
    and optionally re-encoding it as another format."""
    out_fmt = out_fmt or fmt
    if not LEVELLING and out_fmt == fmt:
        return data
    pcm, rate = _decode(data, fmt)
    return _encode((leveller or Leveller()).process(pcm), rate, out_fmt)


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
    try:
        if body.get("stream") or body.get("stream_format") in ("sse", "audio"):
            return await _speech_stream(client, request, body)
        return await _speech_once(client, request, body)
    except httpx.HTTPError as exc:
        return _error(f"tts did not answer: {exc}", 503, "service_unavailable")


async def _speech_once(client, request, body) -> Response:
    """Ask for lossless wav, level it, encode what the client asked for.

    Asking for wav rather than levelling the client's mp3/opus avoids decoding
    and re-encoding a lossy file, which would stack two generations of loss.
    """
    fmt = body.get("response_format") or "wav"
    if fmt not in FORMATS and fmt != "pcm":
        fmt = "wav"  # the engine does the same with an unknown format
    upstream = {**body, "response_format": "wav"} if LEVELLING else body
    reply = await client.post(f"{TTS_URL}/v1/audio/speech", json=upstream,
                              headers=_headers(request), timeout=INFERENCE_TIMEOUT)
    if reply.status_code >= 400 or not LEVELLING:
        return Response(reply.content, status_code=reply.status_code,
                        media_type=reply.headers.get("content-type"), headers=_relayed(reply))
    return Response(level_file(reply.content, "wav", fmt), media_type=media_type(fmt), headers=_relayed(reply))


async def _speech_stream(client, request, body) -> Response:
    """Stream pcm or wav, levelled chunk by chunk.

    wav is always fetched as pcm and given its header here: the engine's own wav
    streaming asserts on this model (its first chunk carries no sample rate), and
    fails after the 200 has gone out, so a raw stream just comes back empty. Done
    even with levelling off, since the passthrough would be that empty stream.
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
    leveller = Leveller()

    if content_type.startswith("text/event-stream"):
        chunks = _level_sse(upstream.aiter_raw(), leveller, fmt)
    elif fmt == "wav":
        chunks = _with_wav_header(_level_raw(upstream.aiter_raw(), leveller))
        content_type = "audio/wav"
    else:
        chunks = _level_raw(upstream.aiter_raw(), leveller)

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


async def _level_raw(chunks, leveller: Leveller):
    async for chunk in chunks:
        yield leveller.process(chunk)


async def _level_sse(chunks, leveller: Leveller, fmt: str):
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
            event, is_audio = _level_sse_event(event, leveller, fmt)
            if is_audio and header:
                yield _sse_delta(header, fmt)
                header = b""
            yield event + b"\n\n"
    if buffer:
        yield buffer


def _sse_delta(audio: bytes, fmt: str) -> bytes:
    payload = {"type": "speech.audio.delta", "audio": base64.b64encode(audio).decode("ascii"),
               "response_format": fmt}
    return b"event: speech.audio.delta\ndata: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


def _level_sse_event(event: bytes, leveller: Leveller, fmt: str) -> tuple[bytes, bool]:
    """(the event, levelled if it carries audio; whether it did)."""
    lines = event.split(b"\n")
    for i, line in enumerate(lines):
        if not line.startswith(b"data:"):
            continue
        try:
            payload = json.loads(line[5:])
        except ValueError:
            return event, False
        kind = payload.get("type")
        if kind == "speech.audio.delta" and payload.get("response_format", "pcm") == "pcm":
            audio = base64.b64decode(payload.get("audio") or "")
            payload["audio"] = base64.b64encode(leveller.process(audio)).decode("ascii")
            payload["response_format"] = fmt
            lines[i] = b"data: " + json.dumps(payload, separators=(",", ":")).encode()
            return b"\n".join(lines), True
    return event, False


@router.post("/v1/audio/speech/batch")
async def speech_batch(request: Request):
    """Every item levelled on its own, each asked for as wav for the same reason
    as _speech_once."""
    body = await _parse(request)
    if isinstance(body, JSONResponse):
        return body
    items = body.get("items")
    wanted: list[str] = []
    if LEVELLING and isinstance(items, list):
        default = body.get("response_format") or "wav"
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
        fmt = wanted[item["index"]] if 0 <= item.get("index", -1) < len(wanted) else "wav"
        wav = base64.b64decode(item["audio_data"])
        item["audio_data"] = base64.b64encode(level_file(wav, "wav", fmt)).decode("ascii")
        item["media_type"] = media_type(fmt)
    return JSONResponse(result, headers=_relayed(reply))


# --------------------------------------------------------------------------
# WebSocket: /v1/audio/speech/stream
# --------------------------------------------------------------------------

@router.websocket("/v1/audio/speech/stream")
async def speech_ws(websocket: WebSocket):
    """Relay the session both ways, levelling audio on the way out.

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
    state = {"format": "wav", "sent": 0}

    async def client_to_engine():
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return
            if (text := message.get("text")) is not None:
                await upstream.send(text)
            elif (data := message.get("bytes")) is not None:
                await upstream.send(data)

    async def engine_to_client():
        async for message in upstream:
            if isinstance(message, bytes):
                if state["format"] == "pcm":
                    message = leveller.process(message)
                else:
                    message = level_file(message, state["format"], leveller=leveller)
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
            elif kind == "audio.chunk" and event.get("audio_b64"):
                audio = leveller.process(base64.b64decode(event["audio_b64"]))
                event["audio_b64"] = base64.b64encode(audio).decode("ascii")
                state["sent"] += len(audio)
                message = json.dumps(event)
            elif kind == "audio.done" and "total_bytes" in event:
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
