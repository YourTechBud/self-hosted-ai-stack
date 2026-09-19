#!/usr/bin/env python3
"""Minimal client: synthesise speech through the OpenAI-compatible endpoint.

    uv run scripts/speak.py "Hello from the GPU in the corner."
    uv run scripts/speak.py "Bonjour" --voice fr_female -o bonjour.wav
    uv run scripts/speak.py --list-voices
    uv run scripts/speak.py "Streaming test" --stream        # reports TTFA

Reads text from a file or stdin with `-f FILE` / `-f -`.
"""
import argparse
import io
import sys
import time

import requests
import soundfile as sf

from _env import api_key_default

# The model always emits mono 24 kHz. Needed to turn raw PCM byte counts into
# seconds when streaming, since raw PCM carries no header.
SAMPLE_RATE = 24000
BYTES_PER_SAMPLE = 2  # s16le


def _headers(api_key):
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def list_voices(url, api_key):
    resp = requests.get(f"{url}/v1/audio/voices", headers=_headers(api_key),
                        timeout=30)
    resp.raise_for_status()
    body = resp.json()
    # The endpoint has shifted shape across vllm-omni releases; accept both a
    # bare list and the {"voices": [...]} envelope rather than guessing.
    voices = body.get("voices", body) if isinstance(body, dict) else body
    for v in voices:
        print(v.get("name", v) if isinstance(v, dict) else v)


def synthesize(url, model, text, voice, fmt, api_key, timeout):
    """Non-streaming. Returns (audio_bytes, total_seconds)."""
    start = time.perf_counter()
    resp = requests.post(
        f"{url}/v1/audio/speech",
        json={"model": model, "input": text, "voice": voice,
              "response_format": fmt},
        headers=_headers(api_key),
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.content, time.perf_counter() - start


def synthesize_stream(url, model, text, voice, api_key, timeout):
    """Streaming. Returns (pcm_bytes, ttfa_seconds, total_seconds).

    `stream_format="audio"` is what actually selects raw bytes; `stream=True`
    alone gives base64-wrapped SSE events instead. Both modes require
    response_format of pcm or wav.
    """
    start = time.perf_counter()
    ttfa = None
    chunks = []
    with requests.post(
        f"{url}/v1/audio/speech",
        json={"model": model, "input": text, "voice": voice,
              "response_format": "pcm", "stream": True,
              "stream_format": "audio"},
        headers=_headers(api_key),
        stream=True,
        timeout=timeout,
    ) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_content(chunk_size=None):
            if not chunk:
                continue
            if ttfa is None:
                ttfa = time.perf_counter() - start
            chunks.append(chunk)
    return b"".join(chunks), ttfa, time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="text to speak")
    ap.add_argument("-f", "--file", help="read text from FILE, or - for stdin")
    ap.add_argument("-o", "--out", default="out.wav")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="voxtral-tts")
    ap.add_argument("--voice", default="casual_female")
    ap.add_argument("--format", default="wav",
                    choices=["wav", "mp3", "flac", "pcm", "opus"])
    ap.add_argument("--stream", action="store_true",
                    help="stream raw PCM and report time-to-first-audio")
    ap.add_argument("--list-voices", action="store_true")
    ap.add_argument("--api-key", default=api_key_default(),
                    help="defaults to $VLLM_API_KEY")
    ap.add_argument("--timeout", type=float, default=900.0)
    # Known upstream defect: the model emits ~200-600 ms of noise before
    # coherent speech, reproduced across several independent ports.
    # See huggingface.co/mistralai/Voxtral-4B-TTS-2603/discussions/20
    ap.add_argument("--trim-ms", type=float, default=0.0,
                    help="drop this many ms from the start (wav/pcm only)")
    args = ap.parse_args()

    if args.list_voices:
        list_voices(args.url, args.api_key)
        return

    if args.file:
        text = sys.stdin.read() if args.file == "-" else open(args.file).read()
    elif args.text:
        text = args.text
    else:
        sys.exit("give text as an argument, or -f FILE / -f -")
    text = text.strip()
    if not text:
        sys.exit("no text to speak")

    try:
        if args.stream:
            audio, ttfa, total = synthesize_stream(
                args.url, args.model, text, args.voice, args.api_key,
                args.timeout)
            fmt = "pcm"
        else:
            audio, total = synthesize(
                args.url, args.model, text, args.voice, args.format,
                args.api_key, args.timeout)
            ttfa, fmt = None, args.format
    except requests.HTTPError as exc:
        sys.exit(f"request failed: {exc}\n{exc.response.text[:500]}")

    if args.trim_ms > 0:
        if fmt not in ("wav", "pcm"):
            sys.exit(f"--trim-ms needs wav or pcm output, not {fmt}")
        cut = int(SAMPLE_RATE * args.trim_ms / 1000) * BYTES_PER_SAMPLE
        if fmt == "pcm":
            audio = audio[cut:]
        else:
            data, sr = sf.read(io.BytesIO(audio), dtype="int16")
            buf = io.BytesIO()
            sf.write(buf, data[int(SAMPLE_RATE * args.trim_ms / 1000):], sr,
                     format="WAV", subtype="PCM_16")
            audio = buf.getvalue()

    # Streaming hands back headerless PCM. Wrap it so the file is playable,
    # unless the caller explicitly asked for raw pcm.
    out = args.out
    if fmt == "pcm" and args.format != "pcm":
        import numpy as np
        pcm = np.frombuffer(audio, dtype="<i2")
        buf = io.BytesIO()
        sf.write(buf, pcm, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        audio = buf.getvalue()

    with open(out, "wb") as fh:
        fh.write(audio)

    if fmt == "pcm" and args.format == "pcm":
        seconds = len(audio) / (SAMPLE_RATE * BYTES_PER_SAMPLE)
    else:
        seconds = sf.info(io.BytesIO(audio)).duration

    print(f"voice      : {args.voice}")
    print(f"characters : {len(text)}")
    print(f"audio      : {seconds:.2f}s -> {out}")
    if ttfa is not None:
        print(f"first audio: {ttfa * 1000:.0f} ms")
    print(f"total      : {total:.2f}s  ({seconds / total:.1f}x realtime)")


if __name__ == "__main__":
    main()
