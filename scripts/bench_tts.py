#!/usr/bin/env python3
"""Latency/concurrency benchmark for the Voxtral TTS endpoint.

Reports real-time factor (RTF = audio seconds produced per wall-clock second).
Higher is better; RTF of 8 means a 60s clip comes back in ~7.5s. Note this is
the inverse of the convention Mistral's model card uses.

    uv run scripts/bench_tts.py --concurrency 1 2 3 5
    uv run scripts/bench_tts.py --text long --concurrency 5 --requests 10
    uv run scripts/bench_tts.py --stream        # adds time-to-first-audio

Nobody has published a 3090 number for this model, so this script exists to
produce one rather than trust an estimate.
"""
import argparse
import io
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import soundfile as sf

from _env import api_key_default

SAMPLE_RATE = 24000
BYTES_PER_SAMPLE = 2

# Three lengths, because TTS cost scales with OUTPUT audio, not input tokens.
# `medium` is ~500 characters to line up with Mistral's own published
# benchmark input, so our numbers are comparable to their H200 table.
TEXTS = {
    "short": (
        "The server is running."
    ),
    "medium": (
        "Voxtral is a speech model released under an open weights licence. "
        "It generates audio at twelve and a half frames per second, which "
        "means a single token of model output corresponds to eighty "
        "milliseconds of sound. The decoder then expands each frame into a "
        "waveform at twenty four kilohertz. Because the acoustic stage runs "
        "several solver steps for every frame, throughput depends far more "
        "on how long the generated speech is than on how much text you "
        "supplied in the first place."
    ),
    "long": (
        "Good morning, and thank you all for coming. I want to talk today "
        "about how we measure the performance of systems that generate "
        "speech, because the numbers people quote are often not comparable. "
        "A real time factor of ten sounds impressive until you discover that "
        "it was measured on a datacentre accelerator at a batch size of one, "
        "with a short input and a warm cache. The same model on a consumer "
        "graphics card, serving five requests at once, will behave quite "
        "differently. What matters for an interactive application is not "
        "total throughput but the delay before the first sound arrives, "
        "because a listener will tolerate slow generation far more readily "
        "than a long silence at the beginning. That is why we report both. "
        "The second thing worth measuring is what happens under contention, "
        "when another model is resident on the same card and competing for "
        "memory bandwidth. Benchmarks run on an idle machine tell you very "
        "little about that case, and it is usually the case you actually "
        "care about in production."
    ),
}


def _headers(api_key):
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def synth(url, model, text, voice, api_key, timeout, stream):
    """One request. Returns (latency_s, audio_seconds, ttfa_s or None)."""
    payload = {"model": model, "input": text, "voice": voice}
    start = time.perf_counter()

    if not stream:
        payload["response_format"] = "wav"
        resp = requests.post(f"{url}/v1/audio/speech", json=payload,
                             headers=_headers(api_key), timeout=timeout)
        elapsed = time.perf_counter() - start
        resp.raise_for_status()
        return elapsed, sf.info(io.BytesIO(resp.content)).duration, None

    payload.update({"response_format": "pcm", "stream": True,
                    "stream_format": "audio"})
    ttfa, nbytes = None, 0
    with requests.post(f"{url}/v1/audio/speech", json=payload,
                       headers=_headers(api_key), stream=True,
                       timeout=timeout) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_content(chunk_size=None):
            if not chunk:
                continue
            if ttfa is None:
                ttfa = time.perf_counter() - start
            nbytes += len(chunk)
    elapsed = time.perf_counter() - start
    return elapsed, nbytes / (SAMPLE_RATE * BYTES_PER_SAMPLE), ttfa


def run_round(url, model, text, voice, api_key, timeout, stream, conc, n):
    """Fire n requests at the given concurrency. Returns (results, wall)."""
    with ThreadPoolExecutor(max_workers=conc) as pool:
        wall_start = time.perf_counter()
        futures = [pool.submit(synth, url, model, text, voice, api_key,
                               timeout, stream) for _ in range(n)]
        results, errors = [], []
        for f in futures:
            try:
                results.append(f.result())
            except Exception as exc:
                detail = getattr(getattr(exc, "response", None), "text", "")
                errors.append(f"{exc}{': ' + detail[:200] if detail else ''}")
        wall = time.perf_counter() - wall_start
    if errors:
        raise RuntimeError(f"{len(errors)}/{n} request(s) failed; "
                           f"first: {errors[0]}")
    return results, wall


def pct(sorted_vals, p):
    idx = min(len(sorted_vals) - 1, int(round(p * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="voxtral-tts")
    ap.add_argument("--voice", default="casual_female")
    ap.add_argument("--text", default="medium",
                    choices=sorted(TEXTS), help="built-in text length")
    ap.add_argument("--text-file", help="use this file's contents instead")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--requests", type=int, default=6,
                    help="requests per concurrency level")
    ap.add_argument("--stream", action="store_true",
                    help="stream PCM and report time-to-first-audio")
    ap.add_argument("--api-key", default=api_key_default())
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--warmup", type=int, default=1)
    args = ap.parse_args()

    text = (open(args.text_file).read().strip() if args.text_file
            else TEXTS[args.text])

    print(f"endpoint   : {args.url}")
    print(f"model      : {args.model}")
    print(f"voice      : {args.voice}")
    print(f"text       : {args.text_file or args.text}  "
          f"({len(text)} characters)")
    print(f"mode       : {'streaming pcm' if args.stream else 'wav'}")

    for _ in range(args.warmup):
        try:
            synth(args.url, args.model, text, args.voice, args.api_key,
                  args.timeout, args.stream)
        except Exception as exc:
            detail = getattr(getattr(exc, "response", None), "text", "")
            sys.exit(f"warmup request failed: {exc}\n{detail[:500]}")
    print(f"warmup     : {args.warmup} request(s) done\n")

    cols = f"{'conc':>5}  {'n':>3}  {'p50 s':>8}  {'p95 s':>8}  {'mean s':>8}"
    if args.stream:
        cols += f"  {'TTFA ms':>8}"
    cols += f"  {'audio s':>8}  {'RTF':>6}  {'char/s':>7}"
    print(cols)
    print("-" * len(cols))

    for conc in args.concurrency:
        try:
            results, wall = run_round(
                args.url, args.model, text, args.voice, args.api_key,
                args.timeout, args.stream, conc, args.requests)
        except RuntimeError as exc:
            print(f"{conc:>5}  {args.requests:>3}  FAILED: {exc}")
            continue

        lat = sorted(r[0] for r in results)
        audio_total = sum(r[1] for r in results)
        row = (f"{conc:>5}  {args.requests:>3}  {statistics.median(lat):>8.2f}  "
               f"{pct(lat, 0.95):>8.2f}  {statistics.fmean(lat):>8.2f}")
        if args.stream:
            ttfas = sorted(r[2] for r in results if r[2] is not None)
            row += f"  {statistics.median(ttfas) * 1000:>8.0f}" if ttfas \
                else f"  {'-':>8}"
        # Aggregate over the whole round: everything produced / wall clock.
        row += (f"  {audio_total / args.requests:>8.2f}  "
                f"{audio_total / wall:>6.1f}  "
                f"{len(text) * args.requests / wall:>7.1f}")
        print(row)

    print("\nRTF is audio seconds produced per wall-clock second, aggregated "
          "across\nthe round. 'audio s' is the mean length of one clip.")


if __name__ == "__main__":
    main()
