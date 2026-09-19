#!/usr/bin/env python3
"""Latency/concurrency benchmark for the Voxtral OpenAI-compatible endpoint.

Reports real-time factor (RTF = audio seconds transcribed per wall-clock second).
Higher is better; RTF of 20 means a 60s clip comes back in ~3s.

Usage:
    uv run scripts/bench.py --file samples/short.wav --concurrency 1 3
"""
import argparse
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from _env import api_key_default


def audio_seconds(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def transcribe(url, model, path, timeout, api_key=""):
    """One request. Returns (elapsed_seconds, text) or raises."""
    with open(path, "rb") as fh:
        start = time.perf_counter()
        resp = requests.post(
            f"{url}/v1/audio/transcriptions",
            files={"file": (path.split("/")[-1], fh, "audio/wav")},
            data={"model": model, "temperature": "0.0",
                  "response_format": "json"},
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=timeout,
        )
        elapsed = time.perf_counter() - start
    resp.raise_for_status()
    return elapsed, resp.json().get("text", "")


def run_round(url, model, path, concurrency, n, timeout, api_key=""):
    """Fire n requests at the given concurrency; return list of latencies."""
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        wall_start = time.perf_counter()
        futures = [pool.submit(transcribe, url, model, path, timeout, api_key)
                   for _ in range(n)]
        results, errors = [], []
        for f in futures:
            try:
                results.append(f.result())
            except Exception as exc:
                detail = getattr(getattr(exc, "response", None), "text", "")
                errors.append(f"{exc}{': ' + detail[:200] if detail else ''}")
        wall = time.perf_counter() - wall_start
    if errors:
        raise RuntimeError(f"{len(errors)}/{n} request(s) failed; first: {errors[0]}")
    return [r[0] for r in results], wall, results[0][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="voxtral")
    ap.add_argument("--file", default="samples/short.wav")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 3],
                    help="concurrency levels to sweep")
    ap.add_argument("--requests", type=int, default=6,
                    help="requests per concurrency level")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--warmup", type=int, default=1)
    # Server-side VLLM_API_KEY, when set, is required on every request.
    ap.add_argument("--api-key", default=api_key_default())
    args = ap.parse_args()

    dur = audio_seconds(args.file)
    print(f"endpoint   : {args.url}")
    print(f"model      : {args.model}")
    print(f"clip       : {args.file}  ({dur:.1f}s of audio)")

    for _ in range(args.warmup):
        try:
            transcribe(args.url, args.model, args.file, args.timeout, args.api_key)
        except Exception as exc:
            sys.exit(f"warmup request failed: {exc}")
    print(f"warmup     : {args.warmup} request(s) done\n")

    hdr = f"{'conc':>5}  {'n':>3}  {'p50 s':>8}  {'p95 s':>8}  {'mean s':>8}  {'RTF':>7}  {'clips/min':>10}"
    print(hdr)
    print("-" * len(hdr))

    first_text = None
    for conc in args.concurrency:
        try:
            lat, wall, text = run_round(args.url, args.model, args.file,
                                        conc, args.requests, args.timeout,
                                        args.api_key)
        except RuntimeError as exc:
            print(f"{conc:>5}  {args.requests:>3}  FAILED: {exc}")
            continue
        first_text = first_text or text
        lat_sorted = sorted(lat)
        p50 = statistics.median(lat_sorted)
        p95 = lat_sorted[min(len(lat_sorted) - 1,
                             int(round(0.95 * (len(lat_sorted) - 1))))]
        mean = statistics.fmean(lat_sorted)
        # Aggregate RTF across the whole round: total audio / wall clock.
        rtf = (dur * args.requests) / wall
        cpm = args.requests / wall * 60
        print(f"{conc:>5}  {args.requests:>3}  {p50:>8.2f}  {p95:>8.2f}  "
              f"{mean:>8.2f}  {rtf:>7.1f}  {cpm:>10.1f}")

    print(f"\ntranscript : {(first_text or '').strip()[:300]}")


if __name__ == "__main__":
    main()
