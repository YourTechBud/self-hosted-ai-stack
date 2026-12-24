#!/usr/bin/env python3
"""Verify that abandoning a request actually frees the engine's slot.

    uv run scripts/check_cancel.py
    uv run scripts/check_cancel.py --model voxtral     # works on any engine

This is the one behaviour in the dispatch path that cannot be checked by
reading the code, and whose failure mode is invisible: if a client disconnect
does not propagate through the router to the engine, it keeps decoding an
answer nobody will read. The request holds the LLM's only slot until the stop
token, so the symptom is that later requests queue for no visible reason -- it looks like load, not like a leak.

It matters here because the pipeline this stack serves does barge-in: a user
interrupting mid-sentence is normal traffic, and every interruption abandons a
generation.

What it does: starts a long streaming generation, reads a few chunks, drops the
connection, then watches the engine's own running-requests gauge. The
gauge going back to zero is the engine confirming it aborted the work.
"""
import argparse
import json
import sys
import time

import requests

from _env import api_key_default


def _headers(api_key):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


# vLLM's name for the gauge, then llama.cpp's.
GAUGES = ("vllm:num_requests_running", "llamacpp:requests_processing")


def running(url, api_key, upstream):
    """The engine's running-requests gauge, via the merged /metrics scrape.

    Returns None when the series is absent, which is not the same as zero:
    an engine that reports no gauge cannot be used to prove anything, and the
    caller says so rather than printing a pass.
    """
    try:
        resp = requests.get(f"{url}/metrics", headers=_headers(api_key), timeout=15)
        resp.raise_for_status()
    except Exception as exc:
        print(f"could not scrape {url}/metrics: {exc}", file=sys.stderr)
        return None

    total = None
    for line in resp.text.splitlines():
        # Exact series name: a substring match would also catch any future
        # family sharing the prefix and silently change the number.
        if line.startswith("#") or not line.startswith(GAUGES):
            continue
        # The router stamps every merged sample with upstream="<name>", which is
        # what makes it possible to ask about one engine out of three.
        if f'upstream="{upstream}"' not in line:
            continue
        try:
            value = float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        total = value if total is None else total + value
    return total


def abandon(url, model, api_key, chunks_before_drop, max_tokens, probe):
    """Start a long generation, read a little, then drop the connection."""
    body = {"model": model,
            "messages": [{"role": "user", "content":
                          "Write a long, detailed essay about the history of "
                          "computing. Take your time and be thorough."}],
            "stream": True, "max_tokens": max_tokens,
            # Little thinking: the point is to abandon a generation that is
            # visibly producing content, not one still deciding.
            "reasoning_effort": "low"}

    resp = requests.post(f"{url}/v1/chat/completions", json=body,
                         headers=_headers(api_key), timeout=120, stream=True)
    if resp.status_code == 400:
        # Not every engine has a jinja chat template to pass kwargs to -- the
        # Voxtral models use Mistral's tokenizer and reject them outright. The
        # kwarg is a convenience here, not the thing under test, so drop it.
        resp.close()
        body.pop("chat_template_kwargs")
        print("note     : engine rejected chat_template_kwargs; retrying "
              "without it", file=sys.stderr)
        resp = requests.post(f"{url}/v1/chat/completions", json=body,
                             headers=_headers(api_key), timeout=120, stream=True)

    seen = 0
    during = None
    resp.raise_for_status()
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        if line[6:] == "[DONE]":
            break
        delta = json.loads(line[6:])["choices"][0].get("delta", {})
        if delta.get("content"):
            seen += 1
            if seen >= chunks_before_drop:
                # Read the gauge while still connected. Without this the test
                # can pass for the wrong reason: if the generation had already
                # finished, "0 running after the drop" proves nothing at all.
                during = probe()
                break
    # close() on an unfinished streamed response is the disconnect: the socket
    # goes away with the generation still running, which is exactly what a
    # barge-in looks like from the server's side.
    resp.close()
    return seen, during


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="muse-glimmer")
    ap.add_argument("--upstream", default=None,
                    help="metrics label of the engine (default: infer from model)")
    ap.add_argument("--chunks", type=int, default=5,
                    help="content chunks to read before dropping")
    ap.add_argument("--max-tokens", type=int, default=2000,
                    help="long enough that the generation is still running")
    ap.add_argument("--settle", type=float, default=10.0,
                    help="seconds to wait for the gauge to fall")
    ap.add_argument("--api-key", default=api_key_default())
    args = ap.parse_args()

    upstream = args.upstream or ("llm" if args.model not in ("voxtral", "voxtral-tts")
                                else "stt" if args.model == "voxtral" else "tts")

    baseline = running(args.url, args.api_key, upstream)
    if baseline is None:
        sys.exit(f"no running-requests gauge for upstream=\"{upstream}\"; "
                 "cannot verify cancellation this way")
    print(f"engine   : {upstream}  (model {args.model})")
    print(f"baseline : {baseline:.0f} running")
    if baseline > 0:
        print("note     : engine is already busy; run this on an idle stack for "
              "a clean reading", file=sys.stderr)

    seen, during = abandon(args.url, args.model, args.api_key, args.chunks,
                           args.max_tokens,
                           lambda: running(args.url, args.api_key, upstream))
    print(f"dropped  : after {seen} content chunk(s), connection closed")

    # A test that can pass for the wrong reason is worse than no test: if the
    # generation had already finished, the gauge would read zero afterwards no
    # matter what the router does.
    if during is None or during <= baseline:
        print(f"result   : INCONCLUSIVE -- the gauge read "
              f"{'nothing' if during is None else f'{during:.0f}'} while the "
              f"request was still open, so it had already finished.\n"
              f"           Raise --max-tokens or lower --chunks and run again.",
              file=sys.stderr)
        sys.exit(2)
    print(f"in flight: {during:.0f} running, confirmed before the drop")

    # Poll rather than sleep-then-check, so a fast abort is reported as fast.
    deadline = time.monotonic() + args.settle
    while time.monotonic() < deadline:
        current = running(args.url, args.api_key, upstream)
        if current is not None and current <= baseline:
            elapsed = args.settle - (deadline - time.monotonic())
            print(f"result   : PASS -- back to {current:.0f} running after "
                  f"{elapsed:.1f}s; the engine aborted the generation")
            return
        time.sleep(0.5)

    current = running(args.url, args.api_key, upstream)
    print(f"result   : FAIL -- still {current} running {args.settle:.0f}s after "
          f"the client went away.")
    print("The disconnect is not reaching the engine, so an interrupted turn "
          "keeps its slot\nuntil the stop token. Check the `finally: "
          "await upstream.aclose()` in router/app.py.", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
