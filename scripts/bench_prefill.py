#!/usr/bin/env python3
"""Where time to first token goes, as a function of prompt length.

    uv run scripts/bench_prefill.py
    uv run scripts/bench_prefill.py --lengths 0 4000 16000 32000
    uv run scripts/bench_prefill.py --direct        # also time inside the engine
    uv run scripts/bench_prefill.py --cached        # second pass, prefix-cached

On a cold prompt, TTFT is almost entirely prefill: the fixed overhead of the
gateway, the router and the first decode step is tens of milliseconds, and
everything else is the engine reading the prompt. This measures the split, so a
change to a prefill knob (`LLM_INT8_ACT`, `LLM_INT8_LAYERS`) can be judged
against a number instead of a hope.

Every prompt gets a unique prefix so nothing is served from the prefix cache --
otherwise the second run of any length reports a fraction of the time and
measures nothing.
`--cached` deliberately does the opposite: it sends each prompt twice and reports
the second time, which is what a multi-turn session actually pays.
"""
import argparse
import json
import subprocess
import sys
import time

import requests

from _env import api_key_default

# Prose, not repeated tokens: the draft vocabulary and the prefix cache both
# behave differently on degenerate input.
FILLER = (
    "the engine stores attention keys and values for every token it has seen and "
    "that storage is drawn from a pool whose size is fixed when the server starts "
).split()

# Calibrated against this tokenizer on this filler; the actual size is measured
# and reported, so this only has to be close.
WORDS_PER_TOKEN = 0.8


def _headers(api_key):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def make_prompt(target_tokens, salt):
    """A prompt of roughly target_tokens tokens, unique at the FRONT.

    The salt has to lead: the prefix cache matches on a prefix, so a unique
    suffix would still hit the cache for everything before it.
    """
    if not target_tokens:
        return f"[{salt}] Reply with the single word OK."
    n = int(target_tokens * WORDS_PER_TOKEN)
    body = " ".join(FILLER[i % len(FILLER)] for i in range(n))
    return f"[doc {salt}] {body}\n\nReply with the single word OK."


def ttft(url, model, prompt, api_key, timeout):
    """Time to the first content token, and the prompt size the engine saw."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8, "stream": True,
            "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    first = None
    usage = {}
    with requests.post(f"{url}/v1/chat/completions", json=body,
                       headers=_headers(api_key), timeout=timeout,
                       stream=True) as resp:
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            if line[6:] == "[DONE]":
                break
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            if not chunk.get("choices"):
                continue
            if chunk["choices"][0].get("delta", {}).get("content") and first is None:
                first = time.perf_counter() - start
    details = usage.get("prompt_tokens_details") or {}
    return first, usage.get("prompt_tokens", 0), details.get("cached_tokens", 0)


# --------------------------------------------------------------------------
# The same request measured inside the engine container
# --------------------------------------------------------------------------
# Isolates the stack's own overhead: nginx, the router's Python hop, JSON
# parsing and host loopback are all absent from this path, so the difference
# between the two columns is what the gateway costs.

_INNER = r'''
import json, time, urllib.request
body = json.load(open("/tmp/bench_prefill.json"))
req = urllib.request.Request(
    "http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + %r})
start = time.perf_counter()
resp = urllib.request.urlopen(req, timeout=%d)
for raw in resp:
    line = raw.decode().strip()
    if not line.startswith("data: "):
        continue
    if line[6:] == "[DONE]":
        break
    chunk = json.loads(line[6:])
    if chunk.get("choices") and chunk["choices"][0].get("delta", {}).get("content"):
        print(time.perf_counter() - start)
        break
'''


def ttft_direct(service, model, prompt, api_key, timeout):
    body = json.dumps({"model": model,
                       "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 8, "stream": True})
    subprocess.run(["docker", "compose", "exec", "-T", service, "bash", "-c",
                    "cat > /tmp/bench_prefill.json"],
                   input=body.encode(), check=True, capture_output=True)
    out = subprocess.run(["docker", "compose", "exec", "-T", service,
                          "/app/venv/bin/python", "-c",
                          _INNER % (api_key or "", int(timeout))],
                         capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--lengths", type=int, nargs="+",
                    default=[0, 1000, 4000, 8000, 16000, 24000],
                    help="approximate prompt sizes in tokens; 0 = trivial prompt")
    ap.add_argument("--direct", action="store_true",
                    help="also time the same request from inside the engine "
                         "container, to price the gateway + router hop")
    ap.add_argument("--service", default="llm",
                    help="compose service to exec into for --direct")
    ap.add_argument("--cached", action="store_true",
                    help="report the SECOND send of each prompt: what a "
                         "multi-turn session pays once the prefix is cached")
    ap.add_argument("--warmup", type=int, default=2,
                    help="warm-up requests before measuring. NOT optional in "
                         "practice: the first prefills after a restart JIT "
                         "Triton kernels and read 30-50%% low")
    ap.add_argument("--api-key", default=api_key_default())
    ap.add_argument("--timeout", type=float, default=900.0)
    args = ap.parse_args()

    print(f"endpoint   : {args.url}")
    print(f"model      : {args.model}")
    print(f"mode       : {'prefix-cached (2nd send)' if args.cached else 'cold (unique prefix)'}")

    # A short prompt does not warm the prefill path -- the chunked multi-step
    # case is the one that JITs -- so warm up on something mid-sized.
    salt0 = int(time.time() * 1000)
    for i in range(args.warmup):
        try:
            ttft(args.url, args.model, make_prompt(2000, f"warm{salt0}-{i}"),
                 args.api_key, args.timeout)
        except Exception as exc:
            sys.exit(f"warmup request failed: {exc}")
    print(f"warmup     : {args.warmup} request(s) done")

    cols = f"{'target':>8}  {'prompt tok':>10}  {'TTFT s':>8}  {'tok/s':>7}"
    if args.cached:
        cols += f"  {'cached tok':>10}"
    if args.direct:
        cols += f"  {'direct s':>8}  {'hop ms':>7}"
    print()
    print(cols)
    print("-" * len(cols))

    salt = int(time.time() * 1000)
    for target in args.lengths:
        salt += 1
        prompt = make_prompt(target, salt)
        try:
            seconds, ptok, cached = ttft(args.url, args.model, prompt,
                                         args.api_key, args.timeout)
            if args.cached:
                # Same prompt again: everything but the last block should hit.
                seconds, ptok, cached = ttft(args.url, args.model, prompt,
                                             args.api_key, args.timeout)
        except RuntimeError as exc:
            print(f"{target:>8}  FAILED: {exc}")
            continue
        if seconds is None:
            print(f"{target:>8}  {ptok:>10}  no content token returned")
            continue

        # Rate is prompt tokens per second of TTFT: for a long prompt that is
        # the prefill rate, for a trivial one it is meaningless, so omit it.
        rate = f"{ptok / seconds:>7.0f}" if target else f"{'-':>7}"
        row = f"{target:>8}  {ptok:>10}  {seconds:>8.3f}  {rate}"
        if args.cached:
            row += f"  {cached:>10}"
        if args.direct:
            salt += 1
            inner = ttft_direct(args.service, args.model,
                                make_prompt(target, salt), args.api_key,
                                args.timeout)
            row += f"  {inner:>8.3f}  {(seconds - inner) * 1000:>7.0f}"
        print(row)

    print("\nTTFT on a cold prompt is essentially all prefill. To make it "
          "smaller: send fewer\ntokens, reuse a prefix (keep the stable part "
          "FIRST), or trade output quality for\nGEMM speed via LLM_INT8_ACT. "
          "See docs/llm.md.")


if __name__ == "__main__":
    main()
