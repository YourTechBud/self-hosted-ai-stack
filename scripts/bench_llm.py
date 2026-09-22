#!/usr/bin/env python3
"""Latency/concurrency benchmark for the LLM endpoint.

Reports time to first token and decode rate, because those are the two numbers
a real-time voice pipeline actually feels. Aggregate throughput matters much
less when TTS starts speaking on the first sentence.

    uv run scripts/bench_llm.py --concurrency 1 2 3
    uv run scripts/bench_llm.py --prompt-tokens 32000 --concurrency 1
    uv run scripts/bench_llm.py --mix --concurrency 3     # 1 long + 2 short
    uv run scripts/bench_llm.py --reasoning medium        # cost of thinking

`--mix` fires one near-full request beside small ones -- the shape a voice
pipeline actually produces. Measured on this box, that does NOT preempt: the
scheduler queues instead, so the cost of a full pool is waiting rather than
recomputation. What does bite is prefill, which serializes across concurrent
long prompts (~15-19 s for a cold 20k prompt).

Pass --distinct whenever you care about the answer: without it, equal long
prompts share cached KV blocks and are both served instantly AND stored once,
so the pool looks much larger than it is. See docs/llm.md.
"""
import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from _env import api_key_default

# Short prompt: asks for a bounded answer, so decode length is predictable and
# the rate is comparable between runs.
SHORT_PROMPT = ("Explain in exactly three sentences why latency matters more "
                "than throughput for an interactive voice assistant.")

# Filler for synthetic long prompts. Prose rather than repeated tokens, because
# prefix caching and the draft vocabulary both behave differently on
# degenerate input, and a benchmark on degenerate input measures the wrong
# thing. WORDS_PER_TOKEN is calibrated against this tokenizer on this filler
# (39,000 words measured as 32,641 tokens); it only has to be close, because
# the prompt size actually reached is measured and printed.
FILLER = (
    "The engine stores attention keys and values for every token it has seen, "
    "and that storage is drawn from a pool whose size is fixed when the server "
    "starts. A request holds its share of the pool for as long as it is being "
    "generated, which means the number of requests that fit at once is decided "
    "by how much context each of them carries rather than by any configured "
    "limit. When the pool runs short the scheduler has two choices, neither of "
    "them free: it can queue a request that has not started, or it can evict "
    "one that has and recompute its context later. The first costs waiting "
    "time and the second costs the work already done. "
)


def _headers(api_key):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _reasoning_payload(mode):
    """Turn --reasoning into the request fields that control thinking.

    Two different switches, which is worth keeping straight: `reasoning_effort`
    sets HOW MUCH thinking, and `enable_thinking` (a chat-template kwarg)
    decides WHETHER there is any. Sending an effort level is enough on its own
    to turn reasoning on, because vLLM derives enable_thinking from it.

    The server defaults to reasoning OFF, so "default" sends neither and shows
    what a client that says nothing actually gets.
    """
    if mode == "default":
        return {}
    if mode == "off":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    if mode == "on":
        return {"chat_template_kwargs": {"enable_thinking": True}}
    return {"reasoning_effort": mode}


WORDS_PER_TOKEN = 0.8


def make_prompt(target_tokens, salt=None):
    """A prompt of roughly target_tokens tokens. Actual size is reported.

    `salt` goes at the FRONT, which is the only place that defeats prefix
    caching -- a shared prefix is both served from cache and stored once, so
    identical long prompts measure neither prefill nor pool capacity. Use it
    when the point is to make several requests genuinely cost what they look
    like they cost.
    """
    if not target_tokens:
        return SHORT_PROMPT
    words = FILLER.split()
    want = int(target_tokens * WORDS_PER_TOKEN)
    filler = " ".join(words[i % len(words)] for i in range(want))
    head = f"[document {salt}] " if salt is not None else ""
    return (f"{head}{filler}\n\nSummarise the passage above in exactly two "
            f"sentences.")


def generate(url, model, prompt, api_key, timeout, reasoning, max_tokens):
    """One streaming request.

    Returns (ttft, total_s, completion_tokens, reasoning_tokens, prompt_tokens).

    ttft is to the first CONTENT token, not the first byte: a reasoning block
    arrives first and timing to that would flatter the number that matters.

    Token counts come from the engine's usage block, NOT from counting deltas.
    With speculative decoding one delta can carry several tokens, so counting
    chunks understates the rate by a large and varying factor -- which would
    make every number in this table wrong in a direction that looks plausible.
    """
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "stream": True, "max_tokens": max_tokens,
            "stream_options": {"include_usage": True},
            **_reasoning_payload(reasoning)}

    start = time.perf_counter()
    ttft = None
    usage = {}

    with requests.post(f"{url}/v1/chat/completions", json=body,
                       headers=_headers(api_key), timeout=timeout,
                       stream=True) as resp:
        # On a streamed response the body is not read yet, so raise_for_status()
        # would surface "400 Bad Request" with no message. Read it first: the
        # engine's own text says which limit was hit and by how much.
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            # The usage-only final chunk carries an empty choices list.
            if not chunk.get("choices"):
                continue
            delta = chunk["choices"][0].get("delta", {})
            if delta.get("content") and ttft is None:
                ttft = time.perf_counter() - start

    details = usage.get("completion_tokens_details") or {}
    return (ttft, time.perf_counter() - start,
            usage.get("completion_tokens", 0),
            details.get("reasoning_tokens", 0),
            usage.get("prompt_tokens", 0))


def preemptions(url, api_key):
    """Total preemptions the engine reports, or None if unavailable.

    Scraped from the merged /metrics rather than inferred from timings: a
    preempted request recomputes its context and looks like a slow request,
    which is indistinguishable from a busy one unless you ask.
    """
    try:
        resp = requests.get(f"{url}/metrics", headers=_headers(api_key),
                            timeout=15)
        resp.raise_for_status()
    except Exception:
        return None
    total = None
    for line in resp.text.splitlines():
        # Exactly this series. "preemption" also matches
        # vllm:num_preemptions_created, which is a creation TIMESTAMP (~1.79e9),
        # not a count -- summing it makes the total meaningless.
        if line.startswith("#") or not line.startswith("vllm:num_preemptions_total"):
            continue
        try:
            value = float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        total = value if total is None else total + value
    return total


def run_round(url, model, prompts, api_key, timeout, reasoning, max_tokens,
              conc):
    """Fire one request per prompt, at the given concurrency."""
    with ThreadPoolExecutor(max_workers=conc) as pool:
        wall_start = time.perf_counter()
        futures = [pool.submit(generate, url, model, p, api_key, timeout,
                               reasoning, max_tokens) for p in prompts]
        results, errors = [], []
        for f in futures:
            try:
                results.append(f.result())
            except Exception as exc:
                detail = getattr(getattr(exc, "response", None), "text", "")
                errors.append(f"{exc}{': ' + detail[:200] if detail else ''}")
        wall = time.perf_counter() - wall_start
    if errors:
        raise RuntimeError(f"{len(errors)}/{len(prompts)} request(s) failed; "
                           f"first: {errors[0]}")
    return results, wall


def pct(sorted_vals, p):
    idx = min(len(sorted_vals) - 1, int(round(p * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--requests", type=int, default=None,
                    help="requests per level (default: one per slot)")
    ap.add_argument("--prompt-tokens", type=int, default=0,
                    help="synthetic prompt of about this many tokens")
    ap.add_argument("--mix", action="store_true",
                    help="one --prompt-tokens request, the rest short: the "
                         "shape that tests the KV pool's real ceiling")
    ap.add_argument("--distinct", action="store_true",
                    help="give every long request a different prefix, so they "
                         "cannot share cached KV blocks. Without this, equal "
                         "prompts are deduplicated and the pool looks larger "
                         "than it is")
    ap.add_argument("--reasoning", default="default",
                    choices=["default", "off", "on", "low", "medium", "xhigh"],
                    help="the server default is off, which is what these "
                         "numbers should reflect; low/medium/xhigh turn it on")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--api-key", default=api_key_default())
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--warmup", type=int, default=1)
    args = ap.parse_args()

    if args.mix and not args.prompt_tokens:
        args.prompt_tokens = 32000

    short_prompt = SHORT_PROMPT

    print(f"endpoint   : {args.url}")
    print(f"model      : {args.model}")
    print(f"reasoning  : {args.reasoning}")
    print(f"max tokens : {args.max_tokens}")
    if args.mix:
        print(f"shape      : mix -- 1 request at ~{args.prompt_tokens} tok, "
              f"rest short")
    elif args.prompt_tokens:
        print(f"shape      : every request at ~{args.prompt_tokens} tok")
    else:
        print(f"shape      : short prompts ({len(short_prompt)} chars)")
    if args.prompt_tokens:
        print(f"prefixes   : {'distinct per request' if args.distinct else 'SHARED (cache-deduplicated)'}")

    for _ in range(args.warmup):
        try:
            # Warm up on a short prompt: the point is to get CUDA graphs and
            # the compile cache hot, not to pay a 32k prefill twice.
            generate(args.url, args.model, short_prompt, args.api_key,
                     args.timeout, args.reasoning, 32)
        except Exception as exc:
            detail = getattr(getattr(exc, "response", None), "text", "")
            sys.exit(f"warmup request failed: {exc}\n{detail[:500]}")
    print(f"warmup     : {args.warmup} request(s) done\n")

    cols = (f"{'conc':>5}  {'n':>3}  {'TTFT p50':>9}  {'TTFT p95':>9}  "
            f"{'tok/s/req':>10}  {'tok/s all':>10}  {'prompt tok':>10}  "
            f"{'preempt':>8}")
    print(cols)
    print("-" * len(cols))

    for conc in args.concurrency:
        n = args.requests or conc
        # A fresh salt per round as well as per request, so a second round
        # does not silently reuse the first round's cached blocks.
        def long_at(i):
            return make_prompt(args.prompt_tokens,
                               salt=f"{conc}-{i}-{time.time():.0f}"
                               if args.distinct else None)
        if args.mix:
            prompts = [long_at(0)] + [short_prompt] * (n - 1)
        elif args.prompt_tokens:
            prompts = [long_at(i) for i in range(n)]
        else:
            prompts = [short_prompt] * n

        before = preemptions(args.url, args.api_key)
        try:
            results, wall = run_round(args.url, args.model, prompts,
                                      args.api_key, args.timeout,
                                      args.reasoning, args.max_tokens, conc)
        except RuntimeError as exc:
            print(f"{conc:>5}  {n:>3}  FAILED: {exc}")
            continue
        after = preemptions(args.url, args.api_key)

        ttfts = sorted(r[0] for r in results if r[0] is not None)
        per_req = [r[2] / r[1] for r in results if r[1] > 0]
        # completion_tokens already includes reasoning tokens.
        total_tokens = sum(r[2] for r in results)
        prompt_tok = max(r[4] for r in results)

        delta = ("n/a" if before is None or after is None
                 else f"{int(after - before)}")
        ttft_p50 = f"{pct(ttfts, 0.50):.2f}s" if ttfts else "-"
        ttft_p95 = f"{pct(ttfts, 0.95):.2f}s" if ttfts else "-"
        print(f"{conc:>5}  {n:>3}  {ttft_p50:>9}  {ttft_p95:>9}  "
              f"{statistics.mean(per_req) if per_req else 0:>10.1f}  "
              f"{total_tokens / wall if wall else 0:>10.1f}  "
              f"{prompt_tok:>10}  {delta:>8}")

    print("\nTTFT is to the first content token, so a reasoning block counts "
          "against it.\n'preempt' is the change in the engine's preemption "
          "counter during the round: anything\nabove 0 means the KV pool ran "
          "short and context was recomputed. docs/llm.md.")


if __name__ == "__main__":
    main()
