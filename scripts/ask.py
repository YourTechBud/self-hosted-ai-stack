#!/usr/bin/env python3
"""Minimal client: one chat completion through the OpenAI-compatible endpoint.

    uv run scripts/ask.py "In one sentence, what is a GPU?"
    uv run scripts/ask.py "Write a haiku about latency" --stream
    uv run scripts/ask.py "2+2?" --reasoning medium     # think more
    uv run scripts/ask.py -f prompt.txt --stream        # read from a file, or -

Exists mostly to check the three things that are easy to get wrong and hard to
see from the outside:

  * that the gateway dispatches this to the LLM and not to a speech model,
  * how much reasoning ran,
  * time to first token, which is what a voice pipeline feels -- total tok/s
    matters much less when TTS starts speaking on the first sentence.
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


def _reasoning_payload(mode):
    """"default" sends nothing, so the model's own default (xhigh) applies."""
    return {} if mode == "default" else {"reasoning_effort": mode}


def ask(url, model, prompt, api_key, timeout, reasoning, max_tokens):
    """Non-streaming. Returns (text, reasoning_text, usage, seconds)."""
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            **_reasoning_payload(reasoning)}
    if max_tokens:
        body["max_tokens"] = max_tokens

    start = time.perf_counter()
    resp = requests.post(f"{url}/v1/chat/completions", json=body,
                         headers=_headers(api_key), timeout=timeout)
    elapsed = time.perf_counter() - start
    resp.raise_for_status()
    body_out = resp.json()
    message = body_out["choices"][0]["message"]
    return (message.get("content") or "", message.get("reasoning_content") or "",
            body_out.get("usage", {}), elapsed)


def ask_stream(url, model, prompt, api_key, timeout, reasoning, max_tokens):
    """Streaming. Returns (text, reasoning_text, ttft, total, usage).

    ttft is time to the first CONTENT token, not the first byte: a reasoning
    block arrives first and timing to that would flatter the number.

    Token counts come from the usage block, NOT from counting deltas. With
    speculative decoding one delta can carry several tokens, so counting chunks
    understates the rate by a large and varying factor.
    """
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "stream": True, "stream_options": {"include_usage": True},
            **_reasoning_payload(reasoning)}
    if max_tokens:
        body["max_tokens"] = max_tokens

    start = time.perf_counter()
    ttft = None
    chunks = []
    thoughts = []
    usage = {}

    with requests.post(f"{url}/v1/chat/completions", json=body,
                       headers=_headers(api_key), timeout=timeout,
                       stream=True) as resp:
        resp.raise_for_status()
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
            if thought := delta.get("reasoning_content"):
                thoughts.append(thought)
            if piece := delta.get("content"):
                if ttft is None:
                    ttft = time.perf_counter() - start
                chunks.append(piece)
                print(piece, end="", flush=True)

    if chunks:
        print()
    return ("".join(chunks), "".join(thoughts), ttft,
            time.perf_counter() - start, usage)


def _report(usage, total, reasoning, ttft=None, streamed=False):
    """One line of honest numbers, from the engine's own usage block."""
    out = usage.get("completion_tokens", 0)
    rate = out / total if total else 0
    parts = []
    if streamed:
        parts.append(f"ttft {ttft:.2f}s" if ttft is not None else "ttft never")
    parts += [f"total {total:.2f}s", f"{out} completion tok", f"{rate:.1f} tok/s",
              f"prompt {usage.get('prompt_tokens', 0)} tok"]
    print("[" + "  ".join(parts) + "]", file=sys.stderr)
    # Worth surfacing separately: it is paid for in latency before the answer.
    if reasoning:
        print(f"[reasoning: {len(reasoning.split())} words before the answer]",
              file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", help="the prompt; omit with -f")
    ap.add_argument("-f", "--file", help="read the prompt from a file, or - for stdin")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="muse-glimmer")
    ap.add_argument("--stream", action="store_true", help="stream, and report TTFT")
    # 'default' sends nothing: what a client that never sets an effort gets.
    ap.add_argument("--reasoning", default="low",
                    choices=["default", "low", "medium", "high", "xhigh"])
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--api-key", default=api_key_default())
    args = ap.parse_args()

    if args.file:
        prompt = sys.stdin.read() if args.file == "-" else open(args.file).read()
    elif args.prompt:
        prompt = args.prompt
    else:
        ap.error("give a prompt, or -f FILE (or -f - for stdin)")

    if args.stream:
        text, reasoning, ttft, total, usage = ask_stream(
            args.url, args.model, prompt, args.api_key, args.timeout,
            args.reasoning, args.max_tokens)
        _report(usage, total, reasoning, ttft, streamed=True)
    else:
        text, reasoning, usage, total = ask(
            args.url, args.model, prompt, args.api_key, args.timeout,
            args.reasoning, args.max_tokens)
        print(text)
        _report(usage, total, reasoning)


if __name__ == "__main__":
    main()
