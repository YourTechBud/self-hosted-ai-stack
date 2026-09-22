#!/usr/bin/env python3
"""Minimal client: one chat completion through the OpenAI-compatible endpoint.

    uv run scripts/ask.py "In one sentence, what is a GPU?"
    uv run scripts/ask.py "Write a haiku about latency" --stream
    uv run scripts/ask.py "2+2?" --reasoning medium     # thinking on
    uv run scripts/ask.py -f prompt.txt --stream        # read from a file, or -

Exists mostly to check the three things that are easy to get wrong and hard to
see from the outside:

  * that the gateway dispatches this to the LLM and not to a speech model,
  * whether reasoning ran at all, and how many tokens it cost,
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
    # NOTE: on this checkpoint `reasoning_content` comes back EMPTY even when the
    # model did think -- the parser strips the block from `content` (verified: no
    # <think> ever leaks) but does not surface it. So the only reliable signal
    # that reasoning happened is usage.completion_tokens_details.reasoning_tokens.
    return (message.get("content") or "", body_out.get("usage", {}), elapsed)


def ask_stream(url, model, prompt, api_key, timeout, reasoning, max_tokens):
    """Streaming. Returns (text, ttft, total, usage).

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
            if piece := delta.get("content"):
                if ttft is None:
                    ttft = time.perf_counter() - start
                chunks.append(piece)
                print(piece, end="", flush=True)

    if chunks:
        print()
    return "".join(chunks), ttft, time.perf_counter() - start, usage


def _report(usage, total, ttft=None, streamed=False):
    """One line of honest numbers, from the engine's own usage block."""
    out = usage.get("completion_tokens", 0)
    think = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    rate = out / total if total else 0
    parts = []
    if streamed:
        parts.append(f"ttft {ttft:.2f}s" if ttft is not None else "ttft never")
    parts += [f"total {total:.2f}s", f"{out} completion tok", f"{rate:.1f} tok/s",
              f"prompt {usage.get('prompt_tokens', 0)} tok"]
    print("[" + "  ".join(parts) + "]", file=sys.stderr)
    # Worth surfacing separately: these tokens are generated and paid for in
    # latency, but their text is not returned anywhere.
    if think:
        print(f"[reasoning: {think} tokens spent before the answer -- "
              f"text not exposed by this checkpoint]", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", help="the prompt; omit with -f")
    ap.add_argument("-f", "--file", help="read the prompt from a file, or - for stdin")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--stream", action="store_true", help="stream, and report TTFT")
    # 'default' sends nothing, which is the case worth testing: it shows what
    # the server's own default does to a client that never thought about it.
    # The server defaults to off, so low/medium/xhigh are what turn it ON.
    ap.add_argument("--reasoning", default="default",
                    choices=["default", "off", "on", "low", "medium", "xhigh"])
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
        text, ttft, total, usage = ask_stream(
            args.url, args.model, prompt, args.api_key, args.timeout,
            args.reasoning, args.max_tokens)
        _report(usage, total, ttft, streamed=True)
    else:
        text, usage, total = ask(
            args.url, args.model, prompt, args.api_key, args.timeout,
            args.reasoning, args.max_tokens)
        print(text)
        _report(usage, total)


if __name__ == "__main__":
    main()
