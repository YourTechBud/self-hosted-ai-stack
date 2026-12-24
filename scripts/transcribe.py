#!/usr/bin/env python3
"""Minimal client: transcribe a file through the OpenAI-compatible endpoint.

    uv run scripts/transcribe.py samples/short.wav
    uv run scripts/transcribe.py recording.mp3 --response-format text
"""
import argparse
import json

from openai import OpenAI

from _env import api_key_default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="cohere")
    ap.add_argument("--language", default=None, help="e.g. en, fr, de (optional)")
    ap.add_argument("--clean", action="store_true",
                    help="drop fillers and repetitions")
    ap.add_argument("--words", action="store_true",
                    help="word timestamps (implies verbose_json)")
    ap.add_argument("--response-format", default="json",
                    choices=["json", "text", "verbose_json"])
    # Server-side VLLM_API_KEY, when set, is required on every request.
    ap.add_argument("--api-key", default=api_key_default())
    args = ap.parse_args()

    client = OpenAI(base_url=args.url, api_key=args.api_key or "not-needed")
    kwargs = {}
    if args.language:
        kwargs["language"] = args.language
    if args.clean:
        kwargs["extra_body"] = {"transcript_mode": "clean"}
    if args.words:
        args.response_format = "verbose_json"
        kwargs["timestamp_granularities"] = ["word"]

    with open(args.audio, "rb") as fh:
        result = client.audio.transcriptions.create(
            model=args.model,
            file=fh,
            response_format=args.response_format,
            **kwargs,
        )

    if args.response_format == "text":
        print(result)
    elif hasattr(result, "model_dump"):
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
    else:
        print(result)


if __name__ == "__main__":
    main()
