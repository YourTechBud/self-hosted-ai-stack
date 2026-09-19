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
    ap.add_argument("--model", default="voxtral")
    ap.add_argument("--language", default=None, help="e.g. en, fr, de (optional)")
    # verbose_json is rejected by vLLM for Voxtral ("Currently do not support
    # verbose_json for voxtral"), so it is not offered here.
    ap.add_argument("--response-format", default="json",
                    choices=["json", "text"])
    # Server-side VLLM_API_KEY, when set, is required on every request.
    ap.add_argument("--api-key", default=api_key_default())
    args = ap.parse_args()

    client = OpenAI(base_url=args.url, api_key=args.api_key or "not-needed")
    kwargs = {}
    if args.language:
        kwargs["language"] = args.language

    with open(args.audio, "rb") as fh:
        result = client.audio.transcriptions.create(
            model=args.model,
            file=fh,
            # 0.0 is Mistral's recommendation for transcription; higher
            # temperatures are for the audio-understanding/chat mode.
            temperature=0.0,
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
