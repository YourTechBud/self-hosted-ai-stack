"""Shared helper: find the API key without making the caller export anything.

The server requires `Authorization: Bearer <key>` whenever VLLM_API_KEY is set
in .env. The Makefile exports it, but `uv run scripts/speak.py ...` typed
directly into a shell would not have it — so fall back to reading .env, which
is the single source of truth for this project anyway.
"""
import os
from pathlib import Path


def api_key_default():
    """VLLM_API_KEY from the environment, else from the project's .env."""
    if key := os.environ.get("VLLM_API_KEY"):
        return key
    env_file = Path(__file__).resolve().parent.parent / ".env"
    try:
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("VLLM_API_KEY="):
                # Strip optional surrounding quotes; the value may be empty,
                # which legitimately means "no authentication".
                return line.split("=", 1)[1].strip().strip("\"'")
    except OSError:
        pass
    return ""
