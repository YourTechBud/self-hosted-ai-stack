# Settings

Everything lives in `.env`. Restart with `make down && make up` after changing
anything — none of it is read at runtime.

Settings are prefixed `STT_` or `TTS_` by the model they configure, and the
name after the prefix is the vLLM flag it sets. The three `VLLM_` names are the
exception: vLLM reads those from the environment itself, so they cannot be
renamed.

## Shared

| Setting | Default | What it does |
|---|---|---|
| `GATEWAY_PORT` | 8000 | Port the API listens on, bound to `0.0.0.0`. |
| `VLLM_API_KEY` | empty | Empty means no password. Any string requires it on every request, on both models; clients send it as their `api_key`. |

## Speech to text

| Setting | Default | What it does |
|---|---|---|
| `STT_MODEL` | FP8 build | Checkpoint to serve. `mistralai/Voxtral-Mini-3B-2507` for bf16 — slower, more VRAM. |
| `STT_SERVED_MODEL_NAME` | `voxtral` | The name clients use, whichever checkpoint is loaded. |
| `STT_MAX_MODEL_LEN` | 8192 | Tokens per request. 8192 covers about 6 minutes of audio. |
| `VLLM_MAX_AUDIO_DECODE_DURATION_S` | 360 | Hard limit on clip length, in seconds. Longer files are rejected. |
| `STT_KV_CACHE_MEMORY_BYTES` | 3 GiB | The main STT VRAM dial. Fits 3 full-length requests at once. |
| `STT_MAX_NUM_SEQS` | 4 | Max requests handled at once. |
| `STT_MAX_NUM_BATCHED_TOKENS` | 8192 | Prefill batch size. |
| `STT_MM_PROCESSOR_CACHE_GB` | 0 | Cache for processed audio features. Off. |
| `STT_LIMIT_AUDIO` | 1 | Audio clips per request. Raise only for multi-audio chat. |
| `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` | 100 | Max upload size. |
| `STT_LINEAR_BACKEND` | `marlin` | FP8 GEMM kernel. `auto` is flaky on Ampere — see [stt.md](stt.md). |

`STT_MAX_MODEL_LEN`, `VLLM_MAX_AUDIO_DECODE_DURATION_S` and
`STT_KV_CACHE_MEMORY_BYTES` describe the same ceiling from three directions. Move
them together or one of them silently becomes the real limit.

## Text to speech

| Setting | Default | What it does |
|---|---|---|
| `TTS_MODEL` | bf16 build | The checkpoint. There is no CUDA-quantized alternative — see [tts.md](tts.md#why-it-is-not-quantized). |
| `TTS_SERVED_MODEL_NAME` | `voxtral-tts` | The name clients use. |
| `TTS_STAGE0_GMU` | 0.50 | Fraction of the **whole** card for the backbone. The main TTS VRAM dial, and 0.48 is the floor — see [vram.md](vram.md). |
| `TTS_STAGE1_GMU` | 0.09 | Fraction of the whole card for the codec decoder. |
| `TTS_MAX_MODEL_LEN` | 2048 | Longest single utterance, in frames. About 2.5 minutes. |
| `TTS_MAX_NUM_SEQS` | 5 | Max synthesis requests at once. Applied to both stages. |

## Memory

The two `_GMU` dials and `STT_KV_CACHE_MEMORY_BYTES` all claim space on the same
card, which sits at ~95% full. Read [vram.md](vram.md) before raising any of
them.
