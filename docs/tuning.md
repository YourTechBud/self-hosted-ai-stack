# Settings

Everything lives in `.env` and is read at startup only: `make restart` after a
change. Prefixes are `STT_`, `TTS_`, `LLM_`, `ROUTER_`; the `VLLM_` names are
vLLM's own and cannot be renamed. The comments in `.env.example` carry the
rationale; this is the index.

## Shared

| Setting | Default | What it does |
|---|---|---|
| `GATEWAY_PORT` | 8000 | API port, bound to `0.0.0.0`. |
| `VLLM_API_KEY` | empty | Empty = no auth. Any string is required on every engine. |

## Speech to text

| Setting | Default | What it does |
|---|---|---|
| `STT_MODEL` | FP8 build | Checkpoint; the bf16 original also works. |
| `STT_SERVED_MODEL_NAME` | `voxtral` | Stable client name. |
| `STT_MAX_MODEL_LEN` | 8192 | Tokens per request; audio is 12.5 tokens/s. |
| `VLLM_MAX_AUDIO_DECODE_DURATION_S` | 360 | Hard clip-length limit. |
| `STT_KV_CACHE_MEMORY_BYTES` | 3 GiB | The STT VRAM dial. |
| `STT_MAX_NUM_SEQS` | 4 | Concurrent requests. |
| `STT_MAX_NUM_BATCHED_TOKENS` | 8192 | Prefill batch size. |
| `STT_MM_PROCESSOR_CACHE_GB` | 0 | Audio feature cache. Off. |
| `STT_LIMIT_AUDIO` | 1 | Clips per request. |
| `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` | 100 | Max upload. |
| `STT_LINEAR_BACKEND` | `marlin` | FP8 kernel; `auto` picks a JIT backend. |

`STT_MAX_MODEL_LEN`, `VLLM_MAX_AUDIO_DECODE_DURATION_S` and
`STT_KV_CACHE_MEMORY_BYTES` describe one ceiling; move them together.

## Text to speech

| Setting | Default | What it does |
|---|---|---|
| `TTS_MODEL` | bf16 build | No CUDA-quantized alternative exists. |
| `TTS_SERVED_MODEL_NAME` | `voxtral-tts` | Stable client name. |
| `TTS_STAGE0_GMU` | 0.50 | Fraction of the **whole** card for the backbone. |
| `TTS_STAGE1_GMU` | 0.09 | Fraction of the whole card for the codec. |
| `TTS_MAX_MODEL_LEN` | 2048 | Longest utterance in frames (12.5/s). |
| `TTS_MAX_NUM_SEQS` | 5 | Concurrent requests, both stages. |
| `TTS_CFG_ALPHA` | 1.5 | Guidance toward the chosen voice. Upstream default 1.2. |
| `TTS_LEVELLING` | 1 | Router levels speech loudness on every route, streaming included. 0 = raw. |
| `TTS_LEVEL_TARGET_DB` | -20 | Speech RMS to hold, dBFS. |

## Language model

| Setting | Default | What it does |
|---|---|---|
| `LLM_MODELS_DIR` | `~/.cache/hyperqwen` | Prepared checkpoint; outside repo and volumes. |
| `LLM_SERVED_MODEL_NAME` | `qwen qwen3.8-27b` | Stable name + alias the upstream scripts need. |
| `LLM_MAX_MODEL_LEN` | 56000 | Context ceiling. Frees **no** memory when lowered. |
| `LLM_MAX_NUM_SEQS` | 3 | Admitted at once; the rest queue. |
| `LLM_SPEC` | `dflash2` | Speculation mode; `mtp` allows `thinking_token_budget`, `off`. |
| `LLM_CTX` | `fast` | KV shape: `fast` 64k, `long` 131k, `huge` 240k. Longer is slower. |
| `LLM_PREFIX_CACHE` | 1 | Reuse computed prompt prefixes. |
| `LLM_GPU_UTIL` | 0.93 | Assumes GPU 1 is otherwise empty. |
| `LLM_INT8_ACT` / `LLM_INT8_LAYERS` | empty | Faster prefill at a quality cost; off. |
| `LLM_PREFILL_ATTN` | empty | Companion to `LLM_INT8_ACT` only. |
| `LLM_DFLASH_TOKENS` | empty | Draft width; empty = launcher default. |
| `LLM_DEFAULT_CHAT_TEMPLATE_KWARGS` | `{"enable_thinking":false}` | Reasoning off; clients send `reasoning_effort`. JSON, no spaces. |
| `LLM_EXTRA_ARGS` | empty | Appended last, so it wins. |

## Router

| Setting | Default | What it does |
|---|---|---|
| `ROUTER_TIMEOUT_S` | 10 | Metadata fan-out; slower means wedged. |
| `ROUTER_INFERENCE_TIMEOUT_S` | 900 | Dispatched inference; matches nginx `proxy_read_timeout`. |

## Memory

Both cards are full. Read [vram.md](vram.md) before raising any memory dial,
and never raise the LLM KV pool.
