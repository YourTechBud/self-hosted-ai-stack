# The memory budget

Two GPUs, both full: GPU 0 holds stt + tts, GPU 1 holds the llm alone. Neither
has room for anything else. Plan against steady state after first traffic, not
fresh boot: the CUDA caching allocator keeps freed blocks.

## GPU 0: the audio models

Each engine's footprint is fixed at startup, so load does not grow it.

- **stt** is pinned by `STT_KV_CACHE_MEMORY_BYTES`. `STT_GPU_UTIL` reserves
  nothing: it is vLLM's startup admission check (free VRAM must exceed
  `total × fraction`). It must sit above stt's own footprint and below what is
  free once tts is up, or `compose restart stt` fails with `Free memory on
  device ... is less than desired GPU memory utilization`.
- **tts** stages are sized by `TTS_STAGE0_GMU` / `TTS_STAGE1_GMU`, fractions of
  the **whole** card. vLLM-Omni gives stage 0 a KV cache of
  `total × fraction − profiled usage`; below the profiled usage it crash-loops
  on `No available memory for the cache blocks`.
- The same error also appears when tts profiles while stt is still allocating.
  `depends_on: stt: service_healthy` serializes them; check start order before
  touching `TTS_STAGE0_GMU`.

## GPU 1: the language model

`LLM_GPU_UTIL=0.93` is upstream's default and assumes an empty card. The KV
pool is pinned by bytes, so `LLM_MAX_MODEL_LEN` changes no memory. The vision
tower is dropped; `VISION=1` in `LLM_EXTRA_ARGS` restores it.

**Do not raise the KV pool.** Upstream reports that a small increase boots
healthy and then OOMs on the first real batch.

## If it OOMs

1. `TTS_MAX_MODEL_LEN` down
2. `TTS_MAX_NUM_SEQS` down
3. `STT_KV_CACHE_MEMORY_BYTES` down

## Finding out

| Question | How |
|---|---|
| Current usage per card | `make status` |
| Per-process usage | `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` |
| tts stage 0: requested vs profiled vs KV | `VLLM_LOGGING_LEVEL=DEBUG` on tts, grep `Profiling fallback` |
| LLM KV pool size | `docker compose logs llm \| grep "GPU KV cache size"` |
| stt headroom for a restart | `make status` with tts up, compare free memory with `total × STT_GPU_UTIL` |
| Steady state | `make status` after a round of `make bench` |
