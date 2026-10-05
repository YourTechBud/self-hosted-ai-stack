# The memory budget

In the default layout both GPUs are full: GPU 0 holds stt + tts, GPU 1 the LLM.
Plan against steady state after first traffic, not fresh boot.

## GPU 0

- **stt** is sized by `STT_KV_CACHE_MEMORY_BYTES`. `STT_GPU_UTIL` sizes
  nothing: it is vLLM's startup check (free VRAM must exceed `total ×
  fraction`). It must sit above stt's footprint and below what is free once tts
  is up, or restarting stt alone fails.
- **tts** stages are sized by `TTS_STAGE0_GMU` / `TTS_STAGE1_GMU`, fractions of
  the whole card. Too low and stage 0 crash-loops on `No available memory for
  the cache blocks`.
- That error also appears if tts profiles while stt is still allocating, which
  is why tts waits for stt to be healthy.

## GPU 1

The launcher assumes an empty card. Its KV pool is pinned by bytes, so
`LLM_MAX_MODEL_LEN` changes no memory. Upstream warns that raising the pool
boots fine and then OOMs on the first real batch.

## If it OOMs

1. `TTS_MAX_MODEL_LEN` down
2. `TTS_MAX_NUM_SEQS` down
3. `STT_KV_CACHE_MEMORY_BYTES` down

## Finding out

| Question | How |
|---|---|
| Usage per card | `make status` |
| Per process | `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` |
| tts stage 0 profiling | `VLLM_LOGGING_LEVEL=DEBUG` on tts, grep `Profiling fallback` |
| Room to restart stt | `make status` with tts up; compare free memory with `total × STT_GPU_UTIL` |
