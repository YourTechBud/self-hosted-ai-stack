# The GPU 0 memory budget

Both models share one RTX 3090. Together they sit at about 95% of its
24,576 MiB, which works, but leaves no room for anything else.

**Plan for 23,414 MiB — 95.3% of the card, leaving about 1.1 GiB free.**

| | VRAM | Notes |
|---|---|---|
| stt | 9,638 MiB | FP8 weights + a 3 GiB KV pool, fixed at startup |
| tts stage 0 | 11,550 MiB | backbone + acoustic transformer + 1.55 GiB KV |
| tts stage 1 | 1,416 MiB | codec decoder |
| **Idle total** | **22,626 MiB** | of 24,576 |

| Scenario | VRAM | Free |
|---|---|---|
| Fresh boot, no traffic yet | 22,626 MiB | 1,950 MiB |
| After any real traffic (steady state) | 23,414 MiB | 1,162 MiB |
| Hard ceiling, sum of all reservations | 23,871 MiB | 705 MiB |

The middle row is the number that matters. Usage climbs ~770 MiB the first time
real work goes through, then stops dead: measured at 23,414 MiB across a full
minute of idle, and unchanged after a second saturating stress round. That is
the CUDA caching allocator holding freed blocks rather than returning them — a
high-water mark, not a leak.

Per process, before and after first traffic:

| | Fresh boot | Steady state |
|---|---|---|
| stt | 9,638 MiB | 10,026 MiB |
| tts stage 0 | 11,550 MiB | 11,734 MiB |
| tts stage 1 | 1,416 MiB | 1,632 MiB |

**Load barely matters, because vLLM pre-allocates.** Each engine reserves its
KV pool at startup and works inside it; traffic does not grow the reservation.
The worst case above was measured with TTS at 7 concurrent requests (its KV
ceiling) and STT at 4 concurrent transcriptions, simultaneously, on long inputs.
The hard ceiling is just the sum of the three reservations:

```
stt           9,638 MiB   (--kv-cache-memory-bytes, fixed)
tts stage 0  12,062 MiB   (0.50 of the card)
tts stage 1   2,171 MiB   (0.09 of the card)
             ----------
             23,871 MiB   of 24,576 -> 705 MiB spare
```

so traffic alone cannot push the card past ~97%.

## The real risk is anything else on GPU 0

About 1.1 GiB of margin is all that separates this from an OOM. Do not run a
display server, a third model, or a CUDA notebook on that card. **GPU 1 is
completely free — use that.**

There is also an open vLLM-Omni bug
([#6946](https://github.com/vllm-project/vllm-omni/issues/6946)) about memory
creeping upward over hours on diffusion stages. It did not reproduce here
across two stress rounds, but `make status` is worth a glance if the box has
been up for days.

## Why stage 0 needs 0.50 and not less

Every guide for this model says it needs a 24 GB card, and published runs
report 19–21 GiB. That is not a requirement — the deploy config shipped with
the model asks for 80% of whatever card it finds, and takes it. The weights are
8 GB.

`TTS_STAGE0_GMU` and `TTS_STAGE1_GMU` are fractions of the **whole** card, not
of what is free, and vLLM-Omni refuses to start a stage unless free memory is
at least that fraction of the total. It then sizes the KV cache as
`(total x fraction) - profiled_usage`, where profiled usage here is:

```
weights              7.81 GiB
profiling overhead   2.42 GiB   (torch activation peak + non-torch)
                    ---------
floor               10.23 GiB   before any KV cache exists
```

`TTS_STAGE0_GMU=0.42` gives a 10.08 GiB budget — *below* that floor — and stage
0 crash-loops on `ValueError: No available memory for the cache blocks`. 0.50
gives 11.78 GiB, leaving 1.55 GiB of KV:

```
GPU KV cache size: 15,632 tokens
Maximum concurrency for 2,048 tokens per request: 7.63x
```

Room for 7 concurrent requests against a target of 5. Don't drop below ~0.48
without also lowering `TTS_MAX_MODEL_LEN`.

## The same error, for a different reason

`No available memory for the cache blocks` also appears when the budget is
fine but the *timing* isn't. Both models size themselves by measuring free
VRAM at startup, so if tts profiles while stt is still allocating, it sees a
card that looks fuller than it will actually be and computes a zero-length KV
cache.

`docker-compose.yml` prevents this by starting tts only after stt is healthy.
stt's footprint is fixed once it starts, so tts then always profiles against
the same known landscape. The cost is a serial start — the port opens a little
later, rather than unpredictably not at all.

If you see this error, check whether stage 0 was profiling at the same time as
another process before reaching for `TTS_STAGE0_GMU`.

## If it OOMs

Turn these in order:

1. `TTS_MAX_MODEL_LEN` → 1536
2. `TTS_MAX_NUM_SEQS` → 3
3. `STT_KV_CACHE_MEMORY_BYTES` (the STT dial) → 2 GiB

## Re-measuring it

The numbers above come from one debug line. Add `VLLM_LOGGING_LEVEL=DEBUG` to
the tts service and look for:

```
Profiling fallback (PID .., GPU 0): requested=11.78, profiled=10.23, available=1.55
```
