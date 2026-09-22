# The memory budget

Two RTX 3090s (24,576 MiB each), both full. Plan against steady state, which is
~450–770 MiB above fresh boot: the CUDA caching allocator holds freed blocks
after first traffic, then stops. A high-water mark, not a leak.

| | Holds | Steady state | Free |
|---|---|---|---|
| GPU 0 | stt + tts | 23,414 MiB | ~1.1 GiB |
| GPU 1 | llm | 23,062 MiB | ~1.5 GiB |

Neither card has room for anything else: no display server, notebook or extra
model. GPU 1 is no longer an escape hatch.

## GPU 0: the audio models

| | Fresh boot | Steady | Reservation ceiling |
|---|---|---|---|
| stt | 9,638 MiB | 10,026 | 9,638 (KV pinned by bytes) |
| tts stage 0 | 11,550 | 11,734 | 12,062 (0.50 of card) |
| tts stage 1 | 1,416 | 1,632 | 2,171 (0.09 of card) |
| total | 22,626 | 23,414 | 23,871 → 705 MiB spare |

Load does not grow usage: vLLM pre-allocates its KV pool and works inside it.
Worst case (TTS at 7 concurrent, STT at 4, long inputs) stayed within the
reservation sum, so traffic cannot push the card past ~97%.

### Why stt needs an explicit 0.44

`STT_GPU_UTIL` is not in the table above because it reserves nothing: stt's
footprint is pinned by `STT_KV_CACHE_MEMORY_BYTES`. It is a startup admission
check -- vLLM compares free VRAM against `total x fraction` in
`request_memory()` before the KV cache is sized, and refuses to start if free
memory is lower.

Leave the flag out and that check uses the default 0.92 = 21.68 GiB, which only
passes on an empty card. The `depends_on` ordering below arranges exactly that
on a cold `compose up`, so the stack comes up fine -- but the invariant is
one-directional. Once TTS holds its ~12.7 GiB, `compose restart stt` fails with

    ValueError: Free memory on device cuda:0 (10.63/23.56 GiB) on startup is
    less than desired GPU memory utilization (0.92, 21.68 GiB)

0.44 (10,618 MiB of the 23.56 GiB torch sees) clears stt's 10,026 MiB steady
state by ~590 MiB and sits under the ~10.6 GiB free alongside TTS, so stt
restarts independently. Raise it and stt stops fitting beside TTS; drop it
below ~0.42 and it fails its own profiling.

An open vLLM-Omni bug
([#6946](https://github.com/vllm-project/vllm-omni/issues/6946)) reports slow
creep on diffusion stages. Did not reproduce here; glance at `make status`
after days of uptime.

### Why stage 0 needs 0.50

`TTS_STAGE0_GMU`/`TTS_STAGE1_GMU` are fractions of the **whole** card, and
vLLM-Omni sizes the KV cache as `(total × fraction) − profiled_usage`, where
profiled usage is 7.81 GiB weights + 2.42 GiB overhead = 10.23 GiB. So 0.42
(10.08 GiB) is below the floor and crash-loops on `No available memory for the
cache blocks`; 0.50 (11.78 GiB) leaves 1.55 GiB of KV = 15,632 tokens = 7.6
concurrent 2048-frame requests against a target of 5. Don't go below ~0.48
without also lowering `TTS_MAX_MODEL_LEN`.

The "24 GB card required" in every guide is because the bundled deploy config
asks for 80% of whatever it finds. The weights are 8 GB.

### The same error, different cause

`No available memory for the cache blocks` also appears when tts profiles
while stt is still allocating: both size themselves from free VRAM at startup.
`depends_on: stt: service_healthy` serializes them. Check timing before
touching `TTS_STAGE0_GMU`.

## GPU 1: the language model

`LLM_GPU_UTIL=0.93` is upstream's default and assumes an empty card.

| | VRAM |
|---|---|
| Weights + draft head + drafter | 15.02 GiB |
| KV pool (pinned by bytes) | 5.20 GiB = 57,381 tokens |
| CUDA graphs | 1.14 GiB |
| Idle → after traffic | 22,614 → 23,062 MiB |

The vision tower is dropped (`--language-model-only`, 0.86 GiB); `VISION=1` in
`LLM_EXTRA_ARGS` restores it.

**The pool is pinned by bytes, not derived from utilization.** The V2 runner's
profiled activation peak swings ~1 GiB between starts, so a fraction would make
the margin non-deterministic. Consequences: `LLM_MAX_MODEL_LEN` changes no
memory, and load cannot move the number (3 × 21k requests: zero preemptions,
they queue).

The pool came in 22% below upstream's arithmetic (69,758 predicted). Trust the
boot log.

### Do not raise the KV pool

Upstream measured on this card: +150 MiB ran, +200 MiB threw
`OutOfMemoryError` on the first real batch, after `/health` was already 200.

## If it OOMs

1. `TTS_MAX_MODEL_LEN` → 1536
2. `TTS_MAX_NUM_SEQS` → 3
3. `STT_KV_CACHE_MEMORY_BYTES` → 2 GiB

## Re-measuring

`VLLM_LOGGING_LEVEL=DEBUG` on tts prints:

```
Profiling fallback (PID .., GPU 0): requested=11.78, profiled=10.23, available=1.55
```
