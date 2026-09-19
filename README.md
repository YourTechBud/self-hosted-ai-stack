# Voxtral speech server

Runs Mistral's Voxtral models on this machine and exposes them as an
OpenAI-compatible API on one port:

| What | Endpoint | Model name |
|---|---|---|
| Speech to text | `/v1/audio/transcriptions` | `voxtral` |
| Text to speech | `/v1/audio/speech` | `voxtral-tts` |

Speech-to-text uses the FP8 version of the model, which is about 1.6x faster
than the full 16-bit one with no measurable quality difference. Text-to-speech
runs in bf16 — see "Why TTS is not quantized" below.

## Start and stop

```bash
make up       # both models on GPU 0 (default, ~23.4 GiB in use)
make up-stt   # speech-to-text only, no TTS (~9.4 GiB)
make down     # stop everything
make health   # check it's serving
```

Plain `docker compose up -d` starts both models too — TTS is in the default
service set, not behind a profile.

The first start downloads about 5.7 GB for STT plus a 10 GB image and an 8 GB
checkpoint for TTS, so budget 15-20 minutes. After that both are healthy about
a minute after `make up`. Follow the slower one with `make logs-tts`.

## Python tooling

The client scripts run through [uv](https://docs.astral.sh/uv/), which builds a
project-local `.venv` from `pyproject.toml` on first use. Nothing is installed
globally.

```bash
uv run scripts/speak.py "Hello there."
uv run scripts/transcribe.py samples/short.wav
uv run scripts/bench_tts.py --concurrency 1 2 3 5
```

The `make` targets wrap the same commands.

If `VLLM_API_KEY` is set in `.env`, the scripts pick it up from there
automatically — you do not need to export anything or pass `--api-key`.

## Using it

Base URL depends on where the client is:

| From | Base URL |
|---|---|
| This machine | `http://localhost:8000/v1` |
| Same LAN | `http://192.168.0.73:8000/v1` |
| Anywhere (Tailscale) | `http://100.105.208.87:8000/v1` |

The model name is always `voxtral`.

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
with open("audio.wav", "rb") as f:
    print(client.audio.transcriptions.create(
        model="voxtral", file=f, temperature=0.0).text)
```

```bash
curl -s http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav -F model=voxtral -F temperature=0.0 | jq -r .text
```

Use `temperature=0.0` for transcription. wav, mp3, m4a, flac and ogg all work.

### Text to speech

```bash
make speak                          # smoke test -> out.wav
make voices                         # list the 20 preset voices
uv run scripts/speak.py "Bonjour" --voice fr_female -o bonjour.wav
```

```python
import httpx
r = httpx.post("http://localhost:8000/v1/audio/speech", timeout=300.0, json={
    "model": "voxtral-tts",
    "input": "Paris is a beautiful city!",
    "voice": "casual_male",
    "response_format": "wav",
})
open("out.wav", "wb").write(r.content)
```

```bash
curl -s http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxtral-tts","input":"Hello there.","voice":"casual_female"}' \
  --output out.wav
```

Output is mono 24 kHz. `wav`, `mp3`, `flac`, `pcm`, `opus` are all accepted as
`response_format`.

**Streaming.** Set `"stream": true` and `"stream_format": "audio"` with
`response_format` of `pcm` or `wav` to get bytes as they are decoded. The first
chunk is 5 frames (400 ms of audio) and the rest are 25 frames (2 s), so
playback starts long before generation finishes. `scripts/speak.py --stream`
does this and reports the first-audio latency.

The 20 preset voices: `neutral_male`, `neutral_female`, `casual_male`,
`casual_female`, `cheerful_female`, and a male and female each for German
(`de_`), Spanish (`es_`), French (`fr_`), Hindi (`hi_`), Italian (`it_`), Dutch
(`nl_`) and Portuguese (`pt_`), plus `ar_male`.

### Three things to know about the TTS model

**The first fraction of a second is noise.** Roughly 200-600 ms of garble
before coherent speech. It is a known upstream defect reproduced across several
independent implementations, with no fix from Mistral
([discussion #20](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603/discussions/20)).
Trim it client-side; `scripts/speak.py --trim-ms 300` shows the shape of the
workaround.

**No voice cloning.** The open-weights checkpoint ships without the encoder,
so `ref_audio` returns a 400. The 20 presets are what you get.

**The licence is CC BY-NC 4.0** — non-commercial only. The speech-to-text model
is Apache 2.0; this one is not.

Also: `seed` is ignored, so the same text produces different audio every time,
and the model deterministically skips German number words in longer sentences
(upstream won't-fix).

There is no password on this by default. Anyone who can reach the machine can
use it. See `VLLM_API_KEY` below to change that.

## What Docker Compose runs

- **voxtral-0** — the vLLM server with the speech-to-text model loaded, on
  GPU 0. Uses about 9.4 GB of VRAM. It publishes no ports at all.
- **voxtral-tts** — the text-to-speech server, also on GPU 0. Uses about
  12.7 GB across its two stages. Also publishes no ports.
- **voxtral-gateway** — an nginx proxy on port 8000. This is the only port
  exposed on the machine. It routes `/v1/audio/speech` to the TTS container and
  everything else to the STT container, and handles the long timeouts audio
  work needs.

The containers talk over a private Docker network, so the model servers can't be
reached except through the gateway.

The STT image is built from `Dockerfile`, which is the official vLLM image plus
the audio libraries it's missing. Without them the server won't start.

TTS uses a **different, unmodified image**: `vllm/vllm-omni`. Voxtral TTS is not
one model but a two-stage pipeline — stage 0 holds a 3.4B Ministral backbone
plus a 390M flow-matching acoustic transformer, stage 1 holds a 300M neural
codec decoder — and plain vLLM cannot run that. vLLM-Omni is the official
multi-stage engine and ships Voxtral as a registered pipeline, so no custom
image is needed. It is also the only supported way to serve this model:
`transformers` support was closed unmerged and `mistral-inference` does not
offer it.

There's an optional second STT replica on GPU 1 for more throughput
(`make up-dual`, which keeps TTS on GPU 0). You probably don't need it — it
only adds about 10% at this level of use. GPU 1 is otherwise left free, and
given how little headroom GPU 0 has, that is the card to use for anything else.

## Configuration

All settings live in `.env`. Restart with `make down && make up` after changing
anything.

| Setting | Default | What it does |
|---|---|---|
| `VLLM_API_KEY` | empty | Empty means no password. Set it to any string to require it; clients then send it as their `api_key`. |
| `GATEWAY_PORT` | 8000 | Port the API listens on. |
| `MAX_MODEL_LEN` | 8192 | How much audio fits in one request. 8192 covers about 6 minutes. |
| `VLLM_MAX_AUDIO_DECODE_DURATION_S` | 360 | Hard limit on clip length in seconds. Longer files are rejected. Raise together with `MAX_MODEL_LEN`. |
| `KV_CACHE_MEMORY_BYTES` | 3 GB | Memory reserved for handling requests. This is the main VRAM dial. Current value fits 3 at once. |
| `MAX_NUM_SEQS` | 4 | Max requests handled at once. |
| `VOXTRAL_MODEL` | FP8 build | Switch to `mistralai/Voxtral-Mini-3B-2507` for the 16-bit version (slower, needs more VRAM). |
| `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` | 100 | Max upload size. |
| `VOXTRAL_TTS_MODEL` | bf16 build | The text-to-speech checkpoint. |
| `TTS_STAGE0_GMU` | 0.42 | Share of the whole card for the TTS backbone. Main TTS VRAM dial. |
| `TTS_STAGE1_GMU` | 0.09 | Share of the whole card for the TTS codec decoder. |
| `TTS_MAX_MODEL_LEN` | 2048 | Longest single utterance, in frames. 2048 is about 2.5 minutes. |
| `TTS_MAX_NUM_SEQS` | 5 | Max synthesis requests handled at once. |

Current setup handles clips up to 5 minutes, 3 at a time. A 5 minute file takes
about 7 seconds; a 10 second clip takes about 0.2 seconds.

To handle longer audio, raise `MAX_MODEL_LEN`, `VLLM_MAX_AUDIO_DECODE_DURATION_S`
and `KV_CACHE_MEMORY_BYTES` together. The model's own limit is 30 minutes.

## Sizing TTS

Every guide for this model says it needs a 24 GB card, and published runs report
19-21 GiB. That is not a requirement — the deploy config that ships with the
model asks for 80% of whatever card it finds, and takes it. The actual weights
are 8 GB.

The dials are `TTS_STAGE0_GMU` and `TTS_STAGE1_GMU`. Both are fractions of the
**whole** card, not of what is free, and vLLM-Omni refuses to start a stage
unless free memory is at least that fraction of the total.

Measured on this machine with both models resident:

| | VRAM | Notes |
|---|---|---|
| STT replica | 9,638 MiB | FP8 weights + a 3 GiB KV pool, fixed at startup |
| TTS stage 0 | 11,550 MiB | backbone + acoustic transformer + 1.55 GiB KV |
| TTS stage 1 | 1,416 MiB | codec decoder |
| **Idle total** | **22,626 MiB** | of 24,576 |

### Maximum VRAM

**Plan for 23,414 MiB — 95.3% of the card, leaving about 1.1 GiB free.**

| Scenario | VRAM | Free |
|---|---|---|
| Fresh boot, no traffic yet | 22,626 MiB | 1,950 MiB |
| After any real traffic (steady state) | 23,414 MiB | 1,162 MiB |
| Hard ceiling, sum of all reservations | 23,871 MiB | 705 MiB |

The number that matters is the middle one. Usage climbs about 770 MiB the first
time real work goes through, then **stops dead**: measured at 23,414 MiB across
a full minute of idle and unchanged after a second saturating stress round.
That is the CUDA caching allocator keeping freed blocks rather than handing them
back — a high-water mark, not a leak.

Per process, before and after first traffic:

| | Fresh boot | Steady state |
|---|---|---|
| STT | 9,638 MiB | 10,026 MiB |
| TTS stage 0 | 11,550 MiB | 11,734 MiB |
| TTS stage 1 | 1,416 MiB | 1,632 MiB |

Load barely matters because **vLLM pre-allocates**. Each engine reserves its KV
pool at startup and works inside it; traffic does not grow the reservation. The
worst case above was measured with TTS at 7 concurrent requests (its KV ceiling)
and STT at 4 concurrent transcriptions, simultaneously, on long inputs.

The hard ceiling is the sum of the three reservations:

```
STT           9,638 MiB   (--kv-cache-memory-bytes, fixed)
TTS stage 0  12,062 MiB   (0.50 of the card)
TTS stage 1   2,171 MiB   (0.09 of the card)
             ----------
             23,871 MiB   of 24,576 -> 705 MiB spare
```

so traffic alone cannot push the card past ~97%.

**The real risk is not traffic, it is anything else on GPU 0.** About 1.1 GiB of
margin is all that separates this from an OOM, so do not run a display server, a
third model, or a CUDA notebook there. GPU 1 is completely free — use that.
There is also an open vLLM-Omni bug
([#6946](https://github.com/vllm-project/vllm-omni/issues/6946)) about memory
creeping upward over hours on diffusion stages. It did not reproduce here across
two stress rounds, but `make status` is worth a look if the box has been up for
days.

### Why stage 0 needs 0.50 and not less

vLLM-Omni sizes the KV cache as `(total x fraction) - profiled_usage`, where
profiled usage on this box is:

```
weights              7.81 GiB
profiling overhead   2.42 GiB   (torch activation peak + non-torch)
                    ---------
floor               10.23 GiB   before any KV cache exists
```

`TTS_STAGE0_GMU=0.42` gives a 10.08 GiB budget — *below* that floor — so
stage 0 crash-looped on `ValueError: No available memory for the cache blocks`.
0.50 gives 11.78 GiB, leaving 1.55 GiB of KV:

```
GPU KV cache size: 15,632 tokens
Maximum concurrency for 2,048 tokens per request: 7.63x
```

So there is room for 7 concurrent requests against a target of 5. Do not drop
this below ~0.48 without also lowering `TTS_MAX_MODEL_LEN`.

If you do hit an OOM, turn these in order: `TTS_MAX_MODEL_LEN` to 1536, then
`TTS_MAX_NUM_SEQS` to 3, then drop `KV_CACHE_MEMORY_BYTES` (the STT dial) from
3 GB to 2 GB.

**Diagnosing it.** The numbers above come from one debug line. If sizing ever
needs revisiting, add `VLLM_LOGGING_LEVEL=DEBUG` to the TTS service and look
for:

```
Profiling fallback (PID .., GPU 0): requested=11.78, profiled=10.23, available=1.55
```

## Measured performance

RTX 3090, bf16, sharing the card with the STT replica. 479 characters of input
producing ~30 s of speech, 6 requests per level:

| Concurrency | p50 latency | mean | TTFA | Aggregate RTF |
|---|---|---|---|---|
| 1 | 6.84 s | 6.90 s | 157 ms | 4.4x |
| 2 | 6.97 s | 6.97 s | 181 ms | 8.0x |
| 3 | 7.29 s | 7.24 s | 211 ms | 11.3x |
| 5 | 7.86 s | 7.82 s | 317 ms | 11.8x |

Per-request latency barely moves between 1 and 5 concurrent — 6.9 s to 7.8 s —
so five at once costs about 13% on any individual request while nearly tripling
total throughput.

Time-to-first-audio is 157 ms at concurrency 1. Mistral quote 70 ms on an H200,
so this card is a bit over twice that, which is still well inside the range
where streamed playback feels immediate.

**Under contention**, with STT running 3 concurrent transcriptions at the same
time, TTS p50 goes from 7.9 s to 19.1 s and STT holds 68.8x RTF. Nothing OOMs;
both models simply time-slice the card. Reproduce any of this with
`make bench-tts`.

### Why TTS is not quantized

You would expect to use an 8-bit build here, as the STT service does. Three
reasons not to:

1. **There isn't one.** No FP8, INT8, AWQ or GPTQ checkpoint of
   `Voxtral-4B-TTS-2603` exists for CUDA. The quantized builds on the Hub are
   all MLX (Apple) or GGUF for a separate C++ runtime.
2. **The memory isn't needed.** bf16 already fits the budget above.
3. **It would cost quality for no speed.** This card has no FP8 hardware, so
   an FP8 checkpoint runs as weight-only W8A16 — a memory-bandwidth trick, and
   TTS here is not bandwidth-starved at these batch sizes. Published 3090
   measurements of this model show that quantizing the backbone all the way to
   int4 bought under 10% throughput.

vLLM-Omni can quantize on the fly (`--quantization fp8`, backbone only — the
acoustic and codec stages stay bf16 by design). That saves about 2 GB and is
worth trying *only* if you run out of VRAM. It has never been tested on Ampere
and its quality was signed off by ear, not measured.

## Files

```
Dockerfile             vLLM image plus the missing audio libraries (STT only)
docker-compose.yml     the model servers and the gateway
.env                   all settings
pyproject.toml         client-side Python deps, managed by uv
nginx/                 gateway config: single.conf (STT), tts.conf (both),
                       dual.conf (two STT replicas)
scripts/transcribe.py  speech-to-text example client
scripts/speak.py       text-to-speech example client
scripts/bench.py       speech-to-text latency measurement
scripts/bench_tts.py   text-to-speech latency measurement
scripts/_env.py        shared: reads VLLM_API_KEY out of .env
samples/               test audio
```
