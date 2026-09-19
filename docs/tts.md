# Text to speech

`mistralai/Voxtral-4B-TTS-2603`, served by vLLM-Omni on GPU 0 as model name
`voxtral-tts`. Output is mono 24 kHz.

**Licence: CC BY-NC 4.0 — non-commercial use only.** Unlike the STT model,
which is Apache 2.0.

## Using it

```bash
curl -s http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxtral-tts","input":"Hello there.","voice":"casual_female"}' \
  --output out.wav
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
make speak                          # smoke test -> out.wav
make voices                         # list the presets
uv run scripts/speak.py "Bonjour" --voice fr_female -o bonjour.wav
```

`response_format` accepts `wav`, `mp3`, `flac`, `pcm` and `opus`.

### Voices

20 presets, and only these — see "No voice cloning" below.

`neutral_male`, `neutral_female`, `casual_male`, `casual_female`,
`cheerful_female`, `ar_male`, and a male and female each for German (`de_`),
Spanish (`es_`), French (`fr_`), Hindi (`hi_`), Italian (`it_`), Dutch (`nl_`)
and Portuguese (`pt_`).

`make voices` lists 21, because the server also exposes `default` as an alias.
`scripts/speak.py` uses `casual_female` when you don't ask for one.

### Streaming

Set `"stream": true` and `"stream_format": "audio"`, with `response_format` of
`pcm` or `wav`, to get bytes as they are decoded. The first chunk is 5 frames
(400 ms of audio) and the rest are 25 frames (2 s), so playback starts long
before generation finishes.

`scripts/speak.py --stream` does this and reports time-to-first-audio. There is
also a WebSocket at `/v1/audio/speech/stream` that accepts text incrementally,
which is what you want when piping from an LLM.

## Known defects

**The first fraction of a second is noise.** Roughly 200–600 ms of garble
before coherent speech. It is an upstream defect, reproduced across several
independent implementations, with no fix from Mistral
([discussion #20](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603/discussions/20)).
Trim it client-side; `scripts/speak.py --trim-ms 300` shows the shape of the
workaround.

**No voice cloning.** The open-weights checkpoint ships without the encoder, so
`ref_audio` returns a 400. The 20 presets are what you get.

**`seed` is ignored**, so the same text produces different audio every time.

**German number words are skipped** deterministically in longer sentences.
Upstream won't-fix.

## Why vLLM-Omni and not plain vLLM

This is not one model but a two-stage pipeline:

| Stage | Holds | Weights |
|---|---|---|
| 0 | 3.4B Ministral backbone + 390M flow-matching acoustic transformer | 7.81 GiB |
| 1 | 300M neural codec decoder | ~0.6 GiB |

Plain vLLM cannot run a multi-stage pipeline — it loads the checkpoint as a
causal LM and dies on the missing `acoustic_transformer` module. vLLM-Omni is
the official multi-stage engine and ships Voxtral as a registered pipeline, so
the stock image works unmodified. It is also the only supported way to serve
this model: `transformers` support was closed unmerged, and `mistral-inference`
doesn't offer it.

Three things that image needs, all in `docker-compose.yml`:

- **`entrypoint: ["vllm", "serve"]`** — unlike `vllm/vllm-openai`, this image
  declares no entrypoint, so the flags would otherwise be exec'd as a program
  name (`stat --model=...: no such file or directory`).
- **`ipc: host`** — the two stages hand audio chunks to each other through
  `/dev/shm`. Docker's default ~64 MB stalls the connector under concurrency.
- **`--omni`** — selects the pipeline engine.

Four flags are deliberately *not* passed:

- `--tokenizer_mode`, `--config_format`, `--load_format` — already set to
  `mistral` per stage in the bundled `vllm_omni/deploy/voxtral_tts.yaml`, which
  is auto-discovered from the model name.
- `--gpu-memory-utilization` — silently ignored in `--omni` mode, since the
  per-stage YAML always wins the left-to-right merge. Use `--stage-overrides`,
  which lands in a separate `stage_N_key` namespace and survives. See
  [vram.md](vram.md).
- `--dtype` — stage 1's codec hard-codes bf16, and forcing float16 crashes the
  server with "expected scalar type BFloat16 but found Half".

## Why it is not quantized

The STT service runs FP8, so the obvious question is why this one doesn't.

1. **There isn't a build.** No FP8, INT8, AWQ or GPTQ checkpoint of
   `Voxtral-4B-TTS-2603` exists for CUDA. The quantized ones on the Hub are all
   MLX (Apple) or GGUF for a separate C++ runtime.
2. **The memory isn't needed.** bf16 already fits the budget in
   [vram.md](vram.md).
3. **It would cost quality for no speed.** This card has no FP8 hardware, so an
   FP8 checkpoint runs as weight-only W8A16 — a memory-bandwidth trick, and TTS
   here is not bandwidth-starved at these batch sizes. Published 3090 numbers
   for this model show that quantizing the backbone all the way to int4 bought
   under 10% throughput, and TTS is far more sensitive to weight error than
   transcription is.

vLLM-Omni can quantize on the fly (`--quantization fp8`, backbone only — the
acoustic and codec stages stay bf16 by design). That saves about 2 GB and is
worth trying *only* if you run out of VRAM. It is untested on Ampere.

## Measured performance

RTX 3090, bf16, sharing the card with STT. 479 characters of input producing
~30 s of speech, 6 requests per level:

| Concurrency | p50 latency | mean | Aggregate RTF | char/s |
|---|---|---|---|---|
| 1 | 7.22 s | 7.02 s | 4.4x | 68.3 |
| 2 | 7.10 s | 7.20 s | 8.3x | 130.8 |
| 3 | 7.60 s | 7.61 s | 11.3x | 180.5 |
| 5 | 8.23 s | 8.23 s | 12.5x | 197.5 |

Per-request latency barely moves between 1 and 5 concurrent — 7.2 s to 8.2 s —
so five at once costs about 14% on any individual request while nearly tripling
total throughput.

Streaming, which is where time-to-first-audio matters:

| Concurrency | p50 | TTFA | Aggregate RTF |
|---|---|---|---|
| 1 | 6.81 s | 160 ms | 4.3x |
| 5 | 8.41 s | 365 ms | 15.9x |

Mistral quote 70 ms TTFA on an H200, so this card is a bit over twice that at
concurrency 1 — still well inside the range where streamed playback feels
immediate.

**Under contention**, with STT running 3 concurrent transcriptions at the same
time, TTS p50 goes from 7.9 s to 19.1 s while STT holds 68.8x RTF. Nothing
OOMs; both models simply time-slice the card.

Reproduce with `make bench-tts`.
