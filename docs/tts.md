# Text to speech

`mistralai/Voxtral-4B-TTS-2603`, served by vLLM-Omni on GPU 0 as
`voxtral-tts`. Mono 24 kHz. **CC BY-NC 4.0: non-commercial only.**

## Using it

```bash
curl -s http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxtral-tts","input":"Hello there.","voice":"casual_female"}' \
  --output out.wav

make speak                          # smoke test -> out.wav
make voices                         # list the presets
uv run scripts/speak.py "Bonjour" --voice fr_female -o bonjour.wav
```

`response_format`: `wav`, `mp3`, `flac`, `pcm`, `opus`.

### Playground

[http://localhost:8000/playground/](http://localhost:8000/playground/), one
static file (`playground/index.html`) served by nginx from the API's origin so
it needs no CORS and no `--allowed-origins`. Tabs: Generate (one POST, every
format), Stream (raw bytes or SSE, time-to-first-audio measured), WebSocket
(`/v1/audio/speech/stream`, text pushed word by word), Batch. Advanced panel
exposes `seed`, `max_new_tokens`, `initial_codec_chunk_frames`, and the
`extra_params` the engine honours (`temperature`, `top_p`, `top_k`,
`cfg_alpha`); a "trim start" slider cuts the leading noise client-side.

With `VLLM_API_KEY` set, paste it into the gear icon once; it lives in
localStorage. The WebSocket route sends it as `?api_key=` because browsers
cannot set handshake headers; the gateway turns it back into the header.

### Voices

20 presets only (no cloning): `neutral_male`, `neutral_female`, `casual_male`,
`casual_female`, `cheerful_female`, `ar_male`, and male/female for `de_`,
`es_`, `fr_`, `hi_`, `it_`, `nl_`, `pt_`. The server also exposes `default`.
`scripts/speak.py` defaults to `casual_female`.

### Streaming

`"stream": true`, `"stream_format": "audio"`, `response_format: "pcm"`. First
chunk is 5 frames (400 ms), then 25-frame (2 s) chunks. `wav` streaming is
accepted by the schema but the engine asserts on this model and 500s, so use
`pcm` and add the header yourself as `scripts/speak.py` does. The WebSocket at
`/v1/audio/speech/stream` accepts text incrementally, for piping from an LLM.

## Known defects

- **First 200–600 ms is noise.** Upstream defect, no fix
  ([discussion #20](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603/discussions/20)).
  Trim client-side (`scripts/speak.py --trim-ms 300`).
- **No voice cloning**: the open checkpoint ships without the encoder; `ref_audio` 400s.
- **`seed` is ignored.**
- **German number words are skipped** in longer sentences. Upstream won't-fix.

## Why vLLM-Omni, not plain vLLM

Two-stage pipeline: stage 0 is the 3.4B backbone + 390M acoustic transformer
(7.81 GiB), stage 1 the 300M codec decoder (~0.6 GiB). Plain vLLM loads it as
a causal LM and dies on the missing `acoustic_transformer`. vLLM-Omni ships
Voxtral as a registered pipeline; it is also the only supported runtime
(`transformers` support was closed unmerged).

Needed in `docker-compose.yml`: `entrypoint: ["vllm","serve"]` (the image has
none), `ipc: host` (stages share audio via `/dev/shm`; 64 MB stalls), `--omni`.

Deliberately not passed:

- `--tokenizer_mode` etc.: already set per stage in the bundled
  `voxtral_tts.yaml`, auto-discovered from the model name.
- `--gpu-memory-utilization`: silently ignored in `--omni` mode; the per-stage
  YAML wins. Use `--stage-overrides`. See [vram.md](vram.md).
- `--dtype`: stage 1 hard-codes bf16; float16 crashes.

## Why it is not quantized

No FP8/INT8/AWQ/GPTQ CUDA checkpoint exists (only MLX and GGUF). bf16 fits the
budget anyway. And this card has no FP8 hardware, so FP8 would run as W8A16, a
bandwidth trick TTS doesn't need at these batch sizes; published 3090 numbers
show even int4 bought under 10%, and TTS is sensitive to weight error.
`--quantization fp8` (backbone only, on the fly) saves ~2 GB if VRAM ever runs
out; untested on Ampere.

## Measured performance

RTX 3090, bf16, sharing with STT. 479 chars → ~30 s of speech:

| Concurrency | p50 | Aggregate RTF |
|---|---|---|
| 1 | 7.22 s | 4.4x |
| 3 | 7.60 s | 11.3x |
| 5 | 8.23 s | 12.5x |

Streaming TTFA: 160 ms at 1, 365 ms at 5 (Mistral quotes 70 ms on an H200).
Five concurrent costs ~14% per request for ~3x throughput. Under contention
with 3 concurrent STT requests, p50 goes 7.9 → 19.1 s; nothing OOMs.
`make bench-tts` reproduces it.
