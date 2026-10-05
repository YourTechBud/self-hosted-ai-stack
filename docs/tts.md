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

`response_format`: `wav`, `mp3`, `flac`, `pcm`, `opus`. Preset voices only.

**Streaming:** `"stream": true` with `response_format` `pcm` or `wav`;
`"stream_format": "audio"` for raw bytes, omit it for SSE. Streamed wav has an
unknown-length header, as OpenAI sends it. The engine's own wav streaming fails
on this model, so the router fetches pcm and adds the header.

**WebSocket** at `/v1/audio/speech/stream` takes text incrementally, for piping
from an LLM; each `input.done` is synthesised as a separate request.

**Playground:** [localhost:8000/playground/](http://localhost:8000/playground/).
With `VLLM_API_KEY` set, paste it into the gear icon.

## Sampling

`TTS_CFG_ALPHA` (guidance toward the chosen voice) is set through a deploy-YAML
overlay (`configs:` in `docker-compose.yml`), because `--stage-overrides` drops
`default_sampling_params`. HTTP requests can override it with
`"extra_params": {"cfg_alpha": x}`. To see which sampling parameters take
effect, read `vllm_omni/model_executor/models/voxtral_tts/` in the container.

## Loudness

`router/speech.py` levels every speech route toward `TTS_LEVEL_TARGET_DB`:
a slow gain rider, then a peak limiter, both causal so streaming is preserved.
One leveller spans a WebSocket connection, so consecutive flushes match.
Non-streaming responses are fetched as wav, levelled, then encoded.

## Why vLLM-Omni

Voxtral TTS is a two-stage pipeline (backbone + acoustic transformer, then a
codec) that plain vLLM cannot load. vLLM-Omni needs `--omni`, an explicit
`entrypoint`, and `ipc: host` (stages pass audio through `/dev/shm`).
`--gpu-memory-utilization` is ignored in this mode; memory is set per stage.

## Upstream defects

- Leading noise at the start of each clip
  ([#20](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603/discussions/20)):
  `scripts/speak.py --trim-ms` or the playground's trim slider.
- No voice cloning: the open checkpoint ships without the encoder.

## Finding out

| Question | How |
|---|---|
| Latency, throughput, time to first audio | `make bench-tts` |
| Stage config the engine resolved | `docker compose exec tts cat /etc/voxtral/tts-deploy.yaml` and the bundled YAML it names |
