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

`response_format`: `wav`, `mp3`, `flac`, `pcm`, `opus`. Preset voices only;
`make voices` lists them.

**Streaming:** `"stream": true`, `"stream_format": "audio"`, with
`"response_format"` `pcm` or `wav`. Omit `stream_format` for SSE. Streamed wav
has a header with both sizes set to `0xFFFFFFFF` (unknown length, as OpenAI
sends it); on SSE the header arrives as its own first `speech.audio.delta`. The
engine's own wav streaming fails on this model, so the router asks for pcm and
adds the header itself. Other formats are rejected when streaming. The WebSocket at
`/v1/audio/speech/stream` takes text incrementally, for piping from an LLM;
each `input.done` is synthesised as a separate request.

**Playground:** [localhost:8000/playground/](http://localhost:8000/playground/),
one static file served from the API's origin (no CORS). With `VLLM_API_KEY`
set, paste it into the gear icon; the WebSocket sends it as `?api_key=`, which
the gateway turns back into the header.

## Sampling

`cfg_alpha` (classifier-free guidance toward the chosen voice) is set by
`TTS_CFG_ALPHA`, through a deploy-YAML overlay (`configs:` in
`docker-compose.yml`) because `--stage-overrides` drops
`default_sampling_params`. HTTP requests can override it with
`"extra_params": {"cfg_alpha": x}`; the WebSocket and batch routes cannot.

To find out which sampling parameters actually take effect, read
`vllm_omni/model_executor/models/voxtral_tts/` in the tts container. To compare
values, set `extra_params.cfg_alpha` in the playground.

## Loudness

`router/speech.py` levels every speech route on the way out, streaming
included: a slow gain rider toward `TTS_LEVEL_TARGET_DB`, then a peak limiter.
Both look only backwards, so chunks are forwarded as they arrive. One leveller
spans a whole WebSocket connection, so consecutive flushes stay close in level.
Non-streaming and batch responses are fetched as wav, levelled, then encoded to
the requested format.

To hear the raw engine output, set `TTS_LEVELLING=0` and restart the router.

## Upstream defects

- Leading noise at the start of each clip
  ([#20](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603/discussions/20)):
  `scripts/speak.py --trim-ms` or the playground's trim slider.
- No voice cloning: the open checkpoint ships without the encoder.

## Why vLLM-Omni, not plain vLLM

Voxtral TTS is a two-stage pipeline (backbone + acoustic transformer, then a
codec decoder). Plain vLLM loads it as a causal LM and fails on the missing
`acoustic_transformer`; vLLM-Omni ships it as a registered pipeline.

Needed in `docker-compose.yml`: `entrypoint: ["vllm","serve"]` (the image has
none), `ipc: host` (stages pass audio through `/dev/shm`), `--omni`.

Deliberately not passed:

- `--tokenizer_mode` etc.: set per stage in the bundled `voxtral_tts.yaml`.
- `--gpu-memory-utilization`: ignored in `--omni` mode; use `--stage-overrides`.
- `--dtype`: stage 1 hard-codes bf16.

## Finding out

| Question | How |
|---|---|
| Latency, throughput, time to first audio | `make bench-tts` |
| Is it quantizable? | Search the Hub for CUDA quantized builds of the checkpoint |
| Stage config the engine actually resolved | `docker compose exec tts cat /etc/voxtral/tts-deploy.yaml`, and the bundled YAML it names |
