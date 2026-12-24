# Speech to text

`CohereLabs/cohere-transcribe-2.0-vllm`, served by vLLM on GPU 0 as `cohere`.
14 languages, detected automatically.

## Using it

```bash
curl -s http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav -F model=cohere | jq -r .text

uv run scripts/transcribe.py samples/short.wav
```

`response_format` is `json`, `text` or `verbose_json`. `language` (e.g. `en`)
is optional. `prompt` and `hotwords` are accepted but the model ignores them.

**Clean transcripts:** verbatim by default. `transcript_mode=clean` drops
fillers and repetitions (`scripts/transcribe.py --clean`). It is not an OpenAI
field; with the OpenAI SDK pass it in `extra_body`.

**Word timestamps:** `response_format=verbose_json` with
`timestamp_granularities[]=word` adds `words`, each with `start` and `end` in
seconds (`scripts/transcribe.py --words`). Not available when streaming.

## The image

Released vLLM does not know this architecture yet, so `stt` runs the build
Cohere's model card names, pinned by digest. To see whether a release has
caught up, look for `CohereAsrV2ForConditionalGeneration` in its
`vllm/model_executor/models/registry.py`.

## Finding out

| Question | How |
|---|---|
| Latency and real-time factor | `make bench-stt` |
| 2B vs Nano | Point `STT_MODEL` at `CohereLabs/cohere-transcribe-2.0-nano-vllm`, `make up`, `make bench-stt` |
