# Speech to text

`mistralai/Voxtral-Mini-3B-2507` (RedHat's FP8 build by default), served by
vLLM on GPU 0 as `voxtral`.

## Using it

```bash
curl -s http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav -F model=voxtral -F temperature=0.0 | jq -r .text

uv run scripts/transcribe.py samples/short.wav
```

Use `temperature=0.0`. `response_format` is `json` or `text`.

## Non-obvious flags

- **`--tokenizer_mode` / `--config_format` / `--load_format` = `mistral`**:
  Voxtral ships in Mistral's native format; all three are required.
- **`--kv-cache-memory-bytes`**: absolute, because the card is shared with tts.
  `--gpu-memory-utilization` only gates startup; see [vram.md](vram.md).
- **`linear_backend: marlin`**: `auto` picks a JIT backend with unreliable cold
  starts on sm_86.

`STT_MAX_MODEL_LEN`, `VLLM_MAX_AUDIO_DECODE_DURATION_S` and
`STT_KV_CACHE_MEMORY_BYTES` are one ceiling (audio is 12.5 tokens/s); move them
together.

## Finding out

| Question | How |
|---|---|
| Latency and real-time factor | `make bench-stt` |
| FP8 vs bf16 | Point `STT_MODEL` at each, `make bench-stt`, compare |

Benchmark on real speech (`samples/speech.mp3`); repeated clips make the model
loop.
