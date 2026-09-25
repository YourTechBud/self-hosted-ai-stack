# Speech to text

`mistralai/Voxtral-Mini-3B-2507`, served by vLLM on GPU 0 as `voxtral`.

The default checkpoint is RedHat's FP8 build. `STT_MODEL` can point at the
bf16 original; clients don't notice because `STT_SERVED_MODEL_NAME` keeps the
name stable.

## Using it

```bash
curl -s http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav -F model=voxtral -F temperature=0.0 | jq -r .text

uv run scripts/transcribe.py samples/short.wav
uv run scripts/transcribe.py recording.mp3 --response-format text
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
with open("audio.wav", "rb") as f:
    print(client.audio.transcriptions.create(
        model="voxtral", file=f, temperature=0.0).text)
```

Use `temperature=0.0`. `response_format` is `json` or `text`.

## Non-obvious flags (docker-compose.yml)

- **`--tokenizer_mode` / `--config_format` / `--load_format` = `mistral`**:
  Voxtral ships in Mistral's native format; all three are required.
- **`--kv-cache-memory-bytes` instead of `--gpu-memory-utilization`**: absolute
  bytes, because a fraction would expand into whatever TTS hasn't claimed on
  the shared card.
- **`--kernel-config={"linear_backend":"marlin"}`**: `auto` picks a JIT backend
  with unreliable cold starts on sm_86. FP8 checkpoint only.

## Tuning

`STT_MAX_MODEL_LEN`, `VLLM_MAX_AUDIO_DECODE_DURATION_S` and
`STT_KV_CACHE_MEMORY_BYTES` describe one ceiling (audio is 12.5 tokens/s);
move them together, or one silently becomes the real limit. Read
[vram.md](vram.md) before raising the KV pool.

## Finding out

| Question | How |
|---|---|
| Latency and real-time factor vs concurrency | `make bench-stt` |
| FP8 vs bf16 | Point `STT_MODEL` at each, `make bench-stt`, compare transcripts |
| Does a second replica help? | Add one behind an nginx `least_conn` upstream, `make bench-stt` |

Benchmark on real speech (`samples/speech.mp3`); the synthetic long samples
repeat one clip, which the model loops on.
