# Speech to text

`mistralai/Voxtral-Mini-3B-2507`, served by vLLM on GPU 0 as `voxtral`.

Default checkpoint is RedHat's FP8 build: ~1.6x faster than bf16, no measurable
quality difference. `STT_MODEL` can point at the bf16 original; clients don't
notice because `STT_SERVED_MODEL_NAME` keeps the name stable.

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

Use `temperature=0.0`. wav, mp3, m4a, flac, ogg work. `response_format` is
`json` or `text`; `verbose_json` is rejected for this model.

## Non-obvious flags (docker-compose.yml)

- **`--tokenizer_mode` / `--config_format` / `--load_format` = `mistral`**:
  Voxtral ships in Mistral's native format; all three are required.
- **`--kv-cache-memory-bytes` instead of `--gpu-memory-utilization`**: absolute
  bytes, because a fraction would silently expand into whatever TTS hasn't
  claimed on the shared card. It overrides the fraction, so both is confusing.
- **`--kernel-config={"linear_backend":"marlin"}`**: `auto` picks the `humming`
  JIT backend, whose NVRTC compile is flaky on sm_86 (cold start fails, then
  self-heals on restart). FP8 checkpoint only.

## Tuning

Three settings describe one ceiling and must move together:

| | Default | Meaning |
|---|---|---|
| `STT_MAX_MODEL_LEN` | 8192 | tokens per request; 12.5 audio tok/s ≈ 6 min |
| `VLLM_MAX_AUDIO_DECODE_DURATION_S` | 360 | hard reject above this |
| `STT_KV_CACHE_MEMORY_BYTES` | 3 GiB | ~120 KiB/token → 3 full-length requests |

Model limit is ~30 min (`STT_MAX_MODEL_LEN=32768`). See [vram.md](vram.md)
before raising the KV pool.

## Measured performance

RTX 3090, FP8, sharing the card with TTS. RTF = audio seconds per wall second.

| Clip | Concurrency | p50 | RTF |
|---|---|---|---|
| 11 s | 1 | 0.20 s | 53.6x |
| 11 s | 3 | 0.23 s | 142.6x |
| 3.4 min | 1 | 4.67 s | 43.4x |
| 3.4 min | 3 | 5.36 s | 111.0x |

Latency barely moves with concurrency, so throughput scales ~linearly to 3.
Under contention with TTS, STT holds 68.8x RTF and TTS absorbs the slowdown.
`make bench-stt` reproduces it. Bench against `samples/speech.mp3`; the
synthetic `long.wav`/`fivemin.wav` repeat an 11 s clip and the model loops on
the repetition, so they read far worse than real audio.

## Scaling out

One replica is plenty. A second `stt` on GPU 1 behind an nginx `least_conn`
upstream was measured at ~10% gain at this load, so it isn't here, and GPU 1
now holds the LLM.
