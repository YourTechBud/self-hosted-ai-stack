# Speech to text

`mistralai/Voxtral-Mini-3B-2507`, served by vLLM on GPU 0 as model name
`voxtral`.

The default checkpoint is RedHat's FP8 build, about 1.6x faster than bf16 with
no measurable quality difference. Point `STT_MODEL` at
`mistralai/Voxtral-Mini-3B-2507` for the 16-bit original; clients don't notice,
because `STT_SERVED_MODEL_NAME` keeps the name stable either way.

## Using it

```bash
curl -s http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav -F model=voxtral -F temperature=0.0 | jq -r .text
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
with open("audio.wav", "rb") as f:
    print(client.audio.transcriptions.create(
        model="voxtral", file=f, temperature=0.0).text)
```

```bash
uv run scripts/transcribe.py samples/short.wav
uv run scripts/transcribe.py recording.mp3 --response-format text
```

Use `temperature=0.0`. wav, mp3, m4a, flac and ogg all work. `response_format`
accepts `json` and `text`; vLLM rejects `verbose_json` for this model.

## The non-obvious flags

Everything below is in `docker-compose.yml`.

**`--tokenizer_mode` / `--config_format` / `--load_format`, all `mistral`.**
Voxtral ships in Mistral's native format rather than a HuggingFace one. All
three are required; the server won't load the checkpoint without them.

**`--kv-cache-memory-bytes` instead of `--gpu-memory-utilization`.** It sets
the KV pool in absolute bytes and *overrides* the utilization fraction, so
passing both is confusing rather than additive. An absolute number is the right
call here because the card is shared with TTS: a fraction would silently expand
into whatever TTS hasn't claimed yet.

**`--kernel-config={"linear_backend":"marlin"}`.** Picks the FP8 GEMM kernel.
`auto` selects vLLM's `humming` JIT backend, whose NVRTC compile is flaky on
sm_86 — a cold start can fail and then self-heal on restart. Marlin is the
long-established Ampere path. This only affects the FP8 checkpoint.

## Tuning

Three settings describe the same ceiling and must move together:

| | Default | Meaning |
|---|---|---|
| `STT_MAX_MODEL_LEN` | 8192 | tokens per request, at 12.5 audio tok/s ≈ 6 min |
| `VLLM_MAX_AUDIO_DECODE_DURATION_S` | 360 | hard reject above this, in seconds |
| `STT_KV_CACHE_MEMORY_BYTES` | 3 GiB | ~120 KiB/token, so 3 full-length requests |

The current setup handles clips up to 5 minutes, 3 at a time. Raising the
ceiling means raising all three; the model's own limit is about 30 minutes
(`STT_MAX_MODEL_LEN=32768`). Full table in [tuning.md](tuning.md); the VRAM this
competes with is in [vram.md](vram.md).

## Measured performance

RTX 3090, FP8, sharing the card with TTS. RTF is audio seconds transcribed per
wall-clock second, so higher is better. 6 requests per level:

| Clip | Concurrency | p50 | RTF |
|---|---|---|---|
| 11 s | 1 | 0.20 s | 53.6x |
| 11 s | 2 | 0.21 s | 102.8x |
| 11 s | 3 | 0.23 s | 142.6x |
| 3.4 min speech | 1 | 4.67 s | 43.4x |
| 3.4 min speech | 3 | 5.36 s | 111.0x |

Latency barely moves as concurrency rises — 0.20 s to 0.23 s on the short clip
— so throughput scales almost linearly to 3 at once.

Reproduce with `make bench-stt`. Under contention — 3 concurrent
transcriptions while TTS synthesises — STT holds 68.8x RTF and TTS absorbs the
slowdown instead; see [tts.md](tts.md#measured-performance).

`samples/` also has synthetic long clips built by repeating an 11 s file
(`long.wav`, `fivemin.wav`). They are a worst case, not a realistic one: the
model loops on the repetition and decode time inflates well past what real
audio of that length costs. Bench against `speech.mp3` for a number you can
trust.

## Scaling out

One replica saturates well past this level of use, so there is only one. If
throughput ever matters more than a free GPU 1, add a second service to
`docker-compose.yml` identical to `stt` but with `device_ids: ["1"]`, and give
nginx both:

```nginx
upstream stt {
    least_conn;                       # requests vary a lot in duration,
    server stt:8000   max_fails=3 fail_timeout=30s;   # so route to the
    server stt-1:8000 max_fails=3 fail_timeout=30s;   # idler card
}
```

Measured, that bought about 10% at this load — which is why it isn't here.
