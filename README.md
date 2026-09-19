# Voxtral speech server

Runs Mistral's Voxtral models on this machine and serves both as one
OpenAI-compatible API on port 8000.

| | Endpoint | Model name | Licence |
|---|---|---|---|
| Speech to text | `/v1/audio/transcriptions` | `voxtral` | Apache 2.0 |
| Text to speech | `/v1/audio/speech` | `voxtral-tts` | CC BY-NC 4.0 |

Both models share GPU 0. They start and stop together.

> **Two things to know.** There is no password by default — anyone who can
> reach this machine can use it (set `VLLM_API_KEY` in `.env` to change that).
> And the TTS model is **non-commercial only**.

## Start

```bash
make up       # start everything
make health   # check both models are serving
make down     # stop everything
```

The first start downloads ~5.7 GB for STT plus a 10 GB image and an 8 GB
checkpoint for TTS, so budget 15–20 minutes.

After that `make up` takes about two minutes. The two models load in sequence
rather than together — they'd otherwise race each other measuring free VRAM
(see [docs/vram.md](docs/vram.md)) — and port 8000 opens once both are healthy,
so the API is never half up. Watch with `make logs`.

## Use it

| From | Base URL |
|---|---|
| This machine | `http://localhost:8000/v1` |
| Same LAN | `http://192.168.0.73:8000/v1` |
| Anywhere (Tailscale) | `http://100.105.208.87:8000/v1` |

```bash
# transcribe
curl -s http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav -F model=voxtral -F temperature=0.0 | jq -r .text

# synthesise
curl -s http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxtral-tts","input":"Hello there.","voice":"casual_female"}' \
  --output out.wav
```

Python examples, streaming, voices and formats are in [docs/stt.md](docs/stt.md)
and [docs/tts.md](docs/tts.md).

## Commands

| | |
|---|---|
| `make up` / `make down` | start / stop the stack |
| `make restart` | restart both model servers |
| `make health` | list the models the gateway is serving |
| `make status` | container state + GPU usage |
| `make logs` | follow everything (`logs-stt`, `logs-tts` for one) |
| `make speak` | synthesis smoke test → `out.wav` |
| `make voices` | list the preset voices |
| `make bench` | benchmark both models (`bench-stt`, `bench-tts`) |

The client scripts run through [uv](https://docs.astral.sh/uv/), which builds a
project-local `.venv` on first use. Nothing is installed globally, and they read
`VLLM_API_KEY` from `.env` themselves:

```bash
uv run scripts/transcribe.py samples/short.wav
uv run scripts/speak.py "Bonjour" --voice fr_female -o bonjour.wav
```

## What's running

- **stt** — vLLM with Voxtral Mini 3B (FP8), ~9,600 MiB on GPU 0.
- **tts** — vLLM-Omni with Voxtral 4B TTS (bf16), ~13,000 MiB on GPU 0.
- **gateway** — nginx on port 8000. The only published port; the model servers
  are reachable only through it.

All settings live in `.env`. Restart after changing anything.

## Docs

| | |
|---|---|
| [stt.md](docs/stt.md) | speech to text: model, client usage, tuning, benchmarks |
| [tts.md](docs/tts.md) | text to speech: voices, streaming, known defects, benchmarks |
| [gateway.md](docs/gateway.md) | how the nginx front door routes and why |
| [vram.md](docs/vram.md) | the GPU 0 memory budget, and what to turn if it OOMs |
| [tuning.md](docs/tuning.md) | every `.env` setting, what it does |

## Files

```
docker-compose.yml     the two model servers and the gateway
Dockerfile             vLLM image plus the audio libraries it lacks (STT only)
nginx/gateway.conf     routing and timeouts
.env                   all settings
scripts/               example clients and benchmarks
samples/               test audio
```
