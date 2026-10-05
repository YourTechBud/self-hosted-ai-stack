# Self-hosted speech + language stack

Speech-to-text, text-to-speech and a 27B language model on one machine, served
as a single OpenAI-compatible API on port 8000. The `model` field picks the engine.

| | Endpoint | Model name | Licence |
|---|---|---|---|
| Speech to text | `/v1/audio/transcriptions` | `voxtral` | Apache 2.0 |
| Text to speech | `/v1/audio/speech` | `voxtral-tts` | CC BY-NC 4.0 |
| Text generation | `/v1/chat/completions` | `qwen` | Apache 2.0 |

> No password by default; set `VLLM_API_KEY` in `.env`. The TTS model is
> **non-commercial only**.

## Start

```bash
cp .env.example .env
make prepare-llm   # first run only: LLM checkpoint
make up            # audio on GPU 0, LLM on GPU 1
make health
```

`make up-batch` instead runs the LLM on both GPUs for throughput, with the
audio models off ([llm.md](docs/llm.md#layouts)). Port 8000 opens once every
engine is healthy.

## Use it

| From | Base URL |
|---|---|
| This machine | `http://localhost:8000/v1` |
| Same LAN | `http://192.168.0.73:8000/v1` |
| Tailscale | `http://100.105.208.87:8000/v1` |

```bash
curl -s http://localhost:8000/v1/audio/transcriptions \
  -F file=@audio.wav -F model=voxtral -F temperature=0.0 | jq -r .text

curl -s http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxtral-tts","input":"Hello there.","voice":"casual_female"}' \
  --output out.wav

curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Say hi."}]}' \
  | jq -r '.choices[0].message.content'
```

Reasoning is off by default; send `"reasoning_effort": "medium"` to turn it on.
A TTS playground is at [localhost:8000/playground/](http://localhost:8000/playground/).
The scripts in `scripts/` run through [uv](https://docs.astral.sh/uv/) and read
`VLLM_API_KEY` from `.env`.

## Commands

| | |
|---|---|
| `make up` / `make up-batch` / `make down` / `make restart` | default layout / batch layout / stop / restart |
| `make prepare-llm` | download + requantize the LLM checkpoint |
| `make health` / `make status` / `make logs` | models served / containers + GPU / logs (`logs-stt`, `-tts`, `-llm`) |
| `make speak` / `make ask` / `make voices` | smoke tests, voice list |
| `make bench` / `make bench-upstream` | all three models / upstream's LLM harness |
| `make check-cancel` | verify an abandoned request frees the engine's slot |
| `make playground` | print the playground URLs |

## Docs

| | |
|---|---|
| [stt.md](docs/stt.md) | speech to text |
| [tts.md](docs/tts.md) | text to speech: streaming, sampling, loudness |
| [llm.md](docs/llm.md) | language model: layouts, reasoning |
| [gateway.md](docs/gateway.md) | nginx + router: routing, merging, dispatch |
| [vram.md](docs/vram.md) | memory budget, what to turn if it OOMs |
