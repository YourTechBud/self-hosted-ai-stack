# Self-hosted speech + language stack

Speech-to-text, text-to-speech and a 30B language model on one machine, served
as a single OpenAI-compatible API on port 8000. The `model` field picks the engine.

| | Endpoint | Model name | Licence |
|---|---|---|---|
| Speech to text | `/v1/audio/transcriptions` | `voxtral` | Apache 2.0 |
| Text to speech | `/v1/audio/speech` | `voxtral-tts` | CC BY-NC 4.0 |
| Text generation | `/v1/chat/completions` | `muse-glimmer` | Apache 2.0 |

> No password by default; set `VLLM_API_KEY` in `.env`. The TTS model is
> **non-commercial only**.

## Start

```bash
cp .env.example .env
make prepare-llm   # first run only: build the LLM engine, download the model
make up            # audio on GPU 0, LLM on GPU 1
make health
```

Port 8000 opens once every engine is healthy.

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
  -d '{"model":"muse-glimmer","reasoning_effort":"low","messages":[{"role":"user","content":"Say hi."}]}' \
  | jq -r '.choices[0].message.content'
```

The model always reasons first. Set how much with `"reasoning_effort"` (`low`,
`medium`, `high`, `xhigh`); leaving it out means `xhigh`, the slowest.
A TTS playground is at [localhost:8000/playground/](http://localhost:8000/playground/).
The scripts in `scripts/` run through [uv](https://docs.astral.sh/uv/) and read
`VLLM_API_KEY` from `.env`.

## Commands

| | |
|---|---|
| `make up` / `make down` / `make restart` | start / stop / restart |
| `make prepare-llm` | build the LLM engine, download the model |
| `make health` / `make status` / `make logs` | models served / containers + GPU / logs (`logs-stt`, `-tts`, `-llm`) |
| `make speak` / `make ask` / `make voices` | smoke tests, voice list |
| `make bench` | benchmark all three models |
| `make check-cancel` | verify an abandoned request frees the engine's slot |
| `make playground` | print the playground URLs |

## Docs

| | |
|---|---|
| [stt.md](docs/stt.md) | speech to text |
| [tts.md](docs/tts.md) | text to speech: streaming, sampling, loudness |
| [llm.md](docs/llm.md) | language model: engine, reasoning |
| [gateway.md](docs/gateway.md) | nginx + router: routing, merging, dispatch |
| [vram.md](docs/vram.md) | memory budget, what to turn if it OOMs |
