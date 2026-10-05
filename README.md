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
make prepare-llm   # first run only: LLM checkpoint
make up
make health
make down
```

The gateway opens port 8000 only once every engine is healthy, so run
`prepare-llm` first or the port sits shut behind the download. The LLM's first
boot compiles kernels (cached after). The audio models load in sequence to
avoid racing for VRAM; the LLM loads in parallel on its own card.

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

`qwen` is a reasoning model with **reasoning off by default** (it would
otherwise think for thousands of tokens before answering). Send
`"reasoning_effort": "medium"` on a request that wants it. See
[docs/llm.md](docs/llm.md).

A browser playground for TTS is at
[http://localhost:8000/playground/](http://localhost:8000/playground/), served
by the gateway itself.

```bash
uv run scripts/transcribe.py samples/short.wav
uv run scripts/speak.py "Bonjour" --voice fr_female -o bonjour.wav
uv run scripts/ask.py "Why is TTFT the number that matters?" --stream
```

Scripts run through [uv](https://docs.astral.sh/uv/) (project-local `.venv`)
and read `VLLM_API_KEY` from `.env`.

## Commands

| | |
|---|---|
| `make up` / `make down` / `make restart` | start / stop / restart |
| `make prepare-llm` | download + requantize the LLM checkpoint (first run) |
| `make up-batch` | temporary: LLM on both GPUs for throughput, audio off; `make up` to return ([llm.md](docs/llm.md#batch-profile-temporary)) |
| `make health` / `make status` / `make logs` | models served / containers + GPU / logs (`logs-stt`, `-tts`, `-llm`) |
| `make speak` / `make ask` / `make voices` | smoke tests, voice list |
| `make check-cancel` | verify an abandoned request frees the engine's slot |
| `make bench` | all three (`bench-stt`, `bench-tts`, `bench-llm`) |
| `make bench-prefill` / `make bench-upstream` | TTFT vs prompt length / upstream's harness |
| `make playground` | print the playground URL |

## What's running

- **stt**: vLLM, Voxtral Mini 3B FP8, GPU 0.
- **tts**: vLLM-Omni, Voxtral 4B TTS bf16, GPU 0.
- **llm**: [HyperQwen](https://github.com/syv-ai/HyperQwen) image, Qwen3.8-27B W4A16, GPU 1.
- **router**: merges `/v1/models`, `/health`, `/metrics`, `/version`, `/load`
  across engines; dispatches `/v1/chat/completions`, `/tokenize`, `/detokenize`
  on the `model` field; levels TTS loudness. No GPU.

`make status` shows what each card is using.
- **gateway**: nginx on port 8000, the only published port.

All settings live in `.env`; restart after changing anything.

## Docs

| | |
|---|---|
| [stt.md](docs/stt.md) | speech to text: usage, flags, tuning |
| [tts.md](docs/tts.md) | text to speech: streaming, sampling, loudness, why vLLM-Omni |
| [llm.md](docs/llm.md) | text generation: reasoning default, configuration, benchmarking |
| [gateway.md](docs/gateway.md) | routing, merging, dispatch |
| [vram.md](docs/vram.md) | both GPUs' budgets, what to turn if it OOMs |
| [tuning.md](docs/tuning.md) | index of every `.env` setting |

## Files

```
docker-compose.yml     three model servers, router, gateway
Dockerfile             vLLM image + audio libs (STT only)
nginx/gateway.conf     routing and timeouts
playground/index.html  browser UI for TTS
router/app.py          merge + dispatch
router/speech.py       TTS loudness levelling
.env                   all settings
scripts/               clients and benchmarks
samples/               test audio
```
