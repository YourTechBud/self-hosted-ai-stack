# The gateway

nginx (`gateway`) is the only published port and moves bytes. `router/app.py`
(`router`) does what nginx cannot: merge answers from every engine, and route
on the `model` field in a request body. The port opens only once every
healthcheck passes.

| Path | Goes to |
|---|---|
| `/v1/audio/speech`, `/v1/audio/speech/batch`, `/v1/audio/speech/stream` (WebSocket) | router → tts, speed and loudness applied |
| `/v1/audio/voices`, `/v1/audio/generate` | tts |
| `/v1/chat/completions`, `/tokenize`, `/detokenize` | router → the engine the `model` field names |
| `/v1/models`, `/health`, `/metrics`, `/version`, `/load` | router, merged across engines |
| `/playground/` | static files; `/` redirects here |
| everything else | stt |

Adding an engine means adding it to `ROUTER_UPSTREAMS`; model names are
discovered from each engine's `/v1/models`.

## Router behaviour

- **`/health`** is 503 if any engine is down. **`/healthz`** is the router
  alone; the container healthcheck uses it so a dead engine does not restart
  the router.
- **`/metrics`** labels every sample `upstream="<name>"` and declares each
  family once. A dead engine shows as `voxtral_router_upstream_up 0`.
- **`/v1/models`** lists live engines; 503 if none answer.
- **Dispatch**: a missing `model` is a 400, an unknown one a 404, a name two
  engines claim a 503. Streams are relayed as raw bytes.
- **The LLM is llama.cpp, the speech engines vLLM.** `/tokenize` takes
  `content` on the LLM, its metrics are `llamacpp:*`, and it has no
  `/version` or `/load` (null in the merged reply).
- **Client disconnect cancels the generation**, freeing the engine's slot.
  `make check-cancel` verifies it.
- **Timeouts**: 10 s for metadata, 900 s for inference, matching nginx.

## nginx

- Every upstream is re-resolved, so containers can be recreated freely. For stt
  and tts the cost is appending `$request_uri` by hand.
- Buffering is off both ways, or streamed TTS arrives as one lump.
- The WebSocket route turns `?api_key=` into `Authorization: Bearer`, since a
  browser cannot set headers on a handshake.

## Authentication

None by default. `VLLM_API_KEY` makes every engine require
`Authorization: Bearer <key>`; the gateway and router only forward it.
