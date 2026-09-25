# The gateway

Two containers: nginx (`gateway`) moves bytes, and `router/app.py` (`router`)
handles what nginx cannot: answers that span every engine, and requests that
name their engine in the body. The gateway is the only published port; the
engines listen on 8000 inside the compose network. Port 8000 opens only once
every healthcheck passes, so it serves the whole stack or nothing.

## Routing

| Path | Goes to |
|---|---|
| `/v1/audio/speech`, `/v1/audio/speech/batch`, `/v1/audio/speech/stream` (WebSocket) | router → tts, loudness-levelled on the way out |
| `/v1/audio/voices`, `/v1/audio/generate` | tts |
| `/v1/chat/completions`, `/tokenize`, `/detokenize` | router → the engine the `model` field names |
| `/v1/models`, `/health`, `/metrics`, `/version`, `/load` | router (asks every engine, merges) |
| `/playground/` | static files; `/` redirects here |
| everything else | stt |

The WebSocket route rewrites `?api_key=` into `Authorization: Bearer`, because
a browser cannot set headers on a handshake. It exists for the playground and
is the only place the gateway touches a credential.

## Why there is a router

The engines are general vLLM servers with a large overlapping API, and nginx
can hand a path to only one of them. Without the router, `/v1/models`,
`/health` and `/metrics` would each describe a single engine.

Audio uploads stay in nginx on purpose: the 900 s timeouts, 256 MB uploads and
unbuffered streaming are the hard parts and nginx already does them. Text is
cheap to relay and the body has to be parsed anyway.

Synthesised speech is the exception. It passes through `router/speech.py` so
its loudness can be levelled (see [tts.md](tts.md#loudness)), which nginx
cannot do. It is processed chunk by chunk, so streaming is preserved.

**Adding an engine** means adding it to `ROUTER_UPSTREAMS` and nothing else.
Model names are discovered from each engine's `/v1/models`, so they cannot
drift from `*_SERVED_MODEL_NAME`.

### Merged endpoints

- **`/health`** is 200 only when every engine is; the body says which one is not.
- **`/healthz`** reports the router process only. Its container healthcheck
  uses this, because `/health` going 503 over a dead engine would restart the
  router and take down the gateway that waits on it.
- **`/metrics`** merges every engine's exposition. A dead engine does not fail
  the scrape; it shows as `voxtral_router_upstream_up{upstream="tts"} 0`.
  Duplicate `HELP`/`TYPE` lines are dropped and families are regrouped, since
  naive concatenation parses but yields each shared family twice. Samples are
  labelled `upstream`, not `engine`: stt's vLLM already uses `engine="0"`.
- **`/v1/models`** lists live engines only. If none answer it returns 503, so a
  broken stack never looks like an empty list. A 401 is passed through.
- **`/version`** is per engine (stt and tts run different vLLM versions).
  **`/load`** sums `server_load` and keeps the key.

### Dispatch on the model field

Routing these by path sent text generation to the speech model. The router
reads `model` and proxies to the engine that serves it.

- The map is cached, rebuilt on a miss, rate-limited to one rebuild per 5 s so
  a client looping on a typo cannot fan out across the stack.
- A name two engines claim is refused with 503 rather than guessed.
- Streaming is relayed as raw bytes; SSE framing belongs to the engine.
- **Client disconnect cancels the generation.** Without this the engine keeps
  decoding an abandoned answer while holding one of `LLM_MAX_NUM_SEQS`, which
  surfaces as mysterious queueing. `make check-cancel` verifies it.
- Two timeouts: `ROUTER_TIMEOUT_S` (10 s) for metadata, where slow means wedged;
  `ROUTER_INFERENCE_TIMEOUT_S` (900 s) for inference, matching nginx's
  `proxy_read_timeout` since the shorter would decide.
- `/v1/completions`, `/v1/messages`, `/v1/responses` still go to stt by path:
  unused here, and each would need its streaming shape verified.
- A request with no `model` field is a 400.

## Non-default nginx config

- **Runtime DNS for tts** (`resolver` + `set $tts`): nginx refuses to start if
  an upstream host does not resolve, and tts is slow to appear on a cold start.
  Also picks up a tts restart without a bounce. Cost: `$request_uri` must be
  appended by hand.
- **`proxy_buffering off` / `proxy_request_buffering off`**: otherwise streamed
  TTS arrives as one lump.
- **900 s timeouts, 256 MB body**: long clips take minutes; vLLM's own upload
  cap is `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`.
- **Exact-match `location =`** for router paths, so they beat the `/` catch-all.
- **No `upstream llm`**: only the router talks to it, and declaring it would
  make nginx depend on that container resolving for nothing.

## Authentication

None by default. `VLLM_API_KEY` in `.env` makes every engine require
`Authorization: Bearer <key>`; the gateway and router only forward the header.
`GATEWAY_PORT` binds `0.0.0.0`, so LAN and Tailscale can reach it.
