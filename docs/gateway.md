# The gateway

`nginx/gateway.conf`, running as the `gateway` container. It is the only thing
on this machine that publishes a port.

Both model servers listen on 8000 inside the compose network and publish
nothing. That gives one address for two models, keeps the engines off the LAN,
and means the model name in a request is the only thing a client has to change
to switch between them.

## Routing

| Path | Goes to |
|---|---|
| `/v1/audio/speech` | tts |
| `/v1/audio/speech/...` | tts (WebSocket, incremental text) |
| `/v1/audio/voices` | tts |
| everything else | stt |

`/v1/models` therefore comes from stt. Voice upload and delete live under
`/v1/audio/voices` too, but the open-weights checkpoint rejects them — it ships
encoder-less, so only the presets work.

The gateway waits on both healthchecks before it starts, so port 8000 either
serves both models or isn't open at all.

## What the config does that isn't default

**Runtime DNS for tts.** The `resolver` plus `set $tts tts:8000` indirection
exists because nginx refuses to start if an upstream hostname doesn't resolve
yet, and tts takes a long time to come up on a cold start while it pulls an
8 GB checkpoint. Resolving per request also means a tts restart is picked up
without bouncing the gateway. The cost: a variable in `proxy_pass` stops nginx
rewriting the URI, so `$request_uri` is appended by hand.

**`proxy_buffering off` and `proxy_request_buffering off`.** Audio has to flow
incrementally in both directions — synthesis chunks out as they are decoded,
large transcription uploads in without being spooled to disk first. With
buffering on, streaming TTS arrives as one lump at the end.

**900 s timeouts and a 256 MB body limit.** A long clip can take minutes to
transcribe, and the default 60 s read timeout cuts it off mid-request. The
upload limit is the outer bound; vLLM's own cap is
`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` (100 MB).

## Authentication

There is none by default. Set `VLLM_API_KEY` in `.env` to any string and both
engines require `Authorization: Bearer <key>` on every request; clients pass it
as their OpenAI `api_key`. The gateway doesn't check it — it just forwards the
header — so the key is enforced by vLLM, on both models, with one setting.

`GATEWAY_PORT` binds to `0.0.0.0`, so the API is reachable from anything that
can route to this host: LAN and Tailscale included.
