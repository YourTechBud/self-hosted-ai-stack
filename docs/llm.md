# The language model

Muse Glimmer 1.5 30B, Meta's 4-bit weights, served by
[glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) (a patched
llama.cpp, compiled into `glimmer-turbo:local` from `llm/`). Model name
`muse-glimmer`. The commit is pinned in `llm/Dockerfile`; it pins llama.cpp and
the model files in turn.

## First run

```bash
make prepare-llm   # compile the engine, download the model, once
make up
make ask
```

`prepare-llm` is optional (`make up` does it too), but without it the gateway
stays shut behind the download. If the compiler crashes at random, restrict it
to stable cores with `LLM_BUILD_CPUS`.

## One request at a time

The engine has one slot; other requests queue. This is deliberate: its fastest
drafting mode turns off entirely when there is more than one.

## Reasoning

The model runs as Meta ships it, with the chat template inside the model file.
It always reasons; `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) sets
how much, and leaving it out means `xhigh`. Send `low` for voice. The reasoning
comes back in `reasoning_content` and counts toward `max_tokens`.

## Using it well

- Prefill dominates cold latency: keep voice prompts short.
- Prefix caching is on: put the stable part of a prompt first.
- Sampling defaults are Meta's, set in `llm/serve.sh`; a request overrides them.

## Finding out

| Question | How |
|---|---|
| TTFT and decode rate | `make bench-llm` |
| Speed and draft acceptance of one request | the `timings` block of its response |
| Is it busy or queued? | `/metrics`: `llamacpp:requests_processing`, `llamacpp:requests_deferred` |
| Does an abandoned request free its slot? | `make check-cancel` |
| What an engine flag does | `docker compose exec llm /app/bin/llama-server --help` |
