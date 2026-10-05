# The language model

Qwen3.8-27B, 4-bit weights, served by
[HyperQwen](https://github.com/syv-ai/HyperQwen) (a patched vLLM, pulled as one
image). Model name `qwen`; `qwen3.8-27b` is kept as an alias because upstream's
bench scripts hardcode it.

## Layouts

| | GPU 0 | GPU 1 | Start |
|---|---|---|---|
| Default | stt + tts | LLM, single-user (`LLM_SPEC`, `LLM_CTX`) | `make up` |
| Batch | LLM, batch mode | LLM, batch mode | `make up-batch` |

Each switches the other off. The batch layout (`docker-compose.batch.yml`) is
for throughput:

- **One engine per card**, behind a least-connections nginx (`llm-lb`), not
  tensor parallelism. Prefill is a per-engine budget, so only a second engine
  doubles it.
- **Upstream's batch defaults**: no speculative decoding, fp8 KV, int8 MLP
  activations, more slots. Per-request latency is worse; total throughput
  scales with concurrency.
- **Speech endpoints are down**; `/health` reports stt and tts unreachable.
- Prompt prefixes are cached per engine, so shared-prefix hit rate drops.

## First run

```bash
make prepare-llm   # download + requantize, once
make up
make ask
```

`prepare-llm` is optional (the container does it too), but without it the
gateway stays shut behind the download.

## Reasoning is off by default

The template otherwise reasons at `xhigh` before the first word, which is fatal
for voice. Clients opt in with `reasoning_effort` (`minimal`/`low`, `medium`,
`high`); a request-level `chat_template_kwargs.enable_thinking` wins over both.
Toggling it mid-session invalidates the prefix cache.

## Structured output is compact

`response_format` JSON and forced tool calls come back without whitespace
(`disable_any_whitespace`, which needs the `xgrammar` backend pinned).

## Using it well

- Prefill dominates cold latency: keep voice prompts short.
- Prefix caching is on: put the stable part of a prompt first.
- `LLM_MAX_NUM_SEQS` are admitted at once; the rest queue.

## Finding out

| Question | How |
|---|---|
| TTFT and decode rate | `make bench-llm` |
| Upstream's benchmarks on this box | `make bench-upstream` |
| Is each engine busy or queued? | `make logs-llm`, the `Running`/`Waiting` lines |
| KV pool size | `make logs-llm \| grep "GPU KV cache size"` |
| Does an abandoned request free its slot? | `make check-cancel` |
| What a launcher setting does | `docker compose exec llm cat /app/single-user/start_qwen.sh` (or `/app/batch/`) |
| Quality cost of a setting | upstream's `bench/quality_battery.py` and its README |
