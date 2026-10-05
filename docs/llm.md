# The language model

Qwen3.8-27B, 4-bit weights, alone on GPU 1. Served by
[HyperQwen](https://github.com/syv-ai/HyperQwen): a pinned vLLM with patches, a
requantized draft head and a block drafter, pulled as one image. Nothing from
it is vendored; this repo only supplies configuration.

| | |
|---|---|
| Model name | `qwen` (stable), plus `qwen3.8-27b` (upstream's bench scripts hardcode it) |
| Endpoint | `/v1/chat/completions`, dispatched by the router |
| Checkpoint | `dbirks/Qwen3.8-27B-W4A16-AutoRound`, prepared into `LLM_MODELS_DIR` |
| Licence | Apache 2.0 |

## First run

```bash
make prepare-llm   # download + requantization, once
make up
make ask
```

`prepare-llm` is optional (the container does it itself), but the gateway waits
on every engine, so without it port 8000 stays shut behind the download. The
first boot JIT-compiles kernels into the `llm-cache` volume; later boots reuse
them.

## Reasoning is off by default

The shipped template reasons at `xhigh`, which spends thousands of tokens
before the first word; fatal for voice. So the server default is
`LLM_DEFAULT_CHAT_TEMPLATE_KWARGS={"enable_thinking":false}`, and a forgotten
code path costs nothing.

Clients opt in per request. `reasoning_effort` alone is enough (vLLM derives
`enable_thinking` from it), so a standard OpenAI client can do it:

| `reasoning_effort` | Result |
|---|---|
| omitted / `none` | off |
| `minimal`, `low` | low |
| `medium` | medium |
| `high`, `xhigh`, `max` | xhigh |

Precedence: client `chat_template_kwargs.enable_thinking` > client
`reasoning_effort` > server default > template `xhigh`.

This does not live in the router: it would break `none`, override clients that
pair an effort with `enable_thinking:false`, and put model knowledge into a
dispatcher whose value is having none.

- Toggling reasoning mid-session changes the prompt prefix and invalidates the
  prefix cache.
- `thinking_token_budget` is rejected under `LLM_SPEC=dflash2`; it needs `mtp`.

## Structured output is compact

Both profiles pass
`--structured-outputs-config {"backend":"xgrammar","disable_any_whitespace":true}`
(hardcoded in `docker-compose.yml`), so `response_format` JSON and forced tool
calls come back without newlines or indentation: fewer tokens, nothing for a
client to strip. Free-text replies are unaffected. The backend is pinned
because vLLM refuses `disable_any_whitespace` under the default `auto` and the
engine will not boot.

To check it took effect, look for `disable_any_whitespace` in the engine's
startup args: `docker logs voxtral-llm 2>&1 | grep disable_any_whitespace`.

## Using it well

- **Prefill dominates cold latency**, so keep voice prompts short.
- **Prefix caching** makes long context usable: put the stable part of a prompt
  first and the variable part last.
- `LLM_MAX_NUM_SEQS` admits that many; the rest queue rather than preempt.

## Configuration

Everything on is quality-neutral: `LLM_SPEC=dflash2` (exact speculation),
`LLM_CTX=fast` (bf16 KV), prefix caching, reasoning off, vision tower dropped.

Off on purpose:

- **`LLM_INT8_ACT`**: faster prefill, but the one setting that trades quality.
  Always set `LLM_INT8_LAYERS` explicitly when it is on: the launcher uses
  `${VAR-default}`, so empty-but-set skips the layer filter.
- **`LLM_DFLASH_TOKENS` above the default**: pays only when output quotes the
  prompt verbatim, and shrinks the KV pool.
- **`LLM_CTX=long`/`huge`**: longer context, slower; suits a load-once,
  ask-many RAG front end, not this pipeline.

## Batch profile (temporary)

For a throughput test: `make up-batch` runs the LLM on **both** cards in
HyperQwen's batch mode and stops stt and tts. `make up` returns to the default
layout. Settings are `LLM_BATCH_*` in `.env`; the overlay is
`docker-compose.batch.yml`.

- **One engine per card, not tensor parallelism.** Each card runs its own
  engine, and `llm-lb` (nginx, least connections) spreads requests between
  them. Prefill is a fixed per-engine budget, and only a second engine doubles
  it. Upstream's own 2x3090 reproductions show `--tensor-parallel-size 2`
  losing aggregate batch throughput to a single card (HyperQwen
  `docs/reproductions/README.md`, `docs/multi-gpu.md`).
- **Batch mode trades latency for throughput**: no speculative decoding, fp8
  KV, 64 slots, longer context. Per-request decode is slower; the total scales
  with concurrency. `LLM_SPEC`/`LLM_CTX` do not apply.
- **int8 activations are on** (`LLM_BATCH_INT8_ACT`), upstream's batch default.
  This is the quality trade the default layout keeps off; empty both
  `LLM_BATCH_INT8_*` to compare.
- **Speech endpoints are down** for the duration; `/health` reports stt and tts
  unreachable.
- **Shared prompt prefixes split across two caches**, so the per-engine prefix
  hit rate drops.
- **First boot JITs from cold** (batch mode compiles differently). GPU 0's engine
  waits for GPU 1's, so it reuses that cache.

| Question | How |
|---|---|
| Is each engine busy, queued, or idle? | `make logs-batch`, the `Running`/`Waiting` lines |
| KV pool per engine | `docker compose -f docker-compose.yml -f docker-compose.batch.yml logs llm llm-gpu0 \| grep "GPU KV cache size"` |
| Throughput at a given concurrency | upstream's `bench/run_benchmarks.sh batch`, via `docker compose exec llm` |

## Finding out

| Question | How |
|---|---|
| TTFT and decode rate, alone and concurrent | `make bench-llm` |
| TTFT vs prompt length, cold and cached | `make bench-prefill` |
| Upstream's published numbers on this box | `make bench-upstream` (run twice, keep the second) |
| KV pool size | `docker compose logs llm \| grep "GPU KV cache size"` |
| Does an abandoned request free its slot? | `make check-cancel` |
| Quality cost of a setting (PPL, GSM8K) | upstream's `bench/quality_battery.py`, below |

The quality battery needs its datasets cached into `llm-cache` once:

```bash
docker compose exec llm /app/venv/bin/pip install --target=/cache/pylibs pyarrow

docker compose exec llm bash -c 'export PATH=/app/venv/bin:$PATH; Q=/cache/quality-data
  hf download openai/gsm8k --repo-type dataset --include "main/test-*" --local-dir $Q/gsm8k
  hf download Salesforce/wikitext --repo-type dataset --include "wikitext-2-raw-v1/test-*" --local-dir $Q/wikitext
  hf download HuggingFaceFW/fineweb-2 --repo-type dataset --include "data/dan_Latn/test/000_00000.parquet" --local-dir $Q/fineweb2'
```

Then per configuration (`VLLM_API` must be set; the script defaults to 18020):

```bash
docker compose exec llm bash -c '
  export PATH=/app/venv/bin:$PATH PYTHONPATH=/cache/pylibs
  export VLLM_API=http://127.0.0.1:8000/v1 QUALITY_DATA=/cache/quality-data
  cd /app && python bench/quality_battery.py <tag>'
```

All settings are `LLM_`-prefixed in `.env`; `make restart` after a change.
