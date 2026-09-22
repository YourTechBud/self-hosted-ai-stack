# The language model

Qwen3.8-27B, 4-bit weights, alone on GPU 1. Served by
[HyperQwen](https://github.com/syv-ai/HyperQwen): a pinned vLLM 0.28.0 with
patches, a requantized draft head and a block drafter, pulled as one image.
Nothing from it is vendored; this repo only supplies configuration.

| | |
|---|---|
| Model name | `qwen` (stable), plus `qwen3.8-27b` (the upstream bench scripts hardcode it) |
| Endpoint | `/v1/chat/completions`, dispatched by the router |
| Checkpoint | `dbirks/Qwen3.8-27B-W4A16-AutoRound`, ~21 GB prepared in `LLM_MODELS_DIR` |
| Context | 32,768 ceiling; pool holds 57,381 tokens |
| Concurrency | 3 admitted, rest queued (measured: never preempts) |
| Decode | 130–205 tok/s depending on output; 127 on upstream's mixed cohort |
| Prefill | ~1,200–1,800 tok/s; cold 8k prompt ≈ 4.5 s |
| Licence | Apache 2.0 |

All numbers below: this box, 300 W board limit, warmed, median of 3.

## First run

```bash
make prepare-llm   # ~21 GB download + requantization, once
make up
make ask
```

`prepare-llm` is optional (the container does it itself) but the gateway waits
on every engine, so without it port 8000 stays shut behind the download. First
cold boot is ~15 min of JIT (cached in the `llm-cache` volume), ~2 min after.

## Reasoning is off by default

The shipped template reasons at `xhigh`: thousands of thinking tokens before the
first word. Fine for a coding agent, fatal for voice. So the server default is
`LLM_DEFAULT_CHAT_TEMPLATE_KWARGS={"enable_thinking":false}`; a forgotten code
path then costs nothing rather than seconds of silence.

Clients opt in per request. Sending `reasoning_effort` alone is enough (vLLM
derives `enable_thinking` from it), so a standard OpenAI client can do it:

| `reasoning_effort` | Result |
|---|---|
| omitted / `none` | off |
| `minimal`, `low` | low |
| `medium` | medium |
| `high`, `xhigh`, `max` | xhigh |

Precedence: client `chat_template_kwargs.enable_thinking` > client
`reasoning_effort` > server default > template `xhigh`.

This deliberately does not live in the router: it would break `none`, override
clients that pair an effort with `enable_thinking:false`, and put model-specific
knowledge into a dispatcher whose value is having none.

Two consequences:

- Toggling reasoning mid-session renders a different prompt prefix and
  invalidates the prefix cache.
- `thinking_token_budget` returns 400 under `LLM_SPEC=dflash2`. Capping length
  needs `mtp`, which costs the 127 tok/s.

## Capacity and latency

Boot log: `GPU KV cache size: 57,381 tokens`, 22% below upstream's arithmetic
for the same 5.2 GiB pin. Trust the log. The pool is pinned by bytes, so
`LLM_MAX_MODEL_LEN` frees nothing; it only stops one request claiming everything.

**Prefill is the binding constraint, not pool capacity.**

| Shape | TTFT p50 | p95 | Preemptions |
|---|---|---|---|
| short, 1 at a time | 0.07s | 0.08s | 0 |
| short, 3 concurrent | 0.13s | 0.16s | 0 |
| 1 × 21k + 2 short | 2.2s | 17.5s | 0 |
| 3 × 21k distinct | 35.1s | 54.4s | 0 |

Zero preemptions even at 63k requested against a 57k pool: the scheduler queues,
so running short costs waiting rather than recomputation. That is why
`LLM_MAX_NUM_SEQS=3` is safe. The 54 s p95 is serialized chunked prefill
(`--max-num-batched-tokens` 2048), not memory pressure.

**Cold TTFT is all prefill.** Fixed overhead (nginx, router, first decode) is
40–100 ms; timing from inside the container matches within noise.

| Prompt tokens | Cold TTFT |
|---|---|
| 51 | 0.08s |
| 1,280 | 1.03s |
| 3,322 | 2.29s |
| 8,185 | 4.49s |
| 19,237 | 16.5s |

Sub-second cold TTFT means staying under ~1,000 prompt tokens.

**Prefix caching is what makes long context usable.** Same 8,185-token prompt:
4.49 s cold, 0.52 s repeated; ~24× at 15k+. So put the stable part of a prompt
first and the variable part last, and do not toggle reasoning mid-session.
Identical prefixes are also stored once across concurrent requests.

**Decode has no single number.** Speculation acceptance depends on how
predictable the output is: 132–194 tok/s on short voice replies, 157–205 on
transcription polish, 105–111 on short prose, 196–212 on Python. Upstream's
127 tok/s (1,024-token mixed cohort) reproduces here (129.9 decode). Per-request
speed falls with concurrency (95 → 66 tok/s at 1 → 3 short requests) while
aggregate climbs (94 → 191).

## The shipped configuration

Two workloads: a real-time voice agent (short prompts, ≤3 concurrent) and a
sporadic transcription-polish job (1k–10k prompts, one at a time). Everything
on is quality-neutral:

| On | Why |
|---|---|
| `LLM_SPEC=dflash2`, 7 drafts | 2.7× decode; speculation is exact, no quality cost |
| `LLM_CTX=fast` (bf16 KV) | fastest prefill and decode; 32k fits with 1.75× headroom |
| `LLM_PREFIX_CACHE=1` | 9–24× on a repeated prefix |
| reasoning off | TTFT 1.01s → 0.07s; clients opt in |
| vision tower dropped | 0.86 GiB reclaimed; text-only pipeline |
| `LLM_MAX_NUM_SEQS=3` | queues rather than preempts |

### Rejected

**`LLM_INT8_ACT`.** int8 activations on int8 tensor cores; the only real prefill
lever, and the one setting that trades quality. Measured with upstream's
`bench/quality_battery.py` (PPL over 32k tokens EN/DA/Py; GSM8K 200 q, greedy):

| `LLM_INT8_LAYERS` | Prefill @19.2k | PPL | GSM8K |
|---|---|---|---|
| **off (shipped)** | 16.5s · 1,162 t/s | 8.2309 | 96.0% |
| `mlp` | 11.2s · 1,713 t/s | 8.4154 (+2.2%) | 96.0% |
| `mlp\|linear_attn\|self_attn` | 8.9s · 2,152 t/s | 8.5766 (+4.2%) | 94.5% |

Off because `mlp` buys 1.4 s on an 8k polish and nothing on a voice turn. Turn
on `mlp` if prompts grow past ~20k. `mlp|linear_attn` crashes on this build.
`LLM_PREFILL_ATTN=int8` is a companion only (negative standalone on some cards).
Always set `LLM_INT8_LAYERS` explicitly when `LLM_INT8_ACT` is on: the launcher
uses `${VAR-default}`, so empty-but-set skips the filter entirely.

**`LLM_DFLASH_TOKENS=15`.** Pays only when output quotes the prompt verbatim
(upstream: 381 tok/s). Polish restructures, so acceptance barely rose while the
KV pool shrank 19% (57,381 → 46,399). Slower on both workloads (voice 188–194 →
154–165 tok/s; polish wall 6.02 → 6.52 s).

**`--max-num-batched-tokens 4096`.** Costs 4% of pool for no measurable prefill
gain, matching upstream's note.

**Raising the KV pool.** Upstream: +150 MiB ran, +200 MiB killed the engine
after it had booted healthy.

## Profiles

| `LLM_CTX` | KV | Ceiling | Pool | Speed |
|---|---|---|---|---|
| `fast` | bf16 | 64k | 57,381 (measured) | 130–205 tok/s |
| `long` | int8 | 131k | ~136k (upstream) | ~95–100 tok/s, slow prefill |
| `huge` | KVarN 4/2-bit | 240k | ~268k (upstream) | 67 tok/s |

`long`/`huge` numbers are upstream's; re-measure before relying on them (the
`fast` figure came in 22% below theirs). `long` suits a RAG front end that loads
one document and asks many questions, not this pipeline.

`LLM_SPEC`: `dflash2` fastest; `mtp` slightly slower but accepts
`thinking_token_budget`; `off` ≈ 46 tok/s.

`LLM_CTX=fast` also sidesteps two upstream KVarN corruption bugs (gotchas 37,
51). This box is sm86, upstream's reference card.

## Benchmarks

```bash
make bench-llm       # TTFT and decode, alone and concurrent
make bench-prefill   # TTFT vs prompt length, cold and cached
make bench-upstream  # upstream harness; run twice, keep the second
make check-cancel    # an abandoned request frees the engine's slot
```

The quality battery needs two things cached into `llm-cache`:

```bash
docker compose exec llm /app/venv/bin/pip install --target=/cache/pylibs pyarrow

docker compose exec llm bash -c 'export PATH=/app/venv/bin:$PATH; Q=/cache/quality-data
  hf download openai/gsm8k --repo-type dataset --include "main/test-*" --local-dir $Q/gsm8k
  hf download Salesforce/wikitext --repo-type dataset --include "wikitext-2-raw-v1/test-*" --local-dir $Q/wikitext
  hf download HuggingFaceFW/fineweb-2 --repo-type dataset --include "data/dan_Latn/test/000_00000.parquet" --local-dir $Q/fineweb2'
```

Then per configuration (~3 min; `VLLM_API` must be set, the script defaults to 18020):

```bash
docker compose exec llm bash -c '
  export PATH=/app/venv/bin:$PATH PYTHONPATH=/cache/pylibs
  export VLLM_API=http://127.0.0.1:8000/v1 QUALITY_DATA=/cache/quality-data
  cd /app && python bench/quality_battery.py <tag>'
```

## Tuning

All `LLM_`-prefixed in `.env`, documented inline. `make restart` after any
change; the chat template default is read at startup too.
