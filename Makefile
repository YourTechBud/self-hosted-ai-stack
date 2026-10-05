.PHONY: up up-batch logs-batch down restart logs logs-stt logs-tts logs-llm status health sample \
        bench bench-stt bench-tts bench-llm speak voices ask prepare-llm \
        check-cancel bench-prefill bench-upstream playground

# uv builds a project-local .venv on first use; nothing installed globally.
PY := uv run

# Export .env so VLLM_API_KEY reaches the scripts and curl below.
-include .env
export

# The temporary batch layout (docker-compose.batch.yml), for addressing its
# extra services by name.
BATCH := -f docker-compose.yml -f docker-compose.batch.yml

up: sample          ## Start all three models and the gateway
	@# Leaving the batch profile: free GPU 0 before stt and tts claim it.
	docker compose $(BATCH) rm -sf llm-gpu0 llm-lb
	docker compose up -d
	@echo "Port 8000 opens once all three models are healthy (~2 min from cold)."
	@echo "First run? 'make prepare-llm' first -- otherwise the 21 GB LLM"
	@echo "download holds the port shut. See docs/llm.md."
	@docker compose ps

# Optional (the entrypoint does it too) but keeps the gateway from being held
# shut behind the download. Idempotent.
prepare-llm:        ## Download + requantize the LLM checkpoint (~21 GB, once)
	docker compose run --rm llm prepare

# TEMPORARY. `make up` returns to the default layout. docs/llm.md
up-batch:           ## LLM on both GPUs in batch mode, audio models off
	docker compose rm -sf stt tts
	docker compose $(BATCH) up -d
	@echo "First boot in batch mode JITs from cold (~15 min); GPU 0's engine starts"
	@echo "once GPU 1's is healthy. Port 8000 opens after both. Follow: make logs-batch"
	@docker compose $(BATCH) ps

logs-batch:         ## Follow both batch-mode LLM engines
	docker compose $(BATCH) logs -f llm llm-gpu0

down:               ## Stop everything
	@# --remove-orphans takes the batch profile's extra services too.
	docker compose down --remove-orphans

restart:            ## Restart every model server
	docker compose restart stt tts llm

logs:               ## Follow all logs
	docker compose logs -f

logs-stt:           ## Follow speech-to-text logs
	docker compose logs -f stt

logs-tts:           ## Follow text-to-speech logs
	docker compose logs -f tts

logs-llm:           ## Follow language-model logs
	docker compose logs -f llm

status:             ## Container state and GPU usage
	@docker compose ps
	@nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

# /v1/models is merged by the router; the voices call exercises the tts route.
health:             ## Check the gateway is serving every model
	@curl -fsS -H "Authorization: Bearer $(VLLM_API_KEY)" \
		http://localhost:8000/v1/models | jq -r '.data[] | "model: " + .id'
	@curl -fsS -H "Authorization: Bearer $(VLLM_API_KEY)" \
		http://localhost:8000/v1/audio/voices \
		| jq -r '"tts: " + (.voices | length | tostring) + " voices"'

bench: bench-stt bench-tts bench-llm   ## Benchmark every model

bench-stt:          ## Speech to text: sweep concurrency on real speech
	$(PY) scripts/bench.py --file samples/short.wav  --concurrency 1 2 3
	$(PY) scripts/bench.py --file samples/speech.mp3 --concurrency 1 3 --requests 6

bench-tts:          ## Text to speech: sweep concurrency, then first-audio latency
	$(PY) scripts/bench_tts.py --concurrency 1 2 3 5
	$(PY) scripts/bench_tts.py --concurrency 1 5 --stream --requests 5

bench-llm:          ## Language model: TTFT and decode rate, alone and concurrent
	$(PY) scripts/bench_llm.py --concurrency 1 2 3

# The number to watch after changing any LLM_INT8_* knob.
bench-prefill:      ## Language model: TTFT vs prompt length, cold and cached
	$(PY) scripts/bench_prefill.py --direct
	$(PY) scripts/bench_prefill.py --cached

# Needs the qwen3.8-27b alias. Run twice, keep the second (first reads low on JIT).
bench-upstream:     ## Language model: reproduce upstream's published benchmarks
	docker compose exec -T llm bash -c 'export PATH=/app/venv/bin:$$PATH PORT=8000; \
		cd /app && bash bench/run_benchmarks.sh single' | grep -E '^ROW|^#'

speak:              ## Synthesis smoke test -> out.wav
	$(PY) scripts/speak.py "The text to speech server is up and running." --stream

ask:                ## Language model smoke test (streams, reports TTFT)
	$(PY) scripts/ask.py "In one sentence, what is a GPU?" --stream

# Run on an idle stack. Failure looks like queueing, not a bug.
check-cancel:       ## Verify an abandoned request frees the engine's slot
	$(PY) scripts/check_cancel.py

voices:             ## List the built-in preset voices
	@$(PY) scripts/speak.py --list-voices

playground:         ## Print the URLs of the browser playground
	@echo "http://localhost:$(GATEWAY_PORT)/playground/"
	@ip -4 -o addr show scope global 2>/dev/null | grep -v -E ' (docker|br-|veth)' \
		| awk '{sub(/\/.*/,"",$$4); print "http://" $$4 ":$(GATEWAY_PORT)/playground/"}'
	@[ -z "$(VLLM_API_KEY)" ] || echo "API key is set: paste VLLM_API_KEY into the page's connection settings (gear icon)."

sample:
	@./scripts/fetch-sample.sh
