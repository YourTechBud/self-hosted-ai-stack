.PHONY: up up-batch down restart logs logs-stt logs-tts logs-llm status health sample \
        bench bench-stt bench-tts bench-llm speak voices ask prepare-llm \
        check-cancel bench-upstream playground

PY := uv run

# Export .env so VLLM_API_KEY reaches the scripts and curl below.
-include .env
export

BATCH := -f docker-compose.yml -f docker-compose.batch.yml

up: sample          ## Default layout: audio on GPU 0, LLM (fast) on GPU 1
	docker compose $(BATCH) rm -sf llm-gpu0 llm-lb
	docker compose up -d
	@docker compose ps

up-batch:           ## Batch layout: LLM on both GPUs, audio off
	docker compose rm -sf stt tts
	docker compose $(BATCH) up -d
	@docker compose $(BATCH) ps

prepare-llm:        ## Download + requantize the LLM checkpoint (first run)
	docker compose run --rm llm prepare

down:               ## Stop everything, either layout
	docker compose down --remove-orphans

restart:            ## Restart every model server
	docker compose restart stt tts llm

logs:               ## Follow all logs
	docker compose $(BATCH) logs -f

logs-stt:           ## Follow speech-to-text logs
	docker compose logs -f stt

logs-tts:           ## Follow text-to-speech logs
	docker compose logs -f tts

logs-llm:           ## Follow language-model logs (both engines in batch layout)
	docker compose $(BATCH) logs -f llm llm-gpu0

status:             ## Container state and GPU usage
	@docker compose $(BATCH) ps
	@nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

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

# Run twice, keep the second (the first pays for JIT).
bench-upstream:     ## Language model: upstream's benchmark harness
	docker compose exec -T llm bash -c 'export PATH=/app/venv/bin:$$PATH PORT=8000; \
		cd /app && bash bench/run_benchmarks.sh single' | grep -E '^ROW|^#'

speak:              ## Synthesis smoke test -> out.wav
	$(PY) scripts/speak.py "The text to speech server is up and running." --stream

ask:                ## Language model smoke test (streams, reports TTFT)
	$(PY) scripts/ask.py "In one sentence, what is a GPU?" --stream

check-cancel:       ## Verify an abandoned request frees the engine's slot (idle stack)
	$(PY) scripts/check_cancel.py

voices:             ## List the built-in preset voices
	@$(PY) scripts/speak.py --list-voices

playground:         ## Print the URLs of the browser playground
	@echo "http://localhost:$(GATEWAY_PORT)/playground/"
	@ip -4 -o addr show scope global 2>/dev/null | grep -v -E ' (docker|br-|veth)' \
		| awk '{sub(/\/.*/,"",$$4); print "http://" $$4 ":$(GATEWAY_PORT)/playground/"}'
