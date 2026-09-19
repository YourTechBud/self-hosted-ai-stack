.PHONY: up down restart logs logs-stt logs-tts status health sample \
        bench bench-stt bench-tts speak voices

# Python tooling runs through uv, which builds .venv from pyproject.toml on
# first use. Nothing is installed into the global interpreter.
PY := uv run

# Load .env and export it, so VLLM_API_KEY reaches the scripts and curl below.
# Without this every target 401s whenever a key is set.
-include .env
export

up: sample          ## Start both models and the gateway
	docker compose up -d
	@echo "Port 8000 opens once both models are healthy (~2 min from cold)."
	@docker compose ps

down:               ## Stop everything
	docker compose down

restart:            ## Restart both model servers
	docker compose restart stt tts

logs:               ## Follow all logs
	docker compose logs -f

logs-stt:           ## Follow speech-to-text logs
	docker compose logs -f stt

logs-tts:           ## Follow text-to-speech logs
	docker compose logs -f tts

status:             ## Container state and GPU usage
	@docker compose ps
	@nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

# One endpoint per model: /v1/models is served by stt, /v1/audio/voices by tts,
# so hitting both proves the whole stack and both gateway routes.
health:             ## Check the gateway is serving both models
	@curl -fsS -H "Authorization: Bearer $(VLLM_API_KEY)" \
		http://localhost:8000/v1/models | jq -r '"stt: " + .data[].id'
	@curl -fsS -H "Authorization: Bearer $(VLLM_API_KEY)" \
		http://localhost:8000/v1/audio/voices \
		| jq -r '"tts: " + (.voices | length | tostring) + " voices"'

bench: bench-stt bench-tts   ## Benchmark both models

bench-stt:          ## Speech to text: sweep concurrency on real speech
	$(PY) scripts/bench.py --file samples/short.wav  --concurrency 1 2 3
	$(PY) scripts/bench.py --file samples/speech.mp3 --concurrency 1 3 --requests 6

bench-tts:          ## Text to speech: sweep concurrency, then first-audio latency
	$(PY) scripts/bench_tts.py --concurrency 1 2 3 5
	$(PY) scripts/bench_tts.py --concurrency 1 5 --stream --requests 5

speak:              ## Synthesis smoke test -> out.wav
	$(PY) scripts/speak.py "The text to speech server is up and running." --stream

voices:             ## List the built-in preset voices
	@$(PY) scripts/speak.py --list-voices

sample:
	@./scripts/fetch-sample.sh
