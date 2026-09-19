.PHONY: up up-stt up-dual down logs logs-tts status bench bench-stress \
        bench-tts sample restart health speak voices

# Python tooling runs through uv, which builds .venv from pyproject.toml on
# first use. Nothing is installed into the global interpreter.
PY := uv run

# Load .env and export it, so VLLM_API_KEY reaches the scripts and curl below.
# Without this every target 401s whenever a key is set.
-include .env
export

up: sample          ## Start STT + TTS, both on GPU 0 (default, ~23.4 GiB)
	docker compose up -d
	@echo "STT answers in under a minute; TTS takes a few more to warm up."
	@docker compose ps

up-stt: sample      ## Start STT only, no TTS (~9.4 GiB, leaves GPU 0 mostly free)
	@docker compose stop voxtral-tts 2>/dev/null || true
	NGINX_CONF=single.conf docker compose up -d voxtral-0 gateway
	@docker compose ps

up-dual: sample     ## Add a second STT replica on GPU 1, keeping TTS on GPU 0
	NGINX_CONF=dual.conf docker compose --profile dual up -d
	@docker compose ps

down:               ## Stop everything (all modes)
	NGINX_CONF=dual.conf docker compose --profile dual down

restart:
	docker compose restart voxtral-0

logs:               ## Follow STT replica logs
	docker compose logs -f voxtral-0

logs-tts:           ## Follow TTS logs
	docker compose logs -f voxtral-tts

status:
	@docker compose ps
	@nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

health:             ## Check the gateway is serving
	@curl -fsS -H "Authorization: Bearer $(VLLM_API_KEY)" \
		http://localhost:8000/v1/models | jq .

sample:
	@./scripts/fetch-sample.sh

bench:              ## STT: sweep concurrency 1/2/3 on real speech
	$(PY) scripts/bench.py --file samples/short.wav  --concurrency 1 2 3
	$(PY) scripts/bench.py --file samples/speech.mp3 --concurrency 1 3 --requests 6

bench-stress:       ## STT worst case: 5 min synthetic loop (model repeats; slow by design)
	$(PY) scripts/bench.py --file samples/fivemin.wav --concurrency 3 --requests 3 --warmup 0

bench-tts:          ## TTS: sweep concurrency 1/2/3/5, then measure first-audio latency
	$(PY) scripts/bench_tts.py --concurrency 1 2 3 5
	$(PY) scripts/bench_tts.py --concurrency 1 5 --stream --requests 5

speak:              ## TTS smoke test -> out.wav
	$(PY) scripts/speak.py "The text to speech server is up and running." --stream

voices:             ## List the built-in preset voices
	@$(PY) scripts/speak.py --list-voices
