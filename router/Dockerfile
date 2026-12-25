# CPU-only. See router/app.py for why it exists.
FROM python:3.12-slim

RUN pip install --no-cache-dir \
        "fastapi==0.115.6" \
        "uvicorn[standard]==0.34.0" \
        "httpx==0.28.1" \
        "websockets==17.1" \
        "numpy==2.2.1" \
        "soundfile==0.13.1"

WORKDIR /app
COPY app.py speech.py stretch.py ./

# 8000 to match the engines.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "warning"]
