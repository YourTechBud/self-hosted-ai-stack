# The official vllm/vllm-openai image ships without the audio I/O stack that
# Voxtral needs. Without soundfile the engine dies during startup profiling:
#   ImportError: `soundfile` is not installed.
# libsndfile1 is the native library soundfile binds to. PyAV (av) is vLLM's
# fallback decoder: without it, anything soundfile can't read from an in-memory
# buffer (mp3, m4a, ogg, webm) is rejected as "Invalid or unsupported audio file".
FROM vllm/vllm-openai:latest

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Pin numpy to the version vLLM ships with so librosa's resolver can't drag in
# an incompatible one and break the engine.
RUN pip install --no-cache-dir \
        "numpy==2.2.6" \
        "mistral-common[audio]" \
        soundfile \
        librosa \
        soxr \
        av \
    && python3 -c "import soundfile, librosa, soxr, av, numpy, vllm; print('audio deps OK, numpy', numpy.__version__, 'av', av.__version__)"
