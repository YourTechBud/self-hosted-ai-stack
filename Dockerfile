# The official vLLM image ships without the audio I/O stack Voxtral needs:
# without soundfile the engine dies during startup profiling, and without PyAV
# anything soundfile can't read from an in-memory buffer (mp3, m4a, ogg, webm)
# is rejected as "Invalid or unsupported audio file". libsndfile1 is the native
# library soundfile binds to.
#
# Used by the stt service only. TTS runs the stock vllm-omni image.
FROM vllm/vllm-openai:latest

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# numpy is pinned to the version vLLM ships with, so librosa's resolver can't
# drag in an incompatible one and break the engine.
RUN pip install --no-cache-dir \
        "numpy==2.2.6" \
        "mistral-common[audio]" \
        soundfile \
        librosa \
        soxr \
        av \
    && python3 -c "import soundfile, librosa, soxr, av, numpy, vllm; print('audio deps OK, numpy', numpy.__version__, 'av', av.__version__)"
