# Official vLLM image + the audio stack it lacks: soundfile (engine dies at
# startup without it) and PyAV (mp3/m4a/ogg/webm otherwise rejected). stt only.
# Pinned to match the tts image (vllm-omni v0.28.0); `latest` drifts.
FROM vllm/vllm-openai:v0.28.0

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# numpy pinned to vLLM's version so librosa cannot pull an incompatible one.
RUN pip install --no-cache-dir \
        "numpy==2.2.6" \
        "mistral-common[audio]" \
        soundfile \
        librosa \
        soxr \
        av \
    && python3 -c "import soundfile, librosa, soxr, av, numpy, vllm; print('audio deps OK, numpy', numpy.__version__, 'av', av.__version__)"
