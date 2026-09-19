#!/usr/bin/env bash
# Fetch a small public-domain speech clip and build a longer one for benchmarking.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p samples

if [ ! -f samples/short.wav ]; then
  echo "Downloading sample (JFK, ~11s, public domain)..."
  curl -fsSL -o samples/short.wav \
    https://github.com/ggml-org/whisper.cpp/raw/master/samples/jfk.wav
fi

# ~60s clip, to exercise a more realistic prefill.
if [ ! -f samples/long.wav ]; then
  printf "file '%s'\n" "$(pwd)/samples/short.wav" > /tmp/voxtral_concat.txt
  for _ in $(seq 2 6); do printf "file '%s'\n" "$(pwd)/samples/short.wav" >> /tmp/voxtral_concat.txt; done
  ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 \
    -i /tmp/voxtral_concat.txt -c copy samples/long.wav
  rm -f /tmp/voxtral_concat.txt
fi

# ~3.5 min of real, varied speech. This is the meaningful long-form benchmark:
# the concatenated clips below are the same 11s repeated, which makes the model
# loop and inflates decode time well beyond what real audio produces.
if [ ! -f samples/speech.mp3 ]; then
  echo "Downloading long-form sample (~203s, public domain)..."
  curl -fsSL -o samples/speech.mp3 \
    https://huggingface.co/datasets/patrickvonplaten/audio_samples/resolve/main/obama.mp3
fi

# ~5 min synthetic loop: worst-case decode stress, NOT representative latency.
if [ ! -f samples/fivemin.wav ]; then
  : > /tmp/voxtral_concat5.txt
  for _ in $(seq 1 27); do printf "file '%s'\n" "$(pwd)/samples/short.wav" >> /tmp/voxtral_concat5.txt; done
  ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 \
    -i /tmp/voxtral_concat5.txt -c copy samples/fivemin.wav
  rm -f /tmp/voxtral_concat5.txt
fi

for f in samples/short.wav samples/long.wav samples/speech.mp3 samples/fivemin.wav; do
  printf "%-22s %s s\n" "$f" \
    "$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")"
done
