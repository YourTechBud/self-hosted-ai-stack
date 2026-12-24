# glimmer-turbo: llama.cpp with patches for Muse Glimmer 1.5 on an RTX 3090.
# Its versions.env pins the llama.cpp commit and the model files. docs/llm.md
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake git libssl-dev \
    && rm -rf /var/lib/apt/lists/*

ARG TURBO_COMMIT=bbd3cb71ed5842cb94242ef56797172435349c9f
WORKDIR /src
RUN git init -q . \
    && git fetch -q --depth 1 https://github.com/NevermindNilas/glimmer-turbo "$TURBO_COMMIT" \
    && git checkout -q FETCH_HEAD \
    && . ./versions.env \
    && git init -q llama.cpp && cd llama.cpp \
    && git fetch -q --depth 1 "$LLAMA_REPO" "$LLAMA_COMMIT" \
    && git checkout -q FETCH_HEAD \
    && for p in turbo w8-attn mask-free-attn chat-cache; do \
         git apply --whitespace=nowarn "../patches/glimmer-$p.patch" || exit 1; done

# CPUs to compile on, as a taskset list; empty means all.
ARG BUILD_CPUS=
# The linker flag: libcuda comes from the host driver, so it is absent here.
RUN cmake -S llama.cpp -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_RPATH='$ORIGIN' \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && ${BUILD_CPUS:+taskset -c "$BUILD_CPUS"} cmake --build build -j 12 --target llama-server

FROM nvidia/cuda:13.2.1-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 libssl3t64 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/bin /app/bin
COPY --from=build /src/versions.env /app/
COPY serve.sh /app/
ENTRYPOINT ["/app/serve.sh"]
