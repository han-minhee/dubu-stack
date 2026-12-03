ARG ROCM_BUILDER=ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b
ARG LLAMA_REVISION=1f1bea07da0d5c35148f36ee83ef429d314dde15
ARG LLAMA_CONVERTER_REVISION=171527522610996f5f0acf12334e185156ca8f44
ARG QWEN4_CONVERTER_REVISION=74e7f44650e264c311e777cd894e24f9847dc050
FROM rust:1.100.0-bookworm@sha256:75d26c23c24cc6ea1cdabf0714a6bff8fd7bf3248716043fd7ae86dac7f41b94 AS build-rust

FROM build-rust AS build-control
WORKDIR /src/uma/appliance
COPY appliance/Cargo.toml appliance/Cargo.lock ./
COPY appliance/src ./src
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    cargo build --locked --release --bins && \
    install -D target/release/uma-appliance /out/uma-appliance
ADD --checksum=sha256:1a5051159e3dbd0ad9743aa4d8931f2ae6773ef1850d87636e3b144245bc6f92 https://github.com/vicanso/pingap/releases/download/v0.16.2/pingap-linux-musl-x86-rustls-full.tar.gz /tmp/pingap.tar.gz
RUN tar -xzf /tmp/pingap.tar.gz -C /tmp && install /tmp/pingap-linux-musl-x86-rustls-full /out/pingap && /out/pingap --version
ADD https://raw.githubusercontent.com/vicanso/pingap/5c8c3130127020e48f37896c7d5c46e8ec3442fb/LICENSE /out/pingap.LICENSE

FROM ${ROCM_BUILDER} AS backend-compiler
ARG ROCM_SERIES=10.2
ARG ROCM_VERSION=10.2.0-2
ENV DEBIAN_FRONTEND=noninteractive
COPY appliance/apt-update.sh /usr/local/bin/
RUN apt-update.sh && apt-get install -y --no-install-recommends ca-certificates curl git cmake ninja-build build-essential python3 binutils gpg libnuma1 libdrm-dev && rm -rf /var/lib/apt/lists/*
COPY appliance/fetch-source.sh appliance/install-rocm.sh /usr/local/bin/
RUN ROCM_SERIES="$ROCM_SERIES" ROCM_VERSION="$ROCM_VERSION" install-rocm.sh

FROM backend-compiler AS converter-source
ARG LLAMA_CONVERTER_REVISION
RUN fetch-source.sh https://github.com/han-minhee/llama.cpp-uma.git "$LLAMA_CONVERTER_REVISION" /src/llama

FROM backend-compiler AS qwen4-converter-source
ARG QWEN4_CONVERTER_REVISION
RUN fetch-source.sh https://github.com/ggml-org/llama.cpp.git "$QWEN4_CONVERTER_REVISION" "/src/converters/$QWEN4_CONVERTER_REVISION"

FROM backend-compiler AS backend-source
ARG LLAMA_REVISION
RUN fetch-source.sh https://github.com/han-minhee/llama.cpp-uma.git "$LLAMA_REVISION" /src/llama
COPY appliance/llama-qwen4.patch /src/
# Backport ggml-org/llama.cpp #33380 and #33626 to the pinned UMA runtime.
RUN if [ "$LLAMA_REVISION" = 1f1bea07da0d5c35148f36ee83ef429d314dde15 ]; then \
      git -C /src/llama apply /src/llama-qwen4.patch; \
    fi
FROM backend-source AS build-backend
# Use the pinned compiler's bin and lib directories without its Debian tools.
COPY --from=build-rust /usr/local/rustup/toolchains/1.100.0-x86_64-unknown-linux-gnu/bin/ /opt/uma-rust/bin/
COPY --from=build-rust /usr/local/rustup/toolchains/1.100.0-x86_64-unknown-linux-gnu/lib/ /opt/uma-rust/lib/
ENV PATH=/opt/uma-rust/bin:$PATH
# USB4 pin changes reuse the ROCm, llama.cpp and Rust layers above.
COPY appliance/backend-pins.env /src/
RUN . /src/backend-pins.env && \
    fetch-source.sh https://github.com/han-minhee/usb4-rdma.git "$USB4_REVISION" /src/usb4
ARG BUILD_JOBS=4
RUN cd /src/usb4 && cargo build --locked --release -j "${BUILD_JOBS}" -p usb4-llama-rpc -p usb4-rdma-ctl && \
    install -D target/release/usb4-rdma-ctl /staging/opt/uma/bin/usb4-rdma-ctl && \
    install -D target/release/libusb4_rpc.so /opt/usb4/lib/libusb4_rpc.so && \
    install -D include/usb4_rpc.h /opt/usb4/include/usb4_rpc.h && \
    install -D adapters/llama-rpc/usb4_socket.hpp /opt/usb4/include/usb4_socket.hpp
COPY appliance/uma-stream.hpp appliance/llama-rpc.patch /src/uma/
ARG LLAMA_HALO_ONLY=OFF
ARG LLAMA_VALIDATION=OFF
ARG GGML_HIP_HALO_MMVQ=upstream
ARG GGML_HIP_HALO_MMVQ_STUDY=OFF
RUN git -C /src/llama apply /src/uma/llama-rpc.patch && \
    { [ "$LLAMA_HALO_ONLY" = OFF ] || grep -q 'option(LLAMA_HALO_ONLY' /src/llama/CMakeLists.txt; } && \
    { [ "$GGML_HIP_HALO_MMVQ" = upstream ] || grep -q 'set(GGML_HIP_HALO_MMVQ "' /src/llama/ggml/src/ggml-hip/CMakeLists.txt; } && \
    { [ "$GGML_HIP_HALO_MMVQ_STUDY" = OFF ] || grep -q 'option(GGML_HIP_HALO_MMVQ_STUDY ' /src/llama/ggml/src/ggml-hip/CMakeLists.txt; } && \
    cmake -S /src/llama -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=OFF -DGGML_HIP=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGPU_TARGETS=gfx1151 \
      -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON \
      -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF -DGGML_CUDA_FA_ALL_QUANTS=ON \
      -DLLAMA_BUILD_TESTS="$LLAMA_VALIDATION" -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_HTML=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
      -DLLAMA_HALO_ONLY="$LLAMA_HALO_ONLY" -DGGML_HIP_HALO_MMVQ="$GGML_HIP_HALO_MMVQ" \
      -DGGML_HIP_HALO_MMVQ_STUDY="$GGML_HIP_HALO_MMVQ_STUDY" \
      -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm && \
    cmake --build /build --parallel "${BUILD_JOBS}" --target llama-server ggml-rpc-server llama-bench llama-imatrix llama-quantize && \
    if [ "$LLAMA_VALIDATION" = ON ]; then \
      cmake --build /build --parallel "${BUILD_JOBS}" --target test-backend-ops llama-perplexity && \
      install -D /build/bin/test-backend-ops /staging-validation/opt/uma/bin/test-backend-ops && \
      install -D /build/bin/llama-perplexity /staging-validation/opt/uma/bin/llama-perplexity && \
      install -D /build/bin/llama-bench /staging-validation/opt/uma/bin/llama-bench; \
    fi

COPY appliance/llama-rpc-attention.patch /src/uma/
RUN git -C /src/llama apply /src/uma/llama-rpc-attention.patch && \
    cmake --build /build --parallel "${BUILD_JOBS}" --target ggml-rpc

COPY appliance/stage-libraries.sh /src/uma/
RUN /src/uma/stage-libraries.sh

FROM build-backend AS build-perplexity
RUN if [ "$LLAMA_HALO_ONLY" = ON ] && [ "$LLAMA_VALIDATION" = OFF ]; then \
      cmake -S /src/llama -B /build -DLLAMA_BUILD_TESTS=ON || exit 1; \
    fi && \
    cmake --build /build --parallel "${BUILD_JOBS}" --target llama-perplexity && \
    install -D /build/bin/llama-perplexity /out/opt/uma/bin/llama-perplexity.bin && \
    install -d /out/opt/uma/lib && \
    cp -a /build/bin/libllama-perplexity-impl.so* /out/opt/uma/lib/

FROM scratch AS perplexity-tool
COPY --from=build-perplexity /out/ /

FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b AS runtime-base
ENV DEBIAN_FRONTEND=noninteractive \
    HOME=/run/uma/home XDG_RUNTIME_DIR=/run/uma/xdg \
    LLAMA_CACHE=/var/cache/uma/rpc PATH=/opt/uma/bin:$PATH
COPY appliance/apt-update.sh /usr/local/bin/
RUN apt-update.sh && apt-get install -y --no-install-recommends ca-certificates libatomic1 libgomp1 libcurl4t64 libdrm2 libdrm-amdgpu1 libnuma1 libelf1t64 libssl3t64 libstdc++6 zlib1g && \
    rm -rf /var/lib/apt/lists/* && groupadd -g 10001 llm && useradd -u 10001 -g 10001 -M -s /usr/sbin/nologin llm && \
    install -d -o 10001 -g 10001 -m 0700 /run/uma /var/cache/uma
COPY --from=build-backend /staging/ /
RUN printf '/opt/uma/lib\n/opt/rocm/lib\n' > /etc/ld.so.conf.d/uma.conf && ldconfig && \
    for binary in /opt/uma/bin/*.bin /opt/uma/lib/*.so* /opt/rocm/lib/*.so*; do \
      if ! ldd -r "$binary" >/tmp/linkage 2>&1 || grep -Eq 'not found|undefined symbol' /tmp/linkage; then \
        printf 'Dynamic linkage failed for %s\n' "$binary"; cat /tmp/linkage; exit 1; \
      fi; \
    done && rm /tmp/linkage

FROM runtime-base AS validation
COPY --from=build-backend /staging-validation/ /
USER 10001:10001

FROM runtime-base AS tools
COPY --from=build-backend /staging-tools/ /
# Quantization search workers score candidates by KL divergence.
COPY --from=build-perplexity /out/ /
ENV UMA_CONVERTER=/opt/llama.cpp UMA_CONVERTER_ROOT=/opt/uma/converters \
    PATH=/opt/uma/venv/bin:/opt/uma/bin:$PATH PYTHONDONTWRITEBYTECODE=1
RUN apt-update.sh && apt-get install -y --no-install-recommends aria2 git python3 python3-venv util-linux && \
    rm -rf /var/lib/apt/lists/* && python3 -m venv /opt/uma/venv
RUN --mount=type=cache,id=uma-llm-tools-pip-amd64,target=/var/cache/uma-build/pip,sharing=locked \
    pip install --cache-dir /var/cache/uma-build/pip --timeout 120 \
        --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0'
COPY --from=converter-source --chown=10001:10001 /src/llama /opt/llama.cpp
COPY --from=qwen4-converter-source --chown=10001:10001 /src/converters /opt/uma/converters
COPY pyproject.toml README.md LICENSE /src/uma/
COPY uma_llm /src/uma/uma_llm
COPY src/behavior_pipeline /src/uma/src/behavior_pipeline
COPY benchmarks/overrefusal-v1.json /src/uma/benchmarks/overrefusal-v1.json
COPY benchmarks/quality-gate.py /src/uma/benchmarks/quality-gate.py
COPY catalog /src/uma/catalog
COPY recipes /src/uma/recipes
COPY searches /src/uma/searches
COPY configs /src/uma/configs
COPY bin /src/uma/bin
RUN --mount=type=cache,id=uma-llm-tools-pip-amd64,target=/var/cache/uma-build/pip,sharing=locked \
    pip install --cache-dir /var/cache/uma-build/pip --timeout 120 \
        '/src/uma[hub,qualification,quant]' -r /opt/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt && \
    python /opt/llama.cpp/convert_hf_to_gguf.py --help >/dev/null && \
    rm -rf /src/uma && \
    for binary in /opt/uma/bin/llama-bench.bin /opt/uma/bin/llama-imatrix.bin /opt/uma/bin/llama-quantize.bin /opt/uma/bin/llama-perplexity.bin; do \
      if ! ldd "$binary" >/tmp/linkage || grep -qF 'not found' /tmp/linkage; then cat /tmp/linkage; exit 1; fi; \
    done && rm /tmp/linkage
WORKDIR /work
USER 10001:10001
ENTRYPOINT ["uma-llm"]

FROM runtime-base AS runtime
COPY --from=build-control /out/uma-appliance /out/pingap /opt/uma/bin/
COPY --from=build-control --chmod=0644 /out/pingap.LICENSE /usr/share/doc/uma-llm/
RUN ! command -v python3 && ! command -v nginx
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["/opt/uma/bin/uma-appliance"]
