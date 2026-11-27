ARG ROCM_BUILDER=ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b
FROM rust:1.100.0-bookworm@sha256:75d26c23c24cc6ea1cdabf0714a6bff8fd7bf3248716043fd7ae86dac7f41b94 AS build-rust

FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b AS build-daemon
ARG BUILD_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive
COPY appliance/apt-update.sh /usr/local/bin/
RUN apt-update.sh && apt-get install -y --no-install-recommends build-essential ca-certificates cmake git ninja-build python3 pkg-config libssl-dev libdrm-dev libcurl4-openssl-dev libzstd-dev && rm -rf /var/lib/apt/lists/*
COPY appliance/fetch-source.sh /usr/local/bin/
RUN fetch-source.sh https://github.com/lemonade-sdk/lemonade.git c6b00068010763bbc75e45f9b3e82d9b15538af3 /src/lemonade
# Match Lemonade's FetchContent pins with one exact-commit fetch per layer.
RUN fetch-source.sh https://github.com/nlohmann/json.git 9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03 /src/lemonade-deps/json
RUN fetch-source.sh https://github.com/CLIUtils/CLI11.git 6c7b07a878ad834957b98d0f9ce1dbe0cb204fc9 /src/lemonade-deps/cli11
RUN fetch-source.sh https://github.com/yhirose/cpp-httplib.git d66d9a95997d51a8ba9822a611d1267757741535 /src/lemonade-deps/httplib
RUN fetch-source.sh https://github.com/warmcat/libwebsockets.git 4415e84c095857629863804e941b9e1c2e9347ef /src/lemonade-deps/libwebsockets
RUN fetch-source.sh https://github.com/Mbed-TLS/mbedtls.git 107ea89daaefb9867ea9121002fbbdf926780e98 /src/lemonade-deps/mbedtls
RUN fetch-source.sh https://github.com/Mbed-TLS/mbedtls-framework.git \
    "$(git -C /src/lemonade-deps/mbedtls rev-parse HEAD:framework)" /src/lemonade-deps/mbedtls/framework
COPY appliance/lemonade-startup.patch /tmp/lemonade-startup.patch
RUN git -C /src/lemonade apply /tmp/lemonade-startup.patch && \
    printf '2026.47.1\n' > /src/lemonade/.version && \
    printf '{}\n' > /src/lemonade/src/cpp/resources/server_models.json && \
    cmake -S /src/lemonade -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_TESTING=OFF -DBUILD_WEB_APP=OFF -DBUILD_TAURI_APP=OFF \
      -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
      -DFETCHCONTENT_SOURCE_DIR_JSON=/src/lemonade-deps/json \
      -DFETCHCONTENT_SOURCE_DIR_CLI11=/src/lemonade-deps/cli11 \
      -DFETCHCONTENT_SOURCE_DIR_HTTPLIB=/src/lemonade-deps/httplib \
      -DFETCHCONTENT_SOURCE_DIR_LIBWEBSOCKETS=/src/lemonade-deps/libwebsockets \
      -DFETCHCONTENT_SOURCE_DIR_MBEDTLS=/src/lemonade-deps/mbedtls \
      -DCMAKE_C_FLAGS='-fstack-protector-strong -D_FORTIFY_SOURCE=2' \
      -DCMAKE_CXX_FLAGS='-fstack-protector-strong -D_FORTIFY_SOURCE=2' \
      -DCMAKE_EXE_LINKER_FLAGS='-Wl,-z,relro,-z,now' && \
    cmake --build /build --parallel "${BUILD_JOBS}" --target lemond && \
    mkdir -p /staging/opt/lemonade /staging/usr/share/doc/halo-llm && \
    install -s /build/lemond /staging/opt/lemonade/ && \
    cp -a /build/resources /staging/opt/lemonade/ && \
    cp /src/lemonade/LICENSE /staging/usr/share/doc/halo-llm/lemonade.LICENSE

FROM ${ROCM_BUILDER} AS backend-source
ENV DEBIAN_FRONTEND=noninteractive
COPY appliance/apt-update.sh /usr/local/bin/
RUN apt-update.sh && apt-get install -y --no-install-recommends ca-certificates curl git cmake ninja-build build-essential python3 binutils gpg libnuma1 libdrm-dev && rm -rf /var/lib/apt/lists/*
COPY appliance/fetch-source.sh appliance/install-rocm.sh /usr/local/bin/
RUN install-rocm.sh
RUN fetch-source.sh https://github.com/ggml-org/llama.cpp.git 171527522610996f5f0acf12334e185156ca8f44 /src/llama
FROM backend-source AS build-backend
# Use the pinned compiler's bin and lib directories without its Debian tools.
COPY --from=build-rust /usr/local/rustup/toolchains/1.100.0-x86_64-unknown-linux-gnu/bin/ /opt/halo-rust/bin/
COPY --from=build-rust /usr/local/rustup/toolchains/1.100.0-x86_64-unknown-linux-gnu/lib/ /opt/halo-rust/lib/
ENV PATH=/opt/halo-rust/bin:$PATH
# USB4 pin changes reuse the ROCm, llama.cpp and Rust layers above.
COPY appliance/backend-pins.env /src/
RUN . /src/backend-pins.env && \
    fetch-source.sh https://github.com/han-minhee/usb4-rdma.git "$USB4_REVISION" /src/usb4
ARG BUILD_JOBS=4
RUN cd /src/usb4 && cargo build --locked --release -j "${BUILD_JOBS}" -p usb4-llama-rpc && \
    install -D target/release/libusb4_rpc.so /opt/usb4/lib/libusb4_rpc.so && \
    install -D include/usb4_rpc.h /opt/usb4/include/usb4_rpc.h && \
    install -D adapters/llama-rpc/usb4_socket.hpp /opt/usb4/include/usb4_socket.hpp
COPY appliance/halo-stream.hpp appliance/patch-rpc.py /src/halo/
RUN python3 /src/halo/patch-rpc.py /src/llama && \
    cmake -S /src/llama -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=OFF -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF \
      -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
      -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm && \
    cmake --build /build --parallel "${BUILD_JOBS}" --target llama-server ggml-rpc-server llama-bench llama-imatrix llama-quantize

COPY appliance/stage-libraries.sh /src/halo/
RUN /src/halo/stage-libraries.sh

FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b AS runtime-base
ENV DEBIAN_FRONTEND=noninteractive \
    HOME=/run/halo/home XDG_RUNTIME_DIR=/run/halo/xdg \
    LLAMA_CACHE=/var/cache/halo/rpc PATH=/opt/halo/bin:$PATH
COPY appliance/apt-update.sh /usr/local/bin/
RUN apt-update.sh && apt-get install -y --no-install-recommends nginx-light libnginx-mod-http-headers-more-filter \
      util-linux python3 ca-certificates libatomic1 libgomp1 libcurl4t64 libdrm2 libdrm-amdgpu1 libnuma1 libelf1t64 libssl3t64 libstdc++6 zlib1g && \
    rm -rf /var/lib/apt/lists/* && groupadd -g 10001 llm && useradd -u 10001 -g 10001 -M -s /usr/sbin/nologin llm && \
    install -d -o 10001 -g 10001 -m 0700 /run/halo /var/cache/halo
COPY --from=build-daemon /staging/ /
COPY --from=build-backend /staging/ /
RUN printf '/opt/halo/lib\n/opt/rocm/lib\n' > /etc/ld.so.conf.d/halo.conf && ldconfig && \
    for binary in /opt/lemonade/lemond /opt/halo/bin/*.bin /opt/halo/lib/*.so* /opt/rocm/lib/*.so*; do \
      if ! ldd "$binary" >/tmp/linkage 2>&1 || grep -qF 'not found' /tmp/linkage; then \
        printf 'Dynamic linkage failed for %s\n' "$binary"; cat /tmp/linkage; exit 1; \
      fi; \
    done && rm /tmp/linkage

FROM runtime-base AS tools
COPY --from=build-backend /staging-tools/ /
ENV HALO_CONVERTER=/opt/llama.cpp PATH=/opt/halo/venv/bin:/opt/halo/bin:$PATH PYTHONDONTWRITEBYTECODE=1
RUN apt-update.sh && apt-get install -y --no-install-recommends aria2 git python3-venv && \
    rm -rf /var/lib/apt/lists/* && python3 -m venv /opt/halo/venv
RUN --mount=type=cache,id=halo-llm-tools-pip-amd64,target=/var/cache/halo-build/pip,sharing=locked \
    pip install --cache-dir /var/cache/halo-build/pip --timeout 120 \
        --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0'
COPY --from=backend-source --chown=10001:10001 /src/llama /opt/llama.cpp
COPY pyproject.toml README.md LICENSE /src/halo/
COPY halo_llm /src/halo/halo_llm
COPY src/behavior_pipeline /src/halo/src/behavior_pipeline
COPY appliance/catalog.py /src/halo/appliance/catalog.py
COPY benchmarks/overrefusal-v1.json /src/halo/benchmarks/overrefusal-v1.json
COPY benchmarks/strix-history/scripts/quality-gate.py /src/halo/benchmarks/strix-history/scripts/quality-gate.py
COPY catalog /src/halo/catalog
COPY recipes /src/halo/recipes
COPY configs /src/halo/configs
COPY bin /src/halo/bin
RUN --mount=type=cache,id=halo-llm-tools-pip-amd64,target=/var/cache/halo-build/pip,sharing=locked \
    pip install --cache-dir /var/cache/halo-build/pip --timeout 120 \
        '/src/halo[hub,qualification]' -r /opt/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt && \
    rm -rf /src/halo && \
    for binary in /opt/halo/bin/llama-bench.bin /opt/halo/bin/llama-imatrix.bin /opt/halo/bin/llama-quantize.bin; do \
      if ! ldd "$binary" >/tmp/linkage || grep -qF 'not found' /tmp/linkage; then cat /tmp/linkage; exit 1; fi; \
    done && rm /tmp/linkage
WORKDIR /work
USER 10001:10001
ENTRYPOINT ["halo-llm"]

FROM runtime-base AS runtime-head
COPY appliance/entrypoint.py appliance/catalog.py appliance/router.py appliance/direct_server.py appliance/nginx.conf /opt/halo/
COPY appliance/gpu-wrapper.py /opt/halo/bin/llama-server
RUN chmod 0444 /opt/halo/entrypoint.py /opt/halo/catalog.py /opt/halo/router.py /opt/halo/direct_server.py /opt/halo/nginx.conf && \
    chmod 0555 /opt/halo/bin/llama-server
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["python3", "/opt/halo/entrypoint.py"]

# Experimental: the pinned llama-server is the head's model router instead of Lemonade.
FROM runtime-head AS direct
ENV HALO_SERVER=direct

FROM runtime-head AS runtime
