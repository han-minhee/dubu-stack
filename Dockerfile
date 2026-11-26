ARG ROCM_BUILDER=ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b

FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b AS build-daemon
ARG BUILD_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive
COPY appliance/apt-update.sh /usr/local/bin/
RUN apt-update.sh && apt-get install -y --no-install-recommends build-essential ca-certificates cmake git ninja-build python3 pkg-config libssl-dev libdrm-dev libcurl4-openssl-dev libzstd-dev && rm -rf /var/lib/apt/lists/*
COPY appliance/fetch-source.sh /usr/local/bin/
RUN fetch-source.sh https://github.com/lemonade-sdk/lemonade.git c6b00068010763bbc75e45f9b3e82d9b15538af3 /src/lemonade
RUN printf '2026.47.1\n' > /src/lemonade/.version && \
    printf '{}\n' > /src/lemonade/src/cpp/resources/server_models.json && \
    cmake -S /src/lemonade -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_TESTING=OFF -DBUILD_WEB_APP=OFF -DBUILD_TAURI_APP=OFF \
      -DCMAKE_C_FLAGS='-fstack-protector-strong -D_FORTIFY_SOURCE=2' \
      -DCMAKE_CXX_FLAGS='-fstack-protector-strong -D_FORTIFY_SOURCE=2' \
      -DCMAKE_EXE_LINKER_FLAGS='-Wl,-z,relro,-z,now' && \
    cmake --build /build --parallel "${BUILD_JOBS}" --target lemond && \
    mkdir -p /staging/opt/lemonade /staging/usr/share/doc/halo-llm && \
    install -s /build/lemond /staging/opt/lemonade/ && \
    cp -a /build/resources /staging/opt/lemonade/ && \
    cp /src/lemonade/LICENSE /staging/usr/share/doc/halo-llm/lemonade.LICENSE

FROM ${ROCM_BUILDER} AS build-backend
ARG BUILD_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive
COPY appliance/apt-update.sh /usr/local/bin/
RUN apt-update.sh && apt-get install -y --no-install-recommends ca-certificates curl git cmake ninja-build build-essential python3 binutils gpg libnuma1 libdrm-dev && rm -rf /var/lib/apt/lists/*
COPY appliance/fetch-source.sh appliance/install-rocm.sh /usr/local/bin/
RUN install-rocm.sh
RUN fetch-source.sh https://github.com/ggml-org/llama.cpp.git 171527522610996f5f0acf12334e185156ca8f44 /src/llama && \
    fetch-source.sh https://github.com/han-minhee/usb4-rdma.git 94fff361cc01b1535b94f5c47c1caa4a7ffe8d2e /src/usb4
RUN curl -fsS https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.0 && \
    cd /src/usb4 && /root/.cargo/bin/cargo build --locked --release -j "${BUILD_JOBS}" -p usb4-rdma && \
    install -D target/release/libusb4_rdma.so /opt/usb4/lib/libusb4_rdma.so && \
    install -D include/usb4_rdma.h /opt/usb4/include/usb4_rdma.h
COPY appliance/halo-stream.hpp appliance/patch-rpc.py /src/halo/
RUN python3 /src/halo/patch-rpc.py /src/llama && \
    cmake -S /src/llama -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=OFF -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF \
      -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF \
      -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm && \
    cmake --build /build --parallel "${BUILD_JOBS}" --target llama-server ggml-rpc-server llama-bench llama-imatrix llama-quantize

COPY appliance/stage-libraries.sh /src/halo/
RUN /src/halo/stage-libraries.sh

FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b AS runtime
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
COPY appliance/entrypoint.py appliance/catalog.py appliance/router.py appliance/nginx.conf /opt/halo/
COPY appliance/gpu-wrapper.py /opt/halo/bin/llama-server
RUN chmod 0444 /opt/halo/entrypoint.py /opt/halo/catalog.py /opt/halo/router.py /opt/halo/nginx.conf && \
    chmod 0555 /opt/halo/bin/llama-server && \
    printf '/opt/halo/lib\n/opt/rocm/lib\n' > /etc/ld.so.conf.d/halo.conf && ldconfig && \
    for binary in /opt/lemonade/lemond /opt/halo/bin/*.bin /opt/halo/lib/*.so* /opt/rocm/lib/*.so*; do \
      if ! ldd "$binary" >/tmp/linkage 2>&1 || grep -qF 'not found' /tmp/linkage; then \
        printf 'Dynamic linkage failed for %s\n' "$binary"; cat /tmp/linkage; exit 1; \
      fi; \
    done && rm /tmp/linkage
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["python3", "/opt/halo/entrypoint.py"]
