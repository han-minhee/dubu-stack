# Pure-Rust Dubu appliance & CubeCL HIP engine runtime (no llama.cpp, no Python).
ARG ROCM_BUILDER=ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b
FROM rust:1.100.0-bookworm@sha256:75d26c23c24cc6ea1cdabf0714a6bff8fd7bf3248716043fd7ae86dac7f41b94 AS build-rust

FROM build-rust AS build-dubu
WORKDIR /src/dubu
COPY Cargo.toml Cargo.lock rust-toolchain.toml* ./
COPY crates ./crates
COPY catalog ./catalog
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    cargo build --locked --release -p dubu-appliance --bins && \
    cargo build --locked --release -p dubu-cli --no-default-features --features hip,usb4-rdma && \
    install -D target/release/dubu-appliance /out/opt/dubu/bin/dubu-appliance && \
    install -D target/release/dubu-deploy /out/opt/dubu/bin/dubu-deploy && \
    install -D target/release/dubu /out/opt/dubu/bin/dubu

ADD --checksum=sha256:1a5051159e3dbd0ad9743aa4d8931f2ae6773ef1850d87636e3b144245bc6f92 \
    https://github.com/vicanso/pingap/releases/download/v0.16.2/pingap-linux-musl-x86-rustls-full.tar.gz /tmp/pingap.tar.gz
RUN tar -xzf /tmp/pingap.tar.gz -C /tmp && \
    install /tmp/pingap-linux-musl-x86-rustls-full /out/opt/dubu/bin/pingap && \
    /out/opt/dubu/bin/pingap --version

FROM ${ROCM_BUILDER} AS build-usb4
ARG ROCM_SERIES=10.2
ARG ROCM_VERSION=10.2.0-2
ARG BUILD_JOBS=4
ENV DEBIAN_FRONTEND=noninteractive
COPY deploy/docker/scripts/apt-update.sh deploy/docker/scripts/fetch-source.sh deploy/docker/scripts/install-rocm.sh /usr/local/bin/
RUN apt-update.sh && apt-get install -y --no-install-recommends ca-certificates curl git gpg libnuma1 libdrm-dev && rm -rf /var/lib/apt/lists/*
RUN ROCM_SERIES="$ROCM_SERIES" ROCM_VERSION="$ROCM_VERSION" install-rocm.sh
COPY --from=build-rust /usr/local/rustup/toolchains/1.100.0-x86_64-unknown-linux-gnu/bin/ /opt/dubu-rust/bin/
COPY --from=build-rust /usr/local/rustup/toolchains/1.100.0-x86_64-unknown-linux-gnu/lib/ /opt/dubu-rust/lib/
ENV PATH=/opt/dubu-rust/bin:$PATH
COPY deploy/pins.env /src/
RUN . /src/pins.env && \
    fetch-source.sh https://github.com/han-minhee/usb4-rdma.git "$USB4_REVISION" /src/usb4 && \
    cd /src/usb4 && \
    cargo build --locked --release -j "${BUILD_JOBS}" -p usb4-rdma-ctl && \
    install -D target/release/usb4-rdma-ctl /out/opt/dubu/bin/usb4-rdma-ctl

FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b AS runtime
ENV DEBIAN_FRONTEND=noninteractive \
    HOME=/run/dubu/home \
    XDG_RUNTIME_DIR=/run/dubu/xdg \
    PATH=/opt/dubu/bin:$PATH
COPY deploy/docker/scripts/apt-update.sh /usr/local/bin/
RUN apt-update.sh && apt-get install -y --no-install-recommends \
    ca-certificates ffmpeg libatomic1 libgomp1 libdrm2 libdrm-amdgpu1 libnuma1 libelf1t64 libssl3t64 libstdc++6 zlib1g && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd -g 10001 dubu && useradd -u 10001 -g 10001 -M -s /usr/sbin/nologin dubu && \
    install -d -o 10001 -g 10001 -m 0700 /run/dubu /var/cache/dubu
COPY --from=build-dubu /out/ /
COPY --from=build-usb4 /out/ /
COPY catalog /opt/dubu/catalog
USER 10001:10001
ENTRYPOINT ["/opt/dubu/bin/dubu-appliance"]
