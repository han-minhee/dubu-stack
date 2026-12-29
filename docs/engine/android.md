# Android Cross-Build (Snapdragon 8 Elite)

`dubu` and `dubu-cli` cross-compile cleanly for `aarch64-linux-android` targeting **Qualcomm Snapdragon 8 Elite (Adreno 830, Android 15 / API 35)** over WGPU/Vulkan with zero external runtime shared-library dependencies beyond standard Android bionic/NDK system libraries (`libandroid.so`, `libdl.so`, `libm.so`, `libc.so`; `libvulkan.so` is loaded dynamically at runtime).

> **Qualcomm scope:** Qualcomm support in `dubu-stack` targets **Snapdragon** platforms only — Snapdragon X Elite, Snapdragon X2 Elite, and Snapdragon 8 Elite (Android).

## Prerequisites

- **Rust toolchain:** `rustc >= 1.94` (verified with `rustc 1.100.0`) with the `aarch64-linux-android` std target installed:
  ```sh
  rustup target add aarch64-linux-android
  ```
- **Android NDK:** NDK r28b (`28.2.13676358`, Clang 19) or newer with `aarch64-linux-android35-clang` and `llvm-ar`.

## Verified Cross-Build Environment

Export the NDK API 35 (`aarch64-linux-android35`) compiler and linker variables before invoking `cargo`:

```sh
export ANDROID_NDK_HOME=/opt/android-ndk
export NDK_TOOLCHAIN_BIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
export PATH="$NDK_TOOLCHAIN_BIN:$PATH"

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK_TOOLCHAIN_BIN/aarch64-linux-android35-clang"
export CC_aarch64_linux_android="$NDK_TOOLCHAIN_BIN/aarch64-linux-android35-clang"
export CXX_aarch64_linux_android="$NDK_TOOLCHAIN_BIN/aarch64-linux-android35-clang++"
export AR_aarch64_linux_android="$NDK_TOOLCHAIN_BIN/llvm-ar"
export RANLIB_aarch64_linux_android="$NDK_TOOLCHAIN_BIN/llvm-ranlib"
```

## Cross-Check and Binary Build Commands

Fetch locked Android target crates once (online), then compile offline with zero warnings:

```sh
cargo fetch --locked --target aarch64-linux-android

# 1. Check the core inference crate (WGPU Vulkan backend) with warnings denied
RUSTFLAGS="-D warnings" cargo check --offline --locked \
  --target aarch64-linux-android -p dubu --no-default-features --features wgpu

# 2. Check the CubeCL Vulkan SPIR-V backend
RUSTFLAGS="-D warnings" cargo check --offline --locked \
  --target aarch64-linux-android -p dubu --no-default-features --features vulkan

# 3. Check or build the standalone Android CLI binary (dubu)
RUSTFLAGS="-D warnings" cargo check --offline --locked \
  --target aarch64-linux-android -p dubu-cli --no-default-features --features wgpu

# Release build (disable LTO for faster cross-builds)
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --offline --locked \
  --target aarch64-linux-android -p dubu-cli --no-default-features --features wgpu
```

## Containerized Build Pattern

When building in a Linux container with `rustc` + `rustup` and an existing Android NDK installation:

```dockerfile
FROM localhost/workspace-linux:20261220
COPY --from=localhost/github-android-runner:20261226-14dabaa /opt/android-sdk/ndk/28.2.13676358 /opt/android-ndk
RUN rustup target add aarch64-linux-android
ENV ANDROID_NDK_HOME=/opt/android-ndk
ENV NDK_TOOLCHAIN_BIN=/opt/android-ndk/toolchains/llvm/prebuilt/linux-x86_64/bin
ENV PATH="${NDK_TOOLCHAIN_BIN}:${PATH}"
ENV CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${NDK_TOOLCHAIN_BIN}/aarch64-linux-android35-clang"
ENV CC_aarch64_linux_android="${NDK_TOOLCHAIN_BIN}/aarch64-linux-android35-clang"
ENV CXX_aarch64_linux_android="${NDK_TOOLCHAIN_BIN}/aarch64-linux-android35-clang++"
ENV AR_aarch64_linux_android="${NDK_TOOLCHAIN_BIN}/llvm-ar"
ENV RANLIB_aarch64_linux_android="${NDK_TOOLCHAIN_BIN}/llvm-ranlib"
```

Verify the linked PIE executable before pushing to a Snapdragon 8 Elite device via `adb push`:

```sh
file target/aarch64-linux-android/release/dubu
# ELF 64-bit LSB pie executable, ARM aarch64, version 1 (SYSV), dynamically linked, interpreter /system/bin/linker64

llvm-readelf -d target/aarch64-linux-android/release/dubu | grep NEEDED
# Shared library: [libandroid.so]
# Shared library: [libdl.so]
# Shared library: [libm.so]
# Shared library: [libc.so]
```

## Android Runtime Notes (Snapdragon 8 Elite / Adreno 830)

- **Memory budgeting:** `MemoryBudget::detect_system_ram()` and `detect_available_system_ram()` read Android `/proc/meminfo` (`MemTotal` / `MemAvailable`) directly so 12 GiB, 16 GiB, and 24 GiB Snapdragon 8 Elite devices enforce accurate UMA headroom instead of falling back to a fixed 16 GiB assumption.
- **GPU execution path:** Adreno GPUs auto-match the `snapdragon-adreno` execution recipe (Wave64 `Q4_K`/`Q6_K` `row4` GEMV, `OpSDot` DP4A prefill over Vulkan `wgpu`, `B=64` prefill scratch cap, and periodic layer synchronization).
- **On-device smoke test (when a Snapdragon 8 Elite device is attached over ADB):**
  ```sh
  adb push target/aarch64-linux-android/release/dubu /data/local/tmp/dubu
  adb shell chmod +x /data/local/tmp/dubu
  adb shell /data/local/tmp/dubu doctor
  adb shell /data/local/tmp/dubu --backend wgpu bench hardware synthetic --iters 3
  ```
