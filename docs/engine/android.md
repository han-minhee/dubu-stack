# Android Cross-Build (Snapdragon 8 Elite)

Cross-compile `dubu` and `dubu-cli` for `aarch64-linux-android` targeting **Snapdragon 8 Elite (Adreno 830, Android 15 / API 35)** over WGPU/Vulkan. Only bionic/NDK libraries are linked (`libandroid.so`, `libdl.so`, `libm.so`, `libc.so`); `libvulkan.so` loads dynamically. Qualcomm support covers **Snapdragon** devices only (X Elite, X2 Elite, 8 Elite).

## Prerequisites & environment

Install Rust `>= 1.94` (verified `1.100.0`), the Android target, and NDK r28b (`28.2.13676358`, Clang 19) or newer:

```sh
rustup target add aarch64-linux-android

export ANDROID_NDK_HOME=/opt/android-ndk
export NDK_TOOLCHAIN_BIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
export PATH="$NDK_TOOLCHAIN_BIN:$PATH"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK_TOOLCHAIN_BIN/aarch64-linux-android35-clang"
export CC_aarch64_linux_android="$NDK_TOOLCHAIN_BIN/aarch64-linux-android35-clang"
export CXX_aarch64_linux_android="$NDK_TOOLCHAIN_BIN/aarch64-linux-android35-clang++"
export AR_aarch64_linux_android="$NDK_TOOLCHAIN_BIN/llvm-ar"
export RANLIB_aarch64_linux_android="$NDK_TOOLCHAIN_BIN/llvm-ranlib"
```

## Check and build

```sh
cargo fetch --locked --target aarch64-linux-android

RUSTFLAGS="-D warnings" cargo check --offline --locked \
  --target aarch64-linux-android -p dubu --no-default-features --features wgpu

RUSTFLAGS="-D warnings" cargo check --offline --locked \
  --target aarch64-linux-android -p dubu --no-default-features --features vulkan

CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --release --offline --locked \
  --target aarch64-linux-android -p dubu-cli --no-default-features --features wgpu
```

Verify the linked PIE executable before pushing:

```sh
file target/aarch64-linux-android/release/dubu
llvm-readelf -d target/aarch64-linux-android/release/dubu | grep NEEDED
```

In Docker, start from `rust:1.100.0-bookworm`, copy NDK r28b to `/opt/android-ndk`, run `rustup target add aarch64-linux-android`, and set the same `ENV` variables above.

## Runtime notes

- Reads `/proc/meminfo` (`MemTotal` / `MemAvailable`) for accurate 12/16/24 GiB UMA headroom.
- Auto-selects the `snapdragon-adreno` recipe (Wave64 `Q4_K`/`Q6_K` GEMV, `OpSDot` DP4A prefill, `B=64`, periodic layer sync).
- Smoke test over ADB:

```sh
adb push target/aarch64-linux-android/release/dubu /data/local/tmp/dubu
adb shell chmod +x /data/local/tmp/dubu
adb shell /data/local/tmp/dubu doctor
adb shell /data/local/tmp/dubu --backend wgpu bench hardware synthetic --iters 3
```
