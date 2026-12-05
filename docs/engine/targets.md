# UMA Target Platforms & Build Matrix

`dubu-engine` compiles pure-Rust `#[cube]` kernels once via CubeCL `0.11.4` and tunes dispatch per hardware family in `dubu_core::DeviceProfile`.

## 1. AMD Strix Halo / Gorgon Halo (`gfx1151`, Linux)

- **Hardware**: Ryzen AI Max+ 395 / Radeon 8060S (40 CUs RDNA 3.5), 256-bit LPDDR5x-8000 (~256 GB/s peak, ~215 GB/s practical), 32 MiB MALL cache, up to 128 GiB unified GTT pool.
- **Profile Defaults** (`TargetFamily::AmdRdnaUma`):
  - `plane_dim`: 64 (Wave64)
  - `dense_gemv_max_batch`: `8`
  - `q4k_ksplit`: `2` (for matrices exceeding 32 MiB MALL, e.g. `14336x6144`)
  - `kv_row_pad_bytes`: `128`
  - `prefer_q8_kv`: `true`
- **Build & Run (ROCm HIP + rocWMMA)**:
  ```sh
  cargo build --release -p dubu-cli --features hip
  ./target/release/uma --backend hip info
  ./target/release/uma --backend hip bench --synthetic
  ```
- **Alternative (Vulkan RADV)**:
  ```sh
  cargo build --release -p dubu-cli --features vulkan
  ./target/release/uma --backend vulkan info
  ```

## 2. Apple M4 MacBook Air / M4 Pro / M4 Max (macOS)

- **Hardware**: Apple Silicon M4 (120 GB/s Air, 273 GB/s Pro, 546 GB/s Max), Dynamic Caching, 32-wide simdgroups.
- **Profile Defaults** (`TargetFamily::AppleSilicon`):
  - `plane_dim`: 32
  - `dense_gemv_max_batch`: `6`
  - `q4k_ksplit`: `1`
  - `kv_row_pad_bytes`: `0` (Dynamic Caching manages local/register footprint)
- **Build & Run**:
  ```sh
  # Native Metal backend (cubecl-metal)
  cargo build --release -p dubu-cli --features metal-native
  ./target/release/uma --backend metal-native info

  # Or WGPU Metal MSL backend
  cargo build --release -p dubu-cli --features metal
  ./target/release/uma --backend metal info
  ```

## 3. Qualcomm Snapdragon X / X2 Windows ARM64 (Adreno X1-85 / X2-90)

- **Hardware**: Snapdragon X2 Elite Extreme (Adreno X2-90 GPU, 64-wide native subgroup, 32 KiB compute shared memory, unified LPDDR5x).
- **Profile Defaults** (`TargetFamily::QualcommAdreno`):
  - `plane_dim`: 64
  - `dense_gemv_max_batch`: `8`
  - `q4k_ksplit`: `2`
  - `kv_row_pad_bytes`: `64`
- **Backend Note (Verified on `win01` Adreno X2-90, driver `0.863.0`)**:
  - Default `wgpu` (`naga` WGSL -> DX12/Vulkan native shaders) executes all `dubu-kernels` and end-to-end Q4_K Qwen3 inference cleanly and passes full numerical parity tests.
  - Experimental `cubecl-spirv` (`--features vulkan`) currently fails on the Qualcomm Windows Vulkan `0.863.0` driver (`"driver implementation is at fault"`), so `wgpu` is the default feature on Windows ARM64.
- **Build & Run**:
  ```powershell
  cargo build --release -p dubu-cli
  .\target\release\uma.exe info
  .\target\release\uma.exe bench --synthetic
  ```
