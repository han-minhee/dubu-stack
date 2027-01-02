//! NVIDIA CUDA capability-gated kernels, Warp32 DP4A fused decode, `cp.async` double-buffered
//! BF16/FP8 WMMA prefill, and `B=1` CUDA Graph decode policies.
//!
//! All kernels in this module are pure Rust CubeCL (`#[cube]`) so they compile on every host,
//! execute natively inside `cuStreamBeginCapture_v2` / `cuGraphLaunch` without external stream
//! interop hazards, and scale analytically across Ampere (`sm_80`), Ada (`sm_89`), Hopper
//! (`sm_90`), Blackwell (`sm_100`/`sm_103`/`sm_120`/`sm_121`), and future `sm_130+` silicon.

mod common;
pub mod dp4a_batch;
pub mod dp4a_fused;
pub mod graph;
pub mod wmma_cp_async;

#[cfg(test)]
mod tests;

pub use dp4a_batch::{
    CUDA_DP4A_MAX_BATCH, try_gemv_q4k_direct_batch_dp4a_cuda, try_gemv_q4k_soa_batch_dp4a_cuda,
    try_gemv_q6k_soa_batch_dp4a_cuda, try_gemv_uprog24_batch_dp4a_cuda,
};
pub use dp4a_fused::{
    CudaFusedAct, try_gemv_q4k_direct_q8_1_gate_up_act_b1_cuda,
    try_gemv_q4k_soa_q8_1_gate_up_act_b1_cuda, try_gemv_q6k_soa_q8_1_gate_up_act_b1_cuda,
    try_gemv_uprog24_q8_1_gate_up_act_b1_cuda,
};
pub use graph::{
    CudaGraphDecodePolicy, cuda_graph_decode_bucket, cuda_graph_policy_for_device,
    should_enable_gemma4_attn_post_cuda_graph, should_enable_gemma4_moe_cuda_graph,
    should_enable_minimax_moe_cuda_graph, should_enable_standard_gpu_graph,
};
pub use wmma_cp_async::{
    gemm_f8_e4m3_cp_async_wmma_cuda, try_gemm_bf16_cp_async_wmma_cuda,
    try_gemm_f16_cp_async_wmma_cuda, try_gemm_q4k_direct_wmma_64x64_cuda,
    try_gemm_q8_0_cp_async_wmma_cuda, try_gemm_w8a8_per_row_cp_async_wmma_cuda,
};

use crate::kernels::backend::Device;

/// Capability descriptor parsed from a CUDA device's CubeCL properties & SM architecture.
///
/// Uses forward-compatible numeric SM generation thresholds (`sm_80+`, `sm_89+`, `sm_90+`,
/// `sm_100+`, `sm_120+`, `sm_130+`) rather than fragile marketing-name allowlists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaCapabilities {
    /// Packed NVIDIA compute capability (`10 * major + minor`, e.g. `75`=T4, `80`=A100,
    /// `89`=L4/L40S/RTX 40, `90`=H100/H200/GH200, `100`=B200, `103`=B300,
    /// `120`=RTX 50/RTX Spark, `121`=DGX Spark GB10, `130+`=Rubin/future).
    pub sm_version: u32,
    pub max_shared_mem_bytes: usize,
    pub is_uma: bool,
    pub has_dp4a: bool,
    /// Hardware asynchronous global->shared copy (`cp.async` + `mbarrier`), available on `sm_80+`.
    pub has_cp_async: bool,
    /// Native BF16 WMMA (`nvcuda::wmma` `bf16 x bf16 -> f32`), available on `sm_80+`.
    pub has_bf16_wmma: bool,
    /// Hardware FP8 (`E4M3`/`E5M2`) tensor-core / conversion support, available on `sm_89+`.
    pub has_fp8_tensor_core: bool,
    /// Hopper+ Tensor Memory Accelerator (`TMA`) and thread-block clusters (`sm_90+`).
    pub has_tma: bool,
    /// Blackwell+ generation (`sm_100+`: B200/B300, RTX 50, DGX Spark GB10, RTX Spark, `sm_130+`).
    pub has_blackwell_plus: bool,
    /// Post-Blackwell future silicon (`sm_130+`, e.g. Rubin and subsequent generations).
    pub has_future_sm130_plus: bool,
    /// Hardware NVFP4 (`E2M1`, 16-element `UE4M3` block scale) MMA (`sm_100+`, `sm_120+`, Rubin).
    pub supports_nvfp4_mma: bool,
    /// Hardware MXFP4 (`E2M1`, 32-element `E8M0` block scale) MMA (`sm_100+`, `sm_120+`, Rubin).
    pub supports_mxfp4_mma: bool,
    /// Datacenter Blackwell 5th-gen `tcgen05.mma` + TMEM (`sm_100`/`103`/`107` and `sm_130+`;
    /// explicitly `false` on consumer/workstation GB20x/GB10 `sm_120`/`sm_121`).
    pub supports_tcgen05: bool,
    /// Per-SM Tensor Memory (TMEM) capacity in bytes (`512 KiB` on `tcgen05` parts, `0` otherwise).
    pub tmem_bytes_per_sm: usize,
}

/// Preferred low-bit matrix format for a given CUDA SM generation and weight encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaLowBitFormat {
    Fp16,
    Bf16,
    Fp8E4M3,
    Mxfp4,
    Nvfp4,
}

/// Preferred Blackwell+ FP4 execution path keeping datacenter `sm_100` distinct from `sm_120`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaFp4Path {
    /// Datacenter `sm_100`/`sm_103`/`sm_107` / `sm_130+`: `tcgen05.mma` + `512 KiB` TMEM + 2-CTA.
    Tcgen05Tmem,
    /// Consumer/workstation `sm_120`/`sm_121`: warp-level `mma.sync` block-scaled FP4 (SageAttn3).
    MmaSyncBlockScaled,
    /// Pre-Blackwell (`< sm_100`): software dequant to FP8/BF16/FP16.
    Unsupported,
}

/// Selected CUDA WMMA prefill tiling & pipeline configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaWmmaTileConfig {
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    /// Number of shared-memory pipeline stages (`2` for `cp.async` double-buffering, `1` fallback).
    pub stages: usize,
    pub use_cp_async: bool,
    /// `true` selects native `<bf16>` WMMA (`sm_80+`), `false` falls back to `<f16>` (`sm_75`).
    pub use_bf16: bool,
    /// `true` when FP8 (`F8_E4M3`) weights are streamed in 1-byte packed form.
    pub use_fp8_weights: bool,
    /// Shared-memory row stride in 2-byte elements (`tile_k + 8`, 16-byte aligned for both
    /// `cp.async.cg` and `nvcuda::wmma::load_matrix_sync` while avoiding 32-bank conflicts).
    pub smem_stride_elems: usize,
    /// Estimated total dynamic shared memory footprint in bytes (staging + epilogue + barriers).
    pub smem_bytes: usize,
}

/// Parse packed compute capability (`89`, `90`, `100`, `120`, `121`, `130`, ...) from a CubeCL
/// CUDA fingerprint (`"ptx_sm89"`, `"sm_121a"`, `"ptx_sm130"`, etc.).
pub fn parse_cuda_sm_version(fingerprint: &str) -> Option<u32> {
    let lower = fingerprint.to_ascii_lowercase();
    let idx = lower.find("sm")?;
    let mut rest = &lower[idx + 2..];
    if let Some(stripped) = rest.strip_prefix('_') {
        rest = stripped;
    }
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.len() < 2 {
        return None;
    }
    digits.parse::<u32>().ok()
}

impl CudaCapabilities {
    /// Construct capabilities from numeric SM version, shared-memory ceiling, and UMA flag.
    pub fn from_sm(
        sm_version: u32,
        max_shared_mem_bytes: usize,
        is_uma: bool,
        has_dp4a: bool,
        has_cp_async: bool,
        has_bf16_wmma: bool,
    ) -> Self {
        // Datacenter Blackwell (sm_100/103/107) and Rubin+ (sm_130+) expose tcgen05 + 512 KiB
        // TMEM; consumer/workstation GB20x/GB10 (sm_120..129) expose NVFP4/MXFP4 via mma.sync
        // with zero TMEM.
        let is_datacenter_tcgen05 = (100..120).contains(&sm_version) || sm_version >= 130;
        let has_blackwell_plus = sm_version >= 100;
        Self {
            sm_version,
            max_shared_mem_bytes,
            is_uma,
            has_dp4a,
            has_cp_async: has_cp_async && sm_version >= 80,
            has_bf16_wmma: has_bf16_wmma && sm_version >= 80,
            has_fp8_tensor_core: sm_version >= 89,
            has_tma: sm_version >= 90,
            has_blackwell_plus,
            has_future_sm130_plus: sm_version >= 130,
            supports_nvfp4_mma: has_blackwell_plus,
            supports_mxfp4_mma: has_blackwell_plus,
            supports_tcgen05: is_datacenter_tcgen05,
            tmem_bytes_per_sm: if is_datacenter_tcgen05 { 512 * 1024 } else { 0 },
        }
    }

    /// Select the Blackwell+ FP4 execution path without collapsing `sm_100` and `sm_120`.
    #[inline]
    pub const fn fp4_path(&self) -> CudaFp4Path {
        if self.supports_tcgen05 && self.tmem_bytes_per_sm > 0 {
            CudaFp4Path::Tcgen05Tmem
        } else if self.supports_nvfp4_mma || self.supports_mxfp4_mma {
            CudaFp4Path::MmaSyncBlockScaled
        } else {
            CudaFp4Path::Unsupported
        }
    }

    /// Choose the highest-throughput supported tensor format for the requested weight encoding.
    #[inline]
    pub const fn preferred_low_bit_format(
        &self,
        is_nvfp4: bool,
        is_mxfp4: bool,
        is_fp8: bool,
    ) -> CudaLowBitFormat {
        if is_nvfp4 && self.supports_nvfp4_mma {
            CudaLowBitFormat::Nvfp4
        } else if is_mxfp4 && self.supports_mxfp4_mma {
            CudaLowBitFormat::Mxfp4
        } else if is_fp8 && self.has_fp8_tensor_core {
            CudaLowBitFormat::Fp8E4M3
        } else if self.has_bf16_wmma {
            CudaLowBitFormat::Bf16
        } else {
            CudaLowBitFormat::Fp16
        }
    }

    /// Inspect an active [`Device`], returning `None` on non-CUDA backends.
    pub fn from_device(dev: &Device) -> Option<Self> {
        if dev.profile.backend_name != "cuda" {
            return None;
        }
        let sm_version = dev
            .cuda_sm_version
            .or_else(|| parse_cuda_sm_version(&dev.fingerprint))
            .unwrap_or(if dev.supports_cmma_bf16_f32 { 80 } else { 75 });
        Some(Self::from_sm(
            sm_version,
            dev.profile.max_shared_mem_bytes,
            dev.profile.unified_memory,
            dev.supports_native_dp4a,
            dev.supports_copy_async,
            dev.supports_cmma_bf16_f32,
        ))
    }

    /// Analytically select double-buffered `cp.async` + BF16/FP8 WMMA tile dimensions for
    /// `(batch, rows, cols)` bounded by shared-memory capacity and SM generation.
    pub fn select_wmma_tile(
        &self,
        batch: usize,
        rows: usize,
        cols: usize,
        is_fp8_weights: bool,
    ) -> CudaWmmaTileConfig {
        let use_cp_async = self.has_cp_async && cols.is_multiple_of(32);
        let stages = if use_cp_async { 2 } else { 1 };
        let use_bf16 = self.has_bf16_wmma;
        let tile_n = 128usize;

        // On 48 KiB default static SMEM ceilings (`< 65_536 B`) or medium prefill shapes where
        // 128x128 under-populates high-SM discrete GPUs (e.g., B=128, N=4096 -> only 32 CTAs on
        // 58-SM L4 / 108-SM A100 / 132-SM H100), prefer `64x64x64` double-buffered `cp.async`
        // (4 warps / 128 threads, 40 KiB SMEM <= 48 KiB, 128 CTAs -> full SM saturation + BK=64).
        let estimate_smem = |m: usize, n: usize, k: usize| -> usize {
            let stride = k + 8;
            let warps = if m == 64 && n == 64 { 4usize } else { 8usize };
            let epilogue = warps * 256 * 4;
            let bar_pad = 64usize;
            if is_fp8_weights {
                let fp8_stage = stages * n * k;
                let w_decoded = n * stride * 2;
                let x_stage = stages * m * stride * 2;
                fp8_stage + w_decoded + x_stage + epilogue + bar_pad
            } else {
                let w_stage = stages * n * stride * 2;
                let x_stage = stages * m * stride * 2;
                w_stage + x_stage + epilogue + bar_pad
            }
        };

        let tiles_128 = batch.div_ceil(128) * rows.div_ceil(128);
        let tiles_64x128 = batch.div_ceil(64) * rows.div_ceil(128);
        let smem_64x64_k64 = estimate_smem(64, 64, 64);
        let want_64x64_k64 = self.sm_version >= 80
            && cols.is_multiple_of(64)
            && smem_64x64_k64 <= self.max_shared_mem_bytes
            && (self.max_shared_mem_bytes < 65_536
                || (!self.is_uma && batch <= 128 && tiles_64x128 <= 64));

        if want_64x64_k64 {
            return CudaWmmaTileConfig {
                tile_m: 64,
                tile_n: 64,
                tile_k: 64,
                stages,
                use_cp_async: use_cp_async && smem_64x64_k64 <= self.max_shared_mem_bytes,
                use_bf16,
                use_fp8_weights: is_fp8_weights,
                smem_stride_elems: 72,
                smem_bytes: smem_64x64_k64,
            };
        }

        // Bandwidth-bound UMA parts (DGX Spark GB10, RTX Spark, Jetson Orin/Thor) promote
        // 128x128 earlier to halve LPDDR5x weight reads; high-SM Hopper/Blackwell/Rubin parts
        // also promote at batch >= 96 when there are enough output tiles to saturate SMs.
        let prefer_m128 = batch >= 128
            || (self.is_uma && batch >= 96 && rows >= 2048)
            || (self.sm_version >= 90 && batch >= 96 && tiles_128 >= 32);
        let tile_m = if prefer_m128 { 128 } else { 64 };

        // Prefer BK=64 on Ada/Hopper/Blackwell/Rubin (`sm_89+`) when shared memory accommodates
        // it cleanly (cuts mbarrier / sync_cube barriers per K-loop in half while keeping
        // >= 2 CTAs/SM on 100-228 KiB opt-in SMEM parts). Fall back to BK=32 on smaller ceilings.
        let smem_bk64 = estimate_smem(tile_m, tile_n, 64);
        let use_bk64 = self.sm_version >= 89
            && cols.is_multiple_of(64)
            && smem_bk64 <= self.max_shared_mem_bytes;

        let (final_m, tile_k, smem_bytes) = if use_bk64 {
            (tile_m, 64, smem_bk64)
        } else {
            let smem_bk32 = estimate_smem(tile_m, tile_n, 32);
            if smem_bk32 <= self.max_shared_mem_bytes {
                (tile_m, 32, smem_bk32)
            } else {
                let smem_64_32 = estimate_smem(64, tile_n, 32);
                (64, 32, smem_64_32)
            }
        };

        CudaWmmaTileConfig {
            tile_m: final_m,
            tile_n,
            tile_k,
            stages,
            use_cp_async: use_cp_async && smem_bytes <= self.max_shared_mem_bytes,
            use_bf16,
            use_fp8_weights: is_fp8_weights,
            smem_stride_elems: tile_k + 8,
            smem_bytes,
        }
    }
}

#[cfg(test)]
static CUDA_CP_ASYNC_TEST_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub fn set_cuda_cp_async_test_override(enabled: Option<bool>) {
    let v = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CUDA_CP_ASYNC_TEST_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Escape hatch (`DUBU_CUDA_CP_ASYNC=0`) to disable CUDA `cp.async` double-buffered WMMA for A/B tests.
#[inline]
pub fn cuda_cp_async_enabled() -> bool {
    #[cfg(test)]
    match CUDA_CP_ASYNC_TEST_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DUBU_CUDA_CP_ASYNC").ok().as_deref() != Some("0"))
}

/// Escape hatch (`DUBU_CUDA_FUSED_DP4A=0`) to disable CUDA fused Warp32 DP4A `gate_up_act` for A/B tests.
#[inline]
pub fn cuda_fused_dp4a_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DUBU_CUDA_FUSED_DP4A").ok().as_deref() != Some("0"))
}
