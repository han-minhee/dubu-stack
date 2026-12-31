//! Hardware device-profile detection, vendor profiles, and compute-plan generation.

mod parsers;
mod planning;
#[cfg(test)]
mod tests;
mod vendors;

pub(super) use parsers::contains_any;

use super::calibration::RdmaLinkCalibration;
use super::plan::ArchGen;
use serde::{Deserialize, Serialize};

/// Target hardware family for compute-kernel dispatch and memory-layout tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TargetFamily {
    /// AMD RDNA 3 / 3.5 / Strix Halo & Gorgon Halo UMA iGPUs (`gfx1151`..`gfx1153`, 890M/780M)
    AmdRdnaUma,
    /// Discrete AMD RDNA 3/4 and CDNA data-center/workstation GPUs
    AmdDiscrete,
    /// Apple Silicon M-series (M1..M6 Base/Pro/Max/Ultra)
    AppleSilicon,
    /// Qualcomm Snapdragon X / X2 / X3 Adreno iGPUs
    QualcommAdreno,
    /// NVIDIA GPUs (discrete RTX/H100/B200 and unified GB10/Thor/Jetson)
    NvidiaGpu,
    /// Intel Arc / Xe GPUs (discrete B-series/A-series and Lunar/Panther/Arrow Lake iGPUs)
    IntelGpu,
    /// ARM Mali / Immortalis GPUs
    ArmMali,
    /// Generic Vulkan/WGPU/DX12/Metal GPU fallback
    GenericGpu,
    /// CPU fallback runtime
    Cpu,
}
/// Hardware-calibrated dispatch and memory-layout profile for a compute device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceProfile {
    pub name: String,
    pub family: TargetFamily,
    pub backend_name: String,
    /// Subgroup / wavefront / simdgroup width (16 on Intel Xe/Mali, 32 on Apple/NVIDIA/RDNA-w32, 64 on RDNA-w64/Adreno).
    pub plane_dim: u32,
    /// Workgroup / threadgroup shared memory budget in bytes.
    pub max_shared_mem_bytes: usize,
    /// Peak theoretical/practical LPDDR5x / GDDR / HBM / unified memory bandwidth in GB/s.
    pub estimated_bandwidth_gbs: f64,
    /// Peak FP16 / tensor TFLOPS estimated for compute-bound prefill and cluster scheduling.
    #[serde(default)]
    pub estimated_tflops_fp16: f64,
    /// Last-level cache / MALL / SLC / L2 capacity in bytes.
    pub last_level_cache_bytes: usize,
    pub supports_f16: bool,
    pub supports_cmma: bool,
    pub unified_memory: bool,

    // --- Tuned dispatch parameters ---
    /// Crossover batch size (`<=` uses quantized GEMV; `>` uses shared-memory tiled GEMM).
    pub dense_gemv_max_batch: usize,
    /// K-dimension split factor for wide matrices exceeding LLC/MALL.
    pub q4k_ksplit: u32,
    /// Output rows computed per workgroup/cube in GEMV kernels.
    pub gemv_rows_per_cube: u32,
    /// KV cache row stride alignment/padding in bytes (0, 64, or 128).
    pub kv_row_pad_bytes: usize,
    /// Prefer Q8_0 KV cache over F16 by default to double effective decode context bandwidth.
    pub prefer_q8_kv: bool,
    /// Optional measured STREAM read bandwidth (GB/s) from calibration / autotuning.
    #[serde(default)]
    pub measured_stream_read_gbs: Option<f64>,
    /// Forward-compatible numeric ISA generation parsed from adapter/ISA strings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch_gen: Option<ArchGen>,
    /// Estimated or probed compute unit / SM / GPU core count.
    #[serde(default)]
    pub estimated_compute_units: u32,
    /// Optional measured sustained FP16/BF16 GEMM TFLOPS from v2 calibration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_tflops_fp16: Option<f64>,
    /// Optional measured sustained INT8/DP4A TOPS/TFLOPS from v2 calibration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_tflops_int8: Option<f64>,
    /// Optional calibrated winning decode GEMV rows-per-plane (`1` or `2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_gemv_rpp: Option<u32>,
    /// Optional calibrated winning prefill GEMM K-tile depth (`32` or `64`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_tile_bk: Option<u32>,
    /// Optional calibrated cluster interconnect metrics (RTT/BW) from v2 calibration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_rdma_link: Option<RdmaLinkCalibration>,
}
