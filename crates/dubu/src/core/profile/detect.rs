use super::calibration::HardwareCalibration;
use super::plan::{
    ComputePlan, DecodeKernelPath, PrefillGraphPath, SyncGraphPolicy, select_size_profile_name,
};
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
}
fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}
fn contains_apple_chip_token(lower: &str) -> bool {
    const PREFIXES: &[&str] = &["m1", "m2", "m3", "m4", "m5", "m6"];
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| PREFIXES.contains(&tok))
}
impl DeviceProfile {
    /// True on Apple M5/M6+ silicon exposing GPU Neural Accelerators (Metal 4 cooperative tensors).
    #[inline]
    pub fn is_apple_m5_plus(&self) -> bool {
        if self.family != TargetFamily::AppleSilicon {
            return false;
        }
        let lower = self.name.to_ascii_lowercase();
        lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| matches!(tok, "m5" | "m6"))
    }

    /// Detect the best device profile from runtime adapter properties without false-positive
    /// vendor collisions across discrete, UMA, and mobile GPUs.
    pub fn detect(
        adapter_name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
        unified_memory: bool,
    ) -> Self {
        let lower = adapter_name.to_ascii_lowercase();
        let backend_lower = backend_name.to_ascii_lowercase();

        if backend_lower == "cpu" || (!unified_memory && contains_any(&lower, &["cpu", "llvmpipe"]))
        {
            return Self {
                name: adapter_name.to_owned(),
                family: TargetFamily::Cpu,
                backend_name: backend_name.to_owned(),
                plane_dim: 1,
                max_shared_mem_bytes: max_shared_mem_bytes.max(16384),
                estimated_bandwidth_gbs: 50.0,
                estimated_tflops_fp16: 1.5,
                last_level_cache_bytes: 32 * 1024 * 1024,
                supports_f16: false,
                supports_cmma: false,
                unified_memory: false,
                dense_gemv_max_batch: 4,
                q4k_ksplit: 1,
                gemv_rows_per_cube: 1,
                kv_row_pad_bytes: 0,
                prefer_q8_kv: true,
                measured_stream_read_gbs: None,
            };
        }

        // 1. NVIDIA (check before Apple so "Tesla M4" / "Quadro M4000" never misclassify)
        if contains_any(
            &lower,
            &[
                "nvidia",
                "geforce",
                "rtx",
                "gtx",
                "quadro",
                "tesla",
                "gb10",
                "gb200",
                "gb300",
                "dgx spark",
                "rtx spark",
                "gh200",
                "h100",
                "h200",
                "b100",
                "b200",
                "b300",
                "l40",
                "a100",
                "orin",
                "thor",
                "jetson",
                "tegra",
            ],
        ) {
            return Self::for_nvidia(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        // 2. Intel Arc / Iris / Data Center Flex / Max
        if contains_any(
            &lower,
            &[
                "intel",
                "arc ",
                "battlemage",
                "celestial",
                "lunar lake",
                "panther lake",
                "meteor lake",
                "arrow lake",
                "b770",
                "b580",
                "b570",
                "b390",
                "a770",
                "140v",
                "130v",
                "iris",
                "uhd",
            ],
        ) {
            return Self::for_intel(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        // 3. Qualcomm Adreno (check before generic GPU)
        if contains_any(
            &lower,
            &[
                "adreno",
                "qualcomm",
                "snapdragon",
                "x3-",
                "x3 ",
                "x2-90",
                "x2-",
                "x1-85",
            ],
        ) || lower.ends_with(" x3")
        {
            return Self::for_adreno(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        // 4. ARM Mali / Immortalis (check before Apple so Mali-G715 etc. stay distinct)
        if contains_any(&lower, &["mali", "immortalis"]) {
            return Self::for_arm_mali(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        // 5. AMD (Strix/Gorgon Halo UMA, Ryzen AI iGPUs, RDNA3/4 & CDNA dGPUs)
        if contains_any(
            &lower,
            &[
                "amd", "radeon", "instinct", "gfx11", "gfx12", "gfx94", "gfx95", "strix", "gorgon",
                "krackan", "8060s", "8050s", "8040s", "890m", "880m", "860m", "840m", "780m",
                "760m", "rx 9070", "rx 9060", "r9700", "rx 7900", "mi300", "mi325", "mi350",
                "mi355",
            ],
        ) {
            return Self::for_amd(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
                unified_memory,
            );
        }

        // 6. Apple Silicon (explicit "apple", Apple M-series Pro/Max/Ultra token, or Metal backend + M-series)
        if lower.contains("apple")
            || (backend_lower.contains("metal") && contains_apple_chip_token(&lower))
            || contains_any(
                &lower,
                &[
                    "m1 pro", "m1 max", "m1 ultra", "m2 pro", "m2 max", "m2 ultra", "m3 pro",
                    "m3 max", "m3 ultra", "m4 pro", "m4 max", "m4 ultra", "m5 pro", "m5 max",
                    "m5 ultra", "m6 pro", "m6 max", "m6 ultra",
                ],
            )
        {
            return Self::for_apple_silicon(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        let effective_plane = if plane_dim == 0 { 32 } else { plane_dim };
        Self {
            name: adapter_name.to_owned(),
            family: TargetFamily::GenericGpu,
            backend_name: backend_name.to_owned(),
            plane_dim: effective_plane,
            max_shared_mem_bytes: max_shared_mem_bytes.max(16384),
            estimated_bandwidth_gbs: 100.0,
            estimated_tflops_fp16: 10.0,
            last_level_cache_bytes: 8 * 1024 * 1024,
            supports_f16: true,
            supports_cmma,
            unified_memory,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
        }
    }

    pub fn for_amd(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
        unified_hint: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let is_halo = contains_any(
            &lower,
            &[
                "gfx1151",
                "gfx1152",
                "gfx1153",
                "8060s",
                "8050s",
                "8040s",
                "strix halo",
                "gorgon",
            ],
        );
        if is_halo {
            let (bw, tflops) = if contains_any(&lower, &["gorgon", "gfx1152", "gfx1153"]) {
                (307.2, 64.0)
            } else {
                (256.0, 59.0)
            };
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdRdnaUma,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 { 64 } else { plane_dim },
                max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
                estimated_bandwidth_gbs: bw,
                estimated_tflops_fp16: tflops,
                last_level_cache_bytes: 32 * 1024 * 1024,
                supports_f16: true,
                supports_cmma,
                unified_memory: true,
                dense_gemv_max_batch: 8,
                q4k_ksplit: 1,
                gemv_rows_per_cube: 4,
                kv_row_pad_bytes: 32,
                prefer_q8_kv: true,
                measured_stream_read_gbs: None,
            };
        }

        let is_cdna = contains_any(
            &lower,
            &[
                "mi355", "mi350", "mi325", "mi300", "gfx942", "gfx950", "instinct",
            ],
        );
        let is_rdna_discrete = contains_any(
            &lower,
            &[
                "rx 9",
                "rx 7",
                "rx 6",
                "9070",
                "9060",
                "r9700",
                "7900",
                "gfx12",
                "gfx1100",
                "gfx1101",
                "gfx1102",
                "radeon pro w",
            ],
        );
        if is_cdna || is_rdna_discrete {
            let is_cdna4 = contains_any(&lower, &["mi355", "mi350", "gfx950"]);
            let (bw, tflops) = if is_cdna4 {
                (8000.0, 2300.0)
            } else if lower.contains("mi325") {
                (6000.0, 1300.0)
            } else if contains_any(&lower, &["mi300", "gfx942", "instinct"]) {
                (5300.0, 1300.0)
            } else if contains_any(&lower, &["7900", "gfx1100"]) {
                (960.0, 122.0)
            } else if contains_any(&lower, &["9070", "r9700", "gfx1200", "gfx1201", "gfx12"]) {
                (640.0, 97.0)
            } else {
                (480.0, 52.0)
            };
            let default_plane = if is_cdna { 64 } else { 32 };
            let llc = if is_cdna {
                256 * 1024 * 1024
            } else if contains_any(&lower, &["7900", "gfx1100"]) {
                96 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            let lds_floor = if is_cdna4 { 163840 } else { 65536 };
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdDiscrete,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 {
                    default_plane
                } else {
                    plane_dim
                },
                max_shared_mem_bytes: max_shared_mem_bytes.max(lds_floor),
                estimated_bandwidth_gbs: bw,
                estimated_tflops_fp16: tflops,
                last_level_cache_bytes: llc,
                supports_f16: true,
                supports_cmma,
                unified_memory: false,
                dense_gemv_max_batch: 8,
                q4k_ksplit: 1,
                gemv_rows_per_cube: 4,
                kv_row_pad_bytes: 128,
                prefer_q8_kv: true,
                measured_stream_read_gbs: None,
            };
        }

        // Smaller RDNA UMA iGPUs (Strix Point / Krackan / Phoenix / Hawk Point) or generic unified Radeon.
        let is_mobile_igpu = contains_any(
            &lower,
            &[
                "gfx1150",
                "gfx1103",
                "890m",
                "880m",
                "860m",
                "840m",
                "780m",
                "760m",
                "strix point",
                "krackan",
            ],
        );
        if is_mobile_igpu || unified_hint {
            let is_gfx1150 = contains_any(&lower, &["gfx1150", "890m"]);
            let shared_floor = if backend_name.eq_ignore_ascii_case("rocm-hip") {
                65536
            } else {
                32768
            };
            let llc = if is_gfx1150 {
                2 * 1024 * 1024
            } else {
                16 * 1024 * 1024
            };
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdRdnaUma,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
                max_shared_mem_bytes: max_shared_mem_bytes.max(shared_floor),
                estimated_bandwidth_gbs: 120.0,
                estimated_tflops_fp16: 18.0,
                last_level_cache_bytes: llc,
                supports_f16: true,
                supports_cmma,
                unified_memory: true,
                dense_gemv_max_batch: 8,
                q4k_ksplit: 1,
                gemv_rows_per_cube: 4,
                kv_row_pad_bytes: 64,
                prefer_q8_kv: true,
                measured_stream_read_gbs: None,
            };
        }

        Self {
            name: name.to_owned(),
            family: TargetFamily::AmdDiscrete,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
            estimated_bandwidth_gbs: 384.0,
            estimated_tflops_fp16: 45.0,
            last_level_cache_bytes: 32 * 1024 * 1024,
            supports_f16: true,
            supports_cmma,
            unified_memory: false,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 128,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
        }
    }

    /// AMD Strix Halo / Gorgon Halo (`gfx1151`..`gfx1153`).
    pub fn for_strix_halo(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        Self::for_amd(
            name,
            backend_name,
            plane_dim,
            max_shared_mem_bytes,
            supports_cmma,
            true,
        )
    }

    /// Apple Silicon M1..M6 Base/Pro/Max/Ultra UMA (32-wide simdgroup, 100-1092+ GB/s).
    pub fn for_apple_silicon(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let is_m4 = lower.contains("m4");
        let is_m5_plus = contains_any(&lower, &["m5", "m6"]);
        let (bw, tflops, llc, max_gemv_b) = if lower.contains("ultra") {
            let (bw, tflops) = if is_m5_plus {
                (1200.0, 260.0)
            } else if is_m4 {
                (1092.0, 72.0)
            } else {
                (800.0, 54.0)
            };
            (bw, tflops, 64 * 1024 * 1024, 8)
        } else if lower.contains("max") {
            let (bw, tflops) = if is_m5_plus {
                (614.4, 130.0)
            } else if is_m4 {
                (546.0, 36.0)
            } else {
                (400.0, 27.0)
            };
            (bw, tflops, 32 * 1024 * 1024, 8)
        } else if lower.contains("pro") {
            let (bw, tflops) = if is_m5_plus {
                (307.2, 65.0)
            } else {
                (273.0, 18.0)
            };
            (bw, tflops, 24 * 1024 * 1024, 6)
        } else if is_m5_plus {
            (153.6, 32.0, 16 * 1024 * 1024, 6)
        } else if is_m4 {
            (120.0, 9.2, 16 * 1024 * 1024, 6)
        } else {
            (100.0, 7.0, 16 * 1024 * 1024, 6)
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::AppleSilicon,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
            estimated_bandwidth_gbs: bw,
            estimated_tflops_fp16: tflops,
            last_level_cache_bytes: llc,
            supports_f16: true,
            supports_cmma,
            unified_memory: true,
            dense_gemv_max_batch: max_gemv_b,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 0,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
        }
    }

    /// Qualcomm Snapdragon X / X2 / X3 Adreno (64-wide subgroup, 134.4-256+ GB/s LPDDR5x).
    pub fn for_adreno(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let (bw, tflops, ahpm) = if contains_any(&lower, &["x3-", "x3 ", "snapdragon x3"])
            || lower.ends_with(" x3")
            || lower == "x3"
        {
            (256.0, 16.0, 24 * 1024 * 1024)
        } else if lower.contains("x2") {
            (228.0, 12.0, 21 * 1024 * 1024)
        } else {
            (134.4, 4.6, 12 * 1024 * 1024)
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::QualcommAdreno,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 64 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
            estimated_bandwidth_gbs: bw,
            estimated_tflops_fp16: tflops,
            last_level_cache_bytes: ahpm,
            supports_f16: true,
            supports_cmma,
            unified_memory: true,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
        }
    }

    /// NVIDIA GeForce / RTX / Data Center / Unified GB10 & Jetson Thor (32-wide warp).
    pub fn for_nvidia(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let unified = contains_any(
            &lower,
            &[
                "gb10",
                "gb200",
                "gb300",
                "gh200",
                "dgx spark",
                "rtx spark",
                "grace",
                "orin",
                "thor",
                "jetson",
                "tegra",
            ],
        );
        let has_token = |tok: &str| {
            lower
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|t| t == tok)
        };
        let (bw, tflops) = if unified {
            if contains_any(&lower, &["gb300", "gb200"]) {
                (8000.0, 2250.0)
            } else if lower.contains("gh200") {
                (4000.0, 989.0)
            } else if contains_any(&lower, &["gb10", "dgx spark", "rtx spark", "thor"]) {
                (273.0, 250.0)
            } else {
                (273.0, 100.0)
            }
        } else if contains_any(&lower, &["b300", "b200", "b100"]) {
            (8000.0, 2250.0)
        } else if lower.contains("h200") {
            (4800.0, 989.0)
        } else if lower.contains("h100") {
            (3350.0, 989.0)
        } else if lower.contains("a100") {
            (2039.0, 312.0)
        } else if lower.contains("l40s") {
            (864.0, 362.0)
        } else if lower.contains("l40") {
            (864.0, 181.0)
        } else if has_token("l4") {
            (300.0, 121.0)
        } else if has_token("t4") {
            (300.0, 65.0)
        } else if contains_any(&lower, &["5090", "pro 6000"]) {
            (1792.0, 419.0)
        } else if lower.contains("4090") {
            (1008.0, 330.0)
        } else if contains_any(&lower, &["5080", "4080"]) {
            (960.0, 220.0)
        } else if lower.contains("5070") {
            (896.0, 180.0)
        } else {
            (504.0, 110.0)
        };
        let llc = if contains_any(&lower, &["pro 6000"]) {
            128 * 1024 * 1024
        } else if contains_any(&lower, &["b300", "b200", "b100", "gb300", "gb200"]) {
            126 * 1024 * 1024
        } else if contains_any(&lower, &["l40", "5090"]) {
            96 * 1024 * 1024
        } else if lower.contains("4090") {
            72 * 1024 * 1024
        } else if contains_any(&lower, &["h200", "h100", "gh200"]) {
            50 * 1024 * 1024
        } else if has_token("l4") {
            48 * 1024 * 1024
        } else if lower.contains("a100") {
            40 * 1024 * 1024
        } else if contains_any(&lower, &["gb10", "dgx spark", "rtx spark"]) {
            24 * 1024 * 1024
        } else if lower.contains("orin") || has_token("t4") {
            4 * 1024 * 1024
        } else if unified {
            32 * 1024 * 1024
        } else {
            64 * 1024 * 1024
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::NvidiaGpu,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(49152),
            estimated_bandwidth_gbs: bw,
            estimated_tflops_fp16: tflops,
            last_level_cache_bytes: llc,
            supports_f16: true,
            supports_cmma,
            unified_memory: unified,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 128,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
        }
    }

    /// Intel Arc B-series / A-series discrete & Lunar/Panther/Arrow Lake iGPU (16-wide Xe subgroup).
    pub fn for_intel(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let discrete = !lower.contains("integrated")
            && contains_any(
                &lower,
                &[
                    "b770",
                    "b580",
                    "b570",
                    "a770",
                    "a750",
                    "a580",
                    "pro b",
                    "pro a",
                    "battlemage",
                    "alchemist",
                ],
            );
        let is_panther_4xe3 = contains_any(&lower, &["b0a0", "spirv_32902_45216", "_45216"]);
        let (bw, tflops, llc, shared_floor) = if discrete {
            if lower.contains("a770") {
                (560.0, 35.0, 16 * 1024 * 1024, 65536)
            } else if lower.contains("b570") {
                (380.0, 48.0, 18 * 1024 * 1024, 65536)
            } else {
                (456.0, 58.0, 18 * 1024 * 1024, 65536)
            }
        } else if is_panther_4xe3 {
            // Panther Lake-H 4-Xe3 (0x8086:0xb0a0): 4 MiB L2, 48 KiB SLM; SMBIOS calibrates actual DDR5/LPDDR5x BW.
            (136.0, 16.0, 4 * 1024 * 1024, 49152)
        } else if contains_any(&lower, &["panther", "b390"]) {
            (153.6, 24.0, 16 * 1024 * 1024, 49152)
        } else if supports_cmma {
            (136.0, 16.0, 8 * 1024 * 1024, 49152)
        } else {
            (136.0, 16.0, 8 * 1024 * 1024, 32768)
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::IntelGpu,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 16 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(shared_floor),
            estimated_bandwidth_gbs: bw,
            estimated_tflops_fp16: tflops,
            last_level_cache_bytes: llc,
            supports_f16: true,
            supports_cmma,
            unified_memory: !discrete,
            dense_gemv_max_batch: 6,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
        }
    }

    /// ARM Mali / Immortalis mobile & edge UMA GPUs (16-wide warp).
    pub fn for_arm_mali(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let (bw, tflops) = if lower.contains("g925") {
            (85.0, 6.0)
        } else if lower.contains("g720") {
            (76.0, 4.5)
        } else {
            (68.0, 3.5)
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::ArmMali,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 16 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(16384),
            estimated_bandwidth_gbs: bw,
            estimated_tflops_fp16: tflops,
            last_level_cache_bytes: 8 * 1024 * 1024,
            supports_f16: true,
            supports_cmma,
            unified_memory: true,
            dense_gemv_max_batch: 6,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
        }
    }

    /// Whether this GPU reaches high-throughput workstation/server bandwidth tiers (>= 250 GB/s).
    pub fn is_high_throughput_gpu(&self) -> bool {
        self.family != TargetFamily::Cpu && self.estimated_bandwidth_gbs >= 250.0
    }

    /// Preferred 1D GEMV workgroup size based on subgroup width, LDS pressure, and output rows.
    pub fn preferred_gemv_cube_dim(&self, rows: usize) -> u32 {
        if self.family == TargetFamily::AppleSilicon
            || self.family == TargetFamily::ArmMali
            || (self.max_shared_mem_bytes <= 32 * 1024 && self.plane_dim <= 32)
            || rows <= 512
        {
            128
        } else {
            256
        }
    }

    /// Preferred workgroup size for row-quad/row-pair vectorized decode kernels.
    pub fn preferred_row4_cube_dim(&self) -> u32 {
        if self.plane_dim >= 64 && self.max_shared_mem_bytes <= 32 * 1024 {
            128
        } else {
            256
        }
    }

    /// Periodic layer sync interval for batched prefill (`None` when single end-of-forward sync suffices).
    pub fn periodic_batch_sync_stride(&self) -> Option<usize> {
        match self.family {
            TargetFamily::QualcommAdreno => {
                if let Ok(raw) = std::env::var("DUBU_ADRENO_SYNC_STRIDE")
                    && let Ok(n) = raw.trim().parse::<usize>()
                {
                    return if n == 0 { None } else { Some(n) };
                }
                Some(16)
            }
            TargetFamily::AppleSilicon => {
                if let Ok(raw) = std::env::var("DUBU_METAL_SYNC_STRIDE")
                    && let Ok(n) = raw.trim().parse::<usize>()
                {
                    return if n == 0 { None } else { Some(n) };
                }
                Some(4)
            }
            _ => None,
        }
    }

    /// Whether batched prefill should periodically sync to avoid mobile/Windows/Metal watchdog timeouts.
    pub fn needs_periodic_batch_sync(&self) -> bool {
        self.periodic_batch_sync_stride().is_some()
    }

    /// Overlay persisted calibration measurements (`STREAM` BW and tuned dispatch thresholds).
    pub fn apply_calibration(&mut self, cal: &HardwareCalibration) {
        if cal.measured_stream_read_gbs.is_finite() && cal.measured_stream_read_gbs > 1.0 {
            self.measured_stream_read_gbs = Some(cal.measured_stream_read_gbs);
            self.estimated_bandwidth_gbs = self
                .estimated_bandwidth_gbs
                .max(cal.measured_stream_read_gbs);
        }
        if let Some(b) = cal.dense_gemv_max_batch
            && b >= 1
        {
            self.dense_gemv_max_batch = b.min(32);
        }
        if let Some(ks) = cal.q4k_ksplit
            && ks >= 1
        {
            self.q4k_ksplit = ks.min(8);
        }
        if let Some(pad) = cal.kv_row_pad_bytes {
            self.kv_row_pad_bytes = pad;
        }
    }

    /// Realized single-node memory bandwidth estimate (GB/s) used for heterogeneous cluster
    /// layer placement and TP vs PP auto-selection. Uses calibrated `STREAM` measurement when
    /// available, else scales raw peak spec by realistic backend efficiency.
    pub fn effective_bandwidth_gbs(&self) -> f64 {
        if let Some(measured) = self.measured_stream_read_gbs
            && measured.is_finite()
            && measured > 1.0
        {
            return measured;
        }
        let factor = if self.family == TargetFamily::QualcommAdreno && !self.supports_f16 {
            0.52
        } else if self.family == TargetFamily::AppleSilicon && self.backend_name == "metal-native" {
            0.84
        } else {
            0.80
        };
        (self.estimated_bandwidth_gbs * factor).max(1.0)
    }

    /// Hardware-agnostic compute/graph/residency plan automatically derived for the running platform.
    /// Keeps `.dubu` artifacts purely size-based (`20gb`, `28gb`, ...) while letting each
    /// runtime host pick optimal kernels, batch caps, sync cadences, and heap-safe KV fallbacks.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_plan(
        &self,
        system_ram_bytes: u64,
        supports_native_dp4a: bool,
        supports_cmma_f16: bool,
        supports_cmma8_f16: bool,
        supports_cmma_xmx: bool,
        supports_metal4_tensor_ops: bool,
        max_alloc_bytes: u64,
    ) -> ComputePlan {
        let mut disable_heap_cap = false;
        let mut heap_override = None;
        if let Ok(raw) = std::env::var("DUBU_GPU_HEAP_CAP_GB") {
            let trimmed = raw.trim().to_ascii_lowercase();
            if matches!(trimmed.as_str(), "0" | "off" | "none" | "unlimited") {
                disable_heap_cap = true;
            } else if let Ok(gb) = trimmed.parse::<f64>()
                && gb.is_finite()
                && gb > 0.0
            {
                heap_override = Some((gb * (1024.0 * 1024.0 * 1024.0)) as u64);
            }
        }
        if !disable_heap_cap
            && heap_override.is_none()
            && cfg!(target_os = "windows")
            && self.backend_name.to_ascii_lowercase().starts_with("wgpu")
            && self.unified_memory
            && self.family != TargetFamily::Cpu
            && let Some(wddm) = crate::core::memory::WddmMemoryInfo::detect()
        {
            heap_override = Some(wddm.effective_gpu_heap_cap_bytes(&self.backend_name));
        }
        let mut plan = self.compute_plan_for_os(
            std::env::consts::OS,
            system_ram_bytes,
            supports_native_dp4a,
            supports_cmma_f16,
            supports_cmma8_f16,
            supports_cmma_xmx,
            supports_metal4_tensor_ops,
            max_alloc_bytes,
            heap_override,
        );
        if disable_heap_cap {
            plan.device_local_heap_cap_bytes = None;
            plan.prefer_ssd_offload_tables = system_ram_bytes <= 64 * 1024 * 1024 * 1024;
        }
        plan
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_plan_for_os(
        &self,
        os: &str,
        system_ram_bytes: u64,
        supports_native_dp4a: bool,
        supports_cmma_f16: bool,
        supports_cmma8_f16: bool,
        supports_cmma_xmx: bool,
        supports_metal4_tensor_ops: bool,
        max_alloc_bytes: u64,
        heap_cap_override_bytes: Option<u64>,
    ) -> ComputePlan {
        let allocatable =
            crate::core::memory::MemoryBudget::for_system(system_ram_bytes).allocatable_bytes();
        let allocatable_gib = allocatable / (1024 * 1024 * 1024);
        let size_profile = select_size_profile_name(1, allocatable_gib);

        let decode_kernel_path = if supports_native_dp4a {
            DecodeKernelPath::Dp4aRowQuad
        } else {
            DecodeKernelPath::BitwiseRowQuad
        };
        let prefill_graph_path = if supports_cmma_f16 {
            PrefillGraphPath::Wmma16x16
        } else if supports_metal4_tensor_ops {
            PrefillGraphPath::Metal4CooperativeTensor
        } else if supports_cmma8_f16 {
            PrefillGraphPath::AppleCmma8x8
        } else if supports_cmma_xmx {
            PrefillGraphPath::IntelXmx8x16
        } else {
            PrefillGraphPath::TiledF32
        };
        let sync_graph_policy = if let Some(every_n_layers) = self.periodic_batch_sync_stride() {
            SyncGraphPolicy::PeriodicLayerSync { every_n_layers }
        } else {
            SyncGraphPolicy::EndOfForwardOnly
        };
        let max_safe_prefill_batch =
            self.safe_max_prefill_batch(system_ram_bytes, supports_cmma_f16);
        let backend_lower = self.backend_name.to_ascii_lowercase();
        let device_local_heap_cap_bytes = heap_cap_override_bytes.or_else(|| {
            if os.eq_ignore_ascii_case("windows")
                && backend_lower.starts_with("wgpu")
                && self.unified_memory
                && self.family != TargetFamily::Cpu
            {
                Some(((system_ram_bytes as f64) * 0.53) as u64)
            } else {
                None
            }
        });
        let chunk_tensors_above_bytes = if max_alloc_bytes > 0 {
            max_alloc_bytes
        } else {
            4 * 1024 * 1024 * 1024
        };
        ComputePlan {
            size_profile,
            decode_kernel_path,
            prefill_graph_path,
            sync_graph_policy,
            max_safe_prefill_batch,
            chunk_tensors_above_bytes,
            device_local_heap_cap_bytes,
            auto_kv_fallback: self.unified_memory && self.family != TargetFamily::Cpu,
            prefer_ssd_offload_tables: system_ram_bytes <= 64 * 1024 * 1024 * 1024
                || device_local_heap_cap_bytes.is_some(),
        }
    }

    /// Safe upper prefill microbatch bound preventing WDDM TDR and Metal command-buffer timeouts
    /// while saturating WMMA/tensor cores on workstation GPUs.
    pub fn safe_max_prefill_batch(&self, system_ram_bytes: u64, supports_cmma_f16: bool) -> usize {
        const GIB: u64 = 1024 * 1024 * 1024;
        match self.family {
            TargetFamily::AppleSilicon => {
                if let Ok(raw) = std::env::var("DUBU_METAL_MAX_PREFILL_BATCH")
                    && let Ok(n) = raw.trim().parse::<usize>()
                    && n > 0
                {
                    return n;
                }
                if system_ram_bytes <= 32 * GIB {
                    32
                } else if system_ram_bytes < 96 * GIB {
                    if self.is_apple_m5_plus() { 128 } else { 64 }
                } else if system_ram_bytes < 160 * GIB {
                    if self.is_apple_m5_plus() { 512 } else { 128 }
                } else if self.is_apple_m5_plus() {
                    2048
                } else {
                    512
                }
            }
            TargetFamily::QualcommAdreno => 64,
            TargetFamily::AmdRdnaUma | TargetFamily::AmdDiscrete | TargetFamily::NvidiaGpu => {
                let tier = if system_ram_bytes < 64 * GIB {
                    512
                } else if system_ram_bytes < 96 * GIB {
                    1024
                } else if system_ram_bytes < 160 * GIB {
                    1536
                } else {
                    2048
                };
                if supports_cmma_f16 || self.supports_cmma {
                    tier
                } else {
                    tier.min(512)
                }
            }
            TargetFamily::IntelGpu => {
                if (supports_cmma_f16 || self.supports_cmma) && system_ram_bytes >= 32 * GIB {
                    512
                } else if system_ram_bytes < 64 * GIB {
                    128
                } else {
                    256
                }
            }
            TargetFamily::ArmMali | TargetFamily::GenericGpu => 64,
            TargetFamily::Cpu => 32,
        }
    }

    /// Override `estimated_bandwidth_gbs` using measured/SMBIOS multi-channel topology when available.
    pub fn calibrate_bandwidth_from_topology(
        &mut self,
        topo: &crate::core::memory::MemoryTopology,
    ) {
        if !self.unified_memory || topo.peak_interleaved_bandwidth_gbs <= 0.0 {
            return;
        }
        // Windows SMBIOS on soldered LPDDR5x UMA systems often reports a single aggregated Type 17
        // DIMM entry whose naive 64-bit/4-byte-width calculation severely under-reports true multi-channel BW.
        let is_explicit_override = topo.source == "env:DUBU_MEMORY_CHANNELS";
        let single_bank_underreport = topo.populated_channels <= 1
            && !is_explicit_override
            && topo.peak_interleaved_bandwidth_gbs < self.estimated_bandwidth_gbs * 0.5;
        if !single_bank_underreport {
            self.estimated_bandwidth_gbs = topo.peak_interleaved_bandwidth_gbs;
        }
    }

    /// Enrich a discovered [`crate::topo::ResourceGraph`] with this compute device's measured or
    /// profiled bandwidth, compute throughput, and memory-backing aliasing.
    ///
    /// UMA devices (`self.unified_memory == true`) always alias onto host `BackingGroupId(0)` so
    /// physical capacity is never double-counted. Discrete GPUs create or reuse a separate
    /// `Gddr`/`Hbm` backing pool coupled via a `PcieRoot` contention group and DMA link.
    pub fn enrich_resource_graph(
        &self,
        graph: &mut crate::topo::ResourceGraph,
        max_alloc_bytes: u64,
    ) -> (crate::topo::ComputeNodeId, crate::topo::AllocDomainId) {
        use crate::topo::{
            AllocDomain, AllocDomainId, BackingGroup, BackingGroupId, BackingKind, CoherenceMode,
            ComputeKind, ComputeNode, ComputeNodeId, ContentionGroup, ContentionGroupId,
            ContentionKind, InlineContentionGroups, LinkEdge, LinkId, MappingAlias, ProvenanceTag,
            TransferMechanism,
        };

        if self.family == TargetFamily::Cpu {
            let cpu_id = graph
                .compute_nodes
                .iter()
                .find(|c| c.kind == ComputeKind::Cpu)
                .map_or(ComputeNodeId(0), |c| c.id);
            let host_dom = graph
                .alloc_domains
                .first()
                .map_or(AllocDomainId(0), |d| d.id);
            return (cpu_id, host_dom);
        }

        let eff_bw = self.effective_bandwidth_gbs().max(1.0) * 1.0e9;
        let tflops = self.estimated_tflops_fp16.max(0.1);
        let tops_int8 = tflops * 2.0;
        let host_bg_id = graph
            .backing_groups
            .first()
            .map_or(BackingGroupId(0), |b| b.id);
        let host_dom_id = graph
            .alloc_domains
            .first()
            .map_or(AllocDomainId(0), |d| d.id);

        if self.unified_memory {
            if let Some(bg) = graph.backing_groups.first_mut()
                && matches!(bg.kind, BackingKind::DdrNuma)
            {
                bg.kind = BackingKind::LpddrUma;
            }
            let mem_cg_id = if let Some(cg) = graph
                .contention_groups
                .iter_mut()
                .find(|g| g.kind == ContentionKind::MemController)
            {
                cg.agg_bw_bytes_per_sec = cg.agg_bw_bytes_per_sec.max(eff_bw);
                cg.id
            } else {
                let id = ContentionGroupId(graph.contention_groups.len() as u32);
                graph.contention_groups.push(ContentionGroup {
                    id,
                    name: "uma_mem_ctrl".to_owned(),
                    kind: ContentionKind::MemController,
                    agg_bw_bytes_per_sec: eff_bw,
                    max_power_watts: None,
                    active_load_ewma: 0.0,
                });
                id
            };

            let host_phys = graph
                .backing_group(host_bg_id)
                .map_or(0, |b| b.physical_bytes);
            let dom_id = if let Some(dom) = graph
                .alloc_domains
                .iter_mut()
                .find(|d| d.backing == host_bg_id && d.id != host_dom_id)
            {
                if max_alloc_bytes > 0 && host_phys > 0 {
                    let capped = max_alloc_bytes.min(host_phys);
                    dom.domain_cap_bytes =
                        Some(dom.domain_cap_bytes.map_or(capped, |c| c.min(capped)));
                }
                dom.id
            } else {
                let id = AllocDomainId(graph.alloc_domains.len() as u32);
                let cap = (max_alloc_bytes > 0 && host_phys > 0)
                    .then_some(max_alloc_bytes.min(host_phys));
                graph.alloc_domains.push(AllocDomain {
                    id,
                    name: format!("{}_uma", self.backend_name),
                    backing: host_bg_id,
                    alignment_bytes: 4096,
                    domain_cap_bytes: cap,
                    pinned_dma_capable: true,
                    direct_io_capable: false,
                    supports_inline_bypass: false,
                    virtual_addr_space: id.0,
                });
                id
            };

            let gpu_id = if let Some(node) = graph
                .compute_nodes
                .iter_mut()
                .find(|c| c.kind == ComputeKind::IntegratedGpu)
            {
                node.name = self.name.clone();
                node.effective_tflops_fp16 = tflops;
                node.effective_tops_int8 = tops_int8;
                node.contention_groups = InlineContentionGroups::from([mem_cg_id]);
                node.id
            } else {
                let id = ComputeNodeId(graph.compute_nodes.len() as u32);
                graph.compute_nodes.push(ComputeNode {
                    id,
                    name: self.name.clone(),
                    kind: ComputeKind::IntegratedGpu,
                    effective_tflops_fp16: tflops,
                    effective_tops_int8: tops_int8,
                    dispatch_overhead_us: 250.0,
                    max_power_watts: None,
                    contention_groups: InlineContentionGroups::from([mem_cg_id]),
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "device_profile".to_owned(),
                    },
                });
                id
            };

            if let Some(alias) = graph
                .mapping_aliases
                .iter_mut()
                .find(|a| a.compute == gpu_id && a.domain == dom_id)
            {
                alias.coherence = CoherenceMode::HardwareCoherent;
                alias.effective_bw_bytes_per_sec = eff_bw;
            } else {
                graph.mapping_aliases.push(MappingAlias {
                    compute: gpu_id,
                    domain: dom_id,
                    coherence: CoherenceMode::HardwareCoherent,
                    effective_bw_bytes_per_sec: eff_bw,
                    fixed_latency_us: 0.25,
                });
            }

            if !graph
                .links
                .iter()
                .any(|l| l.src == host_dom_id && l.dst == dom_id)
            {
                let link_id = LinkId(graph.links.len() as u32);
                graph.links.push(LinkEdge {
                    id: link_id,
                    name: "host_to_igpu_uma".to_owned(),
                    src: host_dom_id,
                    dst: dom_id,
                    mechanism: TransferMechanism::ZeroCopyView,
                    coherence: CoherenceMode::HardwareCoherent,
                    eff_bw_bytes_per_sec: eff_bw,
                    fixed_latency_us: 0.25,
                    min_efficient_bytes: 64,
                    max_queue_depth: 64,
                    contention_groups: InlineContentionGroups::from([mem_cg_id]),
                    supports_multi_hop: true,
                    verified: true,
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "device_profile".to_owned(),
                    },
                });
            }
            return (gpu_id, dom_id);
        }

        // Discrete GPU: ensure a distinct VRAM BackingGroup (Hbm or Gddr) + PcieRoot + DMA link.
        let lower = self.name.to_ascii_lowercase();
        let is_hbm = contains_any(
            &lower,
            &[
                "a100", "h100", "h200", "b100", "b200", "b300", "gb200", "mi300", "mi325", "mi350",
                "mi355", "gh200",
            ],
        );
        let vram_kind = if is_hbm {
            BackingKind::Hbm
        } else {
            BackingKind::Gddr
        };
        let default_vram = if is_hbm {
            80u64 << 30
        } else {
            max_alloc_bytes.max(16u64 << 30)
        };
        let vram_bg_id = if let Some(bg) = graph
            .backing_groups
            .iter_mut()
            .find(|b| matches!(b.kind, BackingKind::Gddr | BackingKind::Hbm))
        {
            bg.kind = vram_kind;
            bg.id
        } else {
            let id = BackingGroupId(graph.backing_groups.len() as u32);
            graph.backing_groups.push(BackingGroup {
                id,
                name: format!("{}_vram", self.backend_name),
                kind: vram_kind,
                physical_bytes: default_vram,
                os_reserved_bytes: (default_vram / 10).min(2u64 << 30),
                endurance_budget_bytes_per_day: None,
                allocatable_subregions: true,
                fast_interleaved_bytes: None,
                slow_tail_bytes: 0,
                provenance: ProvenanceTag::OsDiscovery {
                    source: "device_profile".to_owned(),
                },
            });
            id
        };

        let vram_phys = graph
            .backing_group(vram_bg_id)
            .map_or(default_vram, |b| b.physical_bytes);
        let vram_dom_id = if let Some(dom) = graph
            .alloc_domains
            .iter_mut()
            .find(|d| d.backing == vram_bg_id)
        {
            dom.id
        } else {
            let id = AllocDomainId(graph.alloc_domains.len() as u32);
            graph.alloc_domains.push(AllocDomain {
                id,
                name: format!("{}_vram_domain", self.backend_name),
                backing: vram_bg_id,
                alignment_bytes: 256,
                domain_cap_bytes: (max_alloc_bytes > 0).then_some(max_alloc_bytes.min(vram_phys)),
                pinned_dma_capable: true,
                direct_io_capable: false,
                supports_inline_bypass: false,
                virtual_addr_space: id.0,
            });
            id
        };

        let pcie_cg_id = if let Some(cg) = graph
            .contention_groups
            .iter()
            .find(|g| g.kind == ContentionKind::PcieRoot)
        {
            cg.id
        } else {
            let id = ContentionGroupId(graph.contention_groups.len() as u32);
            graph.contention_groups.push(ContentionGroup {
                id,
                name: "pcie_root".to_owned(),
                kind: ContentionKind::PcieRoot,
                agg_bw_bytes_per_sec: 52_000_000_000.0,
                max_power_watts: None,
                active_load_ewma: 0.0,
            });
            id
        };
        let host_mem_cg = graph
            .contention_groups
            .iter()
            .find(|g| g.kind == ContentionKind::MemController)
            .map(|g| g.id);

        let gpu_id = if let Some(node) = graph
            .compute_nodes
            .iter_mut()
            .find(|c| c.kind == ComputeKind::DiscreteGpu)
        {
            node.name = self.name.clone();
            node.effective_tflops_fp16 = tflops;
            node.effective_tops_int8 = tops_int8;
            node.contention_groups = InlineContentionGroups::from([pcie_cg_id]);
            node.id
        } else {
            let id = ComputeNodeId(graph.compute_nodes.len() as u32);
            graph.compute_nodes.push(ComputeNode {
                id,
                name: self.name.clone(),
                kind: ComputeKind::DiscreteGpu,
                effective_tflops_fp16: tflops,
                effective_tops_int8: tops_int8,
                dispatch_overhead_us: 15.0,
                max_power_watts: None,
                contention_groups: InlineContentionGroups::from([pcie_cg_id]),
                provenance: ProvenanceTag::OsDiscovery {
                    source: "device_profile".to_owned(),
                },
            });
            id
        };

        if let Some(alias) = graph
            .mapping_aliases
            .iter_mut()
            .find(|a| a.compute == gpu_id && a.domain == vram_dom_id)
        {
            alias.effective_bw_bytes_per_sec = eff_bw;
        } else {
            graph.mapping_aliases.push(MappingAlias {
                compute: gpu_id,
                domain: vram_dom_id,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: eff_bw,
                fixed_latency_us: 0.3,
            });
        }

        if !graph
            .links
            .iter()
            .any(|l| l.src == host_dom_id && l.dst == vram_dom_id)
        {
            let mut cgs = InlineContentionGroups::from([pcie_cg_id]);
            if let Some(mcg) = host_mem_cg {
                let _ = cgs.push(mcg);
            }
            let link_id = LinkId(graph.links.len() as u32);
            graph.links.push(LinkEdge {
                id: link_id,
                name: "host_to_vram_dma".to_owned(),
                src: host_dom_id,
                dst: vram_dom_id,
                mechanism: TransferMechanism::Dma,
                coherence: CoherenceMode::NoneExplicitCopyOnly,
                eff_bw_bytes_per_sec: 52_000_000_000.0,
                fixed_latency_us: 15.0,
                min_efficient_bytes: 4096,
                max_queue_depth: 64,
                contention_groups: cgs,
                supports_multi_hop: true,
                verified: true,
                provenance: ProvenanceTag::OsDiscovery {
                    source: "device_profile".to_owned(),
                },
            });
        }

        (gpu_id, vram_dom_id)
    }
}

#[cfg(test)]
mod intel_detect_tests {
    use super::*;

    #[test]
    fn detects_panther_lake_4xe3_by_pci_id_and_fingerprint() {
        for name in [
            "Intel(R) Graphics (spirv_32902_45216)",
            "Intel(R) Graphics (PCI 8086:b0a0)",
        ] {
            let p = DeviceProfile::detect(name, "wgpu-vulkan", 32, 49152, true, true);
            assert_eq!(p.family, TargetFamily::IntelGpu);
            assert!(p.unified_memory);
            assert_eq!(p.last_level_cache_bytes, 4 * 1024 * 1024);
            assert_eq!(p.max_shared_mem_bytes, 49152);
            assert_eq!(p.plane_dim, 32);
        }
    }
}
