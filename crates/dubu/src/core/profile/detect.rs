use super::calibration::{HardwareCalibration, RdmaLinkCalibration};
use super::plan::{
    ArchGen, ComputePlan, DecodeKernelPath, HardwareCapabilities, MmaKind, PrefillGraphPath,
    SyncGraphPolicy, select_size_profile_name,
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
fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn has_token(lower: &str, tok: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|t| t == tok)
}

/// Parse AMD numeric GFX ISA generation (`gfx942` -> 942, `gfx1151` -> 1151, `gfx1201` -> 1201, `gfx1300` -> 1300).
pub(crate) fn parse_amd_gfx(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix("gfx") {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if (3..=4).contains(&digits.len())
                && let Ok(val) = digits.parse::<u32>()
            {
                return Some(val);
            }
        }
    }
    None
}

/// Parse NVIDIA numeric SM compute capability (`sm_75` -> 75, `sm_89` -> 89, `sm_120` -> 120, `sm_130` -> 130).
pub(crate) fn parse_nvidia_sm(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let rest = tok
            .strip_prefix("sm_")
            .or_else(|| tok.strip_prefix("sm").filter(|r| !r.is_empty()));
        if let Some(rest) = rest {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if (2..=3).contains(&digits.len())
                && let Ok(val) = digits.parse::<u32>()
            {
                return Some(val);
            }
        }
    }
    None
}

/// Parse Apple Silicon M-series numeric generation (`m1` -> 1, `m5` -> 5, `m6` -> 6, `m7` -> 7, ...).
pub(crate) fn parse_apple_m_gen(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix('m')
            && (1..=2).contains(&rest.len())
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(val) = rest.parse::<u32>()
            && val >= 1
        {
            return Some(val);
        }
    }
    None
}

/// Parse Intel Xe numeric generation (`xe2` -> 2, `xe3` -> 3, `xe4` -> 4, `xe5` -> 5, ...).
pub(crate) fn parse_intel_xe_gen(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix("xe")
            && (1..=2).contains(&rest.len())
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(val) = rest.parse::<u32>()
            && val >= 1
        {
            return Some(val);
        }
    }
    if lower.contains("druid") {
        Some(5)
    } else if contains_any(lower, &["celestial", "c770", "c580", "c570"]) {
        Some(4)
    } else if contains_any(lower, &["panther", "b390", "b0a0", "45216"]) {
        Some(3)
    } else if contains_any(
        lower,
        &[
            "battlemage",
            "lunar",
            "b770",
            "b580",
            "b570",
            "140v",
            "130v",
        ],
    ) {
        Some(2)
    } else if contains_any(
        lower,
        &["alchemist", "meteor", "arrow", "a770", "a750", "a580"],
    ) {
        Some(1)
    } else {
        None
    }
}

/// Parse Qualcomm Snapdragon X / Adreno numeric generation (`x1-85` -> 1, `x2-90` -> 2, `x3` -> 3, `x4` -> 4).
pub(crate) fn parse_adreno_x_gen(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix('x') {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if (1..=2).contains(&digits.len())
                && (rest.len() == digits.len() || rest[digits.len()..].starts_with('e'))
                && let Ok(val) = digits.parse::<u32>()
                && val >= 1
            {
                return Some(val);
            }
        }
    }
    None
}

/// Parse ARM Mali / Immortalis G-series numeric generation (`g715` -> 715, `g925` -> 925, `g1025` -> 1025).
pub(crate) fn parse_mali_g_gen(lower: &str) -> Option<u32> {
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok.strip_prefix('g')
            && (3..=4).contains(&rest.len())
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(val) = rest.parse::<u32>()
        {
            return Some(val);
        }
    }
    None
}

impl DeviceProfile {
    /// True on Apple M5/M6/M7+ silicon exposing GPU Neural Accelerators (Metal 4 cooperative tensors).
    #[inline]
    pub fn is_apple_m5_plus(&self) -> bool {
        if self.family != TargetFamily::AppleSilicon {
            return false;
        }
        if let Some(arch) = self.arch_gen {
            return arch.is_apple_m5_plus();
        }
        parse_apple_m_gen(&self.name.to_ascii_lowercase()).is_some_and(|g| g >= 5)
    }

    /// Detect the best device profile from runtime adapter properties using forward-compatible
    /// numeric ISA generation parsing first and SKU names only as optional refinements.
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
            let cores = std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(8);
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
                arch_gen: None,
                estimated_compute_units: cores,
                calibrated_tflops_fp16: None,
                calibrated_tflops_int8: None,
                calibrated_gemv_rpp: None,
                calibrated_tile_bk: None,
                calibrated_rdma_link: None,
            };
        }

        // 1. NVIDIA (check before Apple so "Tesla M4" / "Quadro M4000" never misclassify;
        // match "tegra"/"orin"/"thor" as whole tokens so "integrated" never matches "tegra")
        if parse_nvidia_sm(&lower).is_some()
            || has_token(&lower, "tegra")
            || has_token(&lower, "orin")
            || has_token(&lower, "thor")
            || contains_any(
                &lower,
                &[
                    "nvidia",
                    "geforce",
                    "rtx",
                    "gtx",
                    "quadro",
                    "tesla",
                    "rubin",
                    "gb10",
                    "gb200",
                    "gb300",
                    "gr200",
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
                    "jetson",
                ],
            )
        {
            return Self::for_nvidia_with_hint(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
                unified_memory,
            );
        }

        // 2. Intel Arc / Iris / Xe (Alchemist..Panther Lake..Celestial/Druid Xe4+)
        if parse_intel_xe_gen(&lower).is_some()
            || contains_any(
                &lower,
                &[
                    "intel",
                    "arc ",
                    "battlemage",
                    "celestial",
                    "druid",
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
            )
        {
            return Self::for_intel_with_hint(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
                unified_memory,
            );
        }

        // 3. Qualcomm Adreno (check before generic GPU)
        if contains_any(
            &lower,
            &[
                "adreno",
                "qualcomm",
                "snapdragon",
                "x4-",
                "x4 ",
                "x3-",
                "x3 ",
                "x2-90",
                "x2-",
                "x1-85",
            ],
        ) || lower.ends_with(" x3")
            || lower.ends_with(" x4")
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

        // 5. AMD (Strix/Gorgon Halo UMA, Ryzen AI iGPUs, RDNA 3/4/5+ UDNA & CDNA 3/4+)
        if parse_amd_gfx(&lower).is_some()
            || contains_any(
                &lower,
                &[
                    "amd", "radeon", "instinct", "udna", "rdna", "strix", "gorgon", "krackan",
                    "8060s", "8050s", "8040s", "890m", "880m", "860m", "840m", "780m", "760m",
                    "rx 9070", "rx 9060", "r9700", "rx 7900", "mi300", "mi325", "mi350", "mi355",
                ],
            )
        {
            return Self::for_amd(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
                unified_memory,
            );
        }

        // 6. Apple Silicon (explicit "apple", Metal backend + M<N>, or M<N> Pro/Max/Ultra)
        let has_apple_m = parse_apple_m_gen(&lower).is_some();
        if lower.contains("apple")
            || (backend_lower.contains("metal") && has_apple_m)
            || (has_apple_m && contains_any(&lower, &["pro", "max", "ultra"]))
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
            estimated_bandwidth_gbs: if supports_cmma && max_shared_mem_bytes >= 65536 {
                256.0
            } else {
                100.0
            },
            estimated_tflops_fp16: if supports_cmma { 32.0 } else { 10.0 },
            last_level_cache_bytes: if max_shared_mem_bytes >= 65536 {
                32 * 1024 * 1024
            } else {
                8 * 1024 * 1024
            },
            supports_f16: true,
            supports_cmma,
            unified_memory,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
            measured_stream_read_gbs: None,
            arch_gen: None,
            estimated_compute_units: if supports_cmma { 32 } else { 16 },
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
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
        let gfx_num = parse_amd_gfx(&lower).or_else(|| {
            if contains_any(&lower, &["udna", "rdna 5", "rdna5"]) {
                Some(1300)
            } else if contains_any(
                &lower,
                &["rdna 4", "rdna4", "rx 9", "9070", "9060", "r9700"],
            ) {
                Some(1200)
            } else if lower.contains("gorgon") {
                Some(1153)
            } else if contains_any(&lower, &["strix halo", "8060s", "8050s", "8040s"]) {
                Some(1151)
            } else if contains_any(&lower, &["strix point", "890m"]) {
                Some(1150)
            } else if contains_any(&lower, &["780m", "760m"]) {
                Some(1103)
            } else if contains_any(&lower, &["rx 7", "7900"]) {
                Some(1100)
            } else if contains_any(&lower, &["mi355", "mi350"]) {
                Some(950)
            } else if contains_any(&lower, &["mi325", "mi300", "instinct"]) {
                Some(942)
            } else {
                None
            }
        });
        let arch_gen = gfx_num.map(ArchGen::AmdGfx);

        let is_halo = matches!(gfx_num, Some(1151..=1153))
            || contains_any(&lower, &["8060s", "8050s", "8040s", "strix halo", "gorgon"]);
        if is_halo {
            let (bw, tflops) = if matches!(gfx_num, Some(1152..=1153)) || lower.contains("gorgon") {
                (307.2, 64.0)
            } else {
                (256.0, 59.0)
            };
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdRdnaUma,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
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
                arch_gen,
                estimated_compute_units: 40,
                calibrated_tflops_fp16: None,
                calibrated_tflops_int8: None,
                calibrated_gemv_rpp: None,
                calibrated_tile_bk: None,
                calibrated_rdma_link: None,
            };
        }

        let is_cdna = gfx_num.is_some_and(|g| (900..1000).contains(&g))
            || contains_any(&lower, &["mi355", "mi350", "mi325", "mi300", "instinct"]);
        let known_discrete_amd = contains_any(
            &lower,
            &[
                "rx 9",
                "rx 7",
                "rx 6",
                "9070",
                "9060",
                "r9700",
                "7900",
                "radeon pro w",
            ],
        );
        let is_future_rdna_uma =
            unified_hint && !known_discrete_amd && !is_cdna && gfx_num.is_some_and(|g| g >= 1200);
        if is_future_rdna_uma {
            let (bw, tflops) = if gfx_num.is_some_and(|g| g >= 1300) {
                (384.0, 96.0)
            } else {
                (307.2, 72.0)
            };
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdRdnaUma,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
                max_shared_mem_bytes: max_shared_mem_bytes.max(65536),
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
                arch_gen,
                estimated_compute_units: 48,
                calibrated_tflops_fp16: None,
                calibrated_tflops_int8: None,
                calibrated_gemv_rpp: None,
                calibrated_tile_bk: None,
                calibrated_rdma_link: None,
            };
        }

        let is_rdna_discrete = known_discrete_amd
            || (!unified_hint
                && (gfx_num.is_some_and(|g| g >= 1200 || (1100..=1102).contains(&g))
                    || contains_any(&lower, &["udna", "rdna 5", "rdna5"])));
        if is_cdna || is_rdna_discrete {
            let is_cdna4_plus = gfx_num.is_some_and(|g| (950..1000).contains(&g))
                || contains_any(&lower, &["mi355", "mi350"]);
            let is_udna_plus = gfx_num.is_some_and(|g| g >= 1300);
            let (bw, tflops, cus) = if is_cdna4_plus {
                (8000.0, 2300.0, 256)
            } else if lower.contains("mi325") {
                (6000.0, 1300.0, 304)
            } else if is_cdna {
                (5300.0, 1300.0, 304)
            } else if is_udna_plus {
                (1024.0, 160.0, 96)
            } else if contains_any(&lower, &["7900", "gfx1100"]) {
                (960.0, 122.0, 96)
            } else if gfx_num.is_some_and(|g| g >= 1200) || contains_any(&lower, &["9070", "r9700"])
            {
                (640.0, 97.0, 64)
            } else {
                (480.0, 52.0, 48)
            };
            let default_plane = if is_cdna { 64 } else { 32 };
            let llc = if is_cdna {
                256 * 1024 * 1024
            } else if is_udna_plus || contains_any(&lower, &["7900", "gfx1100"]) {
                96 * 1024 * 1024
            } else {
                64 * 1024 * 1024
            };
            let lds_floor = if is_cdna4_plus { 163840 } else { 65536 };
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
                arch_gen,
                estimated_compute_units: cus,
                calibrated_tflops_fp16: None,
                calibrated_tflops_int8: None,
                calibrated_gemv_rpp: None,
                calibrated_tile_bk: None,
                calibrated_rdma_link: None,
            };
        }

        // Smaller RDNA UMA iGPUs (Strix Point / Krackan / Phoenix / Hawk Point) or generic unified Radeon.
        let is_mobile_igpu = matches!(gfx_num, Some(1150 | 1103))
            || contains_any(
                &lower,
                &[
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
            let is_gfx1150 = gfx_num == Some(1150) || contains_any(&lower, &["gfx1150", "890m"]);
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
                arch_gen,
                estimated_compute_units: 16,
                calibrated_tflops_fp16: None,
                calibrated_tflops_int8: None,
                calibrated_gemv_rpp: None,
                calibrated_tile_bk: None,
                calibrated_rdma_link: None,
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
            arch_gen,
            estimated_compute_units: 36,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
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

    /// Apple Silicon M1..M7+ Base/Pro/Max/Ultra UMA (32-wide simdgroup, numeric M-gen scaling).
    pub fn for_apple_silicon(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let m_gen = parse_apple_m_gen(&lower);
        let arch_gen = m_gen.map(ArchGen::AppleM);
        let is_m4 = m_gen == Some(4);
        let is_m5_plus = m_gen.is_some_and(|g| g >= 5);
        let is_m6_plus = m_gen.is_some_and(|g| g >= 6);
        let (bw, tflops, llc, max_gemv_b, cus) = if lower.contains("ultra") {
            let (bw, tflops) = if is_m6_plus {
                (1400.0, 340.0)
            } else if is_m5_plus {
                (1200.0, 260.0)
            } else if is_m4 {
                (1092.0, 72.0)
            } else {
                (800.0, 54.0)
            };
            (bw, tflops, 64 * 1024 * 1024, 8, 80)
        } else if lower.contains("max") {
            let (bw, tflops) = if is_m6_plus {
                (700.0, 170.0)
            } else if is_m5_plus {
                (614.4, 130.0)
            } else if is_m4 {
                (546.0, 36.0)
            } else {
                (400.0, 27.0)
            };
            (bw, tflops, 32 * 1024 * 1024, 8, 40)
        } else if lower.contains("pro") {
            let (bw, tflops) = if is_m6_plus {
                (350.0, 85.0)
            } else if is_m5_plus {
                (307.2, 65.0)
            } else {
                (273.0, 18.0)
            };
            (bw, tflops, 24 * 1024 * 1024, 6, 20)
        } else if is_m6_plus {
            (180.0, 42.0, 16 * 1024 * 1024, 6, 12)
        } else if is_m5_plus {
            (153.6, 32.0, 16 * 1024 * 1024, 6, 10)
        } else if is_m4 {
            (120.0, 9.2, 16 * 1024 * 1024, 6, 10)
        } else {
            (100.0, 7.0, 16 * 1024 * 1024, 6, 8)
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
            arch_gen,
            estimated_compute_units: cus,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }

    /// Qualcomm Snapdragon X / X2 / X3 / X4+ Adreno (64-wide subgroup, numeric X-gen scaling).
    pub fn for_adreno(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let x_gen = parse_adreno_x_gen(&lower);
        let arch_gen = x_gen.map(ArchGen::AdrenoX);
        let (bw, tflops, ahpm, cus) = match x_gen {
            Some(g) if g >= 4 => (307.2, 24.0, 32 * 1024 * 1024, 24),
            Some(3) => (256.0, 16.0, 24 * 1024 * 1024, 20),
            Some(2) => (228.0, 12.0, 21 * 1024 * 1024, 16),
            _ => (134.4, 4.6, 12 * 1024 * 1024, 12),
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
            arch_gen,
            estimated_compute_units: cus,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }

    /// NVIDIA GeForce / RTX / Data Center / Unified GB10, Jetson Thor, and future Rubin `sm_130+`.
    pub fn for_nvidia(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        Self::for_nvidia_with_hint(
            name,
            backend_name,
            plane_dim,
            max_shared_mem_bytes,
            supports_cmma,
            false,
        )
    }

    fn for_nvidia_with_hint(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
        unified_hint: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let sm_num = parse_nvidia_sm(&lower).or_else(|| {
            if contains_any(&lower, &["rubin", "gr200", "r200", "r100", "6090", "6080"]) {
                Some(130)
            } else if contains_any(&lower, &["gb10", "dgx spark", "rtx spark"]) {
                Some(121)
            } else if contains_any(
                &lower,
                &["5090", "5080", "5070", "5060", "pro 6000", "blackwell"],
            ) {
                Some(120)
            } else if has_token(&lower, "thor") {
                Some(110)
            } else if contains_any(&lower, &["b300", "gb300"]) {
                Some(103)
            } else if contains_any(&lower, &["b200", "b100", "gb200"]) {
                Some(100)
            } else if contains_any(&lower, &["h200", "h100", "gh200", "hopper"]) {
                Some(90)
            } else if contains_any(&lower, &["4090", "4080", "4070", "4060", "l40", "ada"])
                || has_token(&lower, "l4")
            {
                Some(89)
            } else if has_token(&lower, "orin") {
                Some(87)
            } else if contains_any(
                &lower,
                &["3090", "3080", "3070", "3060", "a6000", "a40", "a30", "a10"],
            ) {
                Some(86)
            } else if lower.contains("a100") {
                Some(80)
            } else if has_token(&lower, "t4") {
                Some(75)
            } else {
                None
            }
        });
        let arch_gen = sm_num.map(ArchGen::NvidiaSm);

        let known_discrete_brand = contains_any(&lower, &["tesla", "geforce", "quadro", "gtx"])
            || (lower.contains("rtx") && !lower.contains("spark"));
        let unified = has_token(&lower, "orin")
            || has_token(&lower, "thor")
            || has_token(&lower, "tegra")
            || contains_any(
                &lower,
                &[
                    "gb10",
                    "gb200",
                    "gb300",
                    "gr200",
                    "gh200",
                    "dgx spark",
                    "rtx spark",
                    "grace",
                    "jetson",
                ],
            )
            || (unified_hint && !known_discrete_brand && sm_num.is_some_and(|s| s >= 121));
        let (bw, tflops, cus) = if unified {
            if contains_any(&lower, &["gr200"]) || sm_num.is_some_and(|s| s >= 130) {
                (12000.0, 3500.0, 192)
            } else if contains_any(&lower, &["gb300", "gb200"]) {
                (8000.0, 2250.0, 160)
            } else if lower.contains("gh200") {
                (4000.0, 989.0, 132)
            } else if contains_any(&lower, &["gb10", "dgx spark", "rtx spark", "thor"]) {
                (273.0, 250.0, 48)
            } else {
                (273.0, 100.0, 16)
            }
        } else if sm_num.is_some_and(|s| s >= 130) {
            (2400.0, 650.0, 192)
        } else if contains_any(&lower, &["b300", "b200", "b100"]) {
            (8000.0, 2250.0, 160)
        } else if lower.contains("h200") {
            (4800.0, 989.0, 132)
        } else if lower.contains("h100") {
            (3350.0, 989.0, 132)
        } else if lower.contains("a100") {
            (2039.0, 312.0, 108)
        } else if lower.contains("l40s") {
            (864.0, 362.0, 142)
        } else if lower.contains("l40") {
            (864.0, 181.0, 142)
        } else if has_token(&lower, "l4") {
            (300.0, 121.0, 58)
        } else if has_token(&lower, "t4") {
            (300.0, 65.0, 40)
        } else if contains_any(&lower, &["5090", "pro 6000"]) {
            (1792.0, 419.0, 170)
        } else if lower.contains("4090") {
            (1008.0, 330.0, 128)
        } else if contains_any(&lower, &["5080", "4080"]) {
            (960.0, 220.0, 84)
        } else if lower.contains("5070") {
            (896.0, 180.0, 64)
        } else if lower.contains("3090") {
            (936.0, 142.0, 82)
        } else if lower.contains("3080") {
            (760.0, 119.0, 68)
        } else if lower.contains("a6000") {
            (768.0, 155.0, 84)
        } else if lower.contains("a40") {
            (696.0, 150.0, 84)
        } else if lower.contains("3070") {
            (448.0, 81.0, 46)
        } else if lower.contains("3060") {
            (360.0, 51.0, 28)
        } else {
            (504.0, 110.0, 48)
        };
        let llc = if contains_any(&lower, &["pro 6000"]) || sm_num.is_some_and(|s| s >= 130) {
            128 * 1024 * 1024
        } else if contains_any(&lower, &["b300", "b200", "b100", "gb300", "gb200"]) {
            126 * 1024 * 1024
        } else if contains_any(&lower, &["l40", "5090"]) {
            96 * 1024 * 1024
        } else if lower.contains("4090") {
            72 * 1024 * 1024
        } else if contains_any(&lower, &["h200", "h100", "gh200"]) {
            50 * 1024 * 1024
        } else if has_token(&lower, "l4") {
            48 * 1024 * 1024
        } else if lower.contains("a100") {
            40 * 1024 * 1024
        } else if contains_any(&lower, &["3090", "3080", "a6000", "a40", "a30", "a10"]) {
            6 * 1024 * 1024
        } else if contains_any(&lower, &["3070", "3060"]) {
            4 * 1024 * 1024
        } else if contains_any(&lower, &["gb10", "dgx spark", "rtx spark"]) {
            24 * 1024 * 1024
        } else if has_token(&lower, "orin") || has_token(&lower, "t4") {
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
            arch_gen,
            estimated_compute_units: cus,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }

    /// Intel Arc discrete & Lunar/Panther/Arrow Lake/Celestial/Druid Xe4+ GPU (16-wide Xe subgroup).
    pub fn for_intel(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        Self::for_intel_with_hint(
            name,
            backend_name,
            plane_dim,
            max_shared_mem_bytes,
            supports_cmma,
            true,
        )
    }

    fn for_intel_with_hint(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
        unified_hint: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let xe_gen = parse_intel_xe_gen(&lower);
        let arch_gen = xe_gen.map(ArchGen::IntelXe);
        let explicitly_integrated = contains_any(
            &lower,
            &[
                "integrated",
                "lake",
                "140v",
                "130v",
                "b390",
                "b0a0",
                "45216",
            ],
        );
        let discrete = !explicitly_integrated
            && (contains_any(
                &lower,
                &[
                    "b770",
                    "b580",
                    "b570",
                    "c770",
                    "c580",
                    "c570",
                    "a770",
                    "a750",
                    "a580",
                    "pro b",
                    "pro a",
                    "battlemage",
                    "alchemist",
                    "celestial",
                    "druid",
                    "discrete",
                ],
            ) || (!unified_hint && xe_gen.is_some_and(|g| g >= 2)));
        let is_panther_4xe3 = contains_any(&lower, &["b0a0", "spirv_32902_45216", "_45216"]);
        let (bw, tflops, llc, shared_floor, cus) = if discrete {
            if xe_gen.is_some_and(|g| g >= 4) {
                (640.0, 96.0, 24 * 1024 * 1024, 65536, 32)
            } else if lower.contains("a770") {
                (560.0, 35.0, 16 * 1024 * 1024, 65536, 32)
            } else if lower.contains("b570") {
                (380.0, 48.0, 18 * 1024 * 1024, 65536, 18)
            } else {
                (456.0, 58.0, 18 * 1024 * 1024, 65536, 20)
            }
        } else if is_panther_4xe3 {
            // Panther Lake-H 4-Xe3 (0x8086:0xb0a0): 4 MiB L2, 48 KiB SLM; SMBIOS calibrates actual DDR5/LPDDR5x BW.
            (136.0, 16.0, 4 * 1024 * 1024, 49152, 4)
        } else if xe_gen.is_some_and(|g| g >= 4) {
            (204.8, 36.0, 16 * 1024 * 1024, 49152, 16)
        } else if xe_gen == Some(3) || contains_any(&lower, &["panther", "b390"]) {
            (153.6, 24.0, 16 * 1024 * 1024, 49152, 12)
        } else if supports_cmma {
            (136.0, 16.0, 8 * 1024 * 1024, 49152, 8)
        } else {
            (136.0, 16.0, 8 * 1024 * 1024, 32768, 8)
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
            arch_gen,
            estimated_compute_units: cus,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
        }
    }

    /// ARM Mali / Immortalis mobile & edge UMA GPUs (16-wide warp, numeric G-gen scaling).
    pub fn for_arm_mali(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let g_gen = parse_mali_g_gen(&lower);
        let arch_gen = g_gen.map(ArchGen::ArmMaliG);
        let (bw, tflops, cus) = match g_gen {
            Some(g) if g >= 1000 => (102.0, 9.0, 16),
            Some(g) if g >= 900 => (85.0, 6.0, 14),
            Some(g) if g >= 720 => (76.0, 4.5, 12),
            _ => (68.0, 3.5, 10),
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
            arch_gen,
            estimated_compute_units: cus,
            calibrated_tflops_fp16: None,
            calibrated_tflops_int8: None,
            calibrated_gemv_rpp: None,
            calibrated_tile_bk: None,
            calibrated_rdma_link: None,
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

    /// Overlay persisted calibration measurements (`STREAM` BW, TFLOPS, tile hints, RDMA, and dispatch thresholds).
    pub fn apply_calibration(&mut self, cal: &HardwareCalibration) {
        if cal.measured_stream_read_gbs.is_finite() && cal.measured_stream_read_gbs > 1.0 {
            self.measured_stream_read_gbs = Some(cal.measured_stream_read_gbs);
            self.estimated_bandwidth_gbs = self
                .estimated_bandwidth_gbs
                .max(cal.measured_stream_read_gbs);
        }
        if let Some(tf) = cal.measured_tflops_fp16
            && tf.is_finite()
            && tf > 0.0
        {
            self.calibrated_tflops_fp16 = Some(tf);
            self.estimated_tflops_fp16 = tf;
        }
        if let Some(tf8) = cal.measured_tflops_int8
            && tf8.is_finite()
            && tf8 > 0.0
        {
            self.calibrated_tflops_int8 = Some(tf8);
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
        if let Some(ref hints) = cal.tile_hints {
            if let Some(rpp) = hints.gemv_rpp
                && (1..=4).contains(&rpp)
            {
                self.calibrated_gemv_rpp = Some(rpp);
            }
            if let Some(bk) = hints.gemm_tile_bk
                && matches!(bk, 16 | 32 | 64)
            {
                self.calibrated_tile_bk = Some(bk);
            }
        }
        if let Some(ref rdma) = cal.rdma_link {
            self.calibrated_rdma_link = Some(rdma.clone());
        }
    }

    /// Realized single-node FP16 compute throughput (TFLOPS), preferring v2 calibration when present.
    pub fn effective_tflops_fp16(&self) -> f64 {
        if let Some(measured) = self.calibrated_tflops_fp16
            && measured.is_finite()
            && measured > 0.0
        {
            return measured;
        }
        self.estimated_tflops_fp16.max(0.1)
    }

    /// Construct a capability-first [`HardwareCapabilities`] snapshot from this profile and runtime flags.
    #[allow(clippy::too_many_arguments)]
    pub fn capabilities(
        &self,
        allocatable_bytes: u64,
        supports_native_dp4a: bool,
        supports_cmma_f16: bool,
        supports_cmma8_f16: bool,
        supports_cmma_xmx: bool,
        supports_metal4_tensor_ops: bool,
    ) -> HardwareCapabilities {
        let is_cdna = self.arch_gen.is_some_and(ArchGen::is_amd_cdna);
        let mma_kind = if supports_metal4_tensor_ops {
            MmaKind::Metal4CoopTensor
        } else if is_cdna && (supports_cmma_f16 || self.supports_cmma) {
            MmaKind::MfmaWave64
        } else if supports_cmma_f16 {
            MmaKind::Wmma16x16
        } else if supports_cmma8_f16 {
            MmaKind::MetalCmma8x8
        } else if supports_cmma_xmx {
            MmaKind::IntelXmx8x16
        } else if self.supports_cmma && self.family == TargetFamily::QualcommAdreno {
            MmaKind::AdrenoCoopMatrix
        } else if self.supports_cmma
            && matches!(
                self.family,
                TargetFamily::AmdRdnaUma
                    | TargetFamily::AmdDiscrete
                    | TargetFamily::NvidiaGpu
                    | TargetFamily::GenericGpu
            )
        {
            MmaKind::Wmma16x16
        } else {
            MmaKind::None
        };
        let supports_gpu_graph = matches!(self.backend_name.as_str(), "rocm-hip" | "cuda");
        HardwareCapabilities {
            plane_dim: self.plane_dim,
            max_shared_memory_size: self.max_shared_mem_bytes,
            compute_units: self.estimated_compute_units.max(1),
            mma_kind,
            l2_cache_bytes: self.last_level_cache_bytes,
            is_uma: self.unified_memory,
            allocatable_bytes,
            calibrated_bandwidth_gbs: self.effective_bandwidth_gbs(),
            calibrated_tflops_fp16: self.effective_tflops_fp16(),
            arch_gen: self.arch_gen,
            supports_f16: self.supports_f16,
            supports_dp4a: supports_native_dp4a,
            supports_gpu_graph,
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

        let capabilities = self.capabilities(
            allocatable,
            supports_native_dp4a,
            supports_cmma_f16,
            supports_cmma8_f16,
            supports_cmma_xmx,
            supports_metal4_tensor_ops,
        );
        let tile_bk = self
            .calibrated_tile_bk
            .unwrap_or_else(|| capabilities.derive_tile_bk());
        let gemv_rpp = self
            .calibrated_gemv_rpp
            .unwrap_or_else(|| capabilities.derive_gemv_rpp());
        let k_split = if self.q4k_ksplit > 1 {
            self.q4k_ksplit
        } else {
            capabilities.derive_k_split()
        };
        let kv_dtype_hint = capabilities.derive_kv_dtype_hint().to_owned();
        let rq_wmma = capabilities.derive_rq_wmma_policy();
        let gpu_graph = capabilities.derive_gpu_graph();

        let decode_kernel_path = if supports_native_dp4a {
            DecodeKernelPath::Dp4aRowQuad
        } else {
            DecodeKernelPath::BitwiseRowQuad
        };
        let prefill_graph_path = match capabilities.mma_kind {
            MmaKind::Wmma16x16 | MmaKind::MfmaWave64 => PrefillGraphPath::Wmma16x16,
            MmaKind::Metal4CoopTensor => PrefillGraphPath::Metal4CooperativeTensor,
            MmaKind::MetalCmma8x8 => PrefillGraphPath::AppleCmma8x8,
            MmaKind::IntelXmx8x16 => PrefillGraphPath::IntelXmx8x16,
            MmaKind::AdrenoCoopMatrix | MmaKind::None => PrefillGraphPath::TiledF32,
        };
        let sync_graph_policy = if let Some(every_n_layers) = self.periodic_batch_sync_stride() {
            SyncGraphPolicy::PeriodicLayerSync { every_n_layers }
        } else {
            SyncGraphPolicy::EndOfForwardOnly
        };
        let max_safe_prefill_batch = if self.family == TargetFamily::AppleSilicon
            && let Ok(raw) = std::env::var("DUBU_METAL_MAX_PREFILL_BATCH")
            && let Ok(n) = raw.trim().parse::<usize>()
            && n > 0
        {
            n
        } else {
            capabilities.derive_prefill_batch_cap(system_ram_bytes)
        };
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
            capabilities,
            tile_bk,
            gemv_rpp,
            k_split,
            kv_dtype_hint,
            rq_wmma,
            gpu_graph,
        }
    }

    /// Safe upper prefill microbatch bound derived analytically from [`HardwareCapabilities`]
    /// while preventing WDDM TDR and Metal command-buffer timeouts.
    pub fn safe_max_prefill_batch(&self, system_ram_bytes: u64, supports_cmma_f16: bool) -> usize {
        if self.family == TargetFamily::AppleSilicon
            && let Ok(raw) = std::env::var("DUBU_METAL_MAX_PREFILL_BATCH")
            && let Ok(n) = raw.trim().parse::<usize>()
            && n > 0
        {
            return n;
        }
        let allocatable =
            crate::core::memory::MemoryBudget::for_system(system_ram_bytes).allocatable_bytes();
        let is_apple_m5 = self.is_apple_m5_plus();
        let is_apple = self.family == TargetFamily::AppleSilicon;
        let is_intel = self.family == TargetFamily::IntelGpu;
        let caps = self.capabilities(
            allocatable,
            false,
            supports_cmma_f16 && !is_apple && !is_intel,
            is_apple && !is_apple_m5,
            is_intel && (supports_cmma_f16 || self.supports_cmma),
            is_apple && is_apple_m5,
        );
        caps.derive_prefill_batch_cap(system_ram_bytes)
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

            let gpu_watts = match self.family {
                TargetFamily::AmdRdnaUma if self.estimated_bandwidth_gbs >= 250.0 => 65.0,
                TargetFamily::AmdRdnaUma => 35.0,
                TargetFamily::AppleSilicon if self.estimated_bandwidth_gbs >= 750.0 => 90.0,
                TargetFamily::AppleSilicon if self.estimated_bandwidth_gbs >= 400.0 => 45.0,
                TargetFamily::AppleSilicon => 22.0,
                TargetFamily::QualcommAdreno => 25.0,
                TargetFamily::IntelGpu => 28.0,
                _ => 45.0,
            };
            let tdp_cg_id = graph
                .contention_groups
                .iter()
                .find(|g| g.kind == ContentionKind::PackageTdp)
                .map(|g| g.id);
            let mut gpu_cgs = InlineContentionGroups::from([mem_cg_id]);
            if let Some(t) = tdp_cg_id {
                let _ = gpu_cgs.push(t);
            }

            let gpu_id = if let Some(node) = graph
                .compute_nodes
                .iter_mut()
                .find(|c| c.kind == ComputeKind::IntegratedGpu)
            {
                node.name = self.name.clone();
                node.effective_tflops_fp16 = tflops;
                node.effective_tops_int8 = tops_int8;
                node.max_power_watts = Some(gpu_watts);
                node.contention_groups = gpu_cgs;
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
                    max_power_watts: Some(gpu_watts),
                    contention_groups: gpu_cgs,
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
