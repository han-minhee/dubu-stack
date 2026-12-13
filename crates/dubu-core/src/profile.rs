use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::dtype::{CoreError, Result};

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

/// Persisted first-run STREAM & autotuning calibration per `(fingerprint, backend)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareCalibration {
    pub schema_version: u32,
    pub fingerprint: String,
    pub adapter_name: String,
    pub measured_stream_read_gbs: f64,
    pub measured_stream_copy_gbs: f64,
    #[serde(default)]
    pub dense_gemv_max_batch: Option<usize>,
    #[serde(default)]
    pub q4k_ksplit: Option<u32>,
    #[serde(default)]
    pub kv_row_pad_bytes: Option<usize>,
}

impl HardwareCalibration {
    pub const CURRENT_SCHEMA_VERSION: u32 = 1;

    pub fn cache_dir() -> Option<PathBuf> {
        #[cfg(target_os = "windows")]
        {
            std::env::var_os("LOCALAPPDATA")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(|root| PathBuf::from(root).join("dubu").join("hw"))
        }
        #[cfg(not(target_os = "windows"))]
        {
            if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
                return Some(PathBuf::from(xdg).join("dubu").join("hw"));
            }
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join(".cache").join("dubu").join("hw"))
        }
    }

    pub fn sanitized_fingerprint(fingerprint: &str) -> String {
        let s: String = fingerprint
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if s.is_empty() {
            "unknown".to_owned()
        } else {
            s
        }
    }

    pub fn cache_path(fingerprint: &str) -> Option<PathBuf> {
        Self::cache_dir()
            .map(|dir| dir.join(format!("{}.json", Self::sanitized_fingerprint(fingerprint))))
    }

    pub fn load_from_path(path: &std::path::Path) -> Option<Self> {
        let text = fs::read_to_string(path).ok()?;
        let cal: Self = serde_json::from_str(&text).ok()?;
        if cal.schema_version != Self::CURRENT_SCHEMA_VERSION {
            return None;
        }
        Some(cal)
    }

    pub fn load_cached(fingerprint: &str) -> Option<Self> {
        let path = Self::cache_path(fingerprint)?;
        Self::load_from_path(&path)
    }

    pub fn save_to_path(&self, path: &std::path::Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                CoreError::CacheError(format!(
                    "create hw calibration dir {}: {e}",
                    parent.display()
                ))
            })?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| CoreError::CacheError(format!("serialize hw calibration: {e}")))?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json).map_err(|e| {
            CoreError::CacheError(format!("write hw calibration {}: {e}", tmp.display()))
        })?;
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            CoreError::CacheError(format!("commit hw calibration {}: {e}", path.display()))
        })?;
        Ok(())
    }

    pub fn save_cached(&self) -> Result<PathBuf> {
        let path = Self::cache_path(&self.fingerprint).ok_or_else(|| {
            CoreError::CacheError("unable to determine hw calibration cache directory".into())
        })?;
        self.save_to_path(&path)?;
        Ok(path)
    }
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
                "dgx spark",
                "gh200",
                "h100",
                "h200",
                "b100",
                "b200",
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
            &["adreno", "qualcomm", "x3-", "x2-90", "x2-", "x1-85"],
        ) {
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
                "760m", "mi300", "mi325", "mi350",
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

        // 6. Apple Silicon (explicit "apple" or Metal backend + Apple M-series token)
        if lower.contains("apple")
            || (backend_lower.contains("metal") && contains_apple_chip_token(&lower))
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
                kv_row_pad_bytes: 128,
                prefer_q8_kv: true,
                measured_stream_read_gbs: None,
            };
        }

        let is_cdna = contains_any(
            &lower,
            &["mi350", "mi325", "mi300", "gfx942", "gfx950", "instinct"],
        );
        let is_rdna_discrete = contains_any(
            &lower,
            &[
                "rx 9",
                "rx 7",
                "rx 6",
                "gfx120",
                "gfx1100",
                "gfx1101",
                "gfx1102",
                "radeon pro w",
            ],
        );
        if is_cdna || is_rdna_discrete {
            let (bw, tflops) =
                if contains_any(&lower, &["mi350", "mi325", "mi300", "gfx942", "gfx950"]) {
                    (5300.0, 1300.0)
                } else if contains_any(&lower, &["7900", "gfx1100"]) {
                    (960.0, 122.0)
                } else if contains_any(&lower, &["9070", "gfx120"]) {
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
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdDiscrete,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 {
                    default_plane
                } else {
                    plane_dim
                },
                max_shared_mem_bytes: max_shared_mem_bytes.max(65536),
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
            return Self {
                name: name.to_owned(),
                family: TargetFamily::AmdRdnaUma,
                backend_name: backend_name.to_owned(),
                plane_dim: if plane_dim == 0 { 64 } else { plane_dim },
                max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
                estimated_bandwidth_gbs: 120.0,
                estimated_tflops_fp16: 18.0,
                last_level_cache_bytes: 16 * 1024 * 1024,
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
        let (bw, tflops, ahpm) = if contains_any(&lower, &["x3-", "x3 "]) {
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
                "dgx spark",
                "grace",
                "orin",
                "thor",
                "jetson",
                "tegra",
            ],
        );
        let (bw, tflops) = if unified {
            if lower.contains("gh200") {
                (4000.0, 989.0)
            } else if contains_any(&lower, &["gb10", "dgx spark", "thor"]) {
                (273.0, 250.0)
            } else {
                (273.0, 100.0)
            }
        } else if contains_any(&lower, &["b200", "b100"]) {
            (8000.0, 2250.0)
        } else if lower.contains("h200") {
            (4800.0, 989.0)
        } else if lower.contains("h100") {
            (3350.0, 989.0)
        } else if lower.contains("5090") {
            (1792.0, 419.0)
        } else if lower.contains("4090") {
            (1008.0, 330.0)
        } else if contains_any(&lower, &["5080", "4080"]) {
            (960.0, 220.0)
        } else {
            (504.0, 110.0)
        };
        let llc = if unified {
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
        let discrete = contains_any(
            &lower,
            &[
                "b770", "b580", "b570", "a770", "a750", "a580", "pro b", "pro a",
            ],
        );
        let (bw, tflops, llc, shared_floor) = if discrete {
            (456.0, 58.0, 18 * 1024 * 1024, 65536)
        } else if lower.contains("panther") {
            (153.6, 24.0, 16 * 1024 * 1024, 65536)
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
        Self {
            name: name.to_owned(),
            family: TargetFamily::ArmMali,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 16 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(16384),
            estimated_bandwidth_gbs: 68.0,
            estimated_tflops_fp16: 3.5,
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

    /// Whether batched prefill should periodically sync to avoid mobile/Windows TDR timeouts.
    pub fn needs_periodic_batch_sync(&self) -> bool {
        self.family == TargetFamily::QualcommAdreno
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

    /// Override `estimated_bandwidth_gbs` using measured/SMBIOS multi-channel topology when available.
    pub fn calibrate_bandwidth_from_topology(&mut self, topo: &crate::memory::MemoryTopology) {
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
}

#[cfg(test)]
mod tests {
    use super::DeviceProfile;
    use crate::memory::MemoryTopology;

    #[test]
    fn smbios_single_bank_underreport_preserves_builtin_uma_bandwidth() {
        let mut prof =
            DeviceProfile::for_adreno("Qualcomm Adreno X2-90 GPU", "wgpu", 64, 32768, false);
        let built_in = prof.estimated_bandwidth_gbs;
        let single_bank = MemoryTopology::from_dimms(
            vec![crate::memory::MemoryDimmInfo {
                device_locator: "DIMM0".into(),
                bank_locator: "BANK 0".into(),
                channel_key: "ch0".into(),
                capacity_bytes: 48 * 1024 * 1024 * 1024,
                speed_mts: 9523,
                data_width_bits: 32,
            }],
            48 * 1024 * 1024 * 1024,
            "windows-smbios-rsmb",
        );
        prof.calibrate_bandwidth_from_topology(&single_bank);
        assert_eq!(prof.estimated_bandwidth_gbs, built_in);

        let explicit = MemoryTopology::from_channels_with_source(
            &[(24 * 1024 * 1024 * 1024, 9523)],
            24 * 1024 * 1024 * 1024,
            "env:DUBU_MEMORY_CHANNELS",
        );
        prof.calibrate_bandwidth_from_topology(&explicit);
        assert_ne!(prof.estimated_bandwidth_gbs, built_in);
    }
}
