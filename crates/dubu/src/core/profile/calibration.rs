use crate::core::dtype::{CoreError, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

/// Winning decode/prefill tile and launch geometry hints persisted by autotuning/benchmarks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileHints {
    /// Winning GEMV rows-per-plane (`1` or `2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemv_rpp: Option<u32>,
    /// Winning GEMV warps/planes-per-workgroup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemv_wpg: Option<u32>,
    /// Winning prefill GEMM K-tile depth (`32` or `64`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemm_tile_bk: Option<u32>,
    /// Optional validated prefill microbatch ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_max_batch: Option<usize>,
}

/// Optional measured cluster interconnect characteristics persisted per host fingerprint.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RdmaLinkCalibration {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport: Option<String>,
    /// Measured unidirectional/bidirectional P2P or raw exchange link bandwidth in GB/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_bw_gbs: Option<f64>,
    /// Measured small-payload round-trip (or 2× half-RTT) latency in microseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_rtt_us: Option<f64>,
    /// Measured collective AllReduce effective bandwidth in GB/s.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_allreduce_bw_gbs: Option<f64>,
}

/// Persisted first-run STREAM, compute roofline, tile-hint, and RDMA calibration
/// per `(fingerprint, backend)`. Backward-compatible with v1 JSON files.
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
    /// Measured sustained FP16/BF16 GEMM throughput in TFLOPS (v2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_tflops_fp16: Option<f64>,
    /// Measured sustained INT8/DP4A GEMM throughput in TOPS/TFLOPS (v2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_tflops_int8: Option<f64>,
    /// Measured winning GEMV/GEMM tile hints (v2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_hints: Option<TileHints>,
    /// Optional measured RDMA/USB4 link latency & bandwidth (v2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rdma_link: Option<RdmaLinkCalibration>,
}

impl Default for HardwareCalibration {
    fn default() -> Self {
        Self {
            schema_version: Self::CURRENT_SCHEMA_VERSION,
            fingerprint: String::new(),
            adapter_name: String::new(),
            measured_stream_read_gbs: 0.0,
            measured_stream_copy_gbs: 0.0,
            dense_gemv_max_batch: None,
            q4k_ksplit: None,
            kv_row_pad_bytes: None,
            measured_tflops_fp16: None,
            measured_tflops_int8: None,
            tile_hints: None,
            rdma_link: None,
        }
    }
}

impl HardwareCalibration {
    pub const MIN_SUPPORTED_SCHEMA_VERSION: u32 = 1;
    pub const CURRENT_SCHEMA_VERSION: u32 = 2;

    /// Build a v2 calibration record with STREAM measurements and optional v2 fields defaulted.
    pub fn new_v2(
        fingerprint: impl Into<String>,
        adapter_name: impl Into<String>,
        measured_stream_read_gbs: f64,
        measured_stream_copy_gbs: f64,
    ) -> Self {
        Self {
            schema_version: Self::CURRENT_SCHEMA_VERSION,
            fingerprint: fingerprint.into(),
            adapter_name: adapter_name.into(),
            measured_stream_read_gbs,
            measured_stream_copy_gbs,
            ..Self::default()
        }
    }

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

    /// Deserialize a v1 or v2 calibration JSON string.
    pub fn from_json_str(text: &str) -> Option<Self> {
        let cal: Self = serde_json::from_str(text).ok()?;
        if !(Self::MIN_SUPPORTED_SCHEMA_VERSION..=Self::CURRENT_SCHEMA_VERSION)
            .contains(&cal.schema_version)
        {
            return None;
        }
        Some(cal)
    }

    pub fn load_from_path(path: &std::path::Path) -> Option<Self> {
        let text = fs::read_to_string(path).ok()?;
        Self::from_json_str(&text)
    }

    pub fn load_cached(fingerprint: &str) -> Option<Self> {
        let path = Self::cache_path(fingerprint)?;
        Self::load_from_path(&path)
    }

    /// Merge RDMA link metrics into this record (upgrading schema_version to v2).
    pub fn merge_rdma_link(&mut self, rdma: RdmaLinkCalibration) {
        self.schema_version = self.schema_version.max(Self::CURRENT_SCHEMA_VERSION);
        self.rdma_link = Some(rdma);
    }

    /// Merge RDMA link metrics into an existing cached calibration file (or create a new v2 file).
    pub fn save_rdma_link_to_path(
        path: &std::path::Path,
        fingerprint: &str,
        adapter_name: &str,
        rdma: RdmaLinkCalibration,
    ) -> Result<()> {
        let mut cal = Self::load_from_path(path).unwrap_or_else(|| {
            Self::new_v2(fingerprint.to_owned(), adapter_name.to_owned(), 0.0, 0.0)
        });
        cal.merge_rdma_link(rdma);
        cal.save_to_path(path)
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
