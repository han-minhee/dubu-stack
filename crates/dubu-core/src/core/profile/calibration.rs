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

/// Measured CPU SIMD and thread capability summary persisted in v3 calibration records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuCalibration {
    pub isa: String,
    pub threads: usize,
    pub stream_gbs: f64,
    pub q8_dot_gbs: f64,
    pub q4_dot_gbs: f64,
}

/// Measured bandwidth and latency for an arbitrary memory or storage tier (v3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TierCalibration {
    pub tier_name: String,
    pub backing_kind: String,
    pub read_gbs: f64,
    pub write_gbs: f64,
    pub latency_us: f64,
}

/// Measured throughput, dispatch latency, and concurrency characteristics for an
/// arbitrary accelerator (NPU, plugin, or future heterogeneous compute engine) (v3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccelCalibration {
    pub name: String,
    pub vendor_tag: String,
    pub fp16_tflops: f64,
    pub int8_tops: f64,
    pub dispatch_us: f64,
    pub handoff_us_per_mb: f64,
    pub contention_eta: f64,
    pub zero_copy: bool,
}

/// Analytically synthesized execution hints for unseen or future hardware profiles,
/// derived strictly from measured v1/v2/v3 calibration fields without vendor string matching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnknownHwPlanHints {
    pub ridge_point_flops_per_byte: f64,
    pub recommended_gemv_max_batch: usize,
    pub recommended_prefill_max_batch: usize,
    pub cpu_moe_crossover_bw_gbs: f64,
    pub prefer_hetero_prefill: bool,
}

/// Persisted first-run STREAM, compute roofline, tile-hint, RDMA, CPU, tier, and
/// accelerator calibration per `(fingerprint, backend)`. Backward-compatible with v1/v2 JSON files.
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
    /// Optional measured CPU ISA and SIMD dot-product bandwidth (v3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu: Option<CpuCalibration>,
    /// Optional measured memory/storage tier bandwidth and latency entries (v3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiers: Option<Vec<TierCalibration>>,
    /// Optional measured heterogeneous accelerator entries (v3).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accelerators: Option<Vec<AccelCalibration>>,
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
            cpu: None,
            tiers: None,
            accelerators: None,
        }
    }
}

impl HardwareCalibration {
    pub const MIN_SUPPORTED_SCHEMA_VERSION: u32 = 1;
    pub const CURRENT_SCHEMA_VERSION: u32 = 3;

    /// Build a calibration record at the current schema version with STREAM measurements
    /// and optional v2/v3 fields defaulted to `None`.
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

    /// Build a v3 calibration record with STREAM measurements and optional v2/v3 fields defaulted.
    pub fn new_v3(
        fingerprint: impl Into<String>,
        adapter_name: impl Into<String>,
        measured_stream_read_gbs: f64,
        measured_stream_copy_gbs: f64,
    ) -> Self {
        Self::new_v2(
            fingerprint,
            adapter_name,
            measured_stream_read_gbs,
            measured_stream_copy_gbs,
        )
    }

    /// Set measured v3 CPU ISA/bandwidth fields and bump `schema_version` to v3.
    pub fn set_cpu_metrics(
        &mut self,
        isa: impl Into<String>,
        threads: usize,
        stream_gbs: f64,
        q8_dot_gbs: f64,
        q4_dot_gbs: f64,
    ) {
        self.schema_version = self.schema_version.max(Self::CURRENT_SCHEMA_VERSION);
        self.cpu = Some(CpuCalibration {
            isa: isa.into(),
            threads,
            stream_gbs,
            q8_dot_gbs,
            q4_dot_gbs,
        });
    }

    /// Append a measured v3 memory/storage tier entry and bump `schema_version` to v3.
    pub fn push_tier_metrics(
        &mut self,
        tier_name: impl Into<String>,
        backing_kind: impl Into<String>,
        read_gbs: f64,
        write_gbs: f64,
        latency_us: f64,
    ) {
        self.schema_version = self.schema_version.max(Self::CURRENT_SCHEMA_VERSION);
        self.tiers
            .get_or_insert_with(Vec::new)
            .push(TierCalibration {
                tier_name: tier_name.into(),
                backing_kind: backing_kind.into(),
                read_gbs,
                write_gbs,
                latency_us,
            });
    }

    /// Append a measured v3 accelerator entry and bump `schema_version` to v3.
    #[allow(clippy::too_many_arguments)]
    pub fn push_accelerator_metrics(
        &mut self,
        name: impl Into<String>,
        vendor_tag: impl Into<String>,
        fp16_tflops: f64,
        int8_tops: f64,
        dispatch_us: f64,
        handoff_us_per_mb: f64,
        contention_eta: f64,
        zero_copy: bool,
    ) {
        self.schema_version = self.schema_version.max(Self::CURRENT_SCHEMA_VERSION);
        self.accelerators
            .get_or_insert_with(Vec::new)
            .push(AccelCalibration {
                name: name.into(),
                vendor_tag: vendor_tag.into(),
                fp16_tflops,
                int8_tops,
                dispatch_us,
                handoff_us_per_mb,
                contention_eta,
                zero_copy,
            });
    }

    /// Synthesize analytical execution hints for arbitrary or future hardware strictly
    /// from measured throughput, bandwidth, latency, and contention fields.
    /// Contains zero vendor-name or architecture-string matching.
    pub fn synthesize_unknown_plan_hints(&self) -> UnknownHwPlanHints {
        let positive_finite = |v: f64| if v.is_finite() && v > 0.0 { v } else { 0.0 };

        let primary_bw_gbs = {
            let r = positive_finite(self.measured_stream_read_gbs);
            let c = positive_finite(self.measured_stream_copy_gbs);
            let cpu_bw = self
                .cpu
                .as_ref()
                .map(|c| positive_finite(c.stream_gbs))
                .unwrap_or(0.0);
            let tier_max = self
                .tiers
                .as_ref()
                .map(|ts| {
                    ts.iter()
                        .map(|t| positive_finite(t.read_gbs))
                        .fold(0.0f64, f64::max)
                })
                .unwrap_or(0.0);
            if r > 0.0 {
                r
            } else if c > 0.0 {
                c
            } else if cpu_bw > 0.0 {
                cpu_bw
            } else {
                tier_max
            }
        };

        let primary_tflops = self
            .measured_tflops_fp16
            .map(positive_finite)
            .filter(|&v| v > 0.0)
            .or_else(|| {
                self.measured_tflops_int8
                    .map(|t| positive_finite(t) * 0.5)
                    .filter(|&v| v > 0.0)
            })
            .unwrap_or(0.0);

        let ridge_point_flops_per_byte = if primary_bw_gbs > 0.0 && primary_tflops > 0.0 {
            (primary_tflops * 1000.0) / primary_bw_gbs
        } else {
            0.0
        };

        // Quantized GEMV performs ~2 FLOP/weight while reading ~0.5-1.0 B/weight, so
        // decode remains memory-bound until batch approaches ridge / O(12..16).
        let recommended_gemv_max_batch = if ridge_point_flops_per_byte > 0.0 {
            ((ridge_point_flops_per_byte / 14.0).round() as usize).clamp(4, 32)
        } else {
            self.dense_gemv_max_batch.unwrap_or(8).clamp(1, 32)
        };

        let recommended_prefill_max_batch = if let Some(hint) = self
            .tile_hints
            .as_ref()
            .and_then(|h| h.prefill_max_batch)
            .filter(|&b| b > 0)
        {
            hint.clamp(32, 4096)
        } else if ridge_point_flops_per_byte > 0.0 {
            let raw = (ridge_point_flops_per_byte * 2.0 + primary_tflops * 2.0).round() as usize;
            let aligned = raw.div_ceil(64) * 64;
            let cap = if primary_bw_gbs > 0.0 && primary_bw_gbs < 80.0 {
                256
            } else {
                2048
            };
            aligned.clamp(64, cap)
        } else {
            128
        };

        let cpu_eff_bw = self
            .cpu
            .as_ref()
            .map(|c| {
                positive_finite(c.q4_dot_gbs)
                    .max(positive_finite(c.q8_dot_gbs))
                    .max(positive_finite(c.stream_gbs) * 0.5)
            })
            .unwrap_or(0.0);

        let spill_tier_bw = self
            .tiers
            .as_ref()
            .map(|ts| {
                ts.iter()
                    .map(|t| positive_finite(t.read_gbs))
                    .filter(|&b| b > 0.0 && (primary_bw_gbs <= 0.0 || b < primary_bw_gbs * 0.8))
                    .fold(0.0f64, f64::max)
            })
            .unwrap_or(0.0);

        let cpu_moe_crossover_bw_gbs = if primary_bw_gbs > 0.0 {
            (primary_bw_gbs * 0.25).max(spill_tier_bw)
        } else if spill_tier_bw > 0.0 {
            spill_tier_bw
        } else {
            cpu_eff_bw.max(20.0)
        };

        let prefer_hetero_prefill = self.accelerators.as_ref().is_some_and(|accels| {
            accels.iter().any(|a| {
                let accel_tflops =
                    positive_finite(a.fp16_tflops).max(positive_finite(a.int8_tops) * 0.5);
                if accel_tflops <= 0.0 {
                    return false;
                }
                let dispatch = if a.dispatch_us.is_finite() && a.dispatch_us >= 0.0 {
                    a.dispatch_us
                } else {
                    f64::INFINITY
                };
                if dispatch >= 2000.0 {
                    return false;
                }
                if primary_tflops <= 0.0 {
                    return true;
                }
                let eta = if a.contention_eta.is_finite() && a.contention_eta > 0.0 {
                    a.contention_eta.min(1.0)
                } else {
                    1.0
                };
                let combined_tflops = (primary_tflops + accel_tflops) * eta;
                accel_tflops >= primary_tflops * 0.20 && combined_tflops > primary_tflops * 1.10
            })
        });

        UnknownHwPlanHints {
            ridge_point_flops_per_byte,
            recommended_gemv_max_batch,
            recommended_prefill_max_batch,
            cpu_moe_crossover_bw_gbs,
            prefer_hetero_prefill,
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

    /// Deserialize a v1, v2, or v3 calibration JSON string.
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

    /// Merge RDMA link metrics into this record (upgrading schema_version to current).
    pub fn merge_rdma_link(&mut self, rdma: RdmaLinkCalibration) {
        self.schema_version = self.schema_version.max(Self::CURRENT_SCHEMA_VERSION);
        self.rdma_link = Some(rdma);
    }

    /// Merge RDMA link metrics into an existing cached calibration file (or create a new record).
    pub fn save_rdma_link_to_path(
        path: &std::path::Path,
        fingerprint: &str,
        adapter_name: &str,
        rdma: RdmaLinkCalibration,
    ) -> Result<()> {
        let mut cal = Self::load_from_path(path).unwrap_or_else(|| {
            Self::new_v3(fingerprint.to_owned(), adapter_name.to_owned(), 0.0, 0.0)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v1_and_v2_json_deserialize_cleanly_with_v3_defaults() {
        let v1_json = r#"{
            "schema_version": 1,
            "fingerprint": "unknown_v1_dev",
            "adapter_name": "FutureGPU Gen1",
            "measured_stream_read_gbs": 180.0,
            "measured_stream_copy_gbs": 160.0
        }"#;
        let v1 = HardwareCalibration::from_json_str(v1_json).expect("v1 should deserialize");
        assert_eq!(v1.schema_version, 1);
        assert!(v1.cpu.is_none());
        assert!(v1.tiers.is_none());
        assert!(v1.accelerators.is_none());

        let v2_json = r#"{
            "schema_version": 2,
            "fingerprint": "unknown_v2_dev",
            "adapter_name": "FutureGPU Gen2",
            "measured_stream_read_gbs": 512.0,
            "measured_stream_copy_gbs": 470.0,
            "measured_tflops_fp16": 96.0,
            "measured_tflops_int8": 192.0,
            "tile_hints": { "gemv_rpp": 2, "gemm_tile_bk": 64 }
        }"#;
        let v2 = HardwareCalibration::from_json_str(v2_json).expect("v2 should deserialize");
        assert_eq!(v2.schema_version, 2);
        assert_eq!(v2.measured_tflops_fp16, Some(96.0));
        assert!(v2.cpu.is_none());
        assert!(v2.tiers.is_none());
        assert!(v2.accelerators.is_none());

        assert!(
            HardwareCalibration::from_json_str(
                r#"{"schema_version": 0, "fingerprint":"x","adapter_name":"y","measured_stream_read_gbs":1.0,"measured_stream_copy_gbs":1.0}"#
            )
            .is_none()
        );
        assert!(
            HardwareCalibration::from_json_str(
                r#"{"schema_version": 4, "fingerprint":"x","adapter_name":"y","measured_stream_read_gbs":1.0,"measured_stream_copy_gbs":1.0}"#
            )
            .is_none()
        );
    }

    #[test]
    fn v3_roundtrips_and_synthesizes_hints_for_unseen_hardware() {
        let mut cal =
            HardwareCalibration::new_v3("synth_2030_soc", "Acme TensorPod X9", 640.0, 580.0);
        cal.measured_tflops_fp16 = Some(160.0);
        cal.measured_tflops_int8 = Some(320.0);
        cal.cpu = Some(CpuCalibration {
            isa: "rvv1.0".into(),
            threads: 24,
            stream_gbs: 210.0,
            q8_dot_gbs: 145.0,
            q4_dot_gbs: 175.0,
        });
        cal.tiers = Some(vec![
            TierCalibration {
                tier_name: "hbm-pool".into(),
                backing_kind: "unified-dram".into(),
                read_gbs: 640.0,
                write_gbs: 580.0,
                latency_us: 0.25,
            },
            TierCalibration {
                tier_name: "cxl-nvme".into(),
                backing_kind: "nvme".into(),
                read_gbs: 28.0,
                write_gbs: 18.0,
                latency_us: 14.0,
            },
        ]);
        cal.accelerators = Some(vec![AccelCalibration {
            name: "Acme NeuralTile 9".into(),
            vendor_tag: "acme-future".into(),
            fp16_tflops: 80.0,
            int8_tops: 320.0,
            dispatch_us: 45.0,
            handoff_us_per_mb: 1.5,
            contention_eta: 0.92,
            zero_copy: true,
        }]);

        let json = serde_json::to_string_pretty(&cal).expect("serialize v3");
        let loaded = HardwareCalibration::from_json_str(&json).expect("deserialize v3");
        assert_eq!(loaded, cal);
        assert_eq!(loaded.schema_version, 3);

        let hints = loaded.synthesize_unknown_plan_hints();
        // ridge = (160 * 1000) / 640 = 250 FLOP/byte
        assert!((hints.ridge_point_flops_per_byte - 250.0).abs() < 1e-6);
        assert_eq!(hints.recommended_gemv_max_batch, 18);
        assert!(hints.recommended_prefill_max_batch >= 512);
        assert!((hints.cpu_moe_crossover_bw_gbs - 160.0).abs() < 1e-6);
        assert!(hints.prefer_hetero_prefill);

        // Low-eta or slow-dispatch accelerator disables hetero prefill recommendation.
        let mut contended = loaded.clone();
        contended.accelerators.as_mut().unwrap()[0].contention_eta = 0.50;
        let contended_hints = contended.synthesize_unknown_plan_hints();
        assert!(!contended_hints.prefer_hetero_prefill);

        // Narrow-bandwidth edge device caps prefill batch analytically.
        let mut edge = HardwareCalibration::new_v3("edge_2030", "TinyEdge SoC", 40.0, 36.0);
        edge.measured_tflops_fp16 = Some(4.0);
        let edge_hints = edge.synthesize_unknown_plan_hints();
        assert!((edge_hints.ridge_point_flops_per_byte - 100.0).abs() < 1e-6);
        assert!(edge_hints.recommended_prefill_max_batch <= 256);
        assert!(!edge_hints.prefer_hetero_prefill);
    }
}
