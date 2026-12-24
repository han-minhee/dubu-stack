use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::bench::behavioral::BehavioralSuiteResult;
use crate::bench::external::ExternalHarnessResult;
use crate::bench::layer_bench::{EvalScope, LayerBenchSuiteResult};
use crate::bench::perf::PerfSuiteResult;
use crate::bench::quant_metrics::QuantFidelityResult;
use crate::bench::stats::sha256_bytes;

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SloConfig {
    pub ttft_ms: f64,
    pub itl_p95_ms: f64,
    pub tpot_ms: f64,
}

impl Default for SloConfig {
    fn default() -> Self {
        Self {
            ttft_ms: 500.0,
            itl_p95_ms: 50.0,
            tpot_ms: 40.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryFootprint {
    pub model_file_bytes: u64,
    pub gpu_weight_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
    pub total_resident_bytes: u64,
    pub bytes_per_decode_token: u64,
    pub estimated_bpw: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunProvenance {
    pub engine_kind: String,
    pub engine_version: String,
    pub model_id: String,
    pub model_path: Option<String>,
    pub model_sha256: Option<String>,
    pub model_file_bytes: Option<u64>,
    pub arch: Option<String>,
    pub quant_recipe: Option<String>,
    pub effective_bpw: Option<f64>,
    pub kv_dtype: Option<String>,
    pub max_context_len: Option<usize>,
    pub repack_soa: Option<bool>,
    pub tokenizer_sha256: Option<String>,
    pub vocab_size: Option<usize>,
    pub chat_template_sha256: Option<String>,
    pub backend: String,
    pub device_name: String,
    pub device_fingerprint: Option<String>,
    pub peak_bandwidth_gbs: Option<f64>,
    pub dist_mode: String,
    pub world_size: usize,
    pub transport: Option<String>,
    pub corpus_sha256: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalScopeMeta {
    pub scope: EvalScope,
    pub original_n_layers: usize,
    pub loaded_n_layers: usize,
    pub selected_layers: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRun {
    pub schema_version: u32,
    pub run_id: String,
    pub created_utc: String,
    pub label: String,
    pub provenance: RunProvenance,
    pub memory: Option<MemoryFootprint>,
    #[serde(default)]
    pub scope: Option<EvalScopeMeta>,
    pub perf: Option<PerfSuiteResult>,
    pub quant: Option<QuantFidelityResult>,
    pub behavioral: Option<BehavioralSuiteResult>,
    #[serde(default)]
    pub layers: Option<LayerBenchSuiteResult>,
    pub external: Vec<ExternalHarnessResult>,
}

impl BenchmarkRun {
    pub fn new(label: impl Into<String>, provenance: RunProvenance) -> Self {
        let label = label.into();
        let (created_utc, nanos) = format_utc_now();
        let id_seed = format!("{created_utc}:{nanos}:{label}:{}", provenance.model_id);
        let short_hash = &sha256_bytes(id_seed.as_bytes())[..8];
        let run_id = format!("{}-{short_hash}", created_utc.replace(':', ""));
        Self {
            schema_version: SCHEMA_VERSION,
            run_id,
            created_utc,
            label,
            provenance,
            memory: None,
            scope: None,
            perf: None,
            quant: None,
            behavioral: None,
            layers: None,
            external: Vec::new(),
        }
    }
}

/// Sanitize non-finite floating-point values so JSON artifacts never emit `NaN` or `Inf`.
pub fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// Format current wall-clock time as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`) plus subsecond nanos.
pub fn format_utc_now() -> (String, u32) {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let nanos = dur.subsec_nanos();
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);
    (
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z"),
        nanos,
    )
}

// Howard Hinnant's civil-from-days algorithm (valid across all proleptic Gregorian dates).
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = y + i64::from(m <= 2);
    (year, m, d)
}
