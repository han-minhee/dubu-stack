use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::bench::schema::{SloConfig, finite_or_zero};
use crate::bench::stats::LatencySummary;
use crate::bench::target::{GenRequest, GenResponse, NativeEngineTarget, Target};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerfConfig {
    pub ctx_sweep: Vec<usize>,
    pub decode_tokens: usize,
    pub concurrency_levels: Vec<usize>,
    pub repeats: usize,
    pub warmup_tokens: usize,
    pub slo: SloConfig,
}

impl Default for PerfConfig {
    fn default() -> Self {
        Self {
            ctx_sweep: vec![512, 2048, 8192],
            decode_tokens: 64,
            concurrency_levels: vec![1],
            repeats: 2,
            warmup_tokens: 16,
            slo: SloConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerfCellResult {
    pub prompt_tokens: usize,
    pub decode_tokens: usize,
    pub concurrency: usize,
    pub repeats: usize,
    pub ttft_ms: LatencySummary,
    pub tpot_ms: LatencySummary,
    pub itl_ms: LatencySummary,
    pub prefill_tok_s_median: f64,
    pub decode_tok_s_per_req_median: f64,
    pub aggregate_decode_tok_s: f64,
    pub goodput_req_s: f64,
    pub goodput_tok_s: f64,
    pub slo_attainment_pct: f64,
    pub effective_bandwidth_gbs_median: Option<f64>,
    pub peak_bandwidth_pct_median: Option<f64>,
    pub avg_kernel_launches: Option<f64>,
    pub avg_comm_ms: Option<f64>,
    /// Separated prefill roofline floors; `None` when the target exposes no
    /// model/hardware metrics (HTTP endpoints or missing model profile).
    #[serde(default)]
    pub roofline_floors: Option<PerfRooflineFloors>,
}

/// Optional separated roofline floors attached to perf reports.
///
/// Both fields default to `None` so older JSON reports without roofline tracking
/// continue to deserialize unchanged. The DRAM weight-read floor and active
/// compute floor are tracked independently (never collapsed into one ceiling).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PerfRooflineFloors {
    #[serde(default)]
    pub dram_weight_read_floor_tok_s: Option<f64>,
    #[serde(default)]
    pub active_compute_floor_tok_s: Option<f64>,
    #[serde(default)]
    pub crossover_tokens: Option<f64>,
}

impl PerfRooflineFloors {
    pub fn from_prefill_shape(
        prompt_tokens: u64,
        weight_bytes: u64,
        active_params: f64,
        aggregate_stream_bw_bytes_per_sec: f64,
        flops_per_sec: f64,
    ) -> Self {
        use dubu_core::plan::bounds::{
            active_compute_floor_tok_s, dram_to_compute_crossover_tokens,
            dram_weight_read_floor_tok_s,
        };
        Self {
            dram_weight_read_floor_tok_s: Some(finite_or_zero(dram_weight_read_floor_tok_s(
                prompt_tokens,
                weight_bytes,
                aggregate_stream_bw_bytes_per_sec,
            ))),
            active_compute_floor_tok_s: Some(finite_or_zero(active_compute_floor_tok_s(
                active_params,
                flops_per_sec,
            ))),
            crossover_tokens: Some(finite_or_zero(dram_to_compute_crossover_tokens(
                weight_bytes,
                active_params,
                aggregate_stream_bw_bytes_per_sec,
                flops_per_sec,
            ))),
        }
    }
}

/// Convenience helper returning separated pp512 roofline floors for a given shape.
pub fn prefill_roofline_floors(
    prompt_tokens: u64,
    weight_bytes: u64,
    active_params: f64,
    aggregate_stream_bw_bytes_per_sec: f64,
    flops_per_sec: f64,
) -> PerfRooflineFloors {
    PerfRooflineFloors::from_prefill_shape(
        prompt_tokens,
        weight_bytes,
        active_params,
        aggregate_stream_bw_bytes_per_sec,
        flops_per_sec,
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerfSuiteResult {
    pub slo: SloConfig,
    pub cells: Vec<PerfCellResult>,
    pub skipped_lengths: Vec<usize>,
    pub headline_ttft_p50_ms: f64,
    pub headline_itl_p95_ms: f64,
    pub headline_decode_tok_s: f64,
    pub headline_prefill_tok_s: f64,
    pub headline_goodput_req_s: f64,
    pub headline_peak_bw_pct: Option<f64>,
    #[serde(default)]
    pub headline_avg_power_watts: Option<f64>,
    #[serde(default)]
    pub headline_energy_j_per_tok: Option<f64>,
    #[serde(default)]
    pub headline_tok_per_s_per_watt: Option<f64>,
}

/// Run Tier-1 performance sweep across prompt lengths and concurrency levels.
pub async fn run_perf_suite(target: &Target<'_>, cfg: &PerfConfig) -> Result<PerfSuiteResult> {
    let max_ctx = target.max_context_len();
    let decode_tokens = cfg.decode_tokens.max(2);
    let repeats = cfg.repeats.max(1);

    // Warm up shaders/allocator/connection before timing any benchmark cell.
    if cfg.warmup_tokens > 0 {
        let warm_req = match target {
            Target::Native(nat) => {
                let ids = make_disjoint_token_ids(nat, cfg.warmup_tokens, 9999);
                GenRequest {
                    token_ids: Some(ids),
                    max_tokens: 4,
                    temperature: 0.0,
                    ..GenRequest::default()
                }
            }
            Target::Http(_) => GenRequest {
                raw_prompt: Some(make_synthetic_prompt(cfg.warmup_tokens, 9999)),
                max_tokens: 4,
                temperature: 0.0,
                ..GenRequest::default()
            },
        };
        let _ = target.generate_async(&warm_req, &cfg.slo).await?;
    }

    let mut active_lengths = Vec::new();
    let mut skipped_lengths = Vec::new();
    for &len in &cfg.ctx_sweep {
        let usable = len.max(8);
        if usable + decode_tokens <= max_ctx {
            active_lengths.push(usable);
        } else {
            skipped_lengths.push(len);
        }
    }
    if active_lengths.is_empty() && max_ctx > decode_tokens + 4 {
        active_lengths.push((max_ctx - decode_tokens).clamp(8, 256));
    }

    let mut cells = Vec::new();
    let mut conc_levels = cfg.concurrency_levels.clone();
    if conc_levels.is_empty() {
        conc_levels.push(1);
    }

    for (len_idx, &prompt_len) in active_lengths.iter().enumerate() {
        // Pre-warm kernels keyed by context span / split_kv / sparse-QSA before rep=0.
        if cfg.warmup_tokens > 0 && prompt_len > cfg.warmup_tokens {
            let warm_seed = len_idx * 100 + 9999;
            match target {
                Target::Native(nat) => {
                    let warm_len = (prompt_len + decode_tokens.saturating_sub(2))
                        .min(max_ctx.saturating_sub(2))
                        .max(1);
                    let ids = make_disjoint_token_ids(nat, warm_len, warm_seed);
                    let warm_req = GenRequest {
                        token_ids: Some(ids),
                        max_tokens: 2,
                        temperature: 0.0,
                        seed: warm_seed as u64,
                        ..GenRequest::default()
                    };
                    let _ = nat.generate(&warm_req, &cfg.slo)?;
                }
                Target::Http(http) => {
                    let warm_req = GenRequest {
                        raw_prompt: Some(make_synthetic_prompt(prompt_len, warm_seed)),
                        max_tokens: 2,
                        temperature: 0.0,
                        seed: warm_seed as u64,
                        ..GenRequest::default()
                    };
                    let _ = http.generate_stream_async(&warm_req, &cfg.slo).await?;
                }
            }
        }
        for &conc in &conc_levels {
            let eff_conc = match target {
                Target::Native(_) => 1,
                Target::Http(_) => conc.max(1),
            };
            if matches!(target, Target::Native(_)) && conc > 1 {
                continue;
            }

            let mut all_resps: Vec<GenResponse> = Vec::new();
            let mut total_wall_secs = 0.0f64;

            for rep in 0..repeats {
                let seed_base = len_idx * 100 + rep * 17 + 1;
                match target {
                    Target::Native(nat) => {
                        let ids = make_disjoint_token_ids(nat, prompt_len, seed_base);
                        let req = GenRequest {
                            token_ids: Some(ids),
                            max_tokens: decode_tokens,
                            temperature: 0.0,
                            seed: (seed_base + 42) as u64,
                            ..GenRequest::default()
                        };
                        let resp = nat.generate(&req, &cfg.slo)?;
                        total_wall_secs += resp.wall_ms / 1000.0;
                        all_resps.push(resp);
                    }
                    Target::Http(http) => {
                        let batch_reqs: Vec<GenRequest> = (0..eff_conc)
                            .map(|c_idx| GenRequest {
                                raw_prompt: Some(make_synthetic_prompt(
                                    prompt_len,
                                    seed_base * 31 + c_idx,
                                )),
                                max_tokens: decode_tokens,
                                temperature: 0.0,
                                seed: (seed_base + c_idx + 42) as u64,
                                ..GenRequest::default()
                            })
                            .collect();
                        let (resps, wall_s) = http
                            .run_concurrent_batch_async(&batch_reqs, eff_conc, &cfg.slo)
                            .await?;
                        total_wall_secs += wall_s;
                        all_resps.extend(resps);
                    }
                }
            }

            let roofline_floors = target_roofline_floors(target, prompt_len);
            cells.push(summarize_perf_cell(
                prompt_len,
                decode_tokens,
                eff_conc,
                repeats,
                &all_resps,
                total_wall_secs,
                roofline_floors,
            ));
        }
    }

    let (
        headline_ttft_p50_ms,
        headline_itl_p95_ms,
        headline_decode_tok_s,
        headline_prefill_tok_s,
        headline_goodput_req_s,
        headline_peak_bw_pct,
    ) = if let Some(first) = cells.first() {
        (
            first.ttft_ms.p50,
            first.itl_ms.p95,
            first.aggregate_decode_tok_s,
            first.prefill_tok_s_median,
            first.goodput_req_s,
            first.peak_bandwidth_pct_median,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, None)
    };

    Ok(PerfSuiteResult {
        slo: cfg.slo.clone(),
        cells,
        skipped_lengths,
        headline_ttft_p50_ms,
        headline_itl_p95_ms,
        headline_decode_tok_s,
        headline_prefill_tok_s,
        headline_goodput_req_s,
        headline_peak_bw_pct,
        headline_avg_power_watts: None,
        headline_energy_j_per_tok: None,
        headline_tok_per_s_per_watt: None,
    })
}

fn estimate_active_params(cfg: &dubu_models::models::ModelConfig) -> f64 {
    let h = cfg.hidden_size as f64;
    let q = cfg.q_dim() as f64;
    let kv = cfg.kv_dim() as f64;
    let n_layers = cfg.n_layers as f64;
    let attn = n_layers * (h * q * 2.0 + h * kv * 2.0);
    let ffn = if cfg.n_experts > 0 {
        let routed = cfg.n_experts_used as f64 * cfg.expert_intermediate_size as f64 * h * 3.0;
        let shared = cfg.intermediate_size as f64 * h * 3.0;
        n_layers * (routed + shared)
    } else {
        n_layers * cfg.intermediate_size as f64 * h * 3.0
    };
    attn + ffn
}

fn target_roofline_floors(target: &Target<'_>, prompt_tokens: usize) -> Option<PerfRooflineFloors> {
    match target {
        Target::Native(nat) => {
            let weight_bytes = nat.memory_footprint().gpu_weight_bytes;
            if weight_bytes == 0 || prompt_tokens == 0 {
                return None;
            }
            let active_params = estimate_active_params(&nat.engine.model.config);
            if !active_params.is_finite() || active_params <= 0.0 {
                return None;
            }
            let profile = nat.engine.profile();
            let bw_gbs = profile
                .measured_stream_read_gbs
                .unwrap_or(profile.estimated_bandwidth_gbs);
            let tflops = profile.effective_tflops_fp16();
            if !bw_gbs.is_finite() || bw_gbs <= 0.0 || !tflops.is_finite() || tflops <= 0.0 {
                return None;
            }
            Some(PerfRooflineFloors::from_prefill_shape(
                prompt_tokens as u64,
                weight_bytes,
                active_params,
                bw_gbs * 1e9,
                tflops * 1e12,
            ))
        }
        Target::Http(_) => None,
    }
}

fn summarize_perf_cell(
    prompt_tokens: usize,
    decode_tokens: usize,
    concurrency: usize,
    repeats: usize,
    resps: &[GenResponse],
    total_wall_secs: f64,
    roofline_floors: Option<PerfRooflineFloors>,
) -> PerfCellResult {
    let ttfts: Vec<f64> = resps.iter().map(|r| r.ttft_ms).collect();
    let tpots: Vec<f64> = resps
        .iter()
        .map(|r| r.tpot_ms)
        .filter(|&v| v > 0.0)
        .collect();
    let itls: Vec<f64> = resps
        .iter()
        .flat_map(|r| r.itl_ms.iter().copied())
        .collect();
    let prefill_rates: Vec<f64> = resps.iter().map(|r| r.prefill_tok_s).collect();
    let decode_rates: Vec<f64> = resps.iter().map(|r| r.decode_tok_s).collect();

    let ttft_ms = LatencySummary::from_samples(&ttfts);
    let tpot_ms = LatencySummary::from_samples(&tpots);
    let itl_ms = LatencySummary::from_samples(&itls);

    let prefill_tok_s_median = LatencySummary::from_samples(&prefill_rates).p50;
    let decode_tok_s_per_req_median = LatencySummary::from_samples(&decode_rates).p50;

    let total_out_tokens: usize = resps.iter().map(|r| r.output_tokens).sum();
    let slo_met_reqs = resps.iter().filter(|r| r.met_slo).count();
    let slo_met_tokens: usize = resps
        .iter()
        .filter(|r| r.met_slo)
        .map(|r| r.output_tokens)
        .sum();
    let n_reqs = resps.len().max(1);
    let wall = total_wall_secs.max(1e-6);

    let aggregate_decode_tok_s = if concurrency == 1 {
        decode_tok_s_per_req_median
    } else {
        finite_or_zero(total_out_tokens as f64 / wall)
    };
    let goodput_req_s = finite_or_zero(slo_met_reqs as f64 / wall);
    let goodput_tok_s = finite_or_zero(slo_met_tokens as f64 / wall);
    let slo_attainment_pct = finite_or_zero((slo_met_reqs as f64) * 100.0 / (n_reqs as f64));

    let bws: Vec<f64> = resps
        .iter()
        .filter_map(|r| r.effective_bandwidth_gbs)
        .collect();
    let bw_pcts: Vec<f64> = resps.iter().filter_map(|r| r.peak_bandwidth_pct).collect();
    let launches: Vec<f64> = resps
        .iter()
        .filter_map(|r| r.kernel_launches.map(|v| v as f64))
        .collect();
    let comms: Vec<f64> = resps.iter().filter_map(|r| r.comm_ms).collect();

    PerfCellResult {
        prompt_tokens,
        decode_tokens,
        concurrency,
        repeats,
        ttft_ms,
        tpot_ms,
        itl_ms,
        prefill_tok_s_median,
        decode_tok_s_per_req_median,
        aggregate_decode_tok_s,
        goodput_req_s,
        goodput_tok_s,
        slo_attainment_pct,
        effective_bandwidth_gbs_median: (!bws.is_empty())
            .then(|| LatencySummary::from_samples(&bws).p50),
        peak_bandwidth_pct_median: (!bw_pcts.is_empty())
            .then(|| LatencySummary::from_samples(&bw_pcts).p50),
        avg_kernel_launches: (!launches.is_empty())
            .then(|| LatencySummary::from_samples(&launches).mean),
        avg_comm_ms: (!comms.is_empty()).then(|| LatencySummary::from_samples(&comms).mean),
        roofline_floors,
    }
}

fn make_disjoint_token_ids(nat: &NativeEngineTarget, len: usize, seed: usize) -> Vec<u32> {
    let vocab = nat.engine.tokenizer.vocab_size().max(4);
    (0..len)
        .map(|i| ((i * (seed + 7) + seed * 1009 + 3) % vocab) as u32)
        .collect()
}

fn make_synthetic_prompt(approx_tokens: usize, seed: usize) -> String {
    let words = [
        "unified",
        "memory",
        "bandwidth",
        "kernel",
        "quantization",
        "wavefront",
        "stream",
        "latency",
        "buffer",
        "vector",
        "schedule",
        "context",
    ];
    let mut s = String::with_capacity(approx_tokens * 7);
    for i in 0..approx_tokens {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(words[(i * (seed + 3) + seed) % words.len()]);
    }
    s
}

#[cfg(test)]
mod roofline_tests {
    use super::*;
    use dubu_core::plan::bounds::{
        PREFILL_PP512_TOKENS, QWEN4_35B_A3B_ACTIVE_PARAMS, QWEN4_35B_A3B_WEIGHT_BYTES_20GIB,
        STRIX_HALO_STREAM_BW_BYTES_PER_SEC, STRIX_HALO_WMMA_FLOPS_PER_SEC,
    };

    #[test]
    fn perf_roofline_floors_separate_and_backward_compatible() {
        let floors = prefill_roofline_floors(
            PREFILL_PP512_TOKENS,
            QWEN4_35B_A3B_WEIGHT_BYTES_20GIB,
            QWEN4_35B_A3B_ACTIVE_PARAMS,
            STRIX_HALO_STREAM_BW_BYTES_PER_SEC,
            STRIX_HALO_WMMA_FLOPS_PER_SEC,
        );
        let dram = floors.dram_weight_read_floor_tok_s.unwrap();
        let compute = floors.active_compute_floor_tok_s.unwrap();
        assert!((dram - 5677.0).abs() < 2.0, "dram floor {dram}");
        assert!((compute - 24750.0).abs() < 50.0, "compute floor {compute}");
        assert_ne!(dram, compute);
        assert!((floors.crossover_tokens.unwrap() - 2230.0).abs() < 25.0);

        // Old JSON without roofline fields still deserializes with None defaults.
        let legacy = "{}";
        let parsed: PerfRooflineFloors = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed, PerfRooflineFloors::default());

        let encoded = serde_json::to_string(&floors).unwrap();
        let decoded: PerfRooflineFloors = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, floors);
    }

    fn sample_cell(roofline_floors: Option<PerfRooflineFloors>) -> PerfCellResult {
        PerfCellResult {
            prompt_tokens: 512,
            decode_tokens: 64,
            concurrency: 1,
            repeats: 2,
            ttft_ms: LatencySummary::default(),
            tpot_ms: LatencySummary::default(),
            itl_ms: LatencySummary::default(),
            prefill_tok_s_median: 1000.0,
            decode_tok_s_per_req_median: 100.0,
            aggregate_decode_tok_s: 100.0,
            goodput_req_s: 1.0,
            goodput_tok_s: 100.0,
            slo_attainment_pct: 100.0,
            effective_bandwidth_gbs_median: Some(200.0),
            peak_bandwidth_pct_median: Some(50.0),
            avg_kernel_launches: Some(12.0),
            avg_comm_ms: Some(0.5),
            roofline_floors,
        }
    }

    #[test]
    fn perf_cell_result_embeds_roofline_floors_with_legacy_default() {
        let floors = prefill_roofline_floors(
            PREFILL_PP512_TOKENS,
            QWEN4_35B_A3B_WEIGHT_BYTES_20GIB,
            QWEN4_35B_A3B_ACTIVE_PARAMS,
            STRIX_HALO_STREAM_BW_BYTES_PER_SEC,
            STRIX_HALO_WMMA_FLOPS_PER_SEC,
        );
        let populated = sample_cell(Some(floors));
        let encoded = serde_json::to_string(&populated).unwrap();
        let decoded: PerfCellResult = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.roofline_floors, Some(floors));

        // Legacy JSON without the new field deserializes with None.
        let mut value = serde_json::to_value(sample_cell(None)).unwrap();
        let obj = value.as_object_mut().unwrap();
        obj.remove("roofline_floors");
        let legacy: PerfCellResult = serde_json::from_value(value).unwrap();
        assert_eq!(legacy.roofline_floors, None);
    }
}
