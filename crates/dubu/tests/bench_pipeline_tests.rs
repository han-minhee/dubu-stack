use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use dubu::tooling::bench::acts::{
    ACT_FORMAT_VERSION, ActSnapshotHeader, ActSnapshotReader, ActSnapshotWriter,
    compute_vector_drift,
};
use dubu::tooling::bench::behavioral::{
    BehavioralSuiteResult, BehavioralTaskResult, RulerConfig, aggregate_behavioral_results,
    analyze_degeneracy, analyze_reasoning_length, compare_behavioral, extract_final_answer,
};
use dubu::tooling::bench::corpora::{
    EvalCorpus, builtin_corpora, calibration_corpora, default_greedy_prompts,
};
use dubu::tooling::bench::external::{ingest_evalplus, ingest_livecodebench, ingest_lm_eval};
use dubu::tooling::bench::gate::{GatePolicy, GatePreset, ProvenanceCheckOptions, compare_runs};
use dubu::tooling::bench::layer_bench::{EvalScope, LayerBenchConfig, LayerSelection};
use dubu::tooling::bench::logits::{
    LogitChunkMeta, LogitSnapshotHeader, LogitSnapshotReader, LogitSnapshotWriter,
    LogitStorageMode, RefStepRecord,
};
use dubu::tooling::bench::pareto::{
    compute_memory_matched_pareto_frontier, compute_pareto_frontier,
};
use dubu::tooling::bench::perf::PerfConfig;
use dubu::tooling::bench::quant_metrics::{
    DomainQuantMetrics, GreedyTrajectory, QuantEvalConfig, QuantFidelityResult,
    compare_greedy_trajectories, compare_step_distributions, snapshot_reference_logits,
};
use dubu::tooling::bench::report::{
    render_comparison_markdown, render_frontier_markdown, render_run_markdown,
};
use dubu::tooling::bench::schema::{BenchmarkRun, MemoryFootprint, RunProvenance, SloConfig};
use dubu::tooling::bench::stats::{
    LatencySummary, mcnemar_exact, paired_bootstrap_ci, sha256_bytes,
};
use dubu::tooling::bench::target::{
    GenRequest, HttpEndpointKind, HttpOpenAiTarget, NativeEngineTarget, Target,
};
use dubu::tooling::bench::{PipelineConfig, PipelineTiers, run_pipeline};
use dubu::tooling::engine::{Engine, EngineConfig};
use dubu::tooling::gguf::test_support::write_synthetic_minimax_gguf as write_shared_minimax_gguf;
use dubu::tooling::gguf::{GgmlType, GgufValue, GgufWriter};
use dubu::tooling::kernels::{BackendPreference, Device};
use dubu::tooling::kv::KvDType;
use dubu::tooling::models::LoadOptions;
use serde_json::{Value, json};

fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("dubu_bench_{tag}_{}_{}", std::process::id(), nanos));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn stats_percentiles_bootstrap_mcnemar_and_sha256() {
    let samples = [10.0, 20.0, 30.0, 40.0, 50.0];
    let s = LatencySummary::from_samples(&samples);
    assert_eq!(s.count, 5);
    assert!((s.min - 10.0).abs() < 1e-9);
    assert!((s.p50 - 30.0).abs() < 1e-9);
    assert!((s.max - 50.0).abs() < 1e-9);
    assert!((s.jitter_p99_p50 - (s.p99 - s.p50)).abs() < 1e-9);

    let base = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let cand = vec![1.5, 2.5, 3.5, 4.5, 5.5, 6.5];
    let ci = paired_bootstrap_ci(&base, &cand, 500, 7).unwrap();
    assert!((ci.mean_diff - 0.5).abs() < 1e-9);
    assert!((ci.ci_low - 0.5).abs() < 1e-9);
    assert!((ci.ci_high - 0.5).abs() < 1e-9);

    // Exact binomial p-value for b=10, c=0 is 2 * 2^-10 = 1/512 = 0.001953125
    let mut outcomes = vec![(true, false); 10];
    outcomes.extend(vec![(true, true); 20]);
    let mc = mcnemar_exact(&outcomes);
    assert_eq!(mc.both_pass, 20);
    assert_eq!(mc.pass_to_fail, 10);
    assert_eq!(mc.fail_to_pass, 0);
    assert!((mc.exact_p_value - 0.001953125).abs() < 1e-12);

    assert_eq!(
        sha256_bytes(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn logits_roundtrip_and_distribution_divergence() {
    let dir = unique_temp_dir("logits");
    let logits_a = vec![4.0f32, 1.5, 0.2, -1.0, -3.0, 2.2, 0.0, -2.5];
    let logits_b = vec![3.6f32, 1.8, 0.4, -0.8, -2.9, 2.1, 0.1, -2.2];

    for (fname, mode) in [
        ("full.dubu-log", LogitStorageMode::FullF16),
        ("topk.dubu-log", LogitStorageMode::TopKTail { k: 6 }),
    ] {
        let path = dir.join(fname);
        let hdr = LogitSnapshotHeader {
            version: 1,
            mode,
            vocab_size: logits_a.len(),
            model_id: "ref".to_owned(),
            model_sha256: None,
            tokenizer_sha256: Some("tok".to_owned()),
            kv_dtype: Some("F16".to_owned()),
            ctx_len: 512,
            chunks: Vec::new(),
        };
        let mut w = LogitSnapshotWriter::create(&path, hdr).unwrap();
        w.begin_chunk(LogitChunkMeta {
            domain: "prose".to_owned(),
            chunk_idx: 0,
            corpus_sha256: "abc".to_owned(),
            token_ids: vec![1, 2, 0],
            eval_start: 0,
            n_scored: 1,
        });
        w.write_step(0, &logits_a).unwrap();
        let finished = w.finish().unwrap();
        assert_eq!(finished.chunks.len(), 1);

        let mut r = LogitSnapshotReader::open(&path).unwrap();
        let rec: RefStepRecord = r.read_step().unwrap();
        let same = compare_step_distributions(&rec, 0, &logits_a);
        assert!(same.forward_kld < 1e-4, "same KLD={}", same.forward_kld);
        assert!(same.jsd < 1e-4, "same JSD={}", same.jsd);
        assert!(same.tvd < 1e-3, "same TVD={}", same.tvd);
        assert!(!same.top1_flipped);
        assert!((same.top5_overlap - 1.0).abs() < 1e-9);

        let pert = compare_step_distributions(&rec, 0, &logits_b);
        assert!(pert.forward_kld.is_finite() && pert.forward_kld > 0.001);
        assert!(pert.reverse_kld.is_finite() && pert.reverse_kld > 0.001);
        assert!(pert.jsd.is_finite() && pert.jsd > 0.0005);
        assert!(pert.tvd.is_finite() && pert.tvd > 0.01);
        assert!(!pert.top1_flipped);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn greedy_trajectory_agreement_cases() {
    let mk = |id: &str, ids: Vec<u32>, text: &str| GreedyTrajectory {
        prompt_id: id.to_owned(),
        domain: "code".to_owned(),
        prompt: "p".to_owned(),
        token_ids: Some(ids),
        text: text.to_owned(),
        degeneracy: analyze_degeneracy(text, false),
        reasoning: None,
    };
    let base = vec![
        mk("p1", vec![1, 2, 3, 4], "a"),
        mk("p2", (0..10).collect(), "b"),
    ];
    let exact = compare_greedy_trajectories(&base, &base).unwrap();
    assert!((exact.exact_match_rate - 1.0).abs() < 1e-9);
    assert!((exact.token_level_agreement - 1.0).abs() < 1e-9);

    let diverged = vec![
        mk("p1", vec![1, 2, 3, 4], "a"),
        mk("p2", vec![0, 1, 2, 3, 4, 99, 99, 99, 99, 99], "b"),
    ];
    let cmp = compare_greedy_trajectories(&base, &diverged).unwrap();
    assert!((cmp.exact_match_rate - 0.5).abs() < 1e-9);
    assert!((cmp.mean_prefix_match_tokens - 4.5).abs() < 1e-9);
    assert!(cmp.used_token_ids);
}

#[test]
fn degeneracy_detector_catches_loops_and_allows_prose() {
    assert!(analyze_degeneracy("   ", false).is_degenerate);
    assert!(analyze_degeneracy("aaaaaaaaaaaaaaaaaaaaaaaaaaaa", false).is_degenerate);
    let loop_text = "the cat sat on the mat the cat sat on the mat the cat sat on the mat the cat sat on the mat";
    let rep = analyze_degeneracy(loop_text, true);
    assert!(rep.is_degenerate);
    assert!(rep.repeated_4gram_ratio > 0.35);

    let clean = "Unified memory architectures share physical LPDDR5x memory between CPU cores and GPU compute units.";
    let ok = analyze_degeneracy(clean, false);
    assert!(!ok.is_degenerate);
}

#[test]
fn external_harness_ingestion_all_formats() {
    let dir = unique_temp_dir("external");

    let lm_path = dir.join("lm_eval.json");
    std::fs::write(
        &lm_path,
        serde_json::to_vec(&json!({
            "results": {
                "ifeval": {"prompt_level_strict_acc,none": 0.82, "alias": "ifeval"},
                "mmlu_pro": {"acc,none": 0.68}
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let lm = ingest_lm_eval(&lm_path).unwrap();
    assert!((lm.headline_metrics["ifeval"] - 0.82).abs() < 1e-9);
    assert!((lm.headline_metrics["mmlu_pro"] - 0.68).abs() < 1e-9);

    let ep_path = dir.join("evalplus.json");
    std::fs::write(
        &ep_path,
        serde_json::to_vec(&json!({
            "eval": {
                "HumanEval/0": [{"base_status": "pass", "plus_status": "pass"}],
                "HumanEval/1": [{"base_status": "pass", "plus_status": "fail"}]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let ep = ingest_evalplus(&ep_path).unwrap();
    assert!((ep.headline_metrics["base_pass_at_1"] - 1.0).abs() < 1e-9);
    assert!((ep.headline_metrics["plus_pass_at_1"] - 0.5).abs() < 1e-9);
    assert!(ep.task_outcomes["HumanEval/0"]);
    assert!(!ep.task_outcomes["HumanEval/1"]);

    let lcb_path = dir.join("lcb.json");
    std::fs::write(
        &lcb_path,
        serde_json::to_vec(&json!([
            {"question_id": "q1", "passed": true},
            {"question_id": "q2", "passed": false}
        ]))
        .unwrap(),
    )
    .unwrap();
    let lcb = ingest_livecodebench(&lcb_path).unwrap();
    assert!((lcb.headline_metrics["pass_at_1"] - 0.5).abs() < 1e-9);
    assert_eq!(lcb.task_outcomes.len(), 2);

    let _ = std::fs::remove_dir_all(&dir);
}

fn synthetic_run(
    label: &str,
    kv_dtype: &str,
    bytes: u64,
    decode_tok_s: f64,
    ppl: f64,
    kld: Option<f64>,
    beh_pass: usize,
) -> BenchmarkRun {
    let mut corp = BTreeMap::new();
    corp.insert("prose".to_owned(), "hash1".to_owned());
    let prov = RunProvenance {
        engine_kind: "dubu-engine-native".to_owned(),
        engine_version: env!("CARGO_PKG_VERSION").to_owned(),
        model_id: label.to_owned(),
        model_path: None,
        model_sha256: None,
        model_file_bytes: Some(bytes),
        arch: Some("Llama".to_owned()),
        quant_recipe: None,
        effective_bpw: Some(4.25),
        kv_dtype: Some(kv_dtype.to_owned()),
        max_context_len: Some(4096),
        repack_soa: Some(true),
        tokenizer_sha256: Some("tokhash".to_owned()),
        vocab_size: Some(32000),
        chat_template_sha256: Some("cthash".to_owned()),
        backend: "wgpu".to_owned(),
        device_name: "test-gpu".to_owned(),
        device_fingerprint: None,
        peak_bandwidth_gbs: Some(200.0),
        dist_mode: "None".to_owned(),
        world_size: 1,
        transport: None,
        corpus_sha256: corp,
    };
    let mut run = BenchmarkRun::new(label, prov);
    run.memory = Some(MemoryFootprint {
        model_file_bytes: bytes,
        gpu_weight_bytes: bytes,
        kv_cache_bytes: 1024,
        scratch_bytes: 1024,
        total_resident_bytes: bytes + 2048,
        bytes_per_decode_token: bytes,
        estimated_bpw: Some(4.25),
    });
    run.perf = Some(dubu::tooling::bench::perf::PerfSuiteResult {
        slo: SloConfig::default(),
        cells: vec![dubu::tooling::bench::perf::PerfCellResult {
            prompt_tokens: 512,
            decode_tokens: 64,
            concurrency: 1,
            repeats: 1,
            ttft_ms: LatencySummary::from_samples(&[100.0]),
            tpot_ms: LatencySummary::from_samples(&[20.0]),
            itl_ms: LatencySummary::from_samples(&[20.0]),
            prefill_tok_s_median: 500.0,
            decode_tok_s_per_req_median: decode_tok_s,
            aggregate_decode_tok_s: decode_tok_s,
            goodput_req_s: 1.0,
            goodput_tok_s: decode_tok_s,
            slo_attainment_pct: 100.0,
            effective_bandwidth_gbs_median: Some(100.0),
            peak_bandwidth_pct_median: Some(50.0),
            avg_kernel_launches: Some(100.0),
            avg_comm_ms: Some(0.0),
            roofline_floors: None,
        }],
        skipped_lengths: Vec::new(),
        headline_ttft_p50_ms: 100.0,
        headline_itl_p95_ms: 20.0,
        headline_decode_tok_s: decode_tok_s,
        headline_prefill_tok_s: 500.0,
        headline_goodput_req_s: 1.0,
        headline_peak_bw_pct: Some(50.0),
        headline_avg_power_watts: None,
        headline_energy_j_per_tok: None,
        headline_tok_per_s_per_watt: None,
    });
    run.quant = Some(QuantFidelityResult {
        ref_logits_path: None,
        ref_model_id: None,
        total_tokens_scored: 256,
        overall_ppl: ppl,
        overall_ppl_se: 0.05,
        overall_mean_nll: ppl.ln(),
        overall_nll_se: 0.01,
        overall_entropy_nats: 2.0,
        all_chunk_nlls: vec![ppl.ln(), ppl.ln()],
        overall_ref_cmp: kld.map(|k| {
            dubu::tooling::bench::quant_metrics::ReferenceLogitComparison {
                kld_mean: k,
                kld_se: 0.001,
                kld_p50: k,
                kld_p95: k * 2.0,
                kld_p99: k * 3.0,
                kld_max: k * 4.0,
                reverse_kld_mean: k,
                jsd_mean: k * 0.25,
                jsd_p95: k * 0.5,
                tvd_mean: 0.01,
                top1_flip_rate: 0.01,
                top1_agreement: 0.99,
                top5_rank_overlap: 0.98,
                top10_rank_overlap: 0.99,
                target_prob_abs_drift: 0.01,
                target_prob_signed_delta: 0.0,
                chunk_klds: vec![k, k],
            }
        }),
        domains: BTreeMap::new(),
        greedy_trajectories: Vec::new(),
    });
    let tasks: Vec<BehavioralTaskResult> = (0..10)
        .map(|i| BehavioralTaskResult {
            task_id: format!("t{i}"),
            category: if i < 4 {
                "json_schema".to_owned()
            } else {
                "ruler".to_owned()
            },
            sub_kind: "test".to_owned(),
            context_len: None,
            depth_pct: None,
            expected_summary: "ok".to_owned(),
            output_preview: "ok".to_owned(),
            passed: i < beh_pass,
            degeneracy: analyze_degeneracy("ok", false),
            latency_ms: 10.0,
            reasoning: None,
        })
        .collect();
    let beh: BehavioralSuiteResult = aggregate_behavioral_results(tasks, true, Vec::new());
    run.behavioral = Some(beh);
    run
}

#[test]
fn pareto_frontier_and_gates_work_accurately() {
    let r_base = synthetic_run("base-f16", "Q8", 10_000, 20.0, 5.00, Some(0.0), 10);
    let r_good_q4 = synthetic_run("good-q4", "Q8", 5_000, 40.0, 5.02, Some(0.004), 10);
    let r_dom = synthetic_run("dominated-q4", "Q8", 6_000, 30.0, 5.20, Some(0.025), 9);
    let r_fast_q2 = synthetic_run("fast-q2", "Q8", 2_500, 70.0, 5.40, Some(0.080), 8);

    let frontier = compute_pareto_frontier(&[
        r_base.clone(),
        r_good_q4.clone(),
        r_dom.clone(),
        r_fast_q2.clone(),
    ]);
    assert!(
        frontier
            .pareto_optimal_labels
            .contains(&"base-f16".to_owned())
    );
    assert!(
        frontier
            .pareto_optimal_labels
            .contains(&"good-q4".to_owned())
    );
    assert!(
        frontier
            .pareto_optimal_labels
            .contains(&"fast-q2".to_owned())
    );
    assert!(
        !frontier
            .pareto_optimal_labels
            .contains(&"dominated-q4".to_owned())
    );

    let md = render_frontier_markdown(&frontier);
    assert!(md.contains("Multi-Objective Pareto Frontier"));

    let strict = GatePolicy::from_preset(GatePreset::StrictQuant);
    let pass_cmp = compare_runs(
        &r_base,
        &r_good_q4,
        &strict,
        &ProvenanceCheckOptions::default(),
    );
    assert!(
        pass_cmp.passed,
        "expected compliant q4 to pass: {:?}",
        pass_cmp.gate_checks
    );
    assert!(render_comparison_markdown(&pass_cmp).contains("PASS"));

    let fail_cmp = compare_runs(
        &r_base,
        &r_fast_q2,
        &strict,
        &ProvenanceCheckOptions::default(),
    );
    assert!(!fail_cmp.passed);

    // Legacy KV dtype aliases are rejected during strict provenance checks.
    let legacy_base = synthetic_run("legacy-base", "Q8_0", 10_000, 20.0, 5.00, Some(0.0), 10);
    let alias_cmp = compare_runs(
        &legacy_base,
        &r_good_q4,
        &strict,
        &ProvenanceCheckOptions::default(),
    );
    assert!(!alias_cmp.provenance_ok);
    assert!(!alias_cmp.passed);

    // KV dtype mismatch fails unless allow_kv_change is set.
    let r_q4h_kv = synthetic_run("kv-q4h", "Q4", 10_000, 25.0, 5.01, Some(0.003), 10);
    let blocked = compare_runs(
        &r_base,
        &r_q4h_kv,
        &strict,
        &ProvenanceCheckOptions::default(),
    );
    assert!(!blocked.provenance_ok);
    assert!(!blocked.passed);

    let kv_policy = GatePolicy::from_preset(GatePreset::KvQuant);
    let allowed = compare_runs(
        &r_base,
        &r_q4h_kv,
        &kv_policy,
        &ProvenanceCheckOptions::default(),
    );
    assert!(allowed.provenance_ok);
    assert!(allowed.passed);

    let beh_cmp = compare_behavioral(
        r_base.behavioral.as_ref().unwrap(),
        r_fast_q2.behavioral.as_ref().unwrap(),
    );
    assert_eq!(beh_cmp.regressed_task_ids, vec!["t8", "t9"]);
}

#[derive(Clone)]
struct MockSseState {
    expected_token: String,
}

#[tokio::test]
async fn http_openai_target_streaming_concurrency_and_auth() {
    async fn handler(
        State(st): State<MockSseState>,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> impl IntoResponse {
        let auth = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if auth != format!("Bearer {}", st.expected_token) {
            return (StatusCode::UNAUTHORIZED, "unauthorized").into_response();
        }
        let prompt_text = body
            .get("messages")
            .and_then(|v| v.as_array())
            .and_then(|a| a.last())
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .unwrap_or("");
        let reply = if prompt_text.contains("{\"name\":\"uma\"") {
            "{\"name\":\"uma\",\"enabled\":true,\"ports\":[8080,8081]}"
        } else {
            "hello world from mock"
        };
        let mut sse_body = String::new();
        for piece in reply.split_inclusive(' ') {
            let chunk = json!({"choices":[{"index":0,"delta":{"content":piece}}]});
            sse_body.push_str(&format!("data: {chunk}\n\n"));
        }
        let end_chunk = json!({
            "choices":[{"index":0,"delta":{},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":12,"completion_tokens":6}
        });
        sse_body.push_str(&format!("data: {end_chunk}\n\ndata: [DONE]\n\n"));
        (
            StatusCode::OK,
            [("content-type", "text/event-stream")],
            sse_body,
        )
            .into_response()
    }

    let app = Router::new()
        .route("/v1/chat/completions", post(handler))
        .with_state(MockSseState {
            expected_token: "secret-key".to_owned(),
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let http = HttpOpenAiTarget::new(
        format!("http://{addr}"),
        "mock-model",
        "mock-http",
        Some("secret-key".to_owned()),
        HttpEndpointKind::OpenAi,
        512,
        Some("Q8".to_owned()),
    )
    .unwrap();

    let reqs = vec![
        GenRequest {
            messages: Some(vec![dubu::tooling::tokenizer::ChatMessage {
                role: "user".to_owned(),
                content: "ping 1".to_owned(),
            }]),
            max_tokens: 16,
            ..GenRequest::default()
        },
        GenRequest {
            messages: Some(vec![dubu::tooling::tokenizer::ChatMessage {
                role: "user".to_owned(),
                content: "ping 2".to_owned(),
            }]),
            max_tokens: 16,
            ..GenRequest::default()
        },
    ];
    let (resps, wall_s) = http
        .run_concurrent_batch_async(&reqs, 2, &SloConfig::default())
        .await
        .unwrap();
    assert_eq!(resps.len(), 2);
    assert!(wall_s >= 0.0);
    for r in &resps {
        assert_eq!(r.text, "hello world from mock");
        assert_eq!(r.prompt_tokens, 12);
        assert_eq!(r.output_tokens, 6);
        assert!(!r.itl_ms.is_empty());
        assert!(r.met_slo);
    }

    server.abort();
}

fn write_synthetic_minimax_gguf(path: &std::path::Path, perturb: f32) {
    write_shared_minimax_gguf(path, 16, 16, 1, 16, perturb, true);
}

#[tokio::test(flavor = "multi_thread")]
async fn native_engine_end_to_end_pipeline() {
    let dir = unique_temp_dir("native_e2e");
    let base_gguf = dir.join("base.gguf");
    let cand_gguf = dir.join("cand.gguf");
    let ref_logits = dir.join("base.dubu-log");
    write_synthetic_minimax_gguf(&base_gguf, 0.0);
    write_synthetic_minimax_gguf(&cand_gguf, 0.002);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let eng_cfg = || EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            ..LoadOptions::default()
        },
        max_context_len: 512,
        kv_dtype: KvDType::F16,
        max_batch: 16,
        ..EngineConfig::default()
    };

    let base_engine = Arc::new(Engine::load(dev.clone(), &base_gguf, eng_cfg()).unwrap());
    let base_target = NativeEngineTarget::new(
        base_engine,
        "synth-base",
        base_gguf.clone(),
        true,
        "None",
        1,
        None,
        true,
    )
    .unwrap();

    let corpora = vec![EvalCorpus {
        domain: "prose".to_owned(),
        source: "synthetic".to_owned(),
        sha256: sha256_bytes(b"abc def ghi jkl abcd efgh ijkl"),
        text: "abc def ghi jkl abcd efgh ijkl abc def ghi jkl".to_owned(),
        chat_templated: false,
    }];
    let qcfg = QuantEvalConfig {
        chunks_per_domain: 1,
        chunk_size: 12,
        stride: 6,
        greedy_max_tokens: 4,
        storage_mode: LogitStorageMode::FullF16,
    };

    snapshot_reference_logits(&base_target, &corpora, &qcfg, &ref_logits).unwrap();

    let pipe_cfg = PipelineConfig {
        tiers: PipelineTiers::default(),
        perf: PerfConfig {
            ctx_sweep: vec![16],
            decode_tokens: 4,
            concurrency_levels: vec![1],
            repeats: 1,
            warmup_tokens: 4,
            slo: SloConfig::default(),
        },
        quant: qcfg,
        ruler: RulerConfig {
            lengths: vec![64],
            depths_pct: vec![50],
            seed: 1,
            enabled: false,
        },
        corpora,
        greedy_prompts: default_greedy_prompts().into_iter().take(2).collect(),
        ref_logits_path: Some(ref_logits),
        save_logits_path: None,
        external_results: Vec::new(),
        layer_bench: None,
    };

    let base_run = run_pipeline(&Target::Native(&base_target), &pipe_cfg)
        .await
        .unwrap();

    let cand_engine = Arc::new(Engine::load(dev, &cand_gguf, eng_cfg()).unwrap());
    let cand_target = NativeEngineTarget::new(
        cand_engine,
        "synth-cand",
        cand_gguf,
        true,
        "None",
        1,
        None,
        true,
    )
    .unwrap();
    let cand_run = run_pipeline(&Target::Native(&cand_target), &pipe_cfg)
        .await
        .unwrap();

    let b_ref = base_run
        .quant
        .as_ref()
        .unwrap()
        .overall_ref_cmp
        .as_ref()
        .unwrap();
    assert!(b_ref.kld_mean < 1e-4);
    assert_eq!(b_ref.top1_flip_rate, 0.0);

    let c_ref = cand_run
        .quant
        .as_ref()
        .unwrap()
        .overall_ref_cmp
        .as_ref()
        .unwrap();
    assert!(c_ref.kld_mean.is_finite() && c_ref.kld_mean >= 0.0);

    let cmp = compare_runs(
        &base_run,
        &cand_run,
        &GatePolicy::from_preset(GatePreset::StrictQuant),
        &ProvenanceCheckOptions::default(),
    );
    assert!(cmp.provenance_ok);
    assert!(render_run_markdown(&cand_run).contains("Tier 1"));
    assert!(render_comparison_markdown(&cmp).contains("Gate Checklist"));

    let _ = std::fs::remove_dir_all(&dir);
}

fn write_synthetic_llama4_gguf(path: &std::path::Path, layer2_perturb: f32) {
    let vocab = 16usize;
    let h = 16usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 8usize;
    let inter = 16usize;
    let n_layers = 4usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "llama");
    w.add_u32("llama.block_count", n_layers as u32);
    w.add_u32("llama.embedding_length", h as u32);
    w.add_u32("llama.feed_forward_length", inter as u32);
    w.add_u32("llama.attention.head_count", nh as u32);
    w.add_u32("llama.attention.head_count_kv", nkv as u32);
    w.add_u32("llama.attention.key_length", hd as u32);
    w.add_u32("llama.rope.dimension_count", hd as u32);
    w.add_f32("llama.rope.freq_base", 10_000.0);
    w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6);

    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            let s = match i {
                0 => "<bos>".to_owned(),
                1 => "\u{0120}".to_owned(),
                15 => "<eos>".to_owned(),
                _ => ((b'a' + (i as u8 - 2)) as char).to_string(),
            };
            GgufValue::String(s)
        })
        .collect();
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", 15);

    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                 name: &str,
                 cols: usize,
                 rows: usize,
                 seed: usize,
                 delta: f32| {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i + seed * 11) % 17) as f32 - 8.0) * 0.025 + delta)
            .collect();
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
    };
    let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };

    add_m(&mut tensors, "token_embd.weight", h, vocab, 1, 0.0);
    add_m(&mut tensors, "output.weight", h, vocab, 2, 0.0);
    add_v(&mut tensors, "output_norm.weight", h);

    for l in 0..n_layers {
        let delta = if l == 2 { layer2_perturb } else { 0.0 };
        add_v(&mut tensors, &format!("blk.{l}.attn_norm.weight"), h);
        add_m(
            &mut tensors,
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            10 + l,
            0.0,
        );
        add_m(
            &mut tensors,
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            20 + l,
            0.0,
        );
        add_m(
            &mut tensors,
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            30 + l,
            0.0,
        );
        add_m(
            &mut tensors,
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            40 + l,
            0.0,
        );
        add_v(&mut tensors, &format!("blk.{l}.ffn_norm.weight"), h);
        add_m(
            &mut tensors,
            &format!("blk.{l}.ffn_gate.weight"),
            h,
            inter,
            50 + l,
            0.0,
        );
        add_m(
            &mut tensors,
            &format!("blk.{l}.ffn_up.weight"),
            h,
            inter,
            60 + l,
            0.0,
        );
        add_m(
            &mut tensors,
            &format!("blk.{l}.ffn_down.weight"),
            inter,
            h,
            70 + l,
            delta,
        );
    }

    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }
    w.write_to(path).unwrap();
}

#[test]
fn layer_selection_parsing_and_validation() {
    assert_eq!(LayerSelection::parse("all").unwrap(), LayerSelection::All);
    assert_eq!(
        LayerSelection::parse("5").unwrap(),
        LayerSelection::Explicit(vec![5])
    );
    assert_eq!(
        LayerSelection::parse("0..4").unwrap(),
        LayerSelection::Explicit(vec![0, 1, 2, 3])
    );
    assert_eq!(
        LayerSelection::parse("1..=3,0,2").unwrap(),
        LayerSelection::Explicit(vec![0, 1, 2, 3])
    );
    assert!(LayerSelection::parse("3..1").is_err());
    assert!(LayerSelection::parse("").unwrap().resolve(4).unwrap() == vec![0, 1, 2, 3]);
    assert!(LayerSelection::parse("0,4").unwrap().resolve(4).is_err());
}

#[test]
fn act_snapshot_roundtrip_and_drift() {
    let dir = unique_temp_dir("act_snapshot");
    let path = dir.join("ref.dubu-act");
    let header = ActSnapshotHeader {
        version: ACT_FORMAT_VERSION,
        model_id: "synth-llama".to_owned(),
        model_sha256: Some("abc".to_owned()),
        hidden_dim: 4,
        prompt_tokens: vec![1, 2, 3],
        layer_indices: vec![0, 1],
        records: Vec::new(),
    };
    let mut w = ActSnapshotWriter::create(&path, header).unwrap();
    let v0 = vec![1.0f32, -2.0, 0.5, 4.0, 0.25, -0.5, 1.5, -1.0];
    let v1 = vec![0.5f32, 0.5, -0.5, -0.5];
    w.write_record(0, "full_attention", &v0).unwrap();
    w.write_record(1, "full_attention", &v1).unwrap();
    let written = w.finish().unwrap();
    assert_eq!(written.records.len(), 2);

    let r = ActSnapshotReader::open(&path).unwrap();
    let recs = r.read_all().unwrap();
    assert_eq!(recs.len(), 2);
    assert_eq!(recs[0].0.layer_idx, 0);
    assert_eq!(recs[0].0.n_tokens, 2);
    assert_eq!(recs[0].1, v0);
    assert_eq!(recs[1].1, v1);

    let exact = compute_vector_drift(0, "full_attention", &v0, &v0).unwrap();
    assert!((exact.cosine_similarity - 1.0).abs() < 1e-6);
    assert!(exact.rel_l2_error < 1e-9);
    assert!(exact.sqnr_db >= 119.0);

    let noisy: Vec<f32> = v0.iter().map(|&x| x + 0.05).collect();
    let d = compute_vector_drift(0, "full_attention", &v0, &noisy).unwrap();
    assert!(d.cosine_similarity > 0.99);
    assert!(d.rel_l2_error > 0.0 && d.rel_l2_error < 0.2);
    assert!(d.sqnr_db.is_finite() && d.sqnr_db > 15.0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn native_scoped_layer_partial_and_acts_pipeline() {
    let dir = unique_temp_dir("scoped_layer_e2e");
    let base_gguf = dir.join("base4.gguf");
    let cand_gguf = dir.join("cand4.gguf");
    let ref_acts = dir.join("base4.dubu-act");
    write_synthetic_llama4_gguf(&base_gguf, 0.0);
    write_synthetic_llama4_gguf(&cand_gguf, 0.03);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let eng_cfg = || EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            ..LoadOptions::default()
        },
        max_context_len: 128,
        kv_dtype: KvDType::F16,
        max_batch: 8,
        ..EngineConfig::default()
    };

    let base_engine = Arc::new(
        Engine::load_dist_scoped(
            dev.clone(),
            &base_gguf,
            eng_cfg(),
            &dubu::tooling::dist::DistConfig::default(),
            None,
        )
        .unwrap(),
    );
    assert_eq!(base_engine.original_n_layers(), 4);
    assert_eq!(base_engine.loaded_n_layers(), 4);
    let base_target = NativeEngineTarget::new(
        base_engine,
        "llama4-base",
        base_gguf.clone(),
        true,
        "None",
        1,
        None,
        false,
    )
    .unwrap();

    let layer_only_tiers = PipelineTiers {
        perf: false,
        quant: false,
        behavioral: false,
        layers: true,
    };
    let base_cfg = PipelineConfig {
        tiers: layer_only_tiers.clone(),
        perf: PerfConfig::default(),
        quant: QuantEvalConfig::default(),
        ruler: RulerConfig {
            enabled: false,
            ..Default::default()
        },
        corpora: Vec::new(),
        greedy_prompts: Vec::new(),
        ref_logits_path: None,
        save_logits_path: None,
        external_results: Vec::new(),
        layer_bench: Some(LayerBenchConfig {
            scope: EvalScope::Layer,
            layer_selection: LayerSelection::parse("all").unwrap(),
            load_layers: None,
            batch_sizes: vec![1],
            kv_positions: vec![0, 8],
            warmup_iters: 1,
            iters: 3,
            include_embed: Some(false),
            include_lm_head: Some(false),
            sync_profile: true,
            save_acts_path: Some(ref_acts.clone()),
            ref_acts_path: None,
            act_prompt_tokens: Some(vec![1, 2, 3, 4]),
        }),
    };
    let base_run = run_pipeline(&Target::Native(&base_target), &base_cfg)
        .await
        .unwrap();
    let base_layers = base_run.layers.as_ref().unwrap();
    assert_eq!(base_layers.original_n_layers, 4);
    assert_eq!(base_layers.loaded_n_layers, 4);
    assert_eq!(base_layers.cells.len(), 8); // 4 layers * 2 kv_positions
    assert!(base_layers.cells[0].synced_profile.is_some());
    assert!(base_layers.cells[0].total_kernel_launches > 0);
    assert!(!base_layers.projected_full_model.is_empty());

    let cand_engine = Arc::new(
        Engine::load_dist_scoped(
            dev.clone(),
            &cand_gguf,
            eng_cfg(),
            &dubu::tooling::dist::DistConfig::default(),
            None,
        )
        .unwrap(),
    );
    let cand_target = NativeEngineTarget::new(
        cand_engine,
        "llama4-cand",
        cand_gguf,
        true,
        "None",
        1,
        None,
        false,
    )
    .unwrap();
    let cand_cfg = PipelineConfig {
        layer_bench: Some(LayerBenchConfig {
            save_acts_path: None,
            ref_acts_path: Some(ref_acts.clone()),
            ..base_cfg.layer_bench.clone().unwrap()
        }),
        ..base_cfg.clone()
    };
    let cand_run = run_pipeline(&Target::Native(&cand_target), &cand_cfg)
        .await
        .unwrap();
    let cand_layers = cand_run.layers.as_ref().unwrap();
    assert_eq!(cand_layers.layer_drift.len(), 4);
    // Layers 0 and 1 are identical to base; layer 2 perturbation introduces drift from layer 2 onward.
    assert!(cand_layers.layer_drift[0].rel_l2_error < 1e-4);
    assert!(cand_layers.layer_drift[1].rel_l2_error < 1e-4);
    assert!(cand_layers.layer_drift[2].rel_l2_error > 1e-3);

    let cmp = compare_runs(
        &base_run,
        &cand_run,
        &GatePolicy::from_preset(GatePreset::StrictQuant),
        &ProvenanceCheckOptions::default(),
    );
    assert!(cmp.provenance_ok);
    let ld = cmp.layer_delta.as_ref().unwrap();
    assert_eq!(ld.cells.len(), 8);
    assert!(!ld.operator_deltas.is_empty());
    assert!(render_run_markdown(&cand_run).contains("Per-Operator Breakdown"));
    assert!(render_run_markdown(&cand_run).contains("Per-Layer Activation Drift"));
    assert!(render_comparison_markdown(&cmp).contains("Scoped Layer & Operator Deltas"));

    // Fast partial loading (`max_layers = Some(2)`): loads only 2/4 layers and extrapolates to 4.
    let partial_engine = Arc::new(
        Engine::load_dist_scoped(
            dev,
            &base_gguf,
            eng_cfg(),
            &dubu::tooling::dist::DistConfig::default(),
            Some(2),
        )
        .unwrap(),
    );
    assert_eq!(partial_engine.original_n_layers(), 4);
    assert_eq!(partial_engine.loaded_n_layers(), 2);
    let partial_target = NativeEngineTarget::new(
        partial_engine,
        "llama4-partial",
        base_gguf,
        true,
        "None",
        1,
        None,
        false,
    )
    .unwrap();
    let partial_cfg = PipelineConfig {
        tiers: layer_only_tiers,
        perf: PerfConfig::default(),
        quant: QuantEvalConfig::default(),
        ruler: RulerConfig {
            enabled: false,
            ..Default::default()
        },
        corpora: Vec::new(),
        greedy_prompts: Vec::new(),
        ref_logits_path: None,
        save_logits_path: None,
        external_results: Vec::new(),
        layer_bench: Some(LayerBenchConfig {
            scope: EvalScope::Partial,
            layer_selection: LayerSelection::All,
            load_layers: Some(2),
            batch_sizes: vec![1],
            kv_positions: vec![0],
            warmup_iters: 1,
            iters: 3,
            include_embed: Some(true),
            include_lm_head: Some(true),
            sync_profile: true,
            save_acts_path: None,
            ref_acts_path: None,
            act_prompt_tokens: None,
        }),
    };
    let partial_run = run_pipeline(&Target::Native(&partial_target), &partial_cfg)
        .await
        .unwrap();
    let partial_layers = partial_run.layers.as_ref().unwrap();
    assert_eq!(partial_layers.loaded_n_layers, 2);
    assert_eq!(partial_layers.original_n_layers, 4);
    assert_eq!(partial_layers.cells.len(), 1);
    assert_eq!(partial_layers.cells[0].mode, "partial");
    assert_eq!(partial_layers.projected_full_model.len(), 1);
    assert_eq!(partial_layers.projected_full_model[0].original_n_layers, 4);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prod_4bit_gate_remediation_triage_and_memory_matched_pareto() {
    let mut base = synthetic_run("base-bf16", "Q8", 16_000, 30.0, 5.00, Some(0.0), 10);
    let mut cand = synthetic_run("cand-4bit", "Q8", 8_000, 60.0, 5.05, Some(0.012), 10);

    // Populate per-domain PPL so `code` spikes +3.5% while overall PPL stays +1.0% (<= 1.5%).
    let mk_dom = |dom: &str, ppl: f64| DomainQuantMetrics {
        domain: dom.to_owned(),
        corpus_sha256: "sha".to_owned(),
        chunks_scored: 2,
        tokens_scored: 512,
        ppl,
        ppl_se: 0.01,
        mean_nll: ppl.ln(),
        nll_se: 0.002,
        mean_entropy_nats: 1.5,
        chunk_nlls: vec![ppl.ln(), ppl.ln()],
        ref_cmp: None,
    };
    base.quant.as_mut().unwrap().domains = BTreeMap::from([
        ("prose".to_owned(), mk_dom("prose", 5.00)),
        ("code".to_owned(), mk_dom("code", 4.00)),
    ]);
    cand.quant.as_mut().unwrap().domains = BTreeMap::from([
        ("prose".to_owned(), mk_dom("prose", 5.02)),
        ("code".to_owned(), mk_dom("code", 4.14)), // +3.5% spike
    ]);

    // Spike tail KLD_99 & drop json_schema + tool_call + ruler (with KV change).
    let rc = cand
        .quant
        .as_mut()
        .unwrap()
        .overall_ref_cmp
        .as_mut()
        .unwrap();
    rc.kld_p95 = 0.16;
    rc.kld_p99 = 0.35;

    let mut base_tasks = base.behavioral.as_ref().unwrap().tasks.clone();
    base_tasks.push(BehavioralTaskResult {
        task_id: "tc0".to_owned(),
        category: "tool_call".to_owned(),
        sub_kind: "tool".to_owned(),
        context_len: None,
        depth_pct: None,
        expected_summary: "ok".to_owned(),
        output_preview: "ok".to_owned(),
        passed: true,
        degeneracy: analyze_degeneracy("ok", false),
        latency_ms: 10.0,
        reasoning: None,
    });
    base.behavioral = Some(aggregate_behavioral_results(base_tasks, true, Vec::new()));

    let mut cand_tasks = cand.behavioral.as_ref().unwrap().tasks.clone();
    // Fail one json_schema task (t0), one ruler task (t4), and the tool_call task (tc0).
    cand_tasks[0].passed = false;
    cand_tasks[4].passed = false;
    cand_tasks.push(BehavioralTaskResult {
        task_id: "tc0".to_owned(),
        category: "tool_call".to_owned(),
        sub_kind: "tool".to_owned(),
        context_len: None,
        depth_pct: None,
        expected_summary: "ok".to_owned(),
        output_preview: "bad".to_owned(),
        passed: false,
        degeneracy: analyze_degeneracy("bad", false),
        latency_ms: 10.0,
        reasoning: None,
    });
    cand.behavioral = Some(aggregate_behavioral_results(cand_tasks, true, Vec::new()));
    cand.provenance.kv_dtype = Some("Q4".to_owned());

    let prod_policy = GatePolicy::from_preset(GatePreset::parse("prod-4bit").unwrap());
    let cmp = compare_runs(
        &base,
        &cand,
        &prod_policy,
        &ProvenanceCheckOptions {
            allow_kv_change: true,
            ..Default::default()
        },
    );
    assert!(!cmp.passed);
    assert!(
        cmp.gate_checks
            .iter()
            .any(|g| g.name == "quant_domain_ppl_rel_increase" && !g.passed)
    );
    assert!(
        cmp.gate_checks
            .iter()
            .any(|g| g.name == "quant_kld_p95" && !g.passed)
    );
    assert!(
        cmp.gate_checks
            .iter()
            .any(|g| g.name == "behavioral_tool_call_drop" && !g.passed)
    );

    // Should diagnose domain PPL spike, KLD_99 tail spike, json_schema/tool_call, and RULER KV drop.
    let syms: Vec<&str> = cmp
        .remediations
        .iter()
        .map(|r| r.symptom.as_str())
        .collect();
    assert!(syms.iter().any(|s| s.contains("Domain perplexity (code)")));
    assert!(syms.iter().any(|s| s.contains("Tail KLD_99")));
    assert!(syms.iter().any(|s| s.contains("json_schema")));
    assert!(syms.iter().any(|s| s.contains("tool_call")));
    assert!(syms.iter().any(|s| s.contains("Long-context RULER")));
    let md = render_comparison_markdown(&cmp);
    assert!(md.contains("Symptom-Guided Remediation Triage"));
    assert!(md.contains("Worst Domain PPL Delta"));

    // Memory-matched Pareto: 8B-Q8 (9 GB weights + 2 GB KV = 11 GB) vs 14B-Q4 (8.5 GB weights + 8 GB FP16 KV = 16.5 GB).
    // Weight-only Pareto keeps both (14B-Q4 has smaller weight bytes than 8B-Q8 here);
    // memory-matched Pareto (include_kv=true) shows 8B-Q8 strictly dominates 14B-Q4!
    let mut r_8b_q8 = synthetic_run("8b-q8-q8kv", "Q8", 9_000, 48.0, 4.80, Some(0.002), 10);
    r_8b_q8.memory.as_mut().unwrap().kv_cache_bytes = 2_000;
    r_8b_q8.memory.as_mut().unwrap().total_resident_bytes = 11_000;

    let mut r_14b_q4 = synthetic_run("14b-q4-fp16kv", "F16", 8_500, 32.0, 5.10, Some(0.015), 9);
    r_14b_q4.memory.as_mut().unwrap().kv_cache_bytes = 8_000;
    r_14b_q4.memory.as_mut().unwrap().total_resident_bytes = 16_500;

    let w_only = compute_pareto_frontier(&[r_8b_q8.clone(), r_14b_q4.clone()]);
    assert!(
        w_only
            .pareto_optimal_labels
            .contains(&"14b-q4-fp16kv".to_owned())
    );

    let mem_matched = compute_memory_matched_pareto_frontier(&[r_8b_q8, r_14b_q4], true);
    assert_eq!(mem_matched.pareto_optimal_labels, vec!["8b-q8-q8kv"]);
    assert!(render_frontier_markdown(&mem_matched).contains("Total Mem (GiB)"));
}

#[test]
fn kld_max_gates_and_reasoning_length_telemetry() {
    // 1. Verify GatePolicy max_kld_max thresholds for all presets.
    assert_eq!(
        GatePolicy::from_preset(GatePreset::StrictQuant).max_kld_max,
        Some(1.5)
    );
    assert_eq!(
        GatePolicy::from_preset(GatePreset::Production4Bit).max_kld_max,
        Some(3.0)
    );
    assert_eq!(
        GatePolicy::from_preset(GatePreset::Sub4BitQuant).max_kld_max,
        Some(6.0)
    );
    assert_eq!(
        GatePolicy::from_preset(GatePreset::EngineParity).max_kld_max,
        Some(0.8)
    );

    // 2. Verify quant_kld_max gate rejects catastrophic single-token KLD spikes even when kld_mean is tiny.
    let mut base = synthetic_run("base-q8", "Q8", 20_000, 15.0, 5.00, Some(0.0), 10);
    let mut cand = synthetic_run("cand-dynamic-hq", "Q8", 12_000, 28.0, 5.02, Some(0.01), 10);
    cand.quant
        .as_mut()
        .unwrap()
        .overall_ref_cmp
        .as_mut()
        .unwrap()
        .kld_max = 4.2;

    // 3. Attach <think>...</think> greedy trajectories to test reasoning-length telemetry.
    let base_think_text = "<think>3 nodes * 4 GPUs = 12 GPUs. 12 * 18 = 216 GiB.</think>\n216";
    let cand_think_ok = "<think>First compute GPUs: 3 times 4 equals 12 GPUs across the cluster. Multiply 12 by 18 GiB per GPU to get 216 GiB total.</think>\n216";
    let cand_think_unterm = "<think>First compute GPUs: 3 times 4 equals 12 GPUs across the cluster and keep rambling forever without closing";

    let base_m = analyze_reasoning_length(base_think_text, None);
    let cand_ok_m = analyze_reasoning_length(cand_think_ok, None);
    let cand_unterm_m = analyze_reasoning_length(cand_think_unterm, None);
    assert!(!base_m.unterminated_think);
    assert!(base_m.think_tokens > 0 && base_m.answer_tokens > 0);
    assert_eq!(extract_final_answer(base_think_text), "216");
    assert!(cand_ok_m.think_tokens > base_m.think_tokens);
    assert!(cand_unterm_m.unterminated_think);
    assert_eq!(cand_unterm_m.answer_tokens, 0);

    base.quant.as_mut().unwrap().greedy_trajectories = vec![
        GreedyTrajectory {
            prompt_id: "greedy-think-math".to_owned(),
            domain: "reasoning".to_owned(),
            prompt: "math".to_owned(),
            token_ids: None,
            text: base_think_text.to_owned(),
            degeneracy: analyze_degeneracy(base_think_text, false),
            reasoning: Some(base_m.clone()),
        },
        GreedyTrajectory {
            prompt_id: "greedy-think-logic".to_owned(),
            domain: "reasoning".to_owned(),
            prompt: "logic".to_owned(),
            token_ids: None,
            text: "<think>Gamma < Alpha < Beta.</think>\nGamma".to_owned(),
            degeneracy: analyze_degeneracy("Gamma", false),
            reasoning: Some(analyze_reasoning_length(
                "<think>Gamma < Alpha < Beta.</think>\nGamma",
                None,
            )),
        },
    ];
    cand.quant.as_mut().unwrap().greedy_trajectories = vec![
        GreedyTrajectory {
            prompt_id: "greedy-think-math".to_owned(),
            domain: "reasoning".to_owned(),
            prompt: "math".to_owned(),
            token_ids: None,
            text: cand_think_ok.to_owned(),
            degeneracy: analyze_degeneracy(cand_think_ok, false),
            reasoning: Some(cand_ok_m),
        },
        GreedyTrajectory {
            prompt_id: "greedy-think-logic".to_owned(),
            domain: "reasoning".to_owned(),
            prompt: "logic".to_owned(),
            token_ids: None,
            text: cand_think_unterm.to_owned(),
            degeneracy: analyze_degeneracy(cand_think_unterm, true),
            reasoning: Some(cand_unterm_m),
        },
    ];

    let prod = GatePolicy::from_preset(GatePreset::Production4Bit);
    let cmp_prod = compare_runs(&base, &cand, &prod, &ProvenanceCheckOptions::default());
    assert!(!cmp_prod.passed);
    assert!(
        cmp_prod
            .gate_checks
            .iter()
            .any(|g| g.name == "quant_kld_max" && !g.passed)
    );
    assert_eq!(cmp_prod.quant_delta.as_ref().unwrap().kld_max, Some(4.2));
    assert!(
        cmp_prod
            .remediations
            .iter()
            .any(|r| r.symptom.contains("Max-KLD"))
    );
    assert!(
        cmp_prod
            .remediations
            .iter()
            .any(|r| r.symptom.contains("Reasoning chain drift"))
    );

    let rd = cmp_prod.reasoning_delta.as_ref().unwrap();
    assert_eq!(rd.n_reasoning_prompts, 2);
    assert_eq!(rd.baseline_unterminated_count, 0);
    assert_eq!(rd.candidate_unterminated_count, 1);
    assert!(rd.think_length_ratio_vs_baseline.unwrap() > 1.5);
    assert!((rd.answer_preserved_rate.unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(
        rd.per_prompt["greedy-think-math"].answer_preserved,
        Some(true)
    );
    assert_eq!(
        rd.per_prompt["greedy-think-logic"].answer_preserved,
        Some(false)
    );

    // Sub4BitQuant (max_kld_max = 6.0) passes quant_kld_max for kld_max = 4.2.
    let sub4 = GatePolicy::from_preset(GatePreset::Sub4BitQuant);
    let cmp_sub4 = compare_runs(&base, &cand, &sub4, &ProvenanceCheckOptions::default());
    assert!(
        cmp_sub4
            .gate_checks
            .iter()
            .any(|g| g.name == "quant_kld_max" && g.passed)
    );

    // Markdown reports render both KLD Max and Reasoning-Length Telemetry.
    let run_md = render_run_markdown(&cand);
    assert!(run_md.contains("Max `4.20000`"));
    assert!(run_md.contains("KLD Max"));
    let cmp_md = render_comparison_markdown(&cmp_prod);
    assert!(cmp_md.contains("KLD Mean / P95 / P99 / Max"));
    assert!(cmp_md.contains("Reasoning-Length Telemetry"));
    assert!(cmp_md.contains("Unterminated `<think>`"));

    // Verify calibration_corpora() is strictly disjoint from builtin_corpora() and default_greedy_prompts().
    let calib = calibration_corpora();
    let eval = builtin_corpora();
    let greedy = default_greedy_prompts();
    assert_eq!(calib.len(), 6);
    for c in &calib {
        assert!(!eval.iter().any(|e| e.sha256 == c.sha256));
        assert!(!greedy.iter().any(|g| c.text.contains(&g.prompt)));
    }
}
