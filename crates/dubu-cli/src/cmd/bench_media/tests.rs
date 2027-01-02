use dubu_models::models::diffusion::minimax_h3::MiniMaxH3DitConfig;

use super::budget::*;
use super::*;
use crate::args::{BenchAction, Cli, Commands};
use clap::Parser;

fn parse_media(cli: &Cli) -> &BenchMediaArgs {
    let Some(Commands::Bench { action }) = &cli.command else {
        panic!("expected bench command");
    };
    let BenchAction::Media(args) = action.as_ref() else {
        panic!("expected bench media action");
    };
    args
}

#[test]
fn parse_models_and_formats_filters() {
    assert_eq!(
        parse_models("flux3-klein").unwrap(),
        vec![MediaModel::Flux3Klein]
    );
    assert_eq!(
        parse_models("flux3,flux3-klein").unwrap(),
        vec![MediaModel::Flux3Klein]
    );
    assert_eq!(
        parse_models("all").unwrap(),
        vec![
            MediaModel::Flux3Klein,
            MediaModel::Krea2Turbo,
            MediaModel::MinimaxH3
        ]
    );
    assert_eq!(
        parse_models("krea2,minimax-h3,krea2-turbo").unwrap(),
        vec![MediaModel::Krea2Turbo, MediaModel::MinimaxH3]
    );
    assert!(parse_models("").is_err());
    assert!(parse_models("flux3-klein,bogus").is_err());

    assert_eq!(
        parse_formats("bf16,int8,fp8").unwrap(),
        vec![BenchFormat::Bf16, BenchFormat::Int8, BenchFormat::Fp8]
    );
    assert_eq!(
        parse_formats("fp8,fp8,fp8e4m3").unwrap(),
        vec![BenchFormat::Fp8]
    );
    assert_eq!(
        parse_formats("all").unwrap(),
        vec![BenchFormat::Bf16, BenchFormat::Int8, BenchFormat::Fp8]
    );
    assert!(parse_formats("").is_err());
    assert!(parse_formats("int4").is_err());
}

#[test]
fn resolution_validation_rejects_bad_sizes() {
    assert!(validate_resolution(0).is_err());
    assert!(validate_resolution(15).is_err());
    assert!(validate_resolution(100).is_err());
    assert!(validate_resolution(500).is_err());
    assert_eq!(validate_resolution(256).unwrap(), 256);
    assert_eq!(validate_resolution(512).unwrap(), 1024);
    assert_eq!(validate_resolution(1024).unwrap(), 4096);
}

#[test]
fn cli_parses_bench_media_and_diffusion_alias() {
    let media = Cli::try_parse_from(["dubu", "bench", "media"]).unwrap();
    let args = parse_media(&media);
    assert_eq!(args.models, "flux3-klein,krea2-turbo");
    assert_eq!(args.formats, "bf16,int8,fp8");
    assert_eq!(args.resolution, 512);
    assert_eq!(args.txt_len, 256);
    assert_eq!(args.steps, 2);
    assert_eq!(args.warmup, 1);
    assert!(!args.teacache);
    assert!(args.max_weight_gib.is_none());
    assert!(args.output.is_none());

    let alias = Cli::try_parse_from([
        "dubu",
        "bench",
        "diffusion",
        "--models",
        "all",
        "--formats",
        "fp8,int8",
        "--resolution",
        "1024",
        "--txt-len",
        "128",
        "--steps",
        "3",
        "--warmup",
        "0",
        "--teacache",
        "--max-weight-gib",
        "16.5",
        "--output",
        "media.json",
    ])
    .unwrap();
    let args = parse_media(&alias);
    assert_eq!(args.models, "all");
    assert_eq!(args.formats, "fp8,int8");
    assert_eq!(args.resolution, 1024);
    assert_eq!(args.txt_len, 128);
    assert_eq!(args.steps, 3);
    assert_eq!(args.warmup, 0);
    assert!(args.teacache);
    assert_eq!(args.max_weight_gib, Some(16.5));
    assert_eq!(args.output, Some(PathBuf::from("media.json")));
}

#[test]
fn report_json_roundtrips_with_skipped_and_error_rows() {
    let report = MediaBenchReport {
        schema_version: SCHEMA_VERSION,
        device_name: "Test GPU".to_owned(),
        backend: "wgpu".to_owned(),
        synthetic_weights: true,
        resolution: 512,
        img_len: 1024,
        txt_len: 256,
        steps_timed: 2,
        warmup: 1,
        results: vec![
            MediaBenchRow {
                model: "flux3-klein".to_owned(),
                format: "bf16".to_owned(),
                status: "ok".to_owned(),
                cold_pool_blocks: 2,
                fallback_reason: None,
                s_per_step: Some(1.25),
                effective_tflops: Some(9.5),
                weight_vram_gib: 12.5,
                std_steps: 15,
                projected_full_gen_s: Some(18.75),
                teacache_hit_rate: Some(0.4),
                teacache_decision_ms: Some(0.05),
                teacache_synthetic_proxy: Some(true),
                error: None,
            },
            MediaBenchRow {
                model: "minimax-h3".to_owned(),
                format: "bf16".to_owned(),
                status: "skipped_budget".to_owned(),
                cold_pool_blocks: 0,
                fallback_reason: None,
                s_per_step: None,
                effective_tflops: None,
                weight_vram_gib: 38.5,
                std_steps: 6,
                projected_full_gen_s: None,
                teacache_hit_rate: None,
                teacache_decision_ms: None,
                teacache_synthetic_proxy: None,
                error: None,
            },
            MediaBenchRow {
                model: "krea2-turbo".to_owned(),
                format: "fp8".to_owned(),
                status: "error".to_owned(),
                cold_pool_blocks: 0,
                fallback_reason: Some("synthetic fallback".to_owned()),
                s_per_step: None,
                effective_tflops: None,
                weight_vram_gib: 24.0,
                std_steps: 8,
                projected_full_gen_s: None,
                teacache_hit_rate: None,
                teacache_decision_ms: None,
                teacache_synthetic_proxy: None,
                error: Some("synthetic allocation failure".to_owned()),
            },
        ],
    };
    let text = serde_json::to_string(&report).unwrap();
    let parsed: MediaBenchReport = serde_json::from_str(&text).unwrap();
    assert_eq!(report, parsed);

    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["schema_version"], SCHEMA_VERSION);
    assert_eq!(value["synthetic_weights"], true);
    assert_eq!(value["results"][1]["status"], "skipped_budget");
    assert!(value["results"][1]["s_per_step"].is_null());
    assert_eq!(value["results"][2]["status"], "error");
    assert_eq!(value["results"][2]["error"], "synthetic allocation failure");
    assert_eq!(
        value["results"][0]["teacache_synthetic_proxy"],
        serde_json::json!(true)
    );
    assert!(value["results"][1].get("fallback_reason").is_none());
    assert_eq!(value["results"][2]["fallback_reason"], "synthetic fallback");
}

#[test]
fn tflops_estimate_scales_with_resolution() {
    let f1024 = estimate_step_flops(MediaModel::Flux3Klein, 4096, 256).unwrap() / 1e12;
    let f512 = estimate_step_flops(MediaModel::Flux3Klein, 1024, 256).unwrap() / 1e12;
    let f256 = estimate_step_flops(MediaModel::Flux3Klein, 256, 256).unwrap() / 1e12;
    assert!((f1024 - 42.919).abs() < 0.01, "flux3 1024 TFLOP={f1024}");
    assert!(f1024 > f512 && f512 > f256 && f256 > 0.0);

    let k1024 = estimate_step_flops(MediaModel::Krea2Turbo, 4096, 256).unwrap() / 1e12;
    assert!((k1024 - 118.831).abs() < 0.05, "krea2 1024 TFLOP={k1024}");

    let m1024 = estimate_step_flops(MediaModel::MinimaxH3, 4096, 256).unwrap() / 1e12;
    assert!((m1024 - 194.86).abs() < 0.05, "minimax 1024 TFLOP={m1024}");
}

#[test]
fn dimension_bounds_and_checked_math_reject_overflow() {
    assert_eq!(
        validate_measurement_params(4096, 4096, 1024, 64).unwrap(),
        65536
    );
    assert!(validate_resolution(4112).is_err());
    assert!(validate_resolution(10000).is_err());
    assert!(validate_measurement_params(512, usize::MAX, 1, 0).is_err());
    assert!(validate_measurement_params(512, 4097, 1, 0).is_err());
    assert!(validate_measurement_params(512, 0, 1, 0).is_err());
    assert!(validate_measurement_params(512, 256, 0, 0).is_err());
    assert!(validate_measurement_params(512, 256, 1025, 0).is_err());
    assert!(validate_measurement_params(512, 256, 1, 65).is_err());

    assert!(checked_elems(usize::MAX, 2, "test elements").is_err());
    assert!(checked_usize_add(usize::MAX, 1, "test add").is_err());
    assert!(checked_u64_mul(u64::MAX, 2, "test bytes").is_err());
    assert!(checked_u64_add(u64::MAX, 1, "test bytes").is_err());
}

#[test]
fn non_finite_and_negative_budget_rejected() {
    assert!(validate_max_weight_gib(None).is_ok());
    assert!(validate_max_weight_gib(Some(0.0)).is_ok());
    assert!(validate_max_weight_gib(Some(16.5)).is_ok());
    assert!(validate_max_weight_gib(Some(f64::NAN)).is_err());
    assert!(validate_max_weight_gib(Some(f64::INFINITY)).is_err());
    assert!(validate_max_weight_gib(Some(f64::NEG_INFINITY)).is_err());
    assert!(validate_max_weight_gib(Some(-1.0)).is_err());
}

#[test]
fn exit_error_when_all_executed_cells_fail() {
    let row = |status: &str| MediaBenchRow {
        model: "flux3-klein".to_owned(),
        format: "bf16".to_owned(),
        status: status.to_owned(),
        cold_pool_blocks: 0,
        fallback_reason: None,
        s_per_step: None,
        effective_tflops: None,
        weight_vram_gib: 12.0,
        std_steps: 15,
        projected_full_gen_s: None,
        teacache_hit_rate: None,
        teacache_decision_ms: None,
        teacache_synthetic_proxy: None,
        error: (status == "error").then(|| "synthetic failure".to_owned()),
    };
    let report = |rows: Vec<MediaBenchRow>| MediaBenchReport {
        schema_version: SCHEMA_VERSION,
        device_name: "Test GPU".to_owned(),
        backend: "wgpu".to_owned(),
        synthetic_weights: true,
        resolution: 512,
        img_len: 1024,
        txt_len: 256,
        steps_timed: 2,
        warmup: 1,
        results: rows,
    };

    assert!(ensure_report_success(&report(vec![row("error")])).is_err());
    assert!(ensure_report_success(&report(vec![row("error"), row("error")])).is_err());
    assert!(ensure_report_success(&report(vec![row("error"), row("skipped_budget")])).is_err());
    assert!(ensure_report_success(&report(vec![row("error"), row("ok")])).is_ok());
    assert!(ensure_report_success(&report(vec![row("skipped_budget")])).is_ok());
}

#[test]
fn fallback_classifier_only_retries_alloc_errors() {
    for message in [
        "allocation failed",
        "device allocation error",
        "out of memory while uploading",
        "CUDA OOM",
        "insufficient memory for buffer",
        "buffer size exceeds limit",
        "VRAM exhausted",
    ] {
        assert!(
            is_alloc_or_oom_error(message),
            "expected alloc/OOM classification for {message:?}"
        );
    }
    for message in [
        "shape mismatch",
        "invalid argument",
        "kernel compilation failed",
        "device lost",
        "panic: arithmetic overflow",
    ] {
        assert!(
            !is_alloc_or_oom_error(message),
            "unexpected alloc/OOM classification for {message:?}"
        );
    }
}

#[test]
fn minimax_adaln_budgeted_at_f32_bytes() {
    let cfg = MiniMaxH3DitConfig::image_33b();
    let d = cfg.hidden_size as u64;
    let attn_dim = (cfg.num_heads * cfg.head_dim) as u64;
    let mlp = cfg.mlp_hidden as u64;
    let layers = cfg.num_layers as u64;
    let dense = 3 * attn_dim * d + d * attn_dim + 2 * mlp * d + d * mlp;
    let dense_out_rows = 3 * attn_dim + d + 2 * mlp + d;
    let norm_elems = 2 * d + 2 * cfg.head_dim as u64;
    let adaln_elems = 6 * d * cfg.adaln_embed_dim as u64;
    let linear_only_1b = dense * layers;

    let int8 = estimate_full_weight_bytes(MediaModel::MinimaxH3, BenchFormat::Int8).unwrap();
    let fp8 = estimate_full_weight_bytes(MediaModel::MinimaxH3, BenchFormat::Fp8).unwrap();
    let bf16 = estimate_full_weight_bytes(MediaModel::MinimaxH3, BenchFormat::Bf16).unwrap();
    assert_eq!(int8, fp8);
    assert!(int8 > linear_only_1b);
    let expected_int8 = (dense + 4 * dense_out_rows + 4 * norm_elems + 4 * adaln_elems) * layers;
    assert_eq!(int8, expected_int8);
    let expected_bf16 = (2 * dense + 4 * norm_elems + 4 * adaln_elems) * layers;
    assert_eq!(bf16, expected_bf16);
}

#[test]
fn teacache_suppressed_on_skipped_or_failed_cells_and_labeled_proxy() {
    let metrics = Some((0.4, 0.05));
    assert_eq!(
        cell_teacache_fields(MediaModel::Flux3Klein, "ok", metrics),
        (Some(0.4), Some(0.05), Some(true))
    );
    assert_eq!(
        cell_teacache_fields(MediaModel::Flux3Klein, "skipped_budget", metrics),
        (None, None, None)
    );
    assert_eq!(
        cell_teacache_fields(MediaModel::Flux3Klein, "error", metrics),
        (None, None, None)
    );
    assert_eq!(
        cell_teacache_fields(MediaModel::Krea2Turbo, "ok", metrics),
        (None, None, None)
    );
    assert_eq!(
        cell_teacache_fields(MediaModel::MinimaxH3, "ok", metrics),
        (None, None, None)
    );
    assert_eq!(
        cell_teacache_fields(MediaModel::Flux3Klein, "ok", None),
        (None, None, None)
    );

    let (hit, ms, proxy) = cell_teacache_fields(MediaModel::Flux3Klein, "ok", metrics);
    let row = MediaBenchRow {
        model: "flux3-klein".to_owned(),
        format: "int8".to_owned(),
        status: "ok".to_owned(),
        cold_pool_blocks: 1,
        fallback_reason: Some("cold-pool fallback 2->1".to_owned()),
        s_per_step: Some(1.0),
        effective_tflops: Some(10.0),
        weight_vram_gib: 10.0,
        std_steps: 15,
        projected_full_gen_s: Some(15.0),
        teacache_hit_rate: hit,
        teacache_decision_ms: ms,
        teacache_synthetic_proxy: proxy,
        error: None,
    };
    let value = serde_json::to_value(&row).unwrap();
    assert_eq!(value["teacache_synthetic_proxy"], true);
    assert_eq!(value["teacache_hit_rate"], 0.4);
    assert_eq!(value["fallback_reason"], "cold-pool fallback 2->1");
}

#[test]
fn atomic_output_write_replaces_target_cleanly() {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "dubu-bench-media-atomic-{}-{unique}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    let target = dir.join("report.json");
    fs::write(&target, "old-content").unwrap();
    write_output_atomic(&target, "{\"ok\":true}\n").unwrap();
    assert_eq!(fs::read_to_string(&target).unwrap(), "{\"ok\":true}\n");
    let leftovers: Vec<String> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name != "report.json")
        .collect();
    assert!(leftovers.is_empty(), "unexpected temp files: {leftovers:?}");
    let _ = fs::remove_dir_all(&dir);
}
