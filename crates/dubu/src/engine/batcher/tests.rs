use super::*;
use crate::gguf::{GgmlType, GgufValue, GgufWriter};
use crate::kernels::BackendPreference;
use crate::models::{LoraDtype, LoraExecMode, LoraTargetPreset, generate_synthetic_lora_gguf};
use std::path::PathBuf;

#[test]
fn cpu_argmax_ignores_nan() {
    assert_eq!(cpu_argmax(&[10.0, f32::NAN, 5.0]), 0);
    assert_eq!(cpu_argmax(&[f32::NAN, 3.0, f32::NAN]), 1);
    assert_eq!(cpu_argmax(&[]), 0);
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn write_synthetic_qwen4_engine_gguf(tag: &str) -> PathBuf {
    let h = 16usize;
    let vocab = 24usize;
    let n_layers = 2usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let rot_dim = 8usize;
    let hc = 2usize;
    let hc_rank = 4usize;
    let dk = 8usize;
    let dv = 8usize;
    let nkh = 2usize;
    let nvh = 2usize;
    let d_conv = 3usize;
    let conv_ch = dk * nkh * 2 + dv * nvh;
    let val_dim = dv * nvh;
    let idx_h = 2usize;
    let idx_d = 8usize;
    let n_experts = 4usize;
    let n_used = 2usize;
    let e_inter = 12usize;
    let s_inter = 8usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", n_layers as u32);
    w.add_u32("qwen4exp.embedding_length", h as u32);
    w.add_u32("qwen4exp.feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", s_inter as u32);
    w.add_u32("qwen4exp.expert_count", n_experts as u32);
    w.add_u32("qwen4exp.expert_used_count", n_used as u32);
    w.add_u32("qwen4exp.attention.head_count", nh as u32);
    w.add_u32("qwen4exp.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen4exp.attention.key_length", hd as u32);
    w.add_u32("qwen4exp.rope.dimension_count", rot_dim as u32);
    w.add_f32("qwen4exp.rope.freq_base", 10_000.0);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("qwen4exp.dsv4.hc_mult", hc as u32);
    w.add_u32("qwen4exp.full_attention_interval", 2);
    w.add_u32("qwen4exp.ssm.conv_kernel", d_conv as u32);
    w.add_u32("qwen4exp.ssm.group_count", nkh as u32);
    w.add_u32("qwen4exp.ssm.time_step_rank", nvh as u32);
    w.add_u32("qwen4exp.ssm.state_size", dk as u32);
    w.add_u32("qwen4exp.attention.indexer.head_count", idx_h as u32);
    w.add_u32("qwen4exp.attention.indexer.key_length", idx_d as u32);
    w.add_u32("qwen4exp.attention.indexer.kpool", 2);
    w.add_u32("qwen4exp.attention.indexer.top_k", 4);

    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            GgufValue::String(if i == 0 {
                "<bos>".into()
            } else if i == 23 {
                "<eos>".into()
            } else {
                format!("t{i}")
            })
        })
        .collect();
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", 23);

    let mut seed = 1usize;
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_mat = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                   seed: &mut usize,
                   name: &str,
                   cols: usize,
                   rows: usize| {
        *seed += 1;
        let s = *seed;
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7 + s * 13) % 19) as f32 - 9.0) * 0.03)
            .collect();
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
    };
    let add_3d = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                  seed: &mut usize,
                  name: &str,
                  cols: usize,
                  rows: usize,
                  slices: usize| {
        *seed += 1;
        let s = *seed;
        let data: Vec<f32> = (0..slices * rows * cols)
            .map(|i| (((i * 11 + s * 5) % 17) as f32 - 8.0) * 0.03)
            .collect();
        ts.push((name.to_owned(), vec![cols, rows, slices], f32_bytes(&data)));
    };
    let add_vec = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };

    add_mat(&mut tensors, &mut seed, "token_embd.weight", h, vocab);
    add_mat(&mut tensors, &mut seed, "output.weight", h, vocab);
    add_vec(&mut tensors, "hc_head_norm.weight", h);
    add_mat(
        &mut tensors,
        &mut seed,
        "hc_head_down.weight",
        hc * h,
        hc_rank,
    );
    add_mat(&mut tensors, &mut seed, "hc_head_up.weight", hc_rank, hc);

    for l in 0..n_layers {
        for pfx in [format!("blk.{l}.hc_attn"), format!("blk.{l}.hc_ffn")] {
            add_vec(&mut tensors, &format!("{pfx}_norm.weight"), h);
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("{pfx}_down.weight"),
                hc * h,
                hc_rank,
            );
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("{pfx}_up.weight"),
                hc_rank,
                hc,
            );
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("{pfx}_inject.weight"),
                hc * h,
                hc,
            );
        }
        add_mat(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
        );
        add_3d(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_experts,
        );
        add_3d(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_experts,
        );
        add_3d(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
        );
        add_mat(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
        );
        add_mat(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_up_shexp.weight"),
            h,
            s_inter,
        );
        add_mat(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
        );
        add_mat(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            h,
            1,
        );
    }

    // Layer 0: DeltaNet
    add_mat(&mut tensors, &mut seed, "blk.0.attn_qkv.weight", h, conv_ch);
    add_mat(
        &mut tensors,
        &mut seed,
        "blk.0.attn_gate.weight",
        h,
        val_dim,
    );
    add_mat(&mut tensors, &mut seed, "blk.0.ssm_beta.weight", h, nvh);
    add_mat(&mut tensors, &mut seed, "blk.0.ssm_alpha.weight", h, nvh);
    add_vec(&mut tensors, "blk.0.ssm_dt.bias", nvh);
    add_vec(&mut tensors, "blk.0.ssm_a", nvh);
    add_vec(&mut tensors, "blk.0.ssm_conv1d.weight", d_conv * conv_ch);
    add_vec(&mut tensors, "blk.0.ssm_norm.weight", dv);
    add_mat(&mut tensors, &mut seed, "blk.0.ssm_out.weight", val_dim, h);

    // Layer 1: QSA
    add_mat(
        &mut tensors,
        &mut seed,
        "blk.1.attn_q.weight",
        h,
        2 * nh * hd,
    );
    add_mat(&mut tensors, &mut seed, "blk.1.attn_k.weight", h, nkv * hd);
    add_mat(&mut tensors, &mut seed, "blk.1.attn_v.weight", h, nkv * hd);
    add_mat(
        &mut tensors,
        &mut seed,
        "blk.1.attn_output.weight",
        nh * hd,
        h,
    );
    add_vec(&mut tensors, "blk.1.attn_q_norm.weight", hd);
    add_vec(&mut tensors, "blk.1.attn_k_norm.weight", hd);
    add_mat(
        &mut tensors,
        &mut seed,
        "blk.1.attn_indexer_q.weight",
        h,
        idx_h * idx_d,
    );
    add_mat(
        &mut tensors,
        &mut seed,
        "blk.1.attn_indexer_k.weight",
        h,
        idx_d,
    );
    add_vec(&mut tensors, "blk.1.attn_indexer_q_norm.weight", idx_d);
    add_vec(&mut tensors, "blk.1.attn_indexer_k_norm.weight", idx_d);

    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_batcher_qwen4_{tag}_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();
    path
}

#[test]
fn continuous_batcher_matches_sequential_mixed_lora_and_lengths() {
    let model_path = write_synthetic_qwen4_engine_gguf("mixed_lora");
    let dev = crate::kernels::Device::init(BackendPreference::Auto).unwrap();
    let cfg = crate::engine::EngineConfig {
        load_options: crate::models::LoadOptions {
            repack_soa: true,
            ..crate::models::LoadOptions::default()
        },
        max_context_len: 64,
        kv_dtype: crate::kv::KvDType::F16,
        max_batch: 8,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    assert!(engine.model.supports_decode_batch());

    let pid = std::process::id();
    let lora_a_path = std::env::temp_dir().join(format!("dubu_batcher_lora_a_{pid}.gguf"));
    let lora_b_path = std::env::temp_dir().join(format!("dubu_batcher_lora_b_{pid}.gguf"));
    generate_synthetic_lora_gguf(
        Some(&model_path),
        Some(&engine.model.config),
        &lora_a_path,
        4,
        8.0,
        LoraDtype::Bf16,
        LoraTargetPreset::AttnDnShared,
        0.25,
        101,
        None,
    )
    .unwrap();
    generate_synthetic_lora_gguf(
        Some(&model_path),
        Some(&engine.model.config),
        &lora_b_path,
        4,
        8.0,
        LoraDtype::Bf16,
        LoraTargetPreset::Attn,
        0.25,
        202,
        None,
    )
    .unwrap();

    engine
        .load_lora_runtime(
            &lora_a_path,
            Some("a".into()),
            1.0,
            LoraExecMode::FusedWave32,
            Some(LoraDtype::Bf16),
        )
        .unwrap();
    engine
        .load_lora_runtime(
            &lora_b_path,
            Some("b".into()),
            1.0,
            LoraExecMode::FusedWave32,
            Some(LoraDtype::Bf16),
        )
        .unwrap();

    let prompts: [Vec<u32>; 4] = [
        vec![1, 2, 3],
        vec![4, 5, 6, 7, 8],
        vec![9, 10],
        vec![11, 12, 13, 14, 15, 16, 17],
    ];
    let adapters: [Option<&str>; 4] = [None, Some("a"), Some("b"), Some("a")];

    let mut seq_expected = Vec::new();
    for i in 0..4 {
        let params = GenerateParams {
            max_tokens: 6,
            temperature: 0.0,
            stop_tokens: vec![],
            lora_adapter: adapters[i].map(str::to_owned),
            ..GenerateParams::default()
        };
        let (toks, _stats) = engine.generate_tokens(&prompts[i], &params, None).unwrap();
        assert_eq!(toks.len(), 6);
        seq_expected.push(toks);
    }

    let batcher = Arc::new(ContinuousBatcher::new(Arc::clone(&engine), 8));
    let mut handles = Vec::new();
    for i in 0..4 {
        let b = Arc::clone(&batcher);
        let p = prompts[i].clone();
        let ad = adapters[i].map(str::to_owned);
        handles.push(std::thread::spawn(move || {
            let (stx, mut srx) = mpsc::unbounded_channel();
            let params = GenerateParams {
                max_tokens: 6,
                temperature: 0.0,
                stop_tokens: vec![],
                lora_adapter: ad,
                ..GenerateParams::default()
            };
            let (toks, stats) = b
                .generate_tokens_blocking(p, params, Some(stx), None)
                .unwrap();
            let mut streamed = Vec::new();
            while let Ok(ev) = srx.try_recv() {
                streamed.push(ev.token_id);
            }
            (toks, streamed, stats)
        }));
    }

    for (i, h) in handles.into_iter().enumerate() {
        let (toks, streamed, stats) = h.join().unwrap();
        assert_eq!(toks, seq_expected[i], "slot {i} token mismatch");
        assert_eq!(streamed, seq_expected[i], "slot {i} stream mismatch");
        assert_eq!(stats.generated_tokens, 6);
    }

    let _ = std::fs::remove_file(model_path);
    let _ = std::fs::remove_file(lora_a_path);
    let _ = std::fs::remove_file(lora_b_path);
}

#[test]
fn continuous_batcher_isolates_bad_requests_and_clamps_max_batch() {
    let model_path = write_synthetic_qwen4_engine_gguf("batcher_chaos");
    let dev = crate::kernels::Device::init(BackendPreference::Auto).unwrap();
    let cfg = crate::engine::EngineConfig {
        kv_dtype: crate::kv::KvDType::F16,
        max_context_len: 64,
        max_batch: 4,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    let batcher = ContinuousBatcher::new(Arc::clone(&engine), 64);
    assert_eq!(batcher.max_batch(), 4);

    let rx_bad_tok = batcher.submit_tokens(
        vec![999],
        GenerateParams {
            max_tokens: 4,
            temperature: 0.0,
            ..GenerateParams::default()
        },
        None,
        None,
    );
    let rx_bad_len = batcher.submit_tokens(
        vec![1; 128],
        GenerateParams {
            max_tokens: 4,
            temperature: 0.0,
            ..GenerateParams::default()
        },
        None,
        None,
    );
    let rx_ok_1 = batcher.submit_tokens(
        vec![1, 2, 3],
        GenerateParams {
            max_tokens: 4,
            temperature: 0.0,
            ..GenerateParams::default()
        },
        None,
        None,
    );
    let rx_ok_2 = batcher.submit_tokens(
        vec![2, 3, 4],
        GenerateParams {
            max_tokens: 4,
            temperature: 0.7,
            top_k: 4,
            top_p: 0.9,
            ..GenerateParams::default()
        },
        None,
        None,
    );

    assert!(rx_bad_tok.blocking_recv().unwrap().is_err());
    assert!(rx_bad_len.blocking_recv().unwrap().is_err());
    assert!(!rx_ok_1.blocking_recv().unwrap().unwrap().0.is_empty());
    assert!(!rx_ok_2.blocking_recv().unwrap().unwrap().0.is_empty());
    drop(batcher);
    assert_eq!(engine.kv_used_blocks(), 0);

    let _ = std::fs::remove_file(model_path);
}

#[test]
fn continuous_batcher_supports_n_gt_1_logprobs_and_stats_histograms() {
    let model_path = write_synthetic_qwen4_engine_gguf("n_logprobs");
    let dev = crate::kernels::Device::init(BackendPreference::Auto).unwrap();
    let cfg = crate::engine::EngineConfig {
        kv_dtype: crate::kv::KvDType::F16,
        max_context_len: 64,
        max_batch: 4,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    let batcher = ContinuousBatcher::with_options(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 4,
            max_queue_depth: 32,
            prefill_chunk_size: 4,
        },
        BatcherScheduleOptions {
            max_prefill_tokens_per_step: 8,
            lpm_queue_threshold: 16,
            aging_boost_ms: 1000,
            enable_suffix_spec: false,
            suffix_max_draft: 4,
            enable_compaction_before_preempt: true,
        },
    );

    let out = batcher
        .generate_tokens_detailed_blocking(
            vec![1, 2, 3, 4],
            GenerateParams {
                max_tokens: 4,
                temperature: 0.7,
                top_k: 4,
                top_p: 0.95,
                logprobs: true,
                top_logprobs: 3,
                prompt_logprobs: 1,
                n: 2,
                stop_tokens: vec![],
                ..GenerateParams::default()
            },
            None,
            None,
        )
        .unwrap();

    assert_eq!(out.choices.len(), 2);
    assert_eq!(out.choices[0].len(), 4);
    assert_eq!(out.choices[1].len(), 4);
    assert_eq!(out.token_logprobs.len(), 4);
    assert_eq!(out.token_logprobs[0].top_logprobs.len(), 3);
    assert_eq!(out.prompt_logprobs.len(), 4);
    assert!(out.prompt_logprobs[0].is_none());
    assert!(out.prompt_logprobs[1].is_some());

    let stats = batcher.stats();
    assert!(stats.total_prefix_lookup_tokens >= 4);
    assert!(stats.ttft_histogram.count >= 1);
    assert!(stats.itl_histogram.count >= 1);

    // Reject n > max_batch cleanly rather than deadlocking.
    let err = batcher.generate_tokens_detailed_blocking(
        vec![1, 2],
        GenerateParams {
            n: 16,
            max_tokens: 2,
            ..GenerateParams::default()
        },
        None,
        None,
    );
    assert!(err.is_err());

    drop(batcher);
    assert_eq!(engine.kv_used_blocks(), 0);
    let _ = std::fs::remove_file(model_path);
}

#[test]
fn latency_histogram_estimates_quantiles() {
    let h = AtomicLatencyHistogram::new();
    h.observe_ms(3.0);
    h.observe_ms(12.0);
    h.observe_ms(80.0);
    h.observe_ms(400.0);
    let snap = h.snapshot();
    assert_eq!(snap.count, 4);
    assert!(snap.sum_ms > 490.0 && snap.sum_ms < 500.0);
    assert_eq!(snap.quantile_ms(0.5), 25.0);
    assert_eq!(snap.quantile_ms(1.0), 500.0);
}
