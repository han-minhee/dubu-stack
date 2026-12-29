use super::*;
use crate::engine::{DraftStrategyKind, SpeculativeConfig};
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
        kv_dtype_explicit: true,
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
        kv_dtype_explicit: true,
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
        kv_dtype_explicit: true,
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

/// One-step deterministic token cycle for the batcher suffix-spec host fixture.
fn suffix_cycle_next(t: u32) -> Option<u32> {
    Some(match t {
        0 => 1,
        1 => 2,
        2 => 3,
        3 => 4,
        4 => 5,
        5 => 6,
        6 => 7,
        7 => 8,
        8 => 9,
        9 => 11,
        10 => 12,
        11 => 5,
        12 => 13,
        13 => 14,
        14 => 10,
        _ => return None,
    })
}

/// Synthetic single-layer dense Llama whose greedy argmax is the deterministic cycle
/// above (`5->6->7->8->9->11->5`, plus filler cycles). Attention/FFN weights are zero so
/// the residual stream equals the last token embedding; `output` selects `next(token)`.
fn write_synthetic_suffix_cycle_llama(tag: &str) -> PathBuf {
    let h = 16usize;
    let vocab = 16usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 8usize;
    let dense_inter = 16usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "llama");
    w.add_u32("llama.block_count", 1);
    w.add_u32("llama.embedding_length", h as u32);
    w.add_u32("llama.feed_forward_length", dense_inter as u32);
    w.add_u32("llama.attention.head_count", nh as u32);
    w.add_u32("llama.attention.head_count_kv", nkv as u32);
    w.add_u32("llama.attention.key_length", hd as u32);
    w.add_u32("llama.rope.dimension_count", hd as u32);
    w.add_f32("llama.rope.freq_base", 10_000.0);
    w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6);

    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            GgufValue::String(if i == 0 {
                "<bos>".into()
            } else if i == vocab - 1 {
                "<eos>".into()
            } else {
                format!("t{i}")
            })
        })
        .collect();
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

    let mut embed = vec![0.0f32; vocab * h];
    for t in 0..vocab {
        embed[t * h + t] = 1.0;
    }
    let mut output = vec![0.0f32; vocab * h];
    for t in 0..vocab as u32 {
        if let Some(next) = suffix_cycle_next(t) {
            output[next as usize * h + t as usize] = 1.0;
        }
    }

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_mat = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                   name: &str,
                   cols: usize,
                   rows: usize,
                   data: Vec<f32>| {
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
    };
    let add_ones = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };
    let add_zeros =
        |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, cols: usize, rows: usize| {
            ts.push((
                name.to_owned(),
                vec![cols, rows],
                f32_bytes(&vec![0.0f32; rows * cols]),
            ));
        };

    add_mat(&mut tensors, "token_embd.weight", h, vocab, embed);
    add_mat(&mut tensors, "output.weight", h, vocab, output);
    add_ones(&mut tensors, "output_norm.weight", h);
    add_ones(&mut tensors, "blk.0.attn_norm.weight", h);
    add_zeros(&mut tensors, "blk.0.attn_q.weight", h, nh * hd);
    add_zeros(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd);
    add_zeros(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd);
    add_zeros(&mut tensors, "blk.0.attn_output.weight", nh * hd, h);
    add_ones(&mut tensors, "blk.0.ffn_norm.weight", h);
    add_zeros(&mut tensors, "blk.0.ffn_gate.weight", h, dense_inter);
    add_zeros(&mut tensors, "blk.0.ffn_up.weight", h, dense_inter);
    add_zeros(&mut tensors, "blk.0.ffn_down.weight", dense_inter, h);

    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_batcher_suffix_cycle_{}_{tag}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();
    path
}

fn load_suffix_cycle_engine(tag: &str) -> Option<Arc<Engine>> {
    let model_path = write_synthetic_suffix_cycle_llama(tag);
    #[cfg(feature = "cpu")]
    let dev = crate::kernels::Device::init(BackendPreference::Cpu)
        .expect("dubu cpu feature requires the CPU backend");
    #[cfg(not(feature = "cpu"))]
    let dev = match crate::kernels::Device::init(BackendPreference::Auto) {
        Ok(dev) => dev,
        Err(err) => {
            let _ = std::fs::remove_file(model_path);
            eprintln!("skipping suffix batcher test ({tag}): no compute device ({err})");
            return None;
        }
    };
    let cfg = crate::engine::EngineConfig {
        kv_dtype: crate::kv::KvDType::F16,
        kv_dtype_explicit: true,
        max_context_len: 64,
        max_batch: 4,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    let _ = std::fs::remove_file(model_path);
    Some(engine)
}

fn suffix_batcher_opts(enable_suffix_spec: bool) -> BatcherScheduleOptions {
    BatcherScheduleOptions {
        max_prefill_tokens_per_step: 8,
        lpm_queue_threshold: 16,
        aging_boost_ms: 1000,
        enable_suffix_spec,
        suffix_max_draft: 5,
        enable_compaction_before_preempt: true,
    }
}

#[test]
fn continuous_batcher_suffix_spec_overlap_fix_and_greedy_parity() {
    let Some(engine) = load_suffix_cycle_engine("overlap") else {
        return;
    };
    // After prefill generates 8, the batcher context is the repeated-4-gram case from the
    // 2735f5f regression: proposal must stop at [9, 11], not overlap the tail as [9, 11, 5].
    let prompt = vec![5u32, 6, 7, 8, 9, 11, 5, 6, 7];
    let greedy = |max_tokens| GenerateParams {
        max_tokens,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };

    let (baseline, _) = engine.generate_tokens(&prompt, &greedy(5), None).unwrap();
    assert_eq!(baseline, vec![8, 9, 11, 5, 6]);

    // Default batcher options (enable_suffix_spec = false): unchanged plain decode.
    let default_batcher = ContinuousBatcher::new(Arc::clone(&engine), 4);
    let (default_toks, default_stats) = default_batcher
        .generate_tokens_blocking(prompt.clone(), greedy(5), None, None)
        .unwrap();
    assert_eq!(default_toks, baseline);
    assert_eq!(default_stats.draft_proposed_tokens, 0);
    let default_metrics = default_batcher.stats();
    assert_eq!(default_metrics.total_suffix_draft_proposed, 0);
    assert_eq!(default_metrics.total_suffix_draft_accepted, 0);
    drop(default_batcher);

    // Enabled suffix spec on batcher: overlap fix caps the proposal at 2 tokens and greedy
    // output stays identical to plain decode.
    let suffix_batcher = ContinuousBatcher::with_options(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 4,
            max_queue_depth: 32,
            prefill_chunk_size: 4,
        },
        suffix_batcher_opts(true),
    );
    let (spec_toks, spec_stats) = suffix_batcher
        .generate_tokens_blocking(prompt.clone(), greedy(5), None, None)
        .unwrap();
    assert_eq!(spec_toks, baseline);
    assert_eq!(spec_stats.draft_proposed_tokens, 2);
    assert_eq!(spec_stats.draft_accepted_tokens, 2);
    let spec_metrics = suffix_batcher.stats();
    assert_eq!(spec_metrics.total_suffix_draft_proposed, 2);
    assert_eq!(spec_metrics.total_suffix_draft_accepted, 2);
    drop(suffix_batcher);

    // `strategy=suffix` reaches the same batcher suffix path even with default schedule opts.
    let suffix_req_batcher = ContinuousBatcher::new(Arc::clone(&engine), 4);
    let (strategy_toks, strategy_stats) = suffix_req_batcher
        .generate_tokens_blocking(
            prompt,
            GenerateParams {
                speculative: SpeculativeConfig {
                    strategy: DraftStrategyKind::Suffix,
                    ..SpeculativeConfig::default()
                },
                ..greedy(5)
            },
            None,
            None,
        )
        .unwrap();
    assert_eq!(strategy_toks, baseline);
    assert_eq!(strategy_stats.draft_proposed_tokens, 2);
    assert_eq!(strategy_stats.draft_accepted_tokens, 2);
    drop(suffix_req_batcher);

    assert_eq!(engine.kv_used_blocks(), 0);
}

#[test]
fn continuous_batcher_suffix_spec_rollback_preserves_greedy_output() {
    let Some(engine) = load_suffix_cycle_engine("rollback") else {
        return;
    };
    let batcher = ContinuousBatcher::with_options(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 4,
            max_queue_depth: 32,
            prefill_chunk_size: 8,
        },
        suffix_batcher_opts(true),
    );

    // Seed the global suffix corpus with `7,8,9,11,12,5,...`. The second request's context
    // becomes `[4,5,6,7,8,9]`, so the corpus drafts `[11, 12]`; the target after 9 is
    // `[11, 5, ...]`, exercising partial acceptance (1/2) and KV rollback.
    let seed = vec![1u32, 2, 3, 7, 8, 9, 11, 12, 5, 6];
    let (seed_toks, _) = batcher
        .generate_tokens_blocking(
            seed,
            GenerateParams {
                max_tokens: 2,
                temperature: 0.0,
                stop_tokens: vec![],
                ..GenerateParams::default()
            },
            None,
            None,
        )
        .unwrap();
    assert_eq!(seed_toks, vec![7, 8]);

    let prompt = vec![4u32, 5, 6, 7, 8];
    let params = GenerateParams {
        max_tokens: 4,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let (baseline, baseline_stats) = engine.generate_tokens(&prompt, &params, None).unwrap();
    assert_eq!(baseline, vec![9, 11, 5, 6]);
    assert_eq!(baseline_stats.draft_proposed_tokens, 0);

    let (toks, stats) = batcher
        .generate_tokens_blocking(prompt, params, None, None)
        .unwrap();
    assert_eq!(toks, baseline, "rollback must preserve exact greedy output");
    assert_eq!(stats.draft_proposed_tokens, 2);
    assert_eq!(stats.draft_accepted_tokens, 1);

    let metrics = batcher.stats();
    assert_eq!(metrics.total_suffix_draft_proposed, 2);
    assert_eq!(metrics.total_suffix_draft_accepted, 1);
    drop(batcher);
    assert_eq!(engine.kv_used_blocks(), 0);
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

fn write_synthetic_standard_batch64_gguf(tag: &str) -> PathBuf {
    let h = 16usize;
    let inter = 32usize;
    let nh = 2usize;
    let nkv = 2usize;
    let hd = 8usize;
    let vocab = 48usize;
    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "llama");
    w.add_u32("llama.block_count", 1);
    w.add_u32("llama.embedding_length", h as u32);
    w.add_u32("llama.feed_forward_length", inter as u32);
    w.add_u32("llama.attention.head_count", nh as u32);
    w.add_u32("llama.attention.head_count_kv", nkv as u32);
    w.add_u32("llama.attention.key_length", hd as u32);
    w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("llama.rope.freq_base", 10_000.0);

    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            GgufValue::String(if i == 0 {
                "<bos>".into()
            } else if i == vocab - 1 {
                "<eos>".into()
            } else {
                format!("tok{i}")
            })
        })
        .collect();
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

    let make_mat = |seed: usize, rows: usize, cols: usize| -> Vec<u8> {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7 + seed * 13) % 23) as f32 - 11.0) * 0.04)
            .collect();
        f32_bytes(&data)
    };
    let ones = |len: usize| -> Vec<u8> { f32_bytes(&vec![1.0f32; len]) };

    let tensors: Vec<(&str, Vec<usize>, Vec<u8>)> = vec![
        ("token_embd.weight", vec![h, vocab], make_mat(1, vocab, h)),
        ("output.weight", vec![h, vocab], make_mat(2, vocab, h)),
        ("output_norm.weight", vec![h], ones(h)),
        ("blk.0.attn_norm.weight", vec![h], ones(h)),
        (
            "blk.0.attn_q.weight",
            vec![h, nh * hd],
            make_mat(3, nh * hd, h),
        ),
        (
            "blk.0.attn_k.weight",
            vec![h, nkv * hd],
            make_mat(4, nkv * hd, h),
        ),
        (
            "blk.0.attn_v.weight",
            vec![h, nkv * hd],
            make_mat(5, nkv * hd, h),
        ),
        (
            "blk.0.attn_output.weight",
            vec![nh * hd, h],
            make_mat(6, h, nh * hd),
        ),
        ("blk.0.ffn_norm.weight", vec![h], ones(h)),
        (
            "blk.0.ffn_gate.weight",
            vec![h, inter],
            make_mat(7, inter, h),
        ),
        ("blk.0.ffn_up.weight", vec![h, inter], make_mat(8, inter, h)),
        (
            "blk.0.ffn_down.weight",
            vec![inter, h],
            make_mat(9, h, inter),
        ),
    ];
    for (name, dims, bytes) in &tensors {
        w.add_tensor(*name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_batch64_std_{tag}_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();
    path
}

#[test]
fn continuous_batcher_scales_to_batch64_and_matches_single_slot_greedy() {
    let model_path = write_synthetic_standard_batch64_gguf("b64");
    let dev = crate::kernels::Device::init(BackendPreference::Auto).unwrap();
    let cfg = crate::engine::EngineConfig {
        max_context_len: 2048,
        kv_dtype: crate::kv::KvDType::F16,
        kv_dtype_explicit: true,
        max_batch: 64,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    assert!(engine.model.supports_decode_batch());

    let greedy = GenerateParams {
        max_tokens: 4,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let mut prompts = Vec::with_capacity(64);
    for i in 0..64usize {
        prompts.push(vec![
            1 + (i % 10) as u32,
            11 + (i % 12) as u32,
            23 + (i % 8) as u32,
        ]);
    }
    let mut expected = Vec::with_capacity(8);
    for p in &prompts[..8] {
        let (toks, _) = engine.generate_tokens(p, &greedy, None).unwrap();
        expected.push(toks);
    }

    let batcher = ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 64,
            max_queue_depth: 256,
            prefill_chunk_size: 512,
        },
    );
    let expected_max = engine.max_batch().min(64);
    assert_eq!(batcher.max_batch(), expected_max);
    assert!(
        batcher.max_batch() > crate::models::MAX_SPEC_VERIFY_K,
        "continuous batcher must exceed old MAX_SPEC_VERIFY_K=16 cap, got {}",
        batcher.max_batch()
    );

    // Directly exercise B=64 decode batch logits + argmax on an explicit 64-slot scratch
    // (even on CPU backends where Engine::load caps default prefill batch to 32).
    {
        let mut kv = engine
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch64 =
            crate::models::ExecutionScratch::new(&engine.model.dev, &engine.model.config, 64);
        let mut seqs64: Vec<SequenceKv> = (0..64)
            .map(|_| kv.new_sequence(&engine.model.dev))
            .collect();
        let toks64: Vec<u32> = (0..64).map(|i| 1 + (i % 10) as u32).collect();
        let mut seq_refs: Vec<&mut SequenceKv> = seqs64.iter_mut().collect();
        let out64 = engine
            .model
            .forward_decode_batch_gpu(&toks64, &mut kv, &mut seq_refs, &mut scratch64)
            .expect("B=64 forward_decode_batch_gpu");
        assert_eq!(out64.len(), 64);
        assert_eq!(out64[0], out64[10]);
        for s in &mut seqs64 {
            kv.free_sequence(s);
        }
    }

    let rxs: Vec<_> = prompts
        .iter()
        .map(|p| batcher.submit_tokens(p.clone(), greedy.clone(), None, None))
        .collect();
    for (i, rx) in rxs.into_iter().enumerate() {
        let (toks, _stats) = rx.blocking_recv().unwrap().unwrap();
        assert_eq!(toks.len(), 4, "slot {i} expected 4 tokens");
        if i < expected.len() {
            assert_eq!(toks, expected[i], "slot {i} greedy mismatch vs B=1");
        }
    }

    let stats = batcher.stats();
    assert_eq!(stats.total_completed, 64);
    assert_eq!(stats.total_errors, 0);
    assert!(
        stats.peak_active_slots >= expected_max / 2,
        "expected high concurrency >= {}, got peak_active_slots={}",
        expected_max / 2,
        stats.peak_active_slots
    );
    drop(batcher);
    assert_eq!(engine.kv_used_blocks(), 0);
    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn continuous_batcher_sampled_batch_modes_succeed_up_to_batch32() {
    let model_path = write_synthetic_standard_batch64_gguf("sampled32");
    let dev = crate::kernels::Device::init(BackendPreference::Auto).unwrap();
    let cfg = crate::engine::EngineConfig {
        max_context_len: 2048,
        kv_dtype: crate::kv::KvDType::F16,
        kv_dtype_explicit: true,
        max_batch: 64,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    let batcher = ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 64,
            max_queue_depth: 128,
            prefill_chunk_size: 512,
        },
    );

    let greedy_p = vec![2u32, 5, 9, 14];
    let greedy_params = GenerateParams {
        max_tokens: 4,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let (greedy_ref, _) = engine
        .generate_tokens(&greedy_p, &greedy_params, None)
        .unwrap();

    // Batch 1: pure GPU Gumbel-max (temp > 0, top_k=0, top_p=1.0) mixed with greedy slots.
    let mut rxs = Vec::with_capacity(32);
    for i in 0..32usize {
        let params = if i % 4 == 0 {
            greedy_params.clone()
        } else if i % 4 == 1 {
            GenerateParams {
                max_tokens: 4,
                temperature: 0.8,
                top_k: 0,
                top_p: 1.0,
                seed: 100 + i as u64,
                stop_tokens: vec![],
                ..GenerateParams::default()
            }
        } else if i % 4 == 2 {
            GenerateParams {
                max_tokens: 4,
                temperature: 0.8,
                top_k: 8,
                top_p: 0.9,
                seed: 200 + i as u64,
                stop_tokens: vec![],
                ..GenerateParams::default()
            }
        } else {
            GenerateParams {
                max_tokens: 4,
                temperature: 0.7,
                top_k: 12,
                top_p: 0.95,
                logprobs: true,
                top_logprobs: 2,
                seed: 300 + i as u64,
                stop_tokens: vec![],
                ..GenerateParams::default()
            }
        };
        let prompt = if i % 4 == 0 {
            greedy_p.clone()
        } else {
            vec![1 + (i % 15) as u32, 16 + (i % 10) as u32, 3]
        };
        rxs.push((
            i,
            batcher.submit_tokens_detailed(prompt, params, None, None),
        ));
    }

    for (i, rx) in rxs {
        let out = rx.blocking_recv().unwrap().unwrap();
        assert!(
            !out.tokens.is_empty() && out.tokens.len() <= 4,
            "slot {i} expected 1..=4 tokens, got {}",
            out.tokens.len()
        );
        if i % 4 == 0 {
            assert_eq!(
                out.tokens, greedy_ref,
                "mixed-batch greedy slot {i} drifted"
            );
        }
        if i % 4 == 3 {
            assert_eq!(
                out.token_logprobs.len(),
                out.tokens.len(),
                "slot {i} missing logprobs"
            );
        }
    }

    drop(batcher);
    assert_eq!(engine.kv_used_blocks(), 0);
    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn continuous_batcher_concurrent_burst_reuses_shared_prefix_lazily() {
    let model_path = write_synthetic_standard_batch64_gguf("prefix_burst");
    let dev = crate::kernels::Device::init(BackendPreference::Auto).unwrap();
    let cfg = crate::engine::EngineConfig {
        max_context_len: 2048,
        kv_dtype: crate::kv::KvDType::F16,
        kv_dtype_explicit: true,
        max_batch: 32,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    let batcher = ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 32,
            max_queue_depth: 128,
            prefill_chunk_size: 40,
        },
    );

    // 32-token shared system prefix (2 full 16-token KV blocks) + 6 unique suffix tokens.
    let shared_prefix: Vec<u32> = (1..=32).collect();
    let params = GenerateParams {
        max_tokens: 3,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let mut rxs = Vec::with_capacity(16);
    for i in 0..16usize {
        let mut p = shared_prefix.clone();
        for k in 0..6u32 {
            p.push(33 + ((i as u32 + k) % 10));
        }
        rxs.push(batcher.submit_tokens(p, params.clone(), None, None));
    }

    let mut total_reused = 0usize;
    for rx in rxs {
        let (toks, stats) = rx.blocking_recv().unwrap().unwrap();
        assert_eq!(toks.len(), 3);
        total_reused += stats.prefix_reused_tokens;
    }

    let stats = batcher.stats();
    assert_eq!(stats.total_completed, 16);
    assert!(
        total_reused >= 32 * 10,
        "expected concurrent burst lazy prefix reuse >= 320 tokens, got {total_reused} (metrics={})",
        stats.total_prefix_reused_tokens
    );
    drop(batcher);
    // Only the 2 committed shared prefix blocks (32 tokens / block_size 16) remain cached;
    // all per-sequence active KV blocks were released cleanly.
    assert_eq!(engine.kv_used_blocks(), 2);
    let _ = std::fs::remove_file(&model_path);
}

#[test]
#[ignore = "live GPU continuous-batcher B=1..=64 scaling, sampling, and prefix-reuse benchmark"]
fn bench_continuous_batcher_gpu_scaling_b1_to_b64() {
    let model_path = std::env::var("DUBU_BENCH_MODEL").unwrap_or_else(|_| {
        "/home/minhee/work/dubu-pareto-20261228/models/gemma-4-31b-20gb/model.dubu".to_owned()
    });
    let max_ctx: usize = std::env::var("DUBU_BENCH_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16384);
    let gen_tokens: usize = std::env::var("DUBU_BENCH_GEN_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);

    let dev = crate::kernels::Device::init(BackendPreference::Auto).expect("init GPU device");
    eprintln!(
        "BATCH64_BENCH device={} backend={} model={} ctx={} gen={}",
        dev.profile.name, dev.profile.backend_name, model_path, max_ctx, gen_tokens
    );
    assert_ne!(
        dev.profile.backend_name, "cpu",
        "live GPU scaling benchmark must not silently run on CPU"
    );

    let cfg = crate::engine::EngineConfig {
        max_context_len: max_ctx,
        kv_dtype: crate::kv::KvDType::Q8,
        max_batch: 128,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, PathBuf::from(&model_path), cfg).expect("load model"));
    assert!(engine.model.supports_decode_batch());

    let shared_prompt_text = "<start_of_turn>user\n\
        You are a concise systems engineer analyzing GPU memory bandwidth, continuous batching, \
        paged KV caches, prefix caching, quantized matrix-vector multiplication, and serving \
        tail latency across modern unified-memory and discrete accelerators. Consider a serving \
        engine handling concurrent multi-turn conversations that share a long system instruction \
        followed by short per-user questions. Explain the three highest-leverage bottlenecks \
        affecting prefill time-to-first-token, inter-token latency under high concurrency, and \
        memory footprint per active sequence, and recommend one concrete kernel or scheduling \
        improvement for each bottleneck.<end_of_turn>\n<start_of_turn>model\n";
    let base_prompt = engine.tokenizer.encode(shared_prompt_text, true);
    let shared_prefix_len = (base_prompt.len() * 4 / 5).max(16);

    // 1. Warmup + greedy single-slot reference (with identical warm prefix cache state).
    let greedy_params = GenerateParams {
        max_tokens: gen_tokens,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let (cold_ref_toks, _) = engine
        .generate_tokens(&base_prompt, &greedy_params, None)
        .expect("B=1 greedy cold warmup");
    let (ref_toks, ref_st) = engine
        .generate_tokens(&base_prompt, &greedy_params, None)
        .expect("B=1 greedy warm ref");
    let cold_vs_warm_match = cold_ref_toks
        .iter()
        .zip(&ref_toks)
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "BATCH64_REF prompt_len={} warm_reused={} cold_vs_warm_prefix_match={}/{}",
        base_prompt.len(),
        ref_st.prefix_reused_tokens,
        cold_vs_warm_match,
        gen_tokens
    );

    // 2. Scaling sweep B = 1, 4, 8, 16, 32, 64 for greedy, Gumbel-max (temp=0.7), and top-k/p.
    let mut b4_greedy_slot0: Option<Vec<u32>> = None;
    for &(label, temp, top_k, top_p) in &[
        ("greedy", 0.0f32, 0usize, 1.0f32),
        ("gumbel_t07", 0.7f32, 0usize, 1.0f32),
        ("topkp_t07", 0.7f32, 40usize, 0.95f32),
    ] {
        for &b in &[1usize, 4, 8, 16, 32, 64] {
            let batcher = ContinuousBatcher::with_config(
                Arc::clone(&engine),
                BatcherConfig {
                    max_batch: 64,
                    max_queue_depth: 256,
                    prefill_chunk_size: 512,
                },
            );
            assert_eq!(batcher.max_batch(), 64);

            let t0 = Instant::now();
            let mut rxs = Vec::with_capacity(b);
            for slot in 0..b {
                let mut p = base_prompt.clone();
                if slot > 0 {
                    // ~80% shared prefix + distinct per-slot user question
                    p.truncate(shared_prefix_len);
                    let suffix = engine.tokenizer.encode(
                        &format!(
                            " Focus on request #{slot} (metric {} and tail latency).<end_of_turn>\n<start_of_turn>model\n",
                            slot * 7
                        ),
                        false,
                    );
                    p.extend_from_slice(&suffix);
                }
                let params = GenerateParams {
                    max_tokens: gen_tokens,
                    temperature: temp,
                    top_k,
                    top_p,
                    seed: 1000 + slot as u64,
                    stop_tokens: vec![],
                    ..GenerateParams::default()
                };
                rxs.push((slot, batcher.submit_tokens(p, params, None, None)));
            }
            let mut total_gen = 0usize;
            let mut total_reused = 0usize;
            let mut sum_ttft = 0.0f64;
            let mut sum_tpot = 0.0f64;
            let mut slot0_toks = Vec::new();
            for (slot, rx) in rxs {
                let (toks, st) = rx.blocking_recv().expect("recv").expect("gen ok");
                total_gen += toks.len();
                total_reused += st.prefix_reused_tokens;
                sum_ttft += st.ttft_ms;
                sum_tpot += st.tpot_ms;
                if slot == 0 {
                    slot0_toks = toks;
                }
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let st = batcher.stats();
            let agg_tok_s = (total_gen as f64) / wall_s.max(1e-6);
            let mean_ttft = sum_ttft / (b as f64);
            let mean_tpot = sum_tpot / (b as f64);
            let decode_step_ms = if st.total_decode_steps > 0 {
                st.itl_histogram.sum_ms / (st.itl_histogram.count.max(1) as f64)
            } else {
                0.0
            };
            let match_ref = if label == "greedy" {
                slot0_toks
                    .iter()
                    .zip(&ref_toks)
                    .take_while(|(a, b)| a == b)
                    .count()
            } else {
                gen_tokens
            };
            if label == "greedy" && b == 4 {
                b4_greedy_slot0 = Some(slot0_toks.clone());
            }
            let match_b4 = if label == "greedy" {
                b4_greedy_slot0
                    .as_ref()
                    .map(|b4| {
                        slot0_toks
                            .iter()
                            .zip(b4)
                            .take_while(|(a, b)| a == b)
                            .count()
                    })
                    .unwrap_or(match_ref)
            } else {
                gen_tokens
            };
            eprintln!(
                "BATCH64_ROW mode={:<10} B={:2} peak={:2} wall={:6.2}s agg={:7.1} tok/s per_slot={:5.2} tok/s ttft_mean={:6.1}ms tpot_mean={:5.1}ms itl_mean={:5.1}ms reused={:5} match_ref={}/{} match_b4={}/{}",
                label,
                b,
                st.peak_active_slots,
                wall_s,
                agg_tok_s,
                agg_tok_s / (b as f64),
                mean_ttft,
                mean_tpot,
                decode_step_ms,
                total_reused,
                match_ref,
                gen_tokens,
                match_b4,
                gen_tokens
            );
            if label == "greedy" && b == 1 {
                assert_eq!(
                    slot0_toks, ref_toks,
                    "greedy B=1 slot 0 must match warm B=1 ref exactly"
                );
            }
            assert_eq!(st.peak_active_slots, b, "expected peak_active_slots == {b}");
            assert_eq!(st.total_errors, 0);
            drop(batcher);
        }
    }

    // 3. Cold concurrent shared-prefix burst (B=16, never-seen-before prefix) to verify
    // progressive per-chunk commit + lazy prefix re-check on live GPU.
    let cold_text = "<start_of_turn>user\n\
        Cold burst verification: analyze paged KV block allocation, radix tree eviction policies, \
        chunked prefill scheduling, batched Gumbel-max sampling, and top-k/top-p candidate \
        filtering across concurrent inference slots sharing a common system prompt with distinct \
        trailing user queries. Compare the latency impact of lazy prefix reuse versus cold \
        independent prefill when sixteen requests arrive simultaneously on a unified memory GPU \
        with block size sixteen and quantized KV cache.";
    let cold_prefix = engine.tokenizer.encode(cold_text, true);
    let cold_aligned = (cold_prefix.len() / 16) * 16;

    let cold_batcher = ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 64,
            max_queue_depth: 128,
            prefill_chunk_size: 256,
        },
    );
    let t_cold = Instant::now();
    let mut cold_rxs = Vec::with_capacity(16);
    for slot in 0..16usize {
        let mut p = cold_prefix.clone();
        let suffix = engine.tokenizer.encode(
            &format!(
                " ColdQuery #{slot}: summarize concisely.<end_of_turn>\n<start_of_turn>model\n"
            ),
            false,
        );
        p.extend_from_slice(&suffix);
        cold_rxs.push(cold_batcher.submit_tokens(
            p,
            GenerateParams {
                max_tokens: 16,
                temperature: 0.7,
                top_k: 40,
                top_p: 0.95,
                seed: 7000 + slot as u64,
                stop_tokens: vec![],
                ..GenerateParams::default()
            },
            None,
            None,
        ));
    }
    let mut cold_reused = 0usize;
    let mut cold_prompt = 0usize;
    let mut cold_gen = 0usize;
    for rx in cold_rxs {
        let (toks, st) = rx.blocking_recv().expect("recv").expect("cold ok");
        cold_reused += st.prefix_reused_tokens;
        cold_prompt += st.prompt_tokens;
        cold_gen += toks.len();
    }
    let cold_wall = t_cold.elapsed().as_secs_f64();
    let hit_pct = 100.0 * (cold_reused as f64) / (cold_prompt.max(1) as f64);
    eprintln!(
        "BATCH64_COLD_BURST B=16 wall={:.2}s gen={} reused={}/{} ({:.1}%)",
        cold_wall, cold_gen, cold_reused, cold_prompt, hit_pct
    );
    assert!(
        cold_reused >= cold_aligned * 10,
        "expected strong lazy prefix reuse on cold concurrent burst, got {cold_reused}/{cold_prompt}"
    );
}

#[test]
#[ignore = "live GPU Qwen4-35B-A3B continuous-batcher B=1..=64 scaling, sampling, and long-prefix reuse benchmark"]
fn bench_qwen4_batcher_gpu_scaling_b1_to_b64() {
    let model_path = std::env::var("DUBU_BENCH_MODEL")
        .unwrap_or_else(|_| "/home/minhee/work/dubu-qwen4-b1-20261229/model/model.dubu".to_owned());
    let max_ctx: usize = std::env::var("DUBU_BENCH_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32768);
    let gen_tokens: usize = std::env::var("DUBU_BENCH_GEN_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);

    let dev = crate::kernels::Device::init(BackendPreference::Auto).expect("init GPU device");
    eprintln!(
        "QWEN4_B64_BENCH device={} backend={} model={} ctx={} gen={}",
        dev.profile.name, dev.profile.backend_name, model_path, max_ctx, gen_tokens
    );
    assert_ne!(
        dev.profile.backend_name, "cpu",
        "live GPU scaling benchmark must not silently run on CPU"
    );

    let cfg = crate::engine::EngineConfig {
        max_context_len: max_ctx,
        kv_dtype: crate::kv::KvDType::Q8,
        max_batch: 128,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, PathBuf::from(&model_path), cfg).expect("load model"));
    assert!(engine.model.supports_decode_batch());

    let shared_prompt_text = "<|im_start|>user\n\
        You are a concise systems engineer analyzing GPU memory bandwidth, continuous batching, \
        hybrid DeltaNet recurrent states, paged KV caches, prefix snapshotting, and MoE routing \
        under high concurrency. Explain the three highest-leverage bottlenecks affecting prefill \
        latency, inter-token decode latency at batch 64, and memory footprint per active slot, \
        and recommend one concrete optimization for each.<|im_end|>\n<|im_start|>assistant\n";
    let base_prompt = engine.tokenizer.encode(shared_prompt_text, true);
    let shared_prefix_len = (base_prompt.len() * 4 / 5).max(16);

    let greedy_params = GenerateParams {
        max_tokens: gen_tokens,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let (cold_ref_toks, _) = engine
        .generate_tokens(&base_prompt, &greedy_params, None)
        .expect("Qwen4 B=1 greedy warmup");
    let (ref_toks, ref_st) = engine
        .generate_tokens(&base_prompt, &greedy_params, None)
        .expect("Qwen4 B=1 greedy warm ref");
    let cold_vs_warm_match = cold_ref_toks
        .iter()
        .zip(&ref_toks)
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "QWEN4_B64_REF prompt_len={} warm_reused={} cold_vs_warm_prefix_match={}/{}",
        base_prompt.len(),
        ref_st.prefix_reused_tokens,
        cold_vs_warm_match,
        gen_tokens
    );

    let mut b4_greedy_slot0: Option<Vec<u32>> = None;
    for &(label, temp, top_k, top_p) in &[
        ("greedy", 0.0f32, 0usize, 1.0f32),
        ("gumbel_t07", 0.7f32, 0usize, 1.0f32),
        ("topkp_t07", 0.7f32, 40usize, 0.95f32),
    ] {
        for &b in &[1usize, 4, 8, 16, 32, 64] {
            let batcher = ContinuousBatcher::with_config(
                Arc::clone(&engine),
                BatcherConfig {
                    max_batch: 64,
                    max_queue_depth: 256,
                    prefill_chunk_size: 512,
                },
            );
            assert_eq!(batcher.max_batch(), 64);

            let t0 = Instant::now();
            let mut rxs = Vec::with_capacity(b);
            for slot in 0..b {
                let mut p = base_prompt.clone();
                if slot > 0 {
                    p.truncate(shared_prefix_len);
                    let suffix = engine.tokenizer.encode(
                        &format!(
                            " Focus on slot #{slot} (metric {} and tail latency).<|im_end|>\n<|im_start|>assistant\n",
                            slot * 7
                        ),
                        false,
                    );
                    p.extend_from_slice(&suffix);
                }
                let params = GenerateParams {
                    max_tokens: gen_tokens,
                    temperature: temp,
                    top_k,
                    top_p,
                    seed: 2000 + slot as u64,
                    stop_tokens: vec![],
                    ..GenerateParams::default()
                };
                rxs.push((slot, batcher.submit_tokens(p, params, None, None)));
            }
            let mut total_gen = 0usize;
            let mut total_reused = 0usize;
            let mut sum_ttft = 0.0f64;
            let mut sum_tpot = 0.0f64;
            let mut slot0_toks = Vec::new();
            for (slot, rx) in rxs {
                let (toks, st) = rx.blocking_recv().expect("recv").expect("gen ok");
                total_gen += toks.len();
                total_reused += st.prefix_reused_tokens;
                sum_ttft += st.ttft_ms;
                sum_tpot += st.tpot_ms;
                if slot == 0 {
                    slot0_toks = toks;
                }
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let st = batcher.stats();
            let agg_tok_s = (total_gen as f64) / wall_s.max(1e-6);
            let mean_ttft = sum_ttft / (b as f64);
            let mean_tpot = sum_tpot / (b as f64);
            let decode_step_ms = if st.total_decode_steps > 0 {
                st.itl_histogram.sum_ms / (st.itl_histogram.count.max(1) as f64)
            } else {
                0.0
            };
            let match_ref = if label == "greedy" {
                slot0_toks
                    .iter()
                    .zip(&ref_toks)
                    .take_while(|(a, b)| a == b)
                    .count()
            } else {
                gen_tokens
            };
            if label == "greedy" && b == 4 {
                b4_greedy_slot0 = Some(slot0_toks.clone());
            }
            let match_b4 = if label == "greedy" {
                b4_greedy_slot0
                    .as_ref()
                    .map(|b4| {
                        slot0_toks
                            .iter()
                            .zip(b4)
                            .take_while(|(a, b)| a == b)
                            .count()
                    })
                    .unwrap_or(match_ref)
            } else {
                gen_tokens
            };
            eprintln!(
                "QWEN4_B64_ROW mode={:<10} B={:2} peak={:2} wall={:6.2}s agg={:7.1} tok/s per_slot={:5.2} tok/s ttft_mean={:6.1}ms tpot_mean={:5.1}ms itl_mean={:5.1}ms reused={:5} match_ref={}/{} match_b4={}/{}",
                label,
                b,
                st.peak_active_slots,
                wall_s,
                agg_tok_s,
                agg_tok_s / (b as f64),
                mean_ttft,
                mean_tpot,
                decode_step_ms,
                total_reused,
                match_ref,
                gen_tokens,
                match_b4,
                gen_tokens
            );
            if label == "greedy" && b == 1 {
                assert_eq!(
                    slot0_toks, ref_toks,
                    "Qwen4 greedy B=1 slot 0 must match warm B=1 ref exactly"
                );
            }
            assert_eq!(st.peak_active_slots, b, "expected peak_active_slots == {b}");
            assert_eq!(st.total_errors, 0);
            drop(batcher);
        }
    }

    // Long cold concurrent shared-prefix burst (B=8, ~2,600-tok shared prefix) verifying Qwen4
    // recurrent prefix snapshotting + lazy prefix re-check on live GPU.
    let para = "Analyze distributed GPU serving architecture: paged KV memory allocation, \
        hybrid DeltaNet state checkpointing at block boundaries, chunked prefill scheduling, \
        batched Gumbel-max sampling, top-k candidate filtering, and USB4-RDMA collectives. ";
    let mut long_text = String::from("<|im_start|>user\n");
    for i in 0..72 {
        long_text.push_str(&format!("[Section {i}] {para}"));
    }
    let long_prefix = engine.tokenizer.encode(&long_text, true);
    let cold_batcher = ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 64,
            max_queue_depth: 128,
            prefill_chunk_size: 512,
        },
    );
    let t_cold = Instant::now();
    let mut cold_rxs = Vec::with_capacity(8);
    for slot in 0..8usize {
        let mut p = long_prefix.clone();
        let suffix = engine.tokenizer.encode(
            &format!(
                " ColdBurst #{slot}: give a 1-sentence summary.<|im_end|>\n<|im_start|>assistant\n"
            ),
            false,
        );
        p.extend_from_slice(&suffix);
        cold_rxs.push(cold_batcher.submit_tokens(
            p,
            GenerateParams {
                max_tokens: 16,
                temperature: 0.7,
                top_k: 40,
                top_p: 0.95,
                seed: 8000 + slot as u64,
                stop_tokens: vec![],
                ..GenerateParams::default()
            },
            None,
            None,
        ));
    }
    let mut cold_reused = 0usize;
    let mut cold_prompt = 0usize;
    let mut cold_gen = 0usize;
    for rx in cold_rxs {
        let (toks, st) = rx.blocking_recv().expect("recv").expect("cold ok");
        cold_reused += st.prefix_reused_tokens;
        cold_prompt += st.prompt_tokens;
        cold_gen += toks.len();
    }
    let cold_wall = t_cold.elapsed().as_secs_f64();
    let hit_pct = 100.0 * (cold_reused as f64) / (cold_prompt.max(1) as f64);
    eprintln!(
        "QWEN4_B64_COLD_BURST B=8 prefix_len={} wall={:.2}s gen={} reused={}/{} ({:.1}%)",
        long_prefix.len(),
        cold_wall,
        cold_gen,
        cold_reused,
        cold_prompt,
        hit_pct
    );
    assert!(
        cold_reused > 0,
        "expected Qwen4 recurrent lazy prefix reuse on cold concurrent burst, got {cold_reused}/{cold_prompt}"
    );
}
