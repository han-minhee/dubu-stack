use super::*;
use dubu_core::core::{NpuMode, NpuOffloadConfig};
use dubu_core::gguf::{GgmlType, GgufValue, GgufWriter};
use dubu_kernels::kernels::BackendPreference;
use dubu_kv::kv::KvDType;
use dubu_models::models::LoadOptions;
use std::sync::atomic::AtomicBool;
use tokio::sync::mpsc;

pub(super) fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[test]
fn engine_loads_and_generates_synthetic_frontier_model() {
    let h = 16usize;
    let vocab = 16usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let dense_inter = 8usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "minimax-m3");
    w.add_u32("minimax-m3.block_count", 1);
    w.add_u32("minimax-m3.embedding_length", h as u32);
    w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    w.add_u32("minimax-m3.leading_dense_block_count", 1);
    w.add_u32("minimax-m3.attention.head_count", nh as u32);
    w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    w.add_u32("minimax-m3.attention.key_length", hd as u32);
    w.add_u32("minimax-m3.rope.dimension_count", 8);
    w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);

    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            GgufValue::String(if i == 0 {
                "<bos>".into()
            } else if i == 15 {
                "<eos>".into()
            } else {
                format!("t{i}")
            })
        })
        .collect();
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", 15);

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                 name: &str,
                 cols: usize,
                 rows: usize,
                 seed: usize| {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i + seed * 7) % 13) as f32 - 6.0) * 0.03)
            .collect();
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
    };
    let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };

    add_m(&mut tensors, "token_embd.weight", h, vocab, 1);
    add_m(&mut tensors, "output.weight", h, vocab, 2);
    add_v(&mut tensors, "output_norm.weight", h);
    add_v(&mut tensors, "blk.0.attn_norm.weight", h);
    add_m(&mut tensors, "blk.0.attn_q.weight", h, nh * hd, 3);
    add_m(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd, 4);
    add_m(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd, 5);
    add_m(&mut tensors, "blk.0.attn_output.weight", nh * hd, h, 6);
    add_v(&mut tensors, "blk.0.attn_q_norm.weight", hd);
    add_v(&mut tensors, "blk.0.attn_k_norm.weight", hd);
    add_v(&mut tensors, "blk.0.ffn_norm.weight", h);
    add_m(&mut tensors, "blk.0.ffn_gate.weight", h, dense_inter, 7);
    add_m(&mut tensors, "blk.0.ffn_up.weight", h, dense_inter, 8);
    add_m(&mut tensors, "blk.0.ffn_down.weight", dense_inter, h, 9);

    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_frontier_e2e_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            ..LoadOptions::default()
        },
        max_context_len: 32,
        kv_dtype: KvDType::F16,
        max_batch: 8,
        ..EngineConfig::default()
    };
    let engine = Engine::load(dev, &path, cfg).unwrap();
    let _ = std::fs::remove_file(&path);

    let (tokens, stats) = engine
        .generate_tokens(
            &[0, 1, 2],
            &GenerateParams {
                max_tokens: 3,
                temperature: 0.0,
                top_k: 8,
                top_p: 1.0,
                seed: 42,
                stop_tokens: Vec::new(),
                speculative: SpeculativeConfig::default(),
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();

    assert!(!tokens.is_empty());
    assert_eq!(stats.prompt_tokens, 3);

    // Multi-token n-gram speculative decode must match greedy non-speculative tokens identically
    let (base_toks, _) = engine
        .generate_tokens(
            &[0, 1, 2, 0, 1, 2],
            &GenerateParams {
                max_tokens: 16,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    let (spec_toks, _) = engine
        .generate_tokens(
            &[0, 1, 2, 0, 1, 2],
            &GenerateParams {
                max_tokens: 16,
                temperature: 0.0,
                speculative: SpeculativeConfig {
                    strategy: DraftStrategyKind::Ngram,
                    ..SpeculativeConfig::default()
                },
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(spec_toks, base_toks);
}

#[test]
fn engine_exposes_validated_topology_runtime_and_zero_spurious_uma_copies() {
    let h = 16usize;
    let vocab = 16usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let dense_inter = 8usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "minimax-m3");
    w.add_u32("minimax-m3.block_count", 1);
    w.add_u32("minimax-m3.embedding_length", h as u32);
    w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    w.add_u32("minimax-m3.leading_dense_block_count", 1);
    w.add_u32("minimax-m3.attention.head_count", nh as u32);
    w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    w.add_u32("minimax-m3.attention.key_length", hd as u32);
    w.add_u32("minimax-m3.rope.dimension_count", 8);
    w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);

    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            GgufValue::String(if i == 0 {
                "<bos>".into()
            } else if i == 15 {
                "<eos>".into()
            } else {
                format!("t{i}")
            })
        })
        .collect();
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", 15);

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                 name: &str,
                 cols: usize,
                 rows: usize,
                 seed: usize| {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i + seed * 7) % 13) as f32 - 6.0) * 0.03)
            .collect();
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
    };
    let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };

    add_m(&mut tensors, "token_embd.weight", h, vocab, 1);
    add_m(&mut tensors, "output.weight", h, vocab, 2);
    add_v(&mut tensors, "output_norm.weight", h);
    add_v(&mut tensors, "blk.0.attn_norm.weight", h);
    add_m(&mut tensors, "blk.0.attn_q.weight", h, nh * hd, 3);
    add_m(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd, 4);
    add_m(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd, 5);
    add_m(&mut tensors, "blk.0.attn_output.weight", nh * hd, h, 6);
    add_v(&mut tensors, "blk.0.attn_q_norm.weight", hd);
    add_v(&mut tensors, "blk.0.attn_k_norm.weight", hd);
    add_v(&mut tensors, "blk.0.ffn_norm.weight", h);
    add_m(&mut tensors, "blk.0.ffn_gate.weight", h, dense_inter, 7);
    add_m(&mut tensors, "blk.0.ffn_up.weight", h, dense_inter, 8);
    add_m(&mut tensors, "blk.0.ffn_down.weight", dense_inter, h, 9);

    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_topology_rt_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            ..LoadOptions::default()
        },
        max_context_len: 32,
        kv_dtype: KvDType::F16,
        max_batch: 8,
        ..EngineConfig::default()
    };
    let engine = Engine::load(dev, &path, cfg).unwrap();
    let _ = std::fs::remove_file(&path);

    assert!(engine.topology.graph.validate(false).is_ok());
    assert!(engine.topology.verify_ledger_invariants().is_ok());
    let summary = engine.topology_summary();
    assert_eq!(summary.spurious_uma_copy_bytes, 0);
    assert!(!summary.decode_kv_prefetch_enabled);
    assert_eq!(summary.epoch_id, 1);
}

#[test]
fn speculative_ngram_and_mtp_match_standard_greedy_and_prefix_cache() {
    let h = 32usize;
    let vocab = 16usize;
    let hc = 2usize;
    let nkh = 1usize;
    let nvh = 2usize;
    let dk = 16usize;
    let dv = 16usize;
    let d_conv = 4usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let n_exp = 4usize;
    let e_inter = 16usize;
    let s_inter = 16usize;
    let key_dim = nkh * dk;
    let val_dim = nvh * dv;
    let conv_ch = key_dim * 2 + val_dim;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "qwen4");
    w.add_u32("qwen4.block_count", 3);
    w.add_u32("qwen4.embedding_length", h as u32);
    w.add_u32("qwen4.feed_forward_length", e_inter as u32);
    w.add_u32("qwen4.expert_feed_forward_length", e_inter as u32);
    w.add_u32("qwen4.expert_shared_feed_forward_length", s_inter as u32);
    w.add_u32("qwen4.expert_count", n_exp as u32);
    w.add_u32("qwen4.expert_used_count", 2);
    w.add_u32("qwen4.attention.head_count", nh as u32);
    w.add_u32("qwen4.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen4.attention.key_length", hd as u32);
    w.add_u32("qwen4.rope.dimension_count", 8);
    w.add_f32("qwen4.rope.freq_base", 10_000.0);
    w.add_f32("qwen4.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("qwen4.ssm.conv_kernel", d_conv as u32);
    w.add_u32("qwen4.ssm.state_size", dk as u32);
    w.add_u32("qwen4.ssm.group_count", nkh as u32);
    w.add_u32("qwen4.ssm.time_step_rank", nvh as u32);
    w.add_u32("qwen4.ssm.inner_size", val_dim as u32);
    w.add_u32("qwen4.full_attention_interval", 2);
    w.add_u32("qwen4.dsv4.hc_mult", hc as u32);
    w.add_u32("qwen4.qsa_compress_ratio", 4);
    w.add_u32("qwen4.qsa_top_k", 16);
    w.add_u32("qwen4.qsa_indexer_heads", 1);
    w.add_u32("qwen4.qsa_indexer_dim", 16);
    w.add_u32("qwen4.nextn_predict_layers", 1);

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

    let mut seed_ctr = 17u64;
    let mut next_data = |len: usize, scale: f32| -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            seed_ctr = seed_ctr
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((seed_ctr >> 33) as f32) / (u32::MAX as f32) - 0.5;
            v.push(x * scale);
        }
        v
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                 next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                 name: &str,
                 cols: usize,
                 rows: usize,
                 sc: f32| {
        let d = next_data(cols * rows, sc);
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&d)));
    };
    let add_3d = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                  next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                  name: &str,
                  cols: usize,
                  rows: usize,
                  depth: usize,
                  sc: f32| {
        let d = next_data(cols * rows * depth, sc);
        ts.push((name.to_owned(), vec![cols, rows, depth], f32_bytes(&d)));
    };
    let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                 next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                 name: &str,
                 len: usize,
                 one: bool| {
        let d = if one {
            vec![1.0f32; len]
        } else {
            next_data(len, 0.2)
        };
        ts.push((name.to_owned(), vec![len], f32_bytes(&d)));
    };

    let hc_rank = 16usize;
    add_m(
        &mut tensors,
        &mut next_data,
        "token_embd.weight",
        h,
        vocab,
        0.3,
    );
    add_m(&mut tensors, &mut next_data, "output.weight", h, vocab, 0.3);
    add_v(&mut tensors, &mut next_data, "hc_head_norm.weight", h, true);
    add_m(
        &mut tensors,
        &mut next_data,
        "hc_head_down.weight",
        hc * h,
        hc_rank,
        0.2,
    );
    add_m(
        &mut tensors,
        &mut next_data,
        "hc_head_up.weight",
        hc_rank,
        hc,
        0.2,
    );

    let add_hc = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                  next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                  prefix: &str| {
        add_v(ts, next_data, &format!("{prefix}_norm.weight"), h, true);
        add_m(
            ts,
            next_data,
            &format!("{prefix}_down.weight"),
            hc * h,
            hc_rank,
            0.2,
        );
        add_m(
            ts,
            next_data,
            &format!("{prefix}_up.weight"),
            hc_rank,
            hc,
            0.2,
        );
        add_m(
            ts,
            next_data,
            &format!("{prefix}_inject.weight"),
            hc * h,
            hc,
            0.2,
        );
    };
    let add_moe = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                   next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                   l: usize| {
        add_m(
            ts,
            next_data,
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_exp,
            0.2,
        );
        add_3d(
            ts,
            next_data,
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_exp,
            0.2,
        );
        add_3d(
            ts,
            next_data,
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_exp,
            0.2,
        );
        add_3d(
            ts,
            next_data,
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_exp,
            0.2,
        );
        add_m(
            ts,
            next_data,
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
            0.2,
        );
        add_m(
            ts,
            next_data,
            &format!("blk.{l}.ffn_up_shexp.weight"),
            h,
            s_inter,
            0.2,
        );
        add_m(
            ts,
            next_data,
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
            0.2,
        );
        add_m(
            ts,
            next_data,
            &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            h,
            1,
            0.2,
        );
    };
    let add_qsa = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                   next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                   l: usize| {
        add_m(
            ts,
            next_data,
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd * 2,
            0.2,
        );
        add_m(
            ts,
            next_data,
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            0.2,
        );
        add_m(
            ts,
            next_data,
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            0.2,
        );
        add_m(
            ts,
            next_data,
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            0.2,
        );
        add_v(
            ts,
            next_data,
            &format!("blk.{l}.attn_q_norm.weight"),
            hd,
            true,
        );
        add_v(
            ts,
            next_data,
            &format!("blk.{l}.attn_k_norm.weight"),
            hd,
            true,
        );
    };

    // Layer 0: Gated DeltaNet
    add_hc(&mut tensors, &mut next_data, "blk.0.hc_attn");
    add_hc(&mut tensors, &mut next_data, "blk.0.hc_ffn");
    add_m(
        &mut tensors,
        &mut next_data,
        "blk.0.attn_qkv.weight",
        h,
        conv_ch,
        0.2,
    );
    add_m(
        &mut tensors,
        &mut next_data,
        "blk.0.attn_gate.weight",
        h,
        val_dim,
        0.2,
    );
    add_m(
        &mut tensors,
        &mut next_data,
        "blk.0.ssm_beta.weight",
        h,
        nvh,
        0.2,
    );
    add_m(
        &mut tensors,
        &mut next_data,
        "blk.0.ssm_alpha.weight",
        h,
        nvh,
        0.2,
    );
    add_v(
        &mut tensors,
        &mut next_data,
        "blk.0.ssm_dt.bias",
        nvh,
        false,
    );
    add_v(&mut tensors, &mut next_data, "blk.0.ssm_a", nvh, true);
    add_v(
        &mut tensors,
        &mut next_data,
        "blk.0.ssm_conv1d.weight",
        d_conv * conv_ch,
        false,
    );
    add_v(
        &mut tensors,
        &mut next_data,
        "blk.0.ssm_norm.weight",
        dv,
        true,
    );
    add_m(
        &mut tensors,
        &mut next_data,
        "blk.0.ssm_out.weight",
        val_dim,
        h,
        0.2,
    );
    add_moe(&mut tensors, &mut next_data, 0);

    // Layer 1: QSA
    add_hc(&mut tensors, &mut next_data, "blk.1.hc_attn");
    add_hc(&mut tensors, &mut next_data, "blk.1.hc_ffn");
    add_qsa(&mut tensors, &mut next_data, 1);
    add_moe(&mut tensors, &mut next_data, 1);

    // Layer 2: Embedded MTP head
    add_v(
        &mut tensors,
        &mut next_data,
        "blk.2.nextn.enorm.weight",
        h,
        true,
    );
    add_v(
        &mut tensors,
        &mut next_data,
        "blk.2.nextn.hnorm.weight",
        h,
        true,
    );
    add_m(
        &mut tensors,
        &mut next_data,
        "blk.2.nextn.eh_proj.weight",
        2 * h,
        h,
        0.2,
    );
    add_hc(&mut tensors, &mut next_data, "blk.2.hc_attn");
    add_qsa(&mut tensors, &mut next_data, 2);
    add_hc(&mut tensors, &mut next_data, "blk.2.hc_ffn");
    add_moe(&mut tensors, &mut next_data, 2);

    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_qwen4_spec_test_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            ..LoadOptions::default()
        },
        max_context_len: 128,
        kv_dtype: KvDType::F16,
        max_batch: 16,
        ..EngineConfig::default()
    };
    let engine = Engine::load(dev, &path, cfg).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(engine.model.has_mtp());

    // Use a > 16 token prompt so block boundary (bs=16) exercises hybrid recurrent prefix cache!
    let prompt: Vec<u32> = (1..=18).map(|i| (i % 14 + 1) as u32).collect();
    let base_params = GenerateParams {
        max_tokens: 10,
        temperature: 0.0,
        ..GenerateParams::default()
    };
    let (base_toks, base_stats) = engine
        .generate_tokens_isolated(&prompt, &base_params, None)
        .unwrap();
    assert_eq!(base_toks.len(), 10);
    assert_eq!(base_stats.prefix_reused_tokens, 0);

    let (ngram_toks, ngram_stats) = engine
        .generate_tokens_isolated(
            &prompt,
            &GenerateParams {
                speculative: SpeculativeConfig {
                    strategy: DraftStrategyKind::Ngram,
                    k: 2,
                    expert_budget: None,
                    adaptive_k: false,
                    suffix_batcher: false,
                },
                ..base_params.clone()
            },
            None,
        )
        .unwrap();
    assert_eq!(ngram_toks, base_toks, "ngram speculative greedy mismatch");
    assert!(ngram_stats.draft_proposed_tokens > 0);

    for k in [1usize, 2usize] {
        let (mtp_toks, mtp_stats) = engine
            .generate_tokens_isolated(
                &prompt,
                &GenerateParams {
                    speculative: SpeculativeConfig {
                        strategy: DraftStrategyKind::Mtp,
                        k,
                        expert_budget: None,
                        adaptive_k: false,
                        suffix_batcher: false,
                    },
                    ..base_params.clone()
                },
                None,
            )
            .unwrap();
        assert_eq!(
            mtp_toks, base_toks,
            "mtp speculative greedy mismatch for k={k}"
        );
        assert!(mtp_stats.draft_proposed_tokens > 0);
    }

    // Turn 1 + Turn 2 hybrid recurrent prefix cache reuse: must match fresh run bit-for-bit!
    let (turn1, _) = engine.generate_tokens(&prompt, &base_params, None).unwrap();
    assert_eq!(turn1, base_toks);
    let (turn2, st2) = engine.generate_tokens(&prompt, &base_params, None).unwrap();
    assert_eq!(turn2, base_toks, "hybrid prefix cache greedy mismatch");
    assert_eq!(st2.prefix_reused_tokens, 16);
}

#[test]
fn cancellation_and_batched_greedy_decode_work_and_match() {
    let h = 32usize;
    let vocab = 16usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let inter = 32usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "llama");
    w.add_u32("llama.block_count", 2);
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

    let mut seed_ctr = 31u64;
    let mut next_data = |len: usize, scale: f32| -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            seed_ctr = seed_ctr
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((seed_ctr >> 33) as f32) / (u32::MAX as f32) - 0.5;
            v.push(x * scale);
        }
        v
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                 nd: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                 name: &str,
                 cols: usize,
                 rows: usize| {
        let d = nd(cols * rows, 0.25);
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&d)));
    };
    let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };

    add_m(&mut tensors, &mut next_data, "token_embd.weight", h, vocab);
    add_m(&mut tensors, &mut next_data, "output.weight", h, vocab);
    add_v(&mut tensors, "output_norm.weight", h);
    for l in 0..2 {
        add_v(&mut tensors, &format!("blk.{l}.attn_norm.weight"), h);
        add_m(
            &mut tensors,
            &mut next_data,
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
        );
        add_v(&mut tensors, &format!("blk.{l}.ffn_norm.weight"), h);
        add_m(
            &mut tensors,
            &mut next_data,
            &format!("blk.{l}.ffn_gate.weight"),
            h,
            inter,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            &format!("blk.{l}.ffn_up.weight"),
            h,
            inter,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            &format!("blk.{l}.ffn_down.weight"),
            inter,
            h,
        );
    }
    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_batch_cancel_test_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            ..LoadOptions::default()
        },
        max_context_len: 128,
        kv_dtype: KvDType::F16,
        max_batch: 16,
        ..EngineConfig::default()
    };
    let engine = Engine::load(dev, &path, cfg).unwrap();
    let _ = std::fs::remove_file(&path);

    // 1. Pre-cancelled & dropped-stream SSE cancellation frees all KV blocks.
    let cancel_flag = Arc::new(AtomicBool::new(true));
    let (cancelled_toks, _) = engine
        .generate_tokens_cancellable(
            &[1, 2, 3, 4],
            &GenerateParams {
                max_tokens: 16,
                ..GenerateParams::default()
            },
            None,
            Some(cancel_flag),
        )
        .unwrap();
    assert!(cancelled_toks.is_empty());
    assert_eq!(engine.kv_used_blocks(), 0);

    let (tx_drop, rx_drop) = mpsc::unbounded_channel();
    drop(rx_drop);
    let (dropped_toks, _) = engine
        .generate_tokens_cancellable(
            &[1, 2, 3, 4],
            &GenerateParams {
                max_tokens: 16,
                ..GenerateParams::default()
            },
            Some(tx_drop),
            None,
        )
        .unwrap();
    assert!(dropped_toks.is_empty());
    assert_eq!(engine.kv_used_blocks(), 0);

    // 2. Multi-slot batched greedy decode across prompts of varying lengths (3, 5, 7)
    // must match individual isolated greedy runs bit-for-bit!
    let prompts = vec![
        vec![1u32, 2, 3],
        vec![4u32, 5, 6, 7, 8],
        vec![2u32, 9, 4, 11, 6, 3, 12],
    ];
    let max_tok = 6usize;
    let single_params = GenerateParams {
        max_tokens: max_tok,
        temperature: 0.0,
        ..GenerateParams::default()
    };
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            engine
                .generate_tokens_isolated(p, &single_params, None)
                .unwrap()
                .0
        })
        .collect();
    let (batched, bst) = engine.generate_batch_greedy(&prompts, max_tok).unwrap();
    assert_eq!(bst.slots, 3);
    assert_eq!(batched, expected);
    assert_eq!(engine.kv_used_blocks(), 0);
}

#[test]
fn kv_compaction_allows_oversized_prompt_and_long_decode_without_leaks() {
    let h = 32usize;
    let vocab = 16usize;
    let nh = 2usize;
    let nkv = 2usize;
    let hd = 16usize;
    let inter = 32usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "qwen3");
    w.add_u32("qwen3.block_count", 1);
    w.add_u32("qwen3.embedding_length", h as u32);
    w.add_u32("qwen3.feed_forward_length", inter as u32);
    w.add_u32("qwen3.attention.head_count", nh as u32);
    w.add_u32("qwen3.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen3.attention.key_length", hd as u32);
    w.add_u32("qwen3.rope.dimension_count", hd as u32);
    w.add_f32("qwen3.rope.freq_base", 10_000.0);
    w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            GgufValue::String(if i == 0 {
                "<bos>".into()
            } else if i == 15 {
                "<eos>".into()
            } else {
                format!("t{i}")
            })
        })
        .collect();
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", 15);

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_f = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize, v: f32| {
        let mut bytes = Vec::with_capacity(len * 4);
        for _ in 0..len {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        ts.push((name.to_owned(), vec![len], bytes));
    };
    let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                 name: &str,
                 in_d: usize,
                 out_d: usize,
                 seed: usize| {
        let mut bytes = Vec::with_capacity(in_d * out_d * 4);
        for o in 0..out_d {
            for i in 0..in_d {
                let v = (((o * 37 + i * 13 + seed) % 19) as f32 - 9.0) * 0.02;
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        ts.push((name.to_owned(), vec![in_d, out_d], bytes));
    };

    add_m(&mut tensors, "token_embd.weight", h, vocab, 1);
    add_m(&mut tensors, "output.weight", h, vocab, 2);
    add_f(&mut tensors, "output_norm.weight", h, 1.0);
    add_f(&mut tensors, "blk.0.attn_norm.weight", h, 1.0);
    add_f(&mut tensors, "blk.0.ffn_norm.weight", h, 1.0);
    add_f(&mut tensors, "blk.0.attn_q_norm.weight", hd, 1.0);
    add_f(&mut tensors, "blk.0.attn_k_norm.weight", hd, 1.0);
    add_m(&mut tensors, "blk.0.attn_q.weight", h, nh * hd, 3);
    add_m(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd, 4);
    add_m(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd, 5);
    add_m(&mut tensors, "blk.0.attn_output.weight", nh * hd, h, 6);
    add_m(&mut tensors, "blk.0.ffn_gate.weight", h, inter, 7);
    add_m(&mut tensors, "blk.0.ffn_up.weight", h, inter, 8);
    add_m(&mut tensors, "blk.0.ffn_down.weight", inter, h, 9);
    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_kv_compact_e2e_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            ..LoadOptions::default()
        },
        max_context_len: 64,
        kv_dtype: KvDType::F16,
        max_batch: 8,
        ..EngineConfig::default()
    };
    let engine = Engine::load(dev, &path, cfg).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(engine.max_context_len(), 64);

    let oversized_prompt: Vec<u32> = (0..80).map(|i| (i % 14) as u32).collect();
    let err = engine
        .generate_tokens_isolated(&oversized_prompt, &GenerateParams::default(), None)
        .unwrap_err()
        .to_string();
    assert!(err.contains("exceeds max context length"));

    for mode in [
        KvCompactionMode::SinkSliding,
        KvCompactionMode::AttentionMatching,
    ] {
        let (out, stats) = engine
            .generate_tokens_isolated(
                &oversized_prompt,
                &GenerateParams {
                    max_tokens: 12,
                    temperature: 0.0,
                    kv_compaction: KvCompactionParams {
                        mode,
                        sink_tokens: 8,
                        recent_tokens: 16,
                        target_tokens: 40,
                        trigger_tokens: 56,
                        ..Default::default()
                    },
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        assert!(!out.is_empty());
        assert!(
            stats.kv_compactions >= 1,
            "expected kv_compactions >= 1 for {mode:?}"
        );
        assert!(
            stats.kv_tokens_evicted > 0,
            "expected kv_tokens_evicted > 0 for {mode:?}"
        );
        assert_eq!(engine.kv_used_blocks(), 0, "KV blocks leaked for {mode:?}");
    }
}

#[test]
fn speculative_multi_token_matches_greedy_baseline_and_offload_gemm_runs() {
    let h = 32usize;
    let vocab = 32usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let dense_inter = 32usize;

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

    let mut tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
    let add_q8 = |ts: &mut Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
                  name: &str,
                  cols: usize,
                  rows: usize,
                  seed: usize| {
        let mut raw = Vec::new();
        for r in 0..rows {
            let row_vals: Vec<f32> = (0..cols)
                .map(|c| (((r * cols + c + seed * 11) % 17) as f32 - 8.0) * 0.04)
                .collect();
            raw.extend_from_slice(&dubu_core::core::quantize_q8_0_row(&row_vals).unwrap());
        }
        ts.push((name.to_owned(), vec![cols, rows], GgmlType::Q8_0, raw));
    };
    let add_v = |ts: &mut Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>, name: &str, len: usize| {
        ts.push((
            name.to_owned(),
            vec![len],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; len]),
        ));
    };

    add_q8(&mut tensors, "token_embd.weight", h, vocab, 1);
    add_q8(&mut tensors, "output.weight", h, vocab, 2);
    add_v(&mut tensors, "output_norm.weight", h);
    add_v(&mut tensors, "blk.0.attn_norm.weight", h);
    add_q8(&mut tensors, "blk.0.attn_q.weight", h, nh * hd, 3);
    add_q8(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd, 4);
    add_q8(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd, 5);
    add_q8(&mut tensors, "blk.0.attn_output.weight", nh * hd, h, 6);
    add_v(&mut tensors, "blk.0.ffn_norm.weight", h);
    add_q8(&mut tensors, "blk.0.ffn_gate.weight", h, dense_inter, 7);
    add_q8(&mut tensors, "blk.0.ffn_up.weight", h, dense_inter, 8);
    add_q8(&mut tensors, "blk.0.ffn_down.weight", dense_inter, h, 9);

    for (name, dims, gty, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), *gty, bytes);
    }

    let path =
        std::env::temp_dir().join(format!("dubu_engine_npu_spec_{}.gguf", std::process::id()));
    w.write_to(&path).unwrap();

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            ..LoadOptions::default()
        },
        max_context_len: 64,
        kv_dtype: KvDType::F16,
        max_batch: 32,
        npu_offload: NpuOffloadConfig {
            mode: NpuMode::Hybrid,
            draft_tokens: 3,
            prefill_min_batch: 16,
            ..NpuOffloadConfig::default()
        },
        ..EngineConfig::default()
    };
    let mut engine = Engine::load(dev, &path, cfg).unwrap();
    let _ = std::fs::remove_file(&path);

    // Prompt with repeated 3-grams and >= 16 tokens to exercise both speculative verify & prefill offload.
    let prompt = vec![0, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5];

    let (base_toks, _) = engine
        .generate_tokens_isolated(
            &prompt,
            &GenerateParams {
                max_tokens: 6,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();

    let (spec_toks, spec_stats) = engine
        .generate_tokens_isolated(
            &prompt,
            &GenerateParams {
                max_tokens: 6,
                temperature: 0.0,
                speculative: SpeculativeConfig {
                    strategy: DraftStrategyKind::Ngram,
                    ..SpeculativeConfig::default()
                },
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(
        spec_toks, base_toks,
        "multi-token speculative verification must stay identical to greedy decode"
    );

    let ref_hybrid = Arc::new(NpuSession::with_reference_executor(NpuOffloadConfig {
        mode: NpuMode::Hybrid,
        draft_tokens: 3,
        prefill_min_batch: 16,
        ..NpuOffloadConfig::default()
    }));
    engine.set_npu_session(ref_hybrid);
    let (hybrid_toks, hybrid_stats) = engine
        .generate_tokens_isolated(
            &prompt,
            &GenerateParams {
                max_tokens: 6,
                temperature: 0.0,
                speculative: SpeculativeConfig {
                    strategy: DraftStrategyKind::Ngram,
                    ..SpeculativeConfig::default()
                },
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(hybrid_toks, base_toks);
    // Tiny 32x32 synthetic matmuls are below the calibrated handoff crossover in Hybrid mode.
    assert_eq!(hybrid_stats.npu.as_ref().unwrap().gemm_ops_offloaded, 0);

    let ref_prefill = Arc::new(NpuSession::with_reference_executor(NpuOffloadConfig {
        mode: NpuMode::Prefill,
        draft_tokens: 3,
        prefill_min_batch: 16,
        ..NpuOffloadConfig::default()
    }));
    engine.set_npu_session(ref_prefill);
    let (npu_toks, npu_stats) = engine
        .generate_tokens_isolated(
            &prompt,
            &GenerateParams {
                max_tokens: 6,
                temperature: 0.0,
                speculative: SpeculativeConfig {
                    strategy: DraftStrategyKind::Ngram,
                    ..SpeculativeConfig::default()
                },
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(
        npu_toks, base_toks,
        "reference NPU prefill offload must match GPU greedy decode"
    );
    let npu_info = npu_stats.npu.expect("npu stats populated");
    assert!(npu_info.gemm_ops_offloaded > 0);
    let _ = spec_stats;
}

#[test]
fn kv_dtype_serde_accepts_canonical_names_only() {
    for (json, expected) in [
        ("\"f16\"", KvDType::F16),
        ("\"q8\"", KvDType::Q8),
        ("\"q4\"", KvDType::Q4),
        ("\"k4v3\"", KvDType::K4V3),
        ("\"k4v2\"", KvDType::K4V2),
    ] {
        let parsed: KvDType = serde_json::from_str(json).unwrap();
        assert_eq!(parsed, expected, "json={json}");
        assert_eq!(serde_json::to_string(&parsed).unwrap(), json);
    }
    for legacy in [
        "\"fp16\"",
        "\"Q8_0\"",
        "\"q8_0\"",
        "\"Q4H\"",
        "\"q4_h\"",
        "\"K4V3H\"",
        "\"K4V2H\"",
    ] {
        assert!(
            serde_json::from_str::<KvDType>(legacy).is_err(),
            "legacy alias {legacy} must be rejected"
        );
    }
}
