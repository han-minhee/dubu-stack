use super::*;
use dubu_gguf::{GgmlType, GgufValue, GgufWriter};
use dubu_kernels::BackendPreference;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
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

    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            use_cache: false,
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
                speculative_ngram: false,
                speculative_mtp: false,
                speculative_self_draft: false,
                speculative_draft_k: 0,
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
                speculative_ngram: false,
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
                speculative_ngram: true,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(spec_toks, base_toks);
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

    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            use_cache: false,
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
                speculative_ngram: true,
                speculative_draft_k: 2,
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
                    speculative_mtp: true,
                    speculative_draft_k: k,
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

    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            use_cache: false,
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
fn engine_inproc_tp2_speculative_and_prefix_parity() {
    let h = 64usize;
    let vocab = 32usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 128usize;
    let dense_inter = 32usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "minimax-m3");
    w.add_u32("minimax-m3.block_count", 1);
    w.add_u32("minimax-m3.embedding_length", h as u32);
    w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    w.add_u32("minimax-m3.leading_dense_block_count", 1);
    w.add_u32("minimax-m3.attention.head_count", nh as u32);
    w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    w.add_u32("minimax-m3.attention.key_length", hd as u32);
    w.add_u32("minimax-m3.rope.dimension_count", 64);
    w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);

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

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                 name: &str,
                 cols: usize,
                 rows: usize,
                 seed: usize| {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 3 + seed * 7) % 19) as f32 - 9.0) * 0.025)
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
        "dubu_engine_tp2_spec_prefix_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();

    let mut world = dubu_dist::inproc::create_inproc_world(2, dubu_dist::WireDType::F32);
    let c0: Arc<dyn CommBackend> = world.remove(0);
    let c1: Arc<dyn CommBackend> = world.remove(0);
    let make_cfg = || EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            use_cache: false,
            ..LoadOptions::default()
        },
        max_context_len: 128,
        kv_dtype: KvDType::Q4,
        max_batch: 16,
        ..EngineConfig::default()
    };
    let path_w = path.clone();
    let worker_handle = std::thread::spawn(move || {
        let dev1 = UmaDevice::init(BackendPreference::Auto).unwrap();
        let eng1 = Engine::load_with_comm(
            dev1,
            &path_w,
            make_cfg(),
            Some(c1),
            ParallelMode::TensorParallel,
            None,
        )
        .unwrap();
        eng1.run_worker_loop().unwrap();
    });

    let dev0 = UmaDevice::init(BackendPreference::Auto).unwrap();
    let eng0 = Engine::load_with_comm(
        dev0,
        &path,
        make_cfg(),
        Some(c0),
        ParallelMode::TensorParallel,
        None,
    )
    .unwrap();

    // Prompt length >= KV block_size (16+) with repeated 4-gram pattern to trigger both
    // cross-request prefix reuse and PLD++ speculative decoding across TP=2 ranks.
    let mut prompt: Vec<u32> = (1..=20).map(|i| (i % 8) + 1).collect();
    prompt.extend_from_slice(&[1, 2, 3, 4]);

    let (base_toks, base_st) = eng0
        .generate_tokens_isolated(
            &prompt,
            &GenerateParams {
                max_tokens: 12,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(base_st.prefix_reused_tokens, 0);

    let (spec_toks, _spec_st) = eng0
        .generate_tokens(
            &prompt,
            &GenerateParams {
                max_tokens: 12,
                temperature: 0.0,
                speculative_ngram: true,
                speculative_draft_k: 4,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(spec_toks, base_toks, "TP=2 PLD++ greedy mismatch");

    let (cached_toks, cached_st) = eng0
        .generate_tokens(
            &prompt,
            &GenerateParams {
                max_tokens: 12,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert!(
        cached_st.prefix_reused_tokens > 0,
        "expected TP=2 prefix cache reuse > 0, got {}",
        cached_st.prefix_reused_tokens
    );
    assert_eq!(cached_toks, base_toks, "TP=2 prefix-cached greedy mismatch");

    eng0.shutdown_workers().unwrap();
    worker_handle.join().unwrap();
    let _ = std::fs::remove_file(&path);
}

#[test]
fn engine_inproc_tp2_hy4_flash_mtp_parity() {
    let h = 64usize;
    let vocab = 32usize;
    let nh = 4usize;
    let q_lora = 32usize;
    let kv_lora = 32usize;
    let rdim = 32usize;
    let abs_dim = kv_lora + rdim;
    let key_mla = 48usize;
    let qk_nope = key_mla - rdim;
    let v_mla = 16usize;
    let hc = 2usize;
    let dense_inter = 32usize;
    let latent = 32usize;
    let d_ff_exp = 64usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let shexp_inter = 32usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "hy_v4_flash");
    w.add_u32("hy_v4_flash.block_count", 2);
    w.add_u32("hy_v4_flash.context_length", 128);
    w.add_u32("hy_v4_flash.embedding_length", h as u32);
    w.add_u32("hy_v4_flash.feed_forward_length", dense_inter as u32);
    w.add_u32("hy_v4_flash.leading_dense_block_count", 1);
    w.add_kv(
        "hy_v4_flash.attention.head_count",
        GgufValue::Array(vec![GgufValue::U32(nh as u32), GgufValue::U32(nh as u32)]),
    );
    w.add_u32("hy_v4_flash.attention.head_count_kv", 1);
    w.add_u32("hy_v4_flash.attention.q_lora_rank", q_lora as u32);
    w.add_u32("hy_v4_flash.attention.kv_lora_rank", kv_lora as u32);
    w.add_u32("hy_v4_flash.attention.key_length", abs_dim as u32);
    w.add_u32("hy_v4_flash.attention.value_length", kv_lora as u32);
    w.add_u32("hy_v4_flash.attention.key_length_mla", key_mla as u32);
    w.add_u32("hy_v4_flash.attention.value_length_mla", v_mla as u32);
    w.add_u32("hy_v4_flash.rope.dimension_count", rdim as u32);
    w.add_f32("hy_v4_flash.rope.freq_base", 1_000_000.0);
    w.add_f32("hy_v4_flash.rope.freq_base_swa", 10_000.0);
    w.add_f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("hy_v4_flash.attention.sliding_window", 16);
    w.add_kv(
        "hy_v4_flash.attention.sliding_window_pattern",
        GgufValue::Array(vec![GgufValue::Bool(false), GgufValue::Bool(false)]),
    );
    w.add_u32("hy_v4_flash.attention.indexer.head_count", 2);
    w.add_u32("hy_v4_flash.attention.indexer.key_length", 48);
    w.add_u32("hy_v4_flash.attention.indexer.top_k", 4);
    w.add_u32("hy_v4_flash.attention.indexer.kpool", 4);
    w.add_kv(
        "hy_v4_flash.attention.indexer.kpool_select_tail",
        GgufValue::Bool(true),
    );
    w.add_kv(
        "hy_v4_flash.attention.indexer.types",
        GgufValue::Array(vec![GgufValue::Bool(false), GgufValue::Bool(false)]),
    );
    w.add_u32("hy_v4_flash.hyper_connection.count", hc as u32);
    w.add_f32("hy_v4_flash.hyper_connection.epsilon", 1e-6);
    w.add_f32("hy_v4_flash.hyper_connection.magnitude", 2.0);
    w.add_u32("hy_v4_flash.expert_count", n_exp as u32);
    w.add_u32("hy_v4_flash.expert_used_count", k_used as u32);
    w.add_u32("hy_v4_flash.expert_feed_forward_length", d_ff_exp as u32);
    w.add_u32("hy_v4_flash.expert_latent_length", latent as u32);
    w.add_u32("hy_v4_flash.expert_shared_count", 1);
    w.add_u32(
        "hy_v4_flash.expert_shared_feed_forward_length",
        shexp_inter as u32,
    );
    w.add_f32("hy_v4_flash.expert_weights_scale", 2.0);
    w.add_kv("hy_v4_flash.expert_weights_norm", GgufValue::Bool(true));
    w.add_u32("hy_v4_flash.expert_gating_func", 2);
    w.add_f32("hy_v4_flash.swiglu_clamp_exp", 0.5);
    w.add_kv("hy_v4_flash.ple.layers", GgufValue::Array(Vec::new()));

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

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut q8_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_d =
        |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, dims: Vec<usize>, seed: usize| {
            let elems: usize = dims.iter().product();
            let data: Vec<f32> = (0..elems)
                .map(|i| (((i * 5 + seed * 11) % 23) as f32 - 11.0) * 0.025)
                .collect();
            ts.push((name.to_owned(), dims, f32_bytes(&data)));
        };
    let add_3d_q8 = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                     name: &str,
                     cols: usize,
                     rows: usize,
                     slices: usize,
                     seed: usize| {
        let mut raw = Vec::new();
        for s_i in 0..slices {
            for r_i in 0..rows {
                let row: Vec<f32> = (0..cols)
                    .map(|c_i| {
                        ((((s_i * rows + r_i) * cols + c_i) * 5 + seed * 11) % 23) as f32 - 11.0
                    })
                    .map(|v| v * 0.025)
                    .collect();
                raw.extend_from_slice(&dubu_core::quant::quantize_q8_0_row(&row).unwrap());
            }
        }
        ts.push((name.to_owned(), vec![cols, rows, slices], raw));
    };
    let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };

    add_d(&mut tensors, "token_embd.weight", vec![h, vocab], 1);
    add_d(&mut tensors, "output.weight", vec![h, vocab], 2);
    add_v(&mut tensors, "output_norm.weight", h);
    add_d(&mut tensors, "output_hc_fn.weight", vec![hc * h, hc], 3);
    add_d(&mut tensors, "output_hc_base.weight", vec![hc], 4);
    add_v(&mut tensors, "output_hc_scale.weight", 1);

    for l in 0..2usize {
        let pfx = format!("blk.{l}");
        let is_nextn = l == 1;
        let s = 10 + l * 30;
        if !is_nextn {
            add_d(
                &mut tensors,
                &format!("{pfx}.hc_attn_fn.weight"),
                vec![hc * h, 2 * hc],
                s,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.hc_attn_base.weight"),
                vec![2 * hc],
                s + 1,
            );
            add_v(&mut tensors, &format!("{pfx}.hc_attn_scale.weight"), 2);
            add_d(
                &mut tensors,
                &format!("{pfx}.hc_ffn_fn.weight"),
                vec![hc * h, 2 * hc],
                s + 2,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.hc_ffn_base.weight"),
                vec![2 * hc],
                s + 3,
            );
            add_v(&mut tensors, &format!("{pfx}.hc_ffn_scale.weight"), 2);
        } else {
            add_v(&mut tensors, &format!("{pfx}.nextn.enorm.weight"), h);
            add_v(&mut tensors, &format!("{pfx}.nextn.hnorm.weight"), h);
            add_d(
                &mut tensors,
                &format!("{pfx}.nextn.eh_proj.weight"),
                vec![2 * h, h],
                s + 4,
            );
            add_v(
                &mut tensors,
                &format!("{pfx}.nextn.shared_head_norm.weight"),
                h,
            );
        }
        add_v(&mut tensors, &format!("{pfx}.attn_norm.weight"), h);
        add_d(
            &mut tensors,
            &format!("{pfx}.attn_sinks.weight"),
            vec![nh],
            s + 5,
        );
        add_d(
            &mut tensors,
            &format!("{pfx}.attn_q_a.weight"),
            vec![h, q_lora],
            s + 6,
        );
        add_v(&mut tensors, &format!("{pfx}.attn_q_a_norm.weight"), q_lora);
        add_d(
            &mut tensors,
            &format!("{pfx}.attn_q_b.weight"),
            vec![q_lora, nh * key_mla],
            s + 7,
        );
        add_d(
            &mut tensors,
            &format!("{pfx}.attn_kv_a_mqa.weight"),
            vec![h, abs_dim],
            s + 8,
        );
        add_v(
            &mut tensors,
            &format!("{pfx}.attn_kv_a_norm.weight"),
            kv_lora,
        );
        add_d(
            &mut tensors,
            &format!("{pfx}.attn_k_b.weight"),
            vec![qk_nope, kv_lora, nh],
            s + 9,
        );
        add_d(
            &mut tensors,
            &format!("{pfx}.attn_v_b.weight"),
            vec![kv_lora, v_mla, nh],
            s + 10,
        );
        add_d(
            &mut tensors,
            &format!("{pfx}.attn_output.weight"),
            vec![nh * v_mla, h],
            s + 11,
        );
        add_d(
            &mut tensors,
            &format!("{pfx}.attn_gate.weight"),
            vec![h, nh * v_mla],
            s + 12,
        );
        add_v(
            &mut tensors,
            &format!("{pfx}.post_attention_norm.weight"),
            h,
        );
        if is_nextn {
            let idx_h = 2usize;
            let idx_d = 48usize;
            let kpool = 4usize;
            add_d(
                &mut tensors,
                &format!("{pfx}.indexer.attn_k.weight"),
                vec![h, idx_d],
                s + 26,
            );
            add_v(&mut tensors, &format!("{pfx}.indexer.k_norm.weight"), idx_d);
            add_d(
                &mut tensors,
                &format!("{pfx}.indexer_compressor_value.weight"),
                vec![idx_d, idx_d],
                s + 27,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.indexer_compressor_gate.weight"),
                vec![idx_d, idx_d],
                s + 28,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.indexer_compressor_ape.weight"),
                vec![kpool * idx_d],
                s + 29,
            );
            add_v(
                &mut tensors,
                &format!("{pfx}.indexer_compressor_norm.weight"),
                idx_d,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.indexer.attn_q_b.weight"),
                vec![q_lora, idx_h * idx_d],
                s + 30,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.indexer.proj.weight"),
                vec![h, idx_h],
                s + 31,
            );
        }
        add_v(&mut tensors, &format!("{pfx}.ffn_norm.weight"), h);
        add_v(&mut tensors, &format!("{pfx}.post_ffw_norm.weight"), h);
        if !is_nextn {
            add_d(
                &mut tensors,
                &format!("{pfx}.ffn_gate.weight"),
                vec![h, dense_inter],
                s + 13,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.ffn_up.weight"),
                vec![h, dense_inter],
                s + 14,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.ffn_down.weight"),
                vec![dense_inter, h],
                s + 15,
            );
        } else {
            add_d(
                &mut tensors,
                &format!("{pfx}.ffn_gate_inp.weight"),
                vec![h, n_exp],
                s + 16,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.exp_probs_b.bias"),
                vec![n_exp],
                s + 17,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.ffn_routed_down.weight"),
                vec![h, latent],
                s + 18,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.ffn_routed_up.weight"),
                vec![latent, h],
                s + 19,
            );
            add_3d_q8(
                &mut q8_tensors,
                &format!("{pfx}.ffn_gate_exps.weight"),
                latent,
                d_ff_exp,
                n_exp,
                s + 20,
            );
            add_3d_q8(
                &mut q8_tensors,
                &format!("{pfx}.ffn_up_exps.weight"),
                latent,
                d_ff_exp,
                n_exp,
                s + 21,
            );
            add_3d_q8(
                &mut q8_tensors,
                &format!("{pfx}.ffn_down_exps.weight"),
                d_ff_exp,
                latent,
                n_exp,
                s + 22,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.ffn_gate_shexp.weight"),
                vec![h, shexp_inter],
                s + 23,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.ffn_up_shexp.weight"),
                vec![h, shexp_inter],
                s + 24,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.ffn_down_shexp.weight"),
                vec![shexp_inter, h],
                s + 25,
            );
        }
    }
    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }
    for (name, dims, bytes) in &q8_tensors {
        w.add_tensor(name, dims.clone(), GgmlType::Q8_0, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_tp2_hy4_mtp_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();

    let mut world = dubu_dist::inproc::create_inproc_world(2, dubu_dist::WireDType::F32);
    let c0: Arc<dyn CommBackend> = world.remove(0);
    let c1: Arc<dyn CommBackend> = world.remove(0);
    let make_cfg = || EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            use_cache: false,
            ..LoadOptions::default()
        },
        max_context_len: 64,
        kv_dtype: KvDType::Q8,
        max_batch: 16,
        ..EngineConfig::default()
    };
    let dev0 = UmaDevice::init(BackendPreference::Auto).unwrap();
    let dev1 = UmaDevice::init(BackendPreference::Auto).unwrap();
    let path_w = path.clone();
    let worker_handle = std::thread::spawn(move || {
        let eng1 = Engine::load_with_comm(
            dev1,
            &path_w,
            make_cfg(),
            Some(c1),
            ParallelMode::TensorParallel,
            None,
        )
        .unwrap();
        assert!(
            eng1.generate_tokens(&[1u32], &GenerateParams::default(), None)
                .is_err(),
            "rank > 0 coordinator call must be rejected"
        );
        eng1.run_worker_loop().unwrap();
    });

    let eng0 = Engine::load_with_comm(
        dev0,
        &path,
        make_cfg(),
        Some(c0),
        ParallelMode::TensorParallel,
        None,
    )
    .unwrap();

    let prompt = vec![1u32, 2, 3, 4, 5, 6];
    let (base_toks, _) = eng0
        .generate_tokens_isolated(
            &prompt,
            &GenerateParams {
                max_tokens: 8,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    let (mtp_toks, mtp_st) = eng0
        .generate_tokens(
            &prompt,
            &GenerateParams {
                max_tokens: 8,
                temperature: 0.0,
                speculative_mtp: true,
                speculative_draft_k: 2,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(mtp_toks, base_toks, "TP=2 HY4-Flash MTP greedy mismatch");
    assert!(mtp_st.draft_proposed_tokens > 0);

    let oob_err = eng0
        .generate_tokens_isolated(&[999_999u32], &GenerateParams::default(), None)
        .unwrap_err()
        .to_string();
    assert!(
        oob_err.contains("out of vocab bounds"),
        "unexpected error for OOB token: {oob_err}"
    );

    let too_long = vec![1u32; eng0.max_context_len() + 1];
    let ctx_err = eng0
        .generate_tokens_isolated(&too_long, &GenerateParams::default(), None)
        .unwrap_err()
        .to_string();
    assert!(
        ctx_err.contains("exceeds max context length"),
        "unexpected error for oversized prompt: {ctx_err}"
    );

    eng0.shutdown_workers().unwrap();
    worker_handle.join().unwrap();
    let _ = std::fs::remove_file(&path);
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

    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            use_cache: false,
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
            raw.extend_from_slice(&dubu_core::quantize_q8_0_row(&row_vals).unwrap());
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

    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            use_cache: false,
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
                speculative_ngram: false,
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
                speculative_ngram: true,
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
                speculative_ngram: true,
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
                speculative_ngram: true,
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
fn engine_inproc_standard_tp2_and_pp2_batch_parity() {
    let h = 32usize;
    let vocab = 32usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 8usize;
    let inter = 64usize;
    let n_layers = 2usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "qwen3");
    w.add_u32("qwen3.block_count", n_layers as u32);
    w.add_u32("qwen3.embedding_length", h as u32);
    w.add_u32("qwen3.feed_forward_length", inter as u32);
    w.add_u32("qwen3.attention.head_count", nh as u32);
    w.add_u32("qwen3.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen3.attention.key_length", hd as u32);
    w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("qwen3.rope.freq_base", 1_000_000.0);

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

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                 name: &str,
                 cols: usize,
                 rows: usize,
                 seed: usize| {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 3 + seed * 7) % 19) as f32 - 9.0) * 0.03)
            .collect();
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
    };
    let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };
    add_m(&mut tensors, "token_embd.weight", h, vocab, 1);
    add_m(&mut tensors, "output.weight", h, vocab, 2);
    add_v(&mut tensors, "output_norm.weight", h);
    for l in 0..n_layers {
        let s = 10 * l + 3;
        add_v(&mut tensors, &format!("blk.{l}.attn_norm.weight"), h);
        add_m(
            &mut tensors,
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            s,
        );
        add_m(
            &mut tensors,
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            s + 1,
        );
        add_m(
            &mut tensors,
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            s + 2,
        );
        add_v(&mut tensors, &format!("blk.{l}.attn_q_norm.weight"), hd);
        add_v(&mut tensors, &format!("blk.{l}.attn_k_norm.weight"), hd);
        add_m(
            &mut tensors,
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            s + 3,
        );
        add_v(&mut tensors, &format!("blk.{l}.ffn_norm.weight"), h);
        add_m(
            &mut tensors,
            &format!("blk.{l}.ffn_gate.weight"),
            h,
            inter,
            s + 4,
        );
        add_m(
            &mut tensors,
            &format!("blk.{l}.ffn_up.weight"),
            h,
            inter,
            s + 5,
        );
        add_m(
            &mut tensors,
            &format!("blk.{l}.ffn_down.weight"),
            inter,
            h,
            s + 6,
        );
    }
    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_std_tp2_pp2_batch_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();

    let make_cfg = || EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            use_cache: false,
            ..LoadOptions::default()
        },
        max_context_len: 64,
        kv_dtype: KvDType::F16,
        max_batch: 16,
        ..EngineConfig::default()
    };

    let ref_dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let ref_eng = Engine::load(ref_dev, &path, make_cfg()).unwrap();
    let prompts = vec![
        vec![1u32, 2, 3],
        vec![4u32, 5, 6, 7],
        vec![8u32, 9],
        vec![10u32, 11, 12, 13, 14],
    ];
    let (expected_batch, _) = ref_eng.generate_batch_greedy(&prompts, 8).unwrap();
    assert_eq!(ref_eng.kv_used_blocks(), 0);

    for mode in [ParallelMode::TensorParallel, ParallelMode::PipelineParallel] {
        let mut world = dubu_dist::inproc::create_inproc_world(2, dubu_dist::WireDType::F32);
        let c0: Arc<dyn CommBackend> = world.remove(0);
        let c1: Arc<dyn CommBackend> = world.remove(0);
        let dev0 = UmaDevice::init(BackendPreference::Auto).unwrap();
        let dev1 = UmaDevice::init(BackendPreference::Auto).unwrap();
        let path_w = path.clone();
        let mut cfg0 = make_cfg();
        cfg0.max_batch = 4;
        let mut cfg1 = make_cfg();
        cfg1.max_batch = 8;
        let worker_handle = std::thread::spawn(move || {
            let eng1 = Engine::load_with_comm(dev1, &path_w, cfg1, Some(c1), mode, None).unwrap();
            eng1.run_worker_loop().unwrap();
        });
        let eng0 = Engine::load_with_comm(dev0, &path, cfg0, Some(c0), mode, None).unwrap();
        let (batched, bst) = eng0.generate_batch_greedy(&prompts, 8).unwrap();
        assert_eq!(bst.slots, 4);
        assert_eq!(
            batched, expected_batch,
            "mode {mode:?} B=4 batch decode mismatch"
        );
        assert_eq!(eng0.kv_used_blocks(), 0);
        eng0.shutdown_workers().unwrap();
        worker_handle.join().unwrap();
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn kv_dtype_serde_accepts_canonical_and_legacy_aliases() {
    for (json, expected) in [
        ("\"F16\"", KvDType::F16),
        ("\"f16\"", KvDType::F16),
        ("\"Q8\"", KvDType::Q8),
        ("\"q8\"", KvDType::Q8),
        ("\"Q8_0\"", KvDType::Q8),
        ("\"q8_0\"", KvDType::Q8),
        ("\"Q4\"", KvDType::Q4),
        ("\"q4\"", KvDType::Q4),
        ("\"Q4H\"", KvDType::Q4),
        ("\"q4_h\"", KvDType::Q4),
        ("\"K4V3\"", KvDType::K4V3),
        ("\"k4v3\"", KvDType::K4V3),
        ("\"K4V3H\"", KvDType::K4V3),
        ("\"K4V2\"", KvDType::K4V2),
        ("\"k4v2\"", KvDType::K4V2),
        ("\"K4V2H\"", KvDType::K4V2),
    ] {
        let parsed: KvDType = serde_json::from_str(json).unwrap();
        assert_eq!(parsed, expected, "json={json}");
    }
}
