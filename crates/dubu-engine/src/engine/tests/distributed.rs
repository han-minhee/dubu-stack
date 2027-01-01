use super::single_node::*;
use super::*;
use dubu_core::gguf::{GgmlType, GgufValue, GgufWriter};
use dubu_dist::dist::{CommBackend, ParallelMode};
use dubu_kernels::kernels::BackendPreference;
use dubu_kv::kv::KvDType;
use dubu_models::models::LoadOptions;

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

    let mut world =
        dubu_dist::dist::inproc::create_inproc_world(2, dubu_dist::dist::WireDType::F32);
    let c0: Arc<dyn CommBackend> = world.remove(0);
    let c1: Arc<dyn CommBackend> = world.remove(0);
    let make_cfg = || EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            ..LoadOptions::default()
        },
        max_context_len: 128,
        kv_dtype: KvDType::Q4,
        max_batch: 16,
        ..EngineConfig::default()
    };
    let path_w = path.clone();
    let worker_handle = std::thread::spawn(move || {
        let dev1 = Device::init(BackendPreference::Auto).unwrap();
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

    let dev0 = Device::init(BackendPreference::Auto).unwrap();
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
                speculative: SpeculativeConfig {
                    strategy: DraftStrategyKind::Ngram,
                    k: 4,
                    expert_budget: None,
                    adaptive_k: false,
                    suffix_batcher: false,
                },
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
                raw.extend_from_slice(&dubu_core::core::quant::quantize_q8_0_row(&row).unwrap());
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

    let mut world =
        dubu_dist::dist::inproc::create_inproc_world(2, dubu_dist::dist::WireDType::F32);
    let c0: Arc<dyn CommBackend> = world.remove(0);
    let c1: Arc<dyn CommBackend> = world.remove(0);
    let make_cfg = || EngineConfig {
        load_options: LoadOptions {
            repack_soa: true,
            ..LoadOptions::default()
        },
        max_context_len: 64,
        kv_dtype: KvDType::Q8,
        max_batch: 16,
        ..EngineConfig::default()
    };
    let dev0 = Device::init(BackendPreference::Auto).unwrap();
    let dev1 = Device::init(BackendPreference::Auto).unwrap();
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
                speculative: SpeculativeConfig {
                    strategy: DraftStrategyKind::Mtp,
                    k: 2,
                    expert_budget: None,
                    adaptive_k: false,
                    suffix_batcher: false,
                },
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
            ..LoadOptions::default()
        },
        max_context_len: 64,
        kv_dtype: KvDType::F16,
        max_batch: 16,
        ..EngineConfig::default()
    };

    let ref_dev = Device::init(BackendPreference::Auto).unwrap();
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
        let mut world =
            dubu_dist::dist::inproc::create_inproc_world(2, dubu_dist::dist::WireDType::F32);
        let c0: Arc<dyn CommBackend> = world.remove(0);
        let c1: Arc<dyn CommBackend> = world.remove(0);
        let dev0 = Device::init(BackendPreference::Auto).unwrap();
        let dev1 = Device::init(BackendPreference::Auto).unwrap();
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
