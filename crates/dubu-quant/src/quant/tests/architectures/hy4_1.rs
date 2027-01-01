use super::super::super::*;
use super::super::GUARD_TEST_LOCK;
use dubu_core::core::DType;
use serde_json::Value;
use std::fs::File;
use std::io::Write;
use std::path::Path;

#[test]
fn hy4_1_flash_hf_int4_quantize_tp1_tp2_and_engram_sidecar() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::core::ShardFile;

    let h = 64usize;
    let vocab = 64usize;
    let n_layers = 2usize;
    let sparse_nh = 4usize;
    let swa_nh = 8usize;
    let hc = 4usize;
    let q_lora = 32usize;
    let kv_lora = 128usize; // divisible by 128 for INT4 group scale and 32 for Q8_0
    let qk_nope = 64usize; // divisible by 32 for Q8_0 attn_k_b
    let rope_dim = 32usize;
    let v_mla = 64usize;
    let idx_h = 2usize;
    let idx_d = 64usize;
    let kpool = 4usize;
    let dense_inter = 64usize;
    let latent = 128usize;
    let d_ff_exp = 128usize;
    let n_exp = 2usize;
    let k_used = 1usize;
    let shexp_inter = 64usize;
    let eg_ngram = 3usize;
    let eg_heads = 2usize;
    let eg_cols = (eg_ngram - 1) * eg_heads; // 4
    let eg_dim = 32usize; // divisible by 32 -> Q8_0 engram.dubu
    let eg_rows = 16usize;

    let make_bf16 = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect()
    };
    let make_f32 =
        |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|&v| v.to_le_bytes()).collect() };
    // 0x38 in F8_E4M3 is +1.0 (sign=0, exp=7, mant=0).
    let make_fp8_const = |r: usize, c: usize, code: u8, scale: f32| -> (Vec<u8>, Vec<u8>) {
        let sr = r.div_ceil(128);
        let sc = c.div_ceil(128);
        (vec![code; r * c], make_bf16(&vec![scale; sr * sc]))
    };
    // Pack symmetric uint4 nibbles (n - 8) into little-endian I32 (8 nibbles per I32).
    let pack_int4 = |r: usize,
                     c: usize,
                     nibble_fn: &dyn Fn(usize, usize) -> u8,
                     scale: f32|
     -> (Vec<u8>, Vec<u8>) {
        assert!(c.is_multiple_of(8));
        let packed_c = c / 8;
        let mut p_bytes = Vec::with_capacity(r * packed_c * 4);
        for row in 0..r {
            for pc in 0..packed_c {
                let mut word = 0u32;
                for lane in 0..8 {
                    let nib = nibble_fn(row, pc * 8 + lane) & 0x0f;
                    word |= (nib as u32) << (lane * 4);
                }
                p_bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
        let s_cols = c.div_ceil(128);
        let s_bytes = make_bf16(&vec![scale; r * s_cols]);
        (p_bytes, s_bytes)
    };
    let write_safetensors = |path: &Path, items: &[(String, &'static str, Vec<usize>, Vec<u8>)]| {
        let mut off = 0usize;
        let mut hdr = serde_json::Map::new();
        for (name, dtype, shape, data) in items {
            let end = off + data.len();
            hdr.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [off, end],
                }),
            );
            off = end;
        }
        let hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(&hdr_bytes).unwrap();
        for (_, _, _, data) in items {
            f.write_all(data).unwrap();
        }
    };

    let build_hf_dir = |dir: &Path, use_int4_experts: bool| {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: String, dt: &'static str, shape: Vec<usize>, data: Vec<u8>| {
            tensors.push((name, dt, shape, data));
        };

        // Ignored multimodal + drafter tensors
        push(
            "vit.blocks.0.attn.qkv.weight".into(),
            "BF16",
            vec![4, 4],
            make_bf16(&[0.1; 16]),
        );
        push(
            "model.dfly_layers.0.norm.weight".into(),
            "BF16",
            vec![4],
            make_bf16(&[1.0; 4]),
        );

        push(
            "model.embed_tokens.weight".into(),
            "BF16",
            vec![vocab, h],
            make_bf16(&vec![0.05; vocab * h]),
        );
        push(
            "lm_head.weight".into(),
            "BF16",
            vec![vocab, h],
            make_bf16(&vec![0.05; vocab * h]),
        );
        push(
            "model.norm.weight".into(),
            "BF16",
            vec![h],
            make_bf16(&vec![1.25; h]),
        );
        push(
            "model.hc_head.hc_head_fn".into(),
            "F32",
            vec![hc * h, hc],
            make_f32(&vec![0.02; hc * h * hc]),
        );
        push(
            "model.hc_head.hc_head_base".into(),
            "F32",
            vec![hc],
            make_f32(&vec![0.1; hc]),
        );
        push(
            "model.hc_head.hc_head_scale".into(),
            "F32",
            vec![1],
            make_f32(&[0.5]),
        );

        for l in 0..n_layers {
            let lp = format!("model.layers.{l}");
            let nh = if l == 0 { sparse_nh } else { swa_nh };
            for sub in ["hc_attn_layer.hc_pre", "hc_mlp_layer.hc_pre"] {
                push(
                    format!("{lp}.{sub}.hc_fn"),
                    "F32",
                    vec![hc * h, 2 * hc],
                    make_f32(&vec![0.01; hc * h * 2 * hc]),
                );
                push(
                    format!("{lp}.{sub}.hc_base"),
                    "F32",
                    vec![2 * hc],
                    make_f32(&vec![0.1; 2 * hc]),
                );
                push(
                    format!("{lp}.{sub}.hc_scale"),
                    "F32",
                    vec![2],
                    make_f32(&[0.5, 0.5]),
                );
            }
            // Norm centered at 1.5 to verify NO Gemma +1.0 offset is applied.
            push(
                format!("{lp}.input_layernorm.weight"),
                "BF16",
                vec![h],
                make_bf16(&vec![1.5; h]),
            );
            push(
                format!("{lp}.post_attention_layernorm.weight"),
                "BF16",
                vec![h],
                make_bf16(&vec![1.5; h]),
            );
            push(
                format!("{lp}.self_attn.learnable_sink_param"),
                "F32",
                vec![nh],
                make_f32(&vec![0.2; nh]),
            );
            push(
                format!("{lp}.self_attn.q_a_layernorm.weight"),
                "BF16",
                vec![q_lora],
                make_bf16(&vec![1.0; q_lora]),
            );
            push(
                format!("{lp}.self_attn.kv_a_layernorm.weight"),
                "BF16",
                vec![kv_lora],
                make_bf16(&vec![0.5; kv_lora]),
            );
            push(
                format!("{lp}.self_attn.post_proj_norm.weight"),
                "BF16",
                vec![h],
                make_bf16(&vec![1.0; h]),
            );

            if l == 0 {
                // Layer 0 uses BF16 attention + distinct kv_b_proj to test transpose vs non-transpose.
                push(
                    format!("{lp}.self_attn.q_a_proj.weight"),
                    "BF16",
                    vec![q_lora, h],
                    make_bf16(&vec![0.02; q_lora * h]),
                );
                push(
                    format!("{lp}.self_attn.q_b_proj.weight"),
                    "BF16",
                    vec![nh * (qk_nope + rope_dim), q_lora],
                    make_bf16(&vec![0.02; nh * (qk_nope + rope_dim) * q_lora]),
                );
                push(
                    format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
                    "BF16",
                    vec![kv_lora + rope_dim, h],
                    make_bf16(&vec![0.02; (kv_lora + rope_dim) * h]),
                );
                push(
                    format!("{lp}.self_attn.o_proj.weight"),
                    "BF16",
                    vec![h, nh * v_mla],
                    make_bf16(&vec![0.02; h * nh * v_mla]),
                );
                push(
                    format!("{lp}.self_attn.linear_gate.weight"),
                    "BF16",
                    vec![nh * v_mla, h],
                    make_bf16(&vec![0.02; nh * v_mla * h]),
                );
                let mut kvb = vec![0.0f32; nh * (qk_nope + v_mla) * kv_lora];
                for hd in 0..nh {
                    for j in 0..qk_nope {
                        for k in 0..kv_lora {
                            kvb[(hd * (qk_nope + v_mla) + j) * kv_lora + k] =
                                if j == 1 && k == 2 { 0.5 } else { 0.0 };
                        }
                    }
                    for j in 0..v_mla {
                        for k in 0..kv_lora {
                            kvb[(hd * (qk_nope + v_mla) + qk_nope + j) * kv_lora + k] =
                                if j == 3 && k == 4 { 0.25 } else { 0.0 };
                        }
                    }
                }
                push(
                    format!("{lp}.self_attn.kv_b_proj.weight"),
                    "BF16",
                    vec![nh * (qk_nope + v_mla), kv_lora],
                    make_bf16(&kvb),
                );

                // Compressed indexer (sparse layer 0)
                let ip = format!("{lp}.self_attn.compressed_indexer");
                push(
                    format!("{ip}.token_key_projection.weight"),
                    "BF16",
                    vec![idx_d, h],
                    make_bf16(&vec![0.02; idx_d * h]),
                );
                push(
                    format!("{ip}.key_value_projection.weight"),
                    "BF16",
                    vec![idx_d, idx_d],
                    make_bf16(&vec![0.02; idx_d * idx_d]),
                );
                push(
                    format!("{ip}.key_gate_projection.weight"),
                    "BF16",
                    vec![idx_d, idx_d],
                    make_bf16(&vec![0.02; idx_d * idx_d]),
                );
                push(
                    format!("{ip}.query_projection.weight"),
                    "BF16",
                    vec![idx_h * idx_d, q_lora],
                    make_bf16(&vec![0.02; idx_h * idx_d * q_lora]),
                );
                push(
                    format!("{ip}.head_weight_projection.weight"),
                    "BF16",
                    vec![idx_h, h],
                    make_bf16(&vec![0.02; idx_h * h]),
                );
                push(
                    format!("{ip}.token_key_norm.weight"),
                    "BF16",
                    vec![idx_d],
                    make_bf16(&vec![1.0; idx_d]),
                );
                push(
                    format!("{ip}.key_norm.weight"),
                    "BF16",
                    vec![idx_d],
                    make_bf16(&vec![1.0; idx_d]),
                );
                push(
                    format!("{ip}.intra_group_ape"),
                    "F32",
                    vec![kpool, idx_d],
                    make_f32(&vec![0.01; kpool * idx_d]),
                );

                // Dense lead FFN
                push(
                    format!("{lp}.mlp.gate_proj.weight"),
                    "BF16",
                    vec![dense_inter, h],
                    make_bf16(&vec![0.02; dense_inter * h]),
                );
                push(
                    format!("{lp}.mlp.up_proj.weight"),
                    "BF16",
                    vec![dense_inter, h],
                    make_bf16(&vec![0.02; dense_inter * h]),
                );
                push(
                    format!("{lp}.mlp.down_proj.weight"),
                    "BF16",
                    vec![h, dense_inter],
                    make_bf16(&vec![0.02; h * dense_inter]),
                );
                push(
                    format!("{lp}.mlp.post_fc2_norm.weight"),
                    "BF16",
                    vec![h],
                    make_bf16(&vec![1.0; h]),
                );
            } else {
                // Layer 1 uses FP8 F8_E4M3 + BF16 block-128 weight_scale for attention projections.
                for (sub, r, c) in [
                    ("self_attn.q_a_proj", q_lora, h),
                    ("self_attn.q_b_proj", nh * (qk_nope + rope_dim), q_lora),
                    ("self_attn.kv_a_proj_with_mqa", kv_lora + rope_dim, h),
                    ("self_attn.kv_b_proj", nh * (qk_nope + v_mla), kv_lora),
                    ("self_attn.o_proj", h, nh * v_mla),
                    ("self_attn.linear_gate", nh * v_mla, h),
                ] {
                    // code=0x38 (1.0), scale=0.5 -> analytical value 0.5
                    let (w, s) = make_fp8_const(r, c, 0x38, 0.5);
                    push(format!("{lp}.{sub}.weight"), "F8_E4M3", vec![r, c], w);
                    push(
                        format!("{lp}.{sub}.weight_scale"),
                        "BF16",
                        vec![r.div_ceil(128), c.div_ceil(128)],
                        s,
                    );
                }

                // Engram on layer 1 (1-based layer_id = 2)
                let eg_in = eg_cols * eg_dim;
                for s in 0..hc {
                    push(
                        format!("{lp}.engram_layer.key_projs.{s}.weight"),
                        "BF16",
                        vec![h, eg_in],
                        make_bf16(&vec![0.01; h * eg_in]),
                    );
                    push(
                        format!("{lp}.engram_layer.key_projs.{s}.bias"),
                        "F32",
                        vec![h],
                        make_f32(&vec![0.0; h]),
                    );
                    push(
                        format!("{lp}.engram_layer.norm_query.{s}.weight"),
                        "BF16",
                        vec![h],
                        make_bf16(&vec![2.0; h]),
                    );
                    push(
                        format!("{lp}.engram_layer.norm_key.{s}.weight"),
                        "BF16",
                        vec![h],
                        make_bf16(&vec![0.25; h]),
                    );
                    push(
                        format!("{lp}.engram_layer.unified_per_hc_scales.{s}"),
                        "F32",
                        vec![h],
                        make_f32(&vec![0.5; h]),
                    );
                }
                push(
                    format!("{lp}.engram_layer.value_proj.weight"),
                    "BF16",
                    vec![h, eg_in],
                    make_bf16(&vec![0.01; h * eg_in]),
                );
                push(
                    format!("{lp}.engram_layer.value_proj.bias"),
                    "F32",
                    vec![h],
                    make_f32(&vec![0.0; h]),
                );
                for c in 0..eg_cols {
                    push(
                        format!("{lp}.engram_layer.lookup_per_head_norms.{c}.weight"),
                        "BF16",
                        vec![eg_dim],
                        make_bf16(&vec![1.0; eg_dim]),
                    );
                }
                push(
                    format!("{lp}.engram_layer.unified_pre_gamma"),
                    "F32",
                    vec![h],
                    make_f32(&vec![1.0; h]),
                );
                let lt: Vec<i32> = (0..vocab as i32).map(|i| i % 8).collect();
                push(
                    format!("{lp}.engram_layer.lookup_table"),
                    "I32",
                    vec![vocab],
                    lt.iter().flat_map(|v| v.to_le_bytes()).collect(),
                );
                push(
                    format!("{lp}.engram_layer.multi_head_embedding.embedding.weight"),
                    "BF16",
                    vec![eg_rows, eg_dim],
                    make_bf16(&vec![0.25; eg_rows * eg_dim]),
                );

                // LatentMoE router + shared + routed experts
                push(
                    format!("{lp}.mlp.gate.weight"),
                    "F32",
                    vec![n_exp, h],
                    make_f32(&vec![0.02; n_exp * h]),
                );
                push(
                    format!("{lp}.mlp.gate.e_score_correction_bias"),
                    "F32",
                    vec![n_exp],
                    make_f32(&[0.1, -0.1]),
                );
                push(
                    format!("{lp}.mlp.routed_expert_down_proj.weight"),
                    "BF16",
                    vec![latent, h],
                    make_bf16(&vec![0.02; latent * h]),
                );
                push(
                    format!("{lp}.mlp.routed_expert_up_proj.weight"),
                    "BF16",
                    vec![h, latent],
                    make_bf16(&vec![0.02; h * latent]),
                );
                push(
                    format!("{lp}.mlp.shared_experts.gate_proj.weight"),
                    "BF16",
                    vec![shexp_inter, h],
                    make_bf16(&vec![0.02; shexp_inter * h]),
                );
                push(
                    format!("{lp}.mlp.shared_experts.up_proj.weight"),
                    "BF16",
                    vec![shexp_inter, h],
                    make_bf16(&vec![0.02; shexp_inter * h]),
                );
                push(
                    format!("{lp}.mlp.shared_experts.down_proj.weight"),
                    "BF16",
                    vec![h, shexp_inter],
                    make_bf16(&vec![0.02; h * shexp_inter]),
                );
                push(
                    format!("{lp}.mlp.combine_output_norm.weight"),
                    "BF16",
                    vec![h],
                    make_bf16(&vec![1.0; h]),
                );

                if use_int4_experts {
                    // gate_up: nibble 9 -> +1, scale 0.25 -> +0.25; down: nibble 6 -> -2, scale 0.25 -> -0.5
                    let (gu_p, gu_s) = pack_int4(n_exp * 2 * d_ff_exp, latent, &|_, _| 9, 0.25);
                    push(
                        format!("{lp}.mlp.experts.gate_up_proj_packed"),
                        "I32",
                        vec![n_exp, 2 * d_ff_exp, latent / 8],
                        gu_p,
                    );
                    push(
                        format!("{lp}.mlp.experts.gate_up_proj_scale"),
                        "BF16",
                        vec![n_exp, 2 * d_ff_exp, latent / 128],
                        gu_s,
                    );
                    let (dn_p, dn_s) = pack_int4(n_exp * latent, d_ff_exp, &|_, _| 6, 0.25);
                    push(
                        format!("{lp}.mlp.experts.down_proj_packed"),
                        "I32",
                        vec![n_exp, latent, d_ff_exp / 8],
                        dn_p,
                    );
                    push(
                        format!("{lp}.mlp.experts.down_proj_scale"),
                        "BF16",
                        vec![n_exp, latent, d_ff_exp / 128],
                        dn_s,
                    );
                } else {
                    push(
                        format!("{lp}.mlp.experts.gate_up_proj"),
                        "BF16",
                        vec![n_exp, 2 * d_ff_exp, latent],
                        make_bf16(&vec![0.25; n_exp * 2 * d_ff_exp * latent]),
                    );
                    push(
                        format!("{lp}.mlp.experts.down_proj"),
                        "BF16",
                        vec![n_exp, latent, d_ff_exp],
                        make_bf16(&vec![-0.5; n_exp * latent * d_ff_exp]),
                    );
                }
            }
        }

        let mut wm = serde_json::Map::new();
        for (name, _, _, _) in &tensors {
            wm.insert(
                name.clone(),
                Value::String("model-00001-of-00001.safetensors".into()),
            );
        }
        write_safetensors(&dir.join("model-00001-of-00001.safetensors"), &tensors);
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&serde_json::json!({ "weight_map": wm })).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "model_type": "hy_v4_flash",
                "text_config": {
                    "num_hidden_layers": n_layers,
                    "hidden_size": h,
                    "intermediate_size": dense_inter,
                    "moe_intermediate_size": d_ff_exp,
                    "routed_expert_hidden_size": latent,
                    "num_attention_heads": sparse_nh,
                    "swa_num_attention_heads": swa_nh,
                    "q_lora_rank": q_lora,
                    "kv_lora_rank": kv_lora,
                    "qk_nope_head_dim": qk_nope,
                    "qk_rope_head_dim": rope_dim,
                    "v_head_dim": v_mla,
                    "vocab_size": vocab,
                    "rms_norm_eps": 1e-5,
                    "hc_mult": hc,
                    "swa_pattern": [0, 1],
                    "mlp_layer_types": ["dense", "moe"],
                    "n_routed_experts": n_exp,
                    "num_experts_per_tok": k_used,
                    "n_shared_experts": 1,
                    "index_n_heads": idx_h,
                    "index_head_dim": idx_d,
                    "index_topk": 4,
                    "compressed_indexer_compress_ratio": kpool,
                    "sliding_window": 16,
                    "rope_parameters": {
                        "deepseek_sparse_attention": { "rope_theta": 10000000.0 },
                        "sliding_attention": { "rope_theta": 10000.0 }
                    },
                    "engram_layer_ids": [2],
                    "engram_max_ngram_size": eg_ngram,
                    "engram_n_head_per_ngram": eg_heads,
                    "engram_n_embed_per_ngram": eg_heads * eg_dim,
                    "engram_pad_id": vocab - 1,
                    "engram_seed": 0,
                    "engram_layer_head_vocab_sizes": {
                        "2": [[4, 4], [4, 4]]
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
    };

    let work_dir = std::env::temp_dir().join(format!(
        "hy4_1_flash_hf_quant_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let hf_int4 = work_dir.join("hf_int4");
    let hf_bf16 = work_dir.join("hf_bf16");
    let tp1_dir = work_dir.join("tp1");
    let tp2_dir = work_dir.join("tp2");
    let bf16_dir = work_dir.join("bf16_tp1");

    build_hf_dir(&hf_int4, true);
    build_hf_dir(&hf_bf16, false);

    // Direct analytical verification of INT4 unpack + FP8 BF16-scale dequant.
    {
        let (p_bytes, s_bytes) = pack_int4(2, 128, &|r, _| if r == 0 { 9 } else { 6 }, 0.25);
        let unpacked =
            encode::unpack_int4_i32_matrix(&p_bytes, 2, 16, "BF16", &s_bytes, 1).unwrap();
        assert!((unpacked[0] - 0.25).abs() < 1e-6);
        assert!((unpacked[128] - (-0.5)).abs() < 1e-6);

        let (fp8_w, fp8_s) = make_fp8_const(4, 128, 0x38, 0.5);
        let w_meta = StTensorMeta {
            dtype: "F8_E4M3".into(),
            shape: vec![4, 128],
            start: 0,
            end: fp8_w.len(),
        };
        let s_meta = StTensorMeta {
            dtype: "BF16".into(),
            shape: vec![1, 1],
            start: 0,
            end: fp8_s.len(),
        };
        let (_, _, deq) =
            encode::dequant_linear_bytes("t", &w_meta, &fp8_w, Some(&(s_meta, fp8_s))).unwrap();
        assert!((deq[0] - 0.5).abs() < 1e-6);
        assert!((deq[deq.len() - 1] - 0.5).abs() < 1e-6);
    }

    for (input, tp, out) in [
        (&hf_int4, 1usize, &tp1_dir),
        (&hf_int4, 2usize, &tp2_dir),
        (&hf_bf16, 1usize, &bf16_dir),
    ] {
        run_quantize(QuantizeOptions {
            input: input.clone(),
            imatrix: None,
            tp,
            recipe: "budget".into(),
            output_dir: out.clone(),
            threads: 0,
            analyze: false,
            budget_gb: None,
            workload: "general".into(),
            ctx: Some(64),
            batch: 1,
            d_over_n: None,
            block_ldlq: false,
            e2e_qp: false,
            gsq: false,
            empirical: false,
            hessians: None,
            sensitivity: None,
            lora: None,
        })
        .unwrap();
    }

    let sh_tp1 = ShardFile::open(tp1_dir.join("model.dubu")).unwrap();
    let eg_tp1 = ShardFile::open(tp1_dir.join("engram.dubu")).unwrap();
    let sh_tp2_0 = ShardFile::open(tp2_dir.join("rank0-of-2.dubu")).unwrap();
    let sh_tp2_1 = ShardFile::open(tp2_dir.join("rank1-of-2.dubu")).unwrap();
    assert!(tp2_dir.join("engram.dubu").is_file());

    // Excluded vision + DFly tensors
    assert!(!sh_tp1.has_tensor("vit.blocks.0.attn.qkv.weight"));
    assert!(!sh_tp1.has_tensor("model.dfly_layers.0.norm.weight"));

    // Engram sidecar check
    let eg_meta = eg_tp1.tensor("per_layer_token_embd.weight").unwrap();
    assert_eq!(eg_meta.dtype, DType::Q8_0);
    assert_eq!(eg_meta.shape, vec![eg_rows, eg_dim]);
    assert!(eg_meta.planes.iter().any(|p| p.plane_name == "data"));

    // F32 locks
    for name in [
        "output_hc_fn.weight",
        "blk.0.hc_attn_fn.weight",
        "blk.0.hc_ffn_fn.weight",
        "blk.0.indexer_compressor_value.weight",
        "blk.0.indexer_compressor_gate.weight",
        "blk.1.engram_gate.weight",
    ] {
        assert_eq!(sh_tp1.tensor(name).unwrap().dtype, DType::F32, "{name}");
    }

    // Q8_0 attn_k_b / attn_v_b
    for name in [
        "blk.0.attn_k_b.weight",
        "blk.0.attn_v_b.weight",
        "blk.1.attn_k_b.weight",
        "blk.1.attn_v_b.weight",
    ] {
        assert_eq!(sh_tp1.tensor(name).unwrap().dtype, DType::Q8_0, "{name}");
    }

    // TP=2 sharding check
    assert_eq!(
        sh_tp2_0.tensor("blk.0.attn_sinks.weight").unwrap().shape,
        vec![sparse_nh / 2]
    );
    assert_eq!(
        sh_tp2_1.tensor("blk.1.attn_sinks.weight").unwrap().shape,
        vec![swa_nh / 2]
    );
    assert_eq!(
        sh_tp2_0.tensor("blk.1.ffn_gate_exps.weight").unwrap().shape,
        vec![n_exp, d_ff_exp / 2, latent]
    );
    assert_eq!(
        sh_tp2_0.tensor("blk.1.ffn_down_exps.weight").unwrap().shape,
        vec![n_exp, latent, d_ff_exp / 2]
    );

    // Verify NO Gemma +1.0 norm offset (input_layernorm was 1.5)
    let an_bytes = sh_tp1
        .plane_bytes(sh_tp1.tensor("blk.0.attn_norm.weight").unwrap(), "data")
        .unwrap();
    let an_vals: &[f32] = bytemuck::cast_slice(an_bytes);
    assert!((an_vals[0] - 1.5).abs() < 1e-3, "got {}", an_vals[0]);

    // Verify engram_gate = norm_query * norm_key = 2.0 * 0.25 = 0.5
    let gate_bytes = sh_tp1
        .plane_bytes(sh_tp1.tensor("blk.1.engram_gate.weight").unwrap(), "data")
        .unwrap();
    let gate_vals: &[f32] = bytemuck::cast_slice(gate_bytes);
    assert!((gate_vals[0] - 0.5).abs() < 1e-6, "got {}", gate_vals[0]);

    // Verify attn_k_b transposed ([k=2, j=1] = 0.5) and attn_v_b non-transposed ([j=3, k=4] = 0.25)
    let read_q8_elem = |sh: &ShardFile, name: &str, cols: usize, row: usize, col: usize| -> f32 {
        let entry = sh.tensor(name).unwrap();
        let qs = sh.plane_bytes(entry, "qs").unwrap();
        let sc = sh.plane_bytes(entry, "scales").unwrap();
        let sc_stride = (cols / 32).div_ceil(2) * 4;
        let q = qs[row * cols + col] as i8 as f32;
        let b = col / 32;
        let d = half::f16::from_le_bytes([
            sc[row * sc_stride + b * 2],
            sc[row * sc_stride + b * 2 + 1],
        ])
        .to_f32();
        q * d
    };
    let kb_2_1 = read_q8_elem(&sh_tp1, "blk.0.attn_k_b.weight", qk_nope, 2, 1);
    assert!((kb_2_1 - 0.5).abs() < 0.02, "attn_k_b[2,1]={kb_2_1}");
    let kb_1_2 = read_q8_elem(&sh_tp1, "blk.0.attn_k_b.weight", qk_nope, 1, 2);
    assert!(kb_1_2.abs() < 1e-4, "attn_k_b[1,2]={kb_1_2} (should be 0)");
    let vb_3_4 = read_q8_elem(&sh_tp1, "blk.0.attn_v_b.weight", kv_lora, 3, 4);
    assert!((vb_3_4 - 0.25).abs() < 0.02, "attn_v_b[3,4]={vb_3_4}");
    let vb_4_3 = read_q8_elem(&sh_tp1, "blk.0.attn_v_b.weight", kv_lora, 4, 3);
    assert!(vb_4_3.abs() < 1e-4, "attn_v_b[4,3]={vb_4_3} (should be 0)");

    // Verify BF16 3D expert variant quantized cleanly with identical tensor names & shapes
    let sh_bf16 = ShardFile::open(bf16_dir.join("model.dubu")).unwrap();
    assert_eq!(
        sh_bf16.tensor("blk.1.ffn_gate_exps.weight").unwrap().shape,
        sh_tp1.tensor("blk.1.ffn_gate_exps.weight").unwrap().shape
    );
    assert_eq!(
        sh_bf16.tensor("blk.1.ffn_down_exps.weight").unwrap().shape,
        sh_tp1.tensor("blk.1.ffn_down_exps.weight").unwrap().shape
    );

    let _ = std::fs::remove_dir_all(&work_dir);
}
