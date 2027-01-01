use super::super::super::*;
use super::super::GUARD_TEST_LOCK;
use serde_json::Value;
use std::fs::File;
use std::io::Write;
use std::path::Path;

#[test]
fn deepseek41_hf_quantize_tp2_shard_and_forward_parity() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use dubu_core::core::{ShardFile, SsdOffloadConfig, SsdOffloadMode};
    use dubu_dist::dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
    use dubu_kernels::kernels::{BackendPreference, Device};
    use dubu_kv::kv::{KvDType, PagedKvCache};
    use dubu_models::models::{ExecutionScratch, LoadOptions, TransformerModel};
    use std::sync::Arc;

    let h = 64usize;
    let vocab = 64usize;
    let n_layers = 2usize;
    let n_heads = 4usize;
    let hd = 64usize;
    let q_lora = 64usize;
    let kv_lora = 64usize;
    let rot_dim = 32usize;
    let o_groups = 2usize;
    let o_group_rank = 32usize;
    let idx_nh = 2usize;
    let idx_dim = 64usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let moe_inter = 128usize; // / 2 = 64 -> multiple of 64 for Row-Quad kernels
    let hc = 2usize;
    let eg_rows = 16usize;
    let eg_n_heads = 2usize;
    let eg_cols = 64usize; // n_heads * per_head -> engram.wkv is [(hc+1)*h, eg_n_heads * eg_cols] = [192, 128]

    let mut seed = 42u64;
    let mut next_f = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.25
    };

    let make_fp8_e8m0 = |r: usize, c: usize, rng: &mut dyn FnMut() -> f32| -> (Vec<u8>, Vec<u8>) {
        let sr = r.div_ceil(32);
        let sc = c.div_ceil(32);
        let mut w = vec![0u8; r * c];
        for v in &mut w {
            // small valid F8_E4M3 normal codes: exp=7..8, sign bit
            let f = rng();
            let sign = if f < 0.0 { 0x80u8 } else { 0u8 };
            let mag = ((f.abs() * 16.0) as u8).clamp(1, 7);
            *v = sign | (7 << 3) | mag;
        }
        let s = vec![127u8; sr * sc]; // 2^0 = 1.0
        (w, s)
    };
    let make_mxfp4_e8m0 =
        |r: usize, c: usize, rng: &mut dyn FnMut() -> f32| -> (Vec<u8>, Vec<u8>) {
            let half_c = c / 2;
            let sc = c / 32;
            let mut w = vec![0u8; r * half_c];
            for v in &mut w {
                let lo = ((rng().abs() * 20.0) as u8) & 0x0F;
                let hi = ((rng().abs() * 20.0) as u8) & 0x0F;
                *v = (hi << 4) | lo;
            }
            let s = vec![126u8; r * sc]; // 2^-1 = 0.5
            (w, s)
        };
    let make_bf16 = |n: usize, val_fn: &mut dyn FnMut(usize) -> f32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| half::bf16::from_f32(val_fn(i)).to_le_bytes())
            .collect()
    };
    let make_f32 = |n: usize, val_fn: &mut dyn FnMut(usize) -> f32| -> Vec<u8> {
        (0..n).flat_map(|i| val_fn(i).to_le_bytes()).collect()
    };

    let mut shard0_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut shard1_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();

    let mut push_s0 = |name: String, dtype: &'static str, shape: Vec<usize>, data: Vec<u8>| {
        shard0_tensors.push((name, dtype, shape, data));
    };
    let mut push_s1 = |name: String, dtype: &'static str, shape: Vec<usize>, data: Vec<u8>| {
        shard1_tensors.push((name, dtype, shape, data));
    };

    push_s0(
        "embed.weight".into(),
        "BF16",
        vec![vocab, h],
        make_bf16(vocab * h, &mut |_| next_f()),
    );
    push_s0(
        "head.weight".into(),
        "BF16",
        vec![vocab, h],
        make_bf16(vocab * h, &mut |_| next_f()),
    );
    push_s0(
        "norm.weight".into(),
        "BF16",
        vec![h],
        make_bf16(h, &mut |_| 1.0 + next_f() * 0.1),
    );

    for l in 0..n_layers {
        let lp = format!("layers.{l}");
        push_s0(
            format!("{lp}.attn_norm.weight"),
            "BF16",
            vec![h],
            make_bf16(h, &mut |_| 1.0 + next_f() * 0.1),
        );
        push_s0(
            format!("{lp}.ffn_norm.weight"),
            "BF16",
            vec![h],
            make_bf16(h, &mut |_| 1.0 + next_f() * 0.1),
        );
        push_s0(
            format!("{lp}.attn.attn_sink"),
            "F32",
            vec![n_heads],
            make_f32(n_heads, &mut |_| next_f()),
        );
        push_s0(
            format!("{lp}.attn.q_norm.weight"),
            "BF16",
            vec![q_lora],
            make_bf16(q_lora, &mut |_| 1.0 + next_f() * 0.1),
        );
        push_s0(
            format!("{lp}.attn.kv_norm.weight"),
            "BF16",
            vec![hd],
            make_bf16(hd, &mut |_| 1.0 + next_f() * 0.1),
        );

        for (sub, r, c) in [
            ("attn.wq_a", q_lora, h),
            ("attn.wq_b", n_heads * hd, q_lora),
            ("attn.wkv", hd, h),
            (
                "attn.wo_a",
                o_groups * o_group_rank,
                (n_heads / o_groups) * hd,
            ),
            ("attn.wo_b", h, o_groups * o_group_rank),
        ] {
            let (w, s) = make_fp8_e8m0(r, c, &mut next_f);
            push_s0(format!("{lp}.{sub}.weight"), "F8_E4M3", vec![r, c], w);
            push_s0(
                format!("{lp}.{sub}.scale"),
                "F8_E8M0",
                vec![r.div_ceil(32), c.div_ceil(32)],
                s,
            );
        }

        if l == 1 {
            for (sub, r, c) in [
                ("attn.compressor.wkv", hd, h),
                ("attn.compressor.wgate", hd, h),
                ("attn.indexer.wk", idx_dim, hd),
            ] {
                push_s0(
                    format!("{lp}.{sub}.weight"),
                    "BF16",
                    vec![r, c],
                    make_bf16(r * c, &mut |_| next_f()),
                );
            }
            push_s0(
                format!("{lp}.attn.compressor.norm.weight"),
                "BF16",
                vec![hd],
                make_bf16(hd, &mut |_| 1.0),
            );
            push_s0(
                format!("{lp}.attn.indexer.k_norm.weight"),
                "BF16",
                vec![idx_dim],
                make_bf16(idx_dim, &mut |_| 1.0),
            );
            let (iqw, iqs) = make_fp8_e8m0(idx_nh * idx_dim, q_lora, &mut next_f);
            push_s0(
                format!("{lp}.attn.indexer.wq_b.weight"),
                "F8_E4M3",
                vec![idx_nh * idx_dim, q_lora],
                iqw,
            );
            push_s0(
                format!("{lp}.attn.indexer.wq_b.scale"),
                "F8_E8M0",
                vec![(idx_nh * idx_dim).div_ceil(32), q_lora.div_ceil(32)],
                iqs,
            );
            push_s0(
                format!("{lp}.attn.indexer.weights_proj.weight"),
                "BF16",
                vec![idx_nh, h],
                make_bf16(idx_nh * h, &mut |_| next_f()),
            );

            let egw_s = vec![127u8; eg_rows * (eg_cols / 32)];
            let (egw, _) = make_fp8_e8m0(eg_rows, eg_cols, &mut next_f);
            push_s1(
                format!("{lp}.engram.embed.weight"),
                "F8_E4M3",
                vec![eg_rows, eg_cols],
                egw,
            );
            push_s1(
                format!("{lp}.engram.embed.scale"),
                "F8_E8M0",
                vec![eg_rows, eg_cols / 32],
                egw_s,
            );
            let (wkv_w, wkv_s) = make_fp8_e8m0((hc + 1) * h, eg_n_heads * eg_cols, &mut next_f);
            push_s1(
                format!("{lp}.engram.wkv.weight"),
                "F8_E4M3",
                vec![(hc + 1) * h, eg_n_heads * eg_cols],
                wkv_w,
            );
            push_s1(
                format!("{lp}.engram.wkv.scale"),
                "F8_E8M0",
                vec![
                    ((hc + 1) * h).div_ceil(32),
                    (eg_n_heads * eg_cols).div_ceil(32),
                ],
                wkv_s,
            );
            push_s1(
                format!("{lp}.engram.q_weight"),
                "BF16",
                vec![hc, h],
                make_bf16(hc * h, &mut |_| 0.5 + next_f()),
            );
            push_s1(
                format!("{lp}.engram.k_weight"),
                "BF16",
                vec![hc, h],
                make_bf16(hc * h, &mut |_| 0.5 + next_f()),
            );
        }

        let hc_rows = (2 + hc) * hc;
        for pfx in ["hc_attn", "hc_ffn"] {
            push_s0(
                format!("{lp}.{pfx}_fn"),
                "F32",
                vec![hc_rows, hc * h],
                make_f32(hc_rows * hc * h, &mut |_| next_f()),
            );
            push_s0(
                format!("{lp}.{pfx}_base"),
                "F32",
                vec![hc_rows],
                make_f32(hc_rows, &mut |_| next_f()),
            );
            push_s0(
                format!("{lp}.{pfx}_scale"),
                "F32",
                vec![3],
                make_f32(3, &mut |_| 0.1),
            );
        }

        push_s0(
            format!("{lp}.ffn.gate.weight"),
            "BF16",
            vec![n_exp, h],
            make_bf16(n_exp * h, &mut |_| next_f()),
        );
        push_s0(
            format!("{lp}.ffn.gate.bias"),
            "F32",
            vec![n_exp],
            make_f32(n_exp, &mut |_| next_f() * 0.1),
        );
        for (sub, r, c) in [
            ("ffn.shared_experts.w1", moe_inter, h),
            ("ffn.shared_experts.w3", moe_inter, h),
            ("ffn.shared_experts.w2", h, moe_inter),
        ] {
            let (w, s) = make_fp8_e8m0(r, c, &mut next_f);
            push_s0(format!("{lp}.{sub}.weight"), "F8_E4M3", vec![r, c], w);
            push_s0(
                format!("{lp}.{sub}.scale"),
                "F8_E8M0",
                vec![r.div_ceil(32), c.div_ceil(32)],
                s,
            );
        }
        for e in 0..n_exp {
            for (wname, r, c) in [
                ("w1", moe_inter, h),
                ("w3", moe_inter, h),
                ("w2", h, moe_inter),
            ] {
                let (w, s) = make_mxfp4_e8m0(r, c, &mut next_f);
                push_s0(
                    format!("{lp}.ffn.experts.{e}.{wname}.weight"),
                    "I8",
                    vec![r, c / 2],
                    w,
                );
                push_s0(
                    format!("{lp}.ffn.experts.{e}.{wname}.scale"),
                    "F8_E8M0",
                    vec![r, c / 32],
                    s,
                );
            }
        }
    }

    let mut weight_map = serde_json::Map::new();
    weight_map.insert(
        "vision.blocks.0.attn.wo.weight".into(),
        Value::String("model-00001-of-00002.safetensors".into()),
    );
    weight_map.insert(
        "mtp.0.norm.weight".into(),
        Value::String("model-00001-of-00002.safetensors".into()),
    );
    for (name, _, _, _) in &shard0_tensors {
        weight_map.insert(
            name.clone(),
            Value::String("model-00001-of-00002.safetensors".into()),
        );
    }
    for (name, _, _, _) in &shard1_tensors {
        weight_map.insert(
            name.clone(),
            Value::String("model-00002-of-00002.safetensors".into()),
        );
    }

    let write_safetensors =
        |path: &Path, items: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>| {
            let mut off = 0usize;
            let mut hdr = serde_json::Map::new();
            for (name, dtype, shape, data) in &items {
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
            for (_, _, _, data) in &items {
                f.write_all(data).unwrap();
            }
        };

    let work_dir = std::env::temp_dir().join(format!("dsv41_quant_e2e_{}", std::process::id()));
    let hf_dir = work_dir.join("hf");
    let tp1_dir = work_dir.join("tp1");
    let tp2_dir = work_dir.join("tp2");
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&hf_dir).unwrap();

    write_safetensors(
        &hf_dir.join("model-00001-of-00002.safetensors"),
        shard0_tensors,
    );
    write_safetensors(
        &hf_dir.join("model-00002-of-00002.safetensors"),
        shard1_tensors,
    );
    std::fs::write(
        hf_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
    std::fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "hidden_size": h,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": 1,
            "head_dim": hd,
            "q_lora_rank": q_lora,
            "kv_lora_rank": kv_lora,
            "o_groups": o_groups,
            "o_lora_rank": o_group_rank,
            "qk_rope_head_dim": rot_dim,
            "vocab_size": vocab,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "compress_rope_theta": 160000.0,
            "n_routed_experts": n_exp,
            "num_experts_per_tok": k_used,
            "moe_intermediate_size": moe_inter,
            "n_shared_experts": 1,
            "routed_scaling_factor": 1.5,
            "norm_topk_prob": true,
            "scoring_func": "sqrtsoftplus",
            "swiglu_limit": 10.0,
            "hc_mult": hc,
            "compress_ratios": [0, 4],
            "kv_source_layer_ids": [1],
            "index_source_layer_ids": [1],
            "index_n_heads": idx_nh,
            "index_head_dim": idx_dim,
            "index_topk": 4,
            "candidate_block_size": 2,
            "candidate_topk_blocks": 2,
            "sliding_window": 32,
            "engram_layer_ids": [1],
            "engram_max_ngram_size": 3,
            "engram_n_heads": 1,
            "engram_num_embeddings": [eg_rows],
            "engram_vocab_size": 8
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        hf_dir.join("engram_meta.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "multipliers": [[13, 29, 47]],
            "vocab_sizes": [[8, 8]],
            "offsets": [[0, 8]],
            "token_map": (0..vocab as i32).collect::<Vec<_>>()
        }))
        .unwrap(),
    )
    .unwrap();

    for (tp, out) in [(1usize, &tp1_dir), (2usize, &tp2_dir)] {
        run_quantize(QuantizeOptions {
            input: hf_dir.clone(),
            imatrix: None,
            tp,
            recipe: "deepseek41-2node-hq".into(),
            output_dir: out.clone(),
            threads: 0,
            analyze: false,
            budget_gb: None,
            workload: "reasoning".into(),
            ctx: None,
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

    let r0_tp1 = ShardFile::open(tp1_dir.join("model.dubu")).unwrap();
    assert!(!r0_tp1.has_tensor("vision.blocks.0.attn.wo.weight"));
    assert!(!r0_tp1.has_tensor("mtp.0.norm.weight"));
    assert!(tp1_dir.join("engram.dubu").is_file());
    assert!(tp2_dir.join("engram.dubu").is_file());

    let dev = Device::init(BackendPreference::Auto).expect("GPU device required");
    let load_opts_ssd = LoadOptions {
        ssd_offload: SsdOffloadConfig {
            mode: SsdOffloadMode::Always,
            ..Default::default()
        },
        ..Default::default()
    };
    let load_opts_mmap = LoadOptions {
        ssd_offload: SsdOffloadConfig {
            mode: SsdOffloadMode::Off,
            ..Default::default()
        },
        ..Default::default()
    };

    let tp1_model =
        TransformerModel::from_uma_shard_dist(dev.clone(), &r0_tp1, &load_opts_ssd, None).unwrap();
    let tp1_kv_cfg = tp1_model
        .config
        .kv_cache_config_dist(&dev.profile, 32, KvDType::F16, None)
        .unwrap();
    let mut kv1 = PagedKvCache::new(&dev, tp1_kv_cfg).unwrap();
    let mut seq1 = kv1.new_sequence(&dev);
    let mut scr1 = ExecutionScratch::new(&dev, &tp1_model.config, 16);
    tp1_model
        .forward_logits_gpu(
            &[1, 3, 2, 4, 5, 7, 9, 11],
            &mut kv1,
            &mut seq1,
            0,
            &mut scr1,
        )
        .unwrap();
    tp1_model
        .forward_logits_gpu(&[6], &mut kv1, &mut seq1, 8, &mut scr1)
        .unwrap();
    let logits1 = tp1_model.read_logits(&scr1).unwrap()[..vocab].to_vec();
    assert!(
        logits1.iter().all(|v| v.is_finite()),
        "TP1 logits contain NaN/Inf"
    );

    let p0 = tp2_dir.join("rank0-of-2.dubu");
    let p1 = tp2_dir.join("rank1-of-2.dubu");
    let comms = create_inproc_world(2, WireDType::F32);
    let paths = [&p0, &p1];
    let results: Vec<Vec<f32>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..2)
            .map(|r| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let shard_path = paths[r];
                let dev_r = dev.clone();
                let opts_r = load_opts_mmap.clone();
                s.spawn(move || {
                    let sh = ShardFile::open(shard_path).unwrap();
                    let model = TransformerModel::from_uma_shard_dist(
                        dev_r.clone(),
                        &sh,
                        &opts_r,
                        Some((comm, ParallelMode::TensorParallel, None)),
                    )
                    .unwrap();
                    let kv_cfg = model
                        .config
                        .kv_cache_config_dist(&dev_r.profile, 32, KvDType::F16, model.dist.as_ref())
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev_r);
                    let mut scr = ExecutionScratch::new(&dev_r, &model.config, 16);
                    model
                        .forward_logits_gpu(
                            &[1, 3, 2, 4, 5, 7, 9, 11],
                            &mut kv,
                            &mut seq,
                            0,
                            &mut scr,
                        )
                        .unwrap();
                    assert_eq!(seq.seq_len, 8);
                    let decode_pos = seq.seq_len;
                    model
                        .forward_logits_gpu(&[6], &mut kv, &mut seq, decode_pos, &mut scr)
                        .unwrap();
                    assert_eq!(seq.seq_len, 9);
                    model.read_logits(&scr).unwrap()[..vocab].to_vec()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let logits2 = &results[0];
    assert!(
        logits2.iter().all(|v| v.is_finite()),
        "TP2 logits contain NaN/Inf"
    );
    let max_diff = logits1
        .iter()
        .zip(logits2.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dot: f64 = logits1
        .iter()
        .zip(logits2.iter())
        .map(|(&a, &b)| a as f64 * b as f64)
        .sum();
    let n1: f64 = logits1
        .iter()
        .map(|&a| (a as f64) * (a as f64))
        .sum::<f64>()
        .sqrt();
    let n2: f64 = logits2
        .iter()
        .map(|&b| (b as f64) * (b as f64))
        .sum::<f64>()
        .sqrt();
    let cos = dot / (n1 * n2).max(1e-12);
    let _ = std::fs::remove_dir_all(&work_dir);
    assert!(
        max_diff < 1e-2 && cos > 0.999,
        "DeepSeekV41 HF TP1 vs TP2 parity failed: max_diff={max_diff}, cos={cos}"
    );
}
