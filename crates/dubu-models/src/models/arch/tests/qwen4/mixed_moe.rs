use super::*;

#[test]
pub(in super::super) fn qwen4_mixed_moe_and_ggml_raw_parity() {
    use dubu_core::core::DType;
    check_qwen4_mixed_moe(DType::Q5_K, DType::Q6_K, 2, "qwen4_mixed_moe");
}

#[test]
pub(in super::super) fn flash_next_grouped_iq_moe_parity() {
    use dubu_core::core::DType;
    check_qwen4_mixed_moe(DType::IQ3_XXS, DType::IQ4_NL, 11, "flash_next_iq");
}

pub(in super::super) fn check_qwen4_mixed_moe(
    gate_dt: dubu_core::core::DType,
    down_dt: dubu_core::core::DType,
    batch: usize,
    tag: &str,
) {
    use crate::models::arch::qwen4::{Qwen4FfnWeights, gpu_run_qwen4_ffn_into_scratch};
    use crate::models::arch::{PackedMoeProj, copy_slice, load_matrix, load_packed_moe_proj};
    use dubu_core::core::{cpu_matvec_f32, quantize_uprog24};

    let h = 256usize;
    let d_ff = 256usize;
    let n_exp = 4usize;
    let k_used = 2usize;

    let mut rng = Rng::new(0x51E4_0042u64);
    let mut wb = GgufBuilder::new();
    wb.add_str("general.architecture", "qwen4exp");
    wb.add_u32("qwen4exp.block_count", 1);
    wb.add_u32("qwen4exp.embedding_length", h as u32);
    wb.add_u32("qwen4exp.feed_forward_length", d_ff as u32);
    wb.add_u32("qwen4exp.expert_feed_forward_length", d_ff as u32);
    wb.add_u32("qwen4exp.expert_count", n_exp as u32);
    wb.add_u32("qwen4exp.expert_used_count", k_used as u32);
    wb.add_u32("qwen4exp.attention.head_count", 4);
    wb.add_u32("qwen4exp.attention.head_count_kv", 2);
    wb.add_u32("qwen4exp.attention.key_length", 64);

    wb.add_mat_q8("token_embd.weight", h, 32, &mut rng, 0.1);
    wb.add_mat("blk.0.ffn_gate_inp.weight", h, n_exp, &mut rng, 0.2);
    wb.add_3d_q8("blk.0.ffn_down_exps.weight", d_ff, h, n_exp, &mut rng, 0.05);
    let gate_f32 = make_raw_3d(
        gate_dt,
        n_exp,
        "blk.1.ffn_gate_exps.weight",
        d_ff,
        h,
        13,
        &mut wb,
    );
    let up_f32 = make_raw_3d(
        gate_dt,
        n_exp,
        "blk.1.ffn_up_exps.weight",
        d_ff,
        h,
        29,
        &mut wb,
    );
    let down_f32 = make_raw_3d(
        down_dt,
        n_exp,
        "blk.1.ffn_down_exps.weight",
        h,
        d_ff,
        41,
        &mut wb,
    );

    let (_guard, gguf) = wb.open(tag);
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let dev = gpu_device();
    let scratch = ExecutionScratch::new(&dev, &cfg, batch);

    let x_host = rng.vec(batch * h, 0.35);
    let x_gpu = dev.create_f32(&x_host);
    copy_slice(&dev, &x_gpu, &scratch.q4_cur, 0, 0, batch * h);

    let mut bytes_out = 0u64;
    let router = load_matrix(
        &dev,
        &gguf,
        "blk.0.ffn_gate_inp.weight",
        &LoadOptions::default(),
        &mut bytes_out,
    )
    .unwrap();

    // Case 1: U_PROG24 gate/up + Q8_0SoA down
    let gu_f32: Vec<f32> = rng.vec(n_exp * d_ff * h, 0.15);
    let uu_f32: Vec<f32> = rng.vec(n_exp * d_ff * h, 0.15);
    let pack_uprog = |src: &[f32]| -> PackedMoeProj {
        let mut phi = Vec::new();
        let mut plo = Vec::new();
        let mut psc = Vec::new();
        let mut padded = 0usize;
        for e in 0..n_exp {
            let rep = quantize_uprog24(&src[e * d_ff * h..(e + 1) * d_ff * h], d_ff, h).unwrap();
            padded = rep.padded_rows;
            phi.extend_from_slice(&rep.plane_hi);
            plo.extend_from_slice(&rep.plane_lo);
            psc.extend_from_slice(&rep.scales);
        }
        PackedMoeProj::UProg24 {
            plane_hi: dev.create_u32(&phi),
            plane_lo: dev.create_u32(&plo),
            scales: dev.create_u32(&psc),
            n_experts: n_exp,
            rows_per_expert: d_ff,
            cols: h,
            padded_rows: padded,
        }
    };
    let down_q8_proj = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_down",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    assert!(matches!(down_q8_proj, PackedMoeProj::Q8_0SoA { .. }));
    let down_q8_f32 = {
        let slices =
            crate::models::arch::cpu_load_3d_slices(&gguf, "blk.0.ffn_down_exps.weight").unwrap();
        slices.concat()
    };

    let ffn_uprog_q8 = Qwen4FfnWeights {
        router,
        gate_exps: pack_uprog(&gu_f32),
        up_exps: pack_uprog(&uu_f32),
        down_exps: down_q8_proj,
        shared: None,
        router_has_shared_gate: false,
    };
    gpu_run_qwen4_ffn_into_scratch(
        &dev,
        &cfg,
        &ffn_uprog_q8,
        batch,
        false,
        false,
        None,
        &scratch,
        0,
        None,
    );
    let top_idx = dev.read_u32(&scratch.q4_moe_top_idx).unwrap();
    let top_w = dev.read_f32(&scratch.q4_moe_top_w).unwrap();
    let got_mixed = dev.read_f32(&scratch.q4_block_out).unwrap();

    let cpu_moe_ref = |gf: &[f32], uf: &[f32], df: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; batch * h];
        for t in 0..batch {
            let xr = &x_host[t * h..(t + 1) * h];
            for s in 0..k_used {
                let w = top_w[t * k_used + s];
                if w == 0.0 {
                    continue;
                }
                let e = top_idx[t * k_used + s] as usize;
                let gv = cpu_matvec_f32(&gf[e * d_ff * h..(e + 1) * d_ff * h], xr, d_ff, h, 1);
                let uv = cpu_matvec_f32(&uf[e * d_ff * h..(e + 1) * d_ff * h], xr, d_ff, h, 1);
                let act: Vec<f32> = gv
                    .iter()
                    .zip(uv.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let dv = cpu_matvec_f32(&df[e * h * d_ff..(e + 1) * h * d_ff], &act, h, d_ff, 1);
                for r in 0..h {
                    out[t * h + r] += w * dv[r];
                }
            }
        }
        out
    };
    let ref_mixed = cpu_moe_ref(&gu_f32, &uu_f32, &down_q8_f32);
    let dot1: f32 = got_mixed[..batch * h]
        .iter()
        .zip(ref_mixed.iter())
        .map(|(a, b)| a * b)
        .sum();
    let n1: f32 = got_mixed[..batch * h]
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    let n2: f32 = ref_mixed.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos1 = dot1 / (n1 * n2).max(1e-6);
    assert!(cos1 > 0.96, "uprog24+q8_0_soa mixed MoE cos={cos1}");

    // Case 2: Mixed raw projections loaded directly from GGUF
    let ggml_gate = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_gate",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    let ggml_up = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_up",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    let ggml_down = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.1.ffn_down_exps.weight",
        "blk.1.ffn_down",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    assert!(matches!(
        ggml_gate,
        PackedMoeProj::GgmlRaw {
            dtype,
            ..
        } if dtype == gate_dt
    ));
    assert!(matches!(
        ggml_down,
        PackedMoeProj::GgmlRaw {
            dtype,
            ..
        } if dtype == down_dt
    ));
    let router2 = load_matrix(
        &dev,
        &gguf,
        "blk.0.ffn_gate_inp.weight",
        &LoadOptions::default(),
        &mut bytes_out,
    )
    .unwrap();
    let ffn_ggml = Qwen4FfnWeights {
        router: router2,
        gate_exps: ggml_gate,
        up_exps: ggml_up,
        down_exps: ggml_down,
        shared: None,
        router_has_shared_gate: false,
    };
    gpu_run_qwen4_ffn_into_scratch(
        &dev, &cfg, &ffn_ggml, batch, false, false, None, &scratch, 0, None,
    );
    let got_ggml = dev.read_f32(&scratch.q4_block_out).unwrap();
    let ref_ggml = cpu_moe_ref(&gate_f32, &up_f32, &down_f32);
    let mad = got_ggml[..batch * h]
        .iter()
        .zip(ref_ggml.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        mad < 5e-2,
        "qwen4 ggml_raw {gate_dt:?}+{down_dt:?} MoE mad={mad}"
    );
}

#[test]
pub(in super::super) fn synthetic_qwen4_batched_decode_and_multi_lora_parity() {
    use crate::models::lora::{
        LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext, LoraTargetPreset,
        generate_synthetic_lora_gguf,
    };

    let (guard, gguf) = build_synthetic_qwen4_hybrid_gguf("qwen4_batch_lora");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    assert!(gpu.supports_decode_batch());
    assert!(gpu.supports_decode_batch_for_kv(KvDType::F16));
    assert!(gpu.supports_decode_batch_for_kv(KvDType::Q8));
    assert!(gpu.supports_decode_batch_for_kv(KvDType::Q4));

    let kv_cfg = cfg.kv_cache_config(&dev.profile, 64, KvDType::F16).unwrap();
    let prompts: [Vec<u32>; 4] = [
        vec![1, 2, 3],
        vec![4, 5, 6, 7, 8],
        vec![9, 10],
        vec![11, 12, 13, 14, 15, 16, 17],
    ];
    let step1 = [18u32, 19, 20, 21];
    let step2 = [22u32, 23, 1, 2];
    let vocab = cfg.vocab_size;

    // 1. Base B=4 batched decode parity across 2 steps vs 4 independent B=1 decodes.
    let mut base_ref_s1 = Vec::new();
    let mut base_ref_s2 = Vec::new();
    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        for b in 0..4 {
            let mut seq = kv.new_sequence(&dev);
            gpu.forward_logits_gpu(&prompts[b], &mut kv, &mut seq, 0, &mut scratch)
                .unwrap();
            gpu.forward_logits_gpu(
                &[step1[b]],
                &mut kv,
                &mut seq,
                prompts[b].len(),
                &mut scratch,
            )
            .unwrap();
            base_ref_s1.push(gpu.read_logits(&scratch).unwrap()[..vocab].to_vec());
            gpu.forward_logits_gpu(
                &[step2[b]],
                &mut kv,
                &mut seq,
                prompts[b].len() + 1,
                &mut scratch,
            )
            .unwrap();
            base_ref_s2.push(gpu.read_logits(&scratch).unwrap()[..vocab].to_vec());
        }
    }

    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        let mut s0 = kv.new_sequence(&dev);
        let mut s1 = kv.new_sequence(&dev);
        let mut s2 = kv.new_sequence(&dev);
        let mut s3 = kv.new_sequence(&dev);
        {
            let seqs_mut = [&mut s0, &mut s1, &mut s2, &mut s3];
            for (b, seq) in seqs_mut.into_iter().enumerate() {
                gpu.forward_logits_gpu(&prompts[b], &mut kv, seq, 0, &mut scratch)
                    .unwrap();
            }
        }

        let mut seqs_ref = [&mut s0, &mut s1, &mut s2, &mut s3];
        gpu.forward_decode_batch_logits_gpu_with_lora(
            &step1,
            &mut kv,
            &mut seqs_ref,
            &mut scratch,
            None,
        )
        .unwrap();
        let got_s1 = gpu.read_batch_logits(&scratch, 4).unwrap();
        let argmax_s1 = gpu.argmax_batch_logits(&scratch, 4).unwrap();
        for b in 0..4 {
            let row = &got_s1[b * vocab..(b + 1) * vocab];
            assert_logits_close(
                &format!("qwen4_b4_base_s1_slot{b}"),
                row,
                &base_ref_s1[b],
                1e-3,
            );
            assert_eq!(argmax_s1[b] as usize, argmax(&base_ref_s1[b]));
        }

        gpu.forward_decode_batch_logits_gpu_with_lora(
            &step2,
            &mut kv,
            &mut seqs_ref,
            &mut scratch,
            None,
        )
        .unwrap();
        let got_s2 = gpu.read_batch_logits(&scratch, 4).unwrap();
        let argmax_s2 = gpu.argmax_batch_logits(&scratch, 4).unwrap();
        for b in 0..4 {
            let row = &got_s2[b * vocab..(b + 1) * vocab];
            assert_logits_close(
                &format!("qwen4_b4_base_s2_slot{b}"),
                row,
                &base_ref_s2[b],
                1e-3,
            );
            assert_eq!(argmax_s2[b] as usize, argmax(&base_ref_s2[b]));
        }
    }

    // 2. Heterogeneous MultiLoraBgmv parity across B=4 mixed lengths & adapters.
    let pid = std::process::id();
    let lora_a_path = std::env::temp_dir().join(format!("uma_qwen4_batch_lora_a_{pid}.gguf"));
    let lora_b_path = std::env::temp_dir().join(format!("uma_qwen4_batch_lora_b_{pid}.gguf"));
    generate_synthetic_lora_gguf(
        Some(&guard.0),
        Some(&gpu.config),
        &lora_a_path,
        4,
        8.0,
        LoraDtype::Bf16,
        LoraTargetPreset::AttnDnShared,
        0.25,
        11,
        None,
    )
    .unwrap();
    generate_synthetic_lora_gguf(
        Some(&guard.0),
        Some(&gpu.config),
        &lora_b_path,
        4,
        8.0,
        LoraDtype::Bf16,
        LoraTargetPreset::Attn,
        0.25,
        22,
        None,
    )
    .unwrap();

    let adapter_a = LoraAdapter::from_gguf(
        &dev,
        &lora_a_path,
        "a".into(),
        1.0,
        LoraExecMode::FusedWave32,
        Some(LoraDtype::Bf16),
    )
    .unwrap();
    let adapter_b = LoraAdapter::from_gguf(
        &dev,
        &lora_b_path,
        "b".into(),
        1.0,
        LoraExecMode::FusedWave32,
        Some(LoraDtype::Bf16),
    )
    .unwrap();
    let mut reg = LoraRegistry::new();
    reg.insert(&dev, adapter_a).unwrap();
    reg.insert(&dev, adapter_b).unwrap();

    let slot_names: [Option<String>; 4] =
        [None, Some("a".into()), Some("b".into()), Some("a".into())];
    let mut lora_ref = Vec::new();
    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        for b in 0..4 {
            let mut seq = kv.new_sequence(&dev);
            let ctx = slot_names[b]
                .as_deref()
                .and_then(|n| reg.get(n))
                .map(LoraRuntimeContext::Single);
            gpu.forward_tokens_gpu_with_lora(
                &prompts[b],
                &mut kv,
                &mut seq,
                0,
                &mut scratch,
                true,
                ctx,
            )
            .unwrap();
            gpu.forward_tokens_gpu_with_lora(
                &[step1[b]],
                &mut kv,
                &mut seq,
                prompts[b].len(),
                &mut scratch,
                true,
                ctx,
            )
            .unwrap();
            lora_ref.push(gpu.read_logits(&scratch).unwrap()[..vocab].to_vec());
        }
    }

    let delta_vs_base: f32 = lora_ref[1]
        .iter()
        .zip(base_ref_s1[1].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        delta_vs_base > 1e-3,
        "expected synthetic LoRA to measurably alter logits, got max_diff={delta_vs_base}"
    );

    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        let mut s0 = kv.new_sequence(&dev);
        let mut s1 = kv.new_sequence(&dev);
        let mut s2 = kv.new_sequence(&dev);
        let mut s3 = kv.new_sequence(&dev);
        {
            let seqs_mut = [&mut s0, &mut s1, &mut s2, &mut s3];
            for (b, seq) in seqs_mut.into_iter().enumerate() {
                let ctx = slot_names[b]
                    .as_deref()
                    .and_then(|n| reg.get(n))
                    .map(LoraRuntimeContext::Single);
                gpu.forward_tokens_gpu_with_lora(
                    &prompts[b],
                    &mut kv,
                    seq,
                    0,
                    &mut scratch,
                    true,
                    ctx,
                )
                .unwrap();
            }
        }
        let mut seqs_ref = [&mut s0, &mut s1, &mut s2, &mut s3];
        let ctx = LoraRuntimeContext::BatchBgmv {
            registry: &reg,
            slot_adapters: &slot_names,
        };
        gpu.forward_decode_batch_logits_gpu_with_lora(
            &step1,
            &mut kv,
            &mut seqs_ref,
            &mut scratch,
            Some(ctx),
        )
        .unwrap();
        let got = gpu.read_batch_logits(&scratch, 4).unwrap();
        for b in 0..4 {
            let row = &got[b * vocab..(b + 1) * vocab];
            assert_logits_close(&format!("qwen4_b4_bgmv_slot{b}"), row, &lora_ref[b], 1e-3);
        }
    }

    let _ = std::fs::remove_file(lora_a_path);
    let _ = std::fs::remove_file(lora_b_path);
}
