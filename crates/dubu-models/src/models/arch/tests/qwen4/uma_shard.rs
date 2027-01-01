use super::*;

#[test]
pub(in super::super) fn synthetic_qwen4_uma_shard_uprog24_q8_ple_parity() {
    use crate::models::arch::{cpu_load_3d_slices, cpu_load_matrix};
    use crate::models::weights::read_f32_vector;
    use dubu_core::core::{
        DType, ShardWriter, quantize_q8_0_row, quantize_uprog24, repack_q8_0_multi_bytes,
    };

    let n_trunk = 2usize;
    let total_blocks = 3usize;
    let h = 128usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let hc = 4usize;
    let hc_lr = 32usize;
    let d_conv = 4usize;
    let nkh = 2usize;
    let nvh = 4usize;
    let dk = 128usize;
    let dv = 128usize;
    let conv_ch = nkh * dk * 2 + nvh * dv;
    let val_dim = nvh * dv;
    let idx_h = 2usize;
    let idx_d = 64usize;
    let kpool = 4usize;
    let n_exp = 4usize;
    let n_used = 2usize;
    let e_inter = 64usize;
    let s_inter = 64usize;
    let vocab = 64usize;
    let ple_vocab = 24usize;
    let ple_dim = 32usize;
    let ple_ngram = 3usize;
    let ple_hpn = 2usize;
    let p_heads = (ple_ngram - 1) * ple_hpn;
    let ple_kern = 4usize;

    let mut rng = Rng::new(0x9E4A_B10Cu64);
    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", total_blocks as u32);
    w.add_u32("qwen4exp.nextn_predict_layers", 1);
    w.add_u32("qwen4exp.embedding_length", h as u32);
    w.add_u32("qwen4exp.feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", s_inter as u32);
    w.add_u32("qwen4exp.expert_count", n_exp as u32);
    w.add_u32("qwen4exp.expert_used_count", n_used as u32);
    w.add_u32("qwen4exp.attention.head_count", nh as u32);
    w.add_u32("qwen4exp.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen4exp.attention.key_length", hd as u32);
    w.add_u32("qwen4exp.rope.dimension_count", rot_dim as u32);
    w.add_f32("qwen4exp.rope.freq_base", 10_000_000.0);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("qwen4exp.hyper_connection.count", hc as u32);
    w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lr as u32);
    w.add_u32_array("qwen4exp.attention.recurrent_layers", &[1, 0, 0]);
    w.add_u32_array(
        "qwen4exp.attention.compress_ratios",
        &[0, kpool as u32, kpool as u32],
    );
    w.add_u32("qwen4exp.ssm.conv_kernel", d_conv as u32);
    w.add_u32("qwen4exp.ssm.group_count", nkh as u32);
    w.add_u32("qwen4exp.ssm.time_step_rank", nvh as u32);
    w.add_u32("qwen4exp.ssm.state_size", dk as u32);
    w.add_u32("qwen4exp.attention.indexer.head_count", idx_h as u32);
    w.add_u32("qwen4exp.attention.indexer.key_length", idx_d as u32);
    w.add_u32("qwen4exp.attention.indexer.top_k", 8);
    w.add_u32_array("qwen4exp.ple.layers", &[1]);
    w.add_u32("qwen4exp.ple.ngram_size", ple_ngram as u32);
    w.add_u32("qwen4exp.ple.heads_per_ngram", ple_hpn as u32);
    w.add_u64_array("qwen4exp.ple.layer_multipliers", &[13, 97, 193]);
    w.add_u64_array("qwen4exp.ple.head_vocab_sizes", &[6, 6, 6, 6]);
    w.add_u64_array("qwen4exp.ple.head_offsets", &[0, 6, 12, 18]);
    w.add_u32("qwen4exp.ple.eos_token_id", 2);
    w.add_u32("qwen4exp.ple.image_token_id", 5);
    w.add_u32("qwen4exp.ple.conv_kernel", ple_kern as u32);

    w.add_mat_q8("token_embd.weight", h, vocab, &mut rng, 0.2);
    w.add_mat_q8("output.weight", h, vocab, &mut rng, 0.2);
    w.add_vec("output_hc_norm.weight", &rng.norm_vec(hc * h));
    w.add_mat_q8("output_hc_down.weight", hc * h, hc_lr, &mut rng, 0.15);
    w.add_mat_q8("output_hc_up.weight", hc_lr, hc * h, &mut rng, 0.15);
    w.add_mat_q8(
        "per_layer_token_embd.weight",
        ple_dim,
        ple_vocab,
        &mut rng,
        0.2,
    );
    w.add_vec("per_layer_token_embd.scale", &[0.75]);

    let add_real_hc = |wb: &mut GgufBuilder, prefix: &str, r: &mut Rng| {
        wb.add_vec(&format!("{prefix}_norm.weight"), &r.norm_vec(hc * h));
        wb.add_mat_q8(
            &format!("{prefix}_down_inject.weight"),
            hc * h,
            hc_lr + hc,
            r,
            0.15,
        );
        wb.add_mat_q8(&format!("{prefix}_up.weight"), hc_lr, hc * h, r, 0.15);
    };
    let add_real_moe = |wb: &mut GgufBuilder, l: usize, r: &mut Rng| {
        wb.add_mat(&format!("blk.{l}.ffn_gate_inp.weight"), h, n_exp, r, 0.25);
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_exp,
            r,
            0.2,
        );
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_exp,
            r,
            0.2,
        );
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_exp,
            r,
            0.2,
        );
        wb.add_mat_q8(
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
            r,
            0.2,
        );
        wb.add_mat_q8(&format!("blk.{l}.ffn_up_shexp.weight"), h, s_inter, r, 0.2);
        wb.add_mat_q8(
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
            r,
            0.2,
        );
        wb.add_vec(
            &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            &r.vec(h, 0.15),
        );
    };

    add_real_hc(&mut w, "blk.0.hc_attn", &mut rng);
    w.add_mat_q8(
        "blk.0.attn_qkv_gate.weight",
        h,
        conv_ch + val_dim,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.0.ssm_beta_alpha.weight", h, 2 * nvh, &mut rng, 0.15);
    w.add_vec("blk.0.ssm_dt.bias", &rng.vec(nvh, 0.1));
    let mut sa = rng.vec(nvh, 0.05);
    for x in &mut sa {
        *x = -x.abs() - 0.02;
    }
    w.add_vec("blk.0.ssm_a", &sa);
    w.add_vec("blk.0.ssm_conv1d.weight", &rng.vec(conv_ch * d_conv, 0.15));
    w.add_vec("blk.0.ssm_norm.weight", &rng.norm_vec(dv));
    w.add_mat_q8("blk.0.ssm_out.weight", val_dim, h, &mut rng, 0.15);
    add_real_hc(&mut w, "blk.0.hc_ffn", &mut rng);
    add_real_moe(&mut w, 0, &mut rng);

    add_real_hc(&mut w, "blk.1.hc_attn", &mut rng);
    w.add_mat_q8("blk.1.attn_q.weight", h, 2 * nh * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_k.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_v.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_output.weight", nh * hd, h, &mut rng, 0.15);
    w.add_vec("blk.1.attn_q_norm.weight", &rng.norm_vec(hd));
    w.add_vec("blk.1.attn_k_norm.weight", &rng.norm_vec(hd));
    w.add_mat_q8(
        "blk.1.indexer.q_proj.weight",
        h,
        idx_h * idx_d,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.1.indexer.k_proj.weight", h, idx_d, &mut rng, 0.15);
    w.add_vec("blk.1.indexer.q_norm.weight", &rng.norm_vec(idx_d));
    w.add_vec("blk.1.indexer.k_norm.weight", &rng.norm_vec(idx_d));
    w.add_mat_q8(
        "blk.1.ple_key.weight",
        p_heads * ple_dim,
        hc * h,
        &mut rng,
        0.15,
    );
    w.add_mat_q8(
        "blk.1.ple_value.weight",
        p_heads * ple_dim,
        h,
        &mut rng,
        0.15,
    );
    w.add_vec("blk.1.ple_norm_key.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_norm_query.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_norm_conv.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_conv1d.weight", &rng.vec(ple_kern * hc * h, 0.1));
    add_real_hc(&mut w, "blk.1.hc_ffn", &mut rng);
    add_real_moe(&mut w, 1, &mut rng);

    w.add_mat_q8("blk.2.nextn.eh_proj.weight", 2 * h, h, &mut rng, 0.15);
    w.add_vec("blk.2.nextn.enorm.weight", &rng.norm_vec(h));
    w.add_vec("blk.2.nextn.hnorm.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.2.nextn.hc_head_norm.weight", &rng.norm_vec(hc * h));
    w.add_mat_q8(
        "blk.2.nextn.hc_head_down.weight",
        hc * h,
        hc_lr,
        &mut rng,
        0.15,
    );
    w.add_mat_q8(
        "blk.2.nextn.hc_head_up.weight",
        hc_lr,
        hc * h,
        &mut rng,
        0.15,
    );
    add_real_hc(&mut w, "blk.2.nextn.hc_attn", &mut rng);
    w.add_mat_q8("blk.2.attn_q.weight", h, 2 * nh * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_k.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_v.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_output.weight", nh * hd, h, &mut rng, 0.15);
    w.add_vec("blk.2.attn_q_norm.weight", &rng.norm_vec(hd));
    w.add_vec("blk.2.attn_k_norm.weight", &rng.norm_vec(hd));
    w.add_mat_q8(
        "blk.2.indexer.q_proj.weight",
        h,
        idx_h * idx_d,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.2.indexer.k_proj.weight", h, idx_d, &mut rng, 0.15);
    w.add_vec("blk.2.indexer.q_norm.weight", &rng.norm_vec(idx_d));
    w.add_vec("blk.2.indexer.k_norm.weight", &rng.norm_vec(idx_d));
    add_real_hc(&mut w, "blk.2.nextn.hc_ffn", &mut rng);
    add_real_moe(&mut w, 2, &mut rng);

    let (_guard, gguf) = w.open("qwen4_shard_src");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let cpu = CpuQwen4Model::from_gguf(&gguf, cfg.clone()).unwrap();

    let shard_path =
        std::env::temp_dir().join(format!("uma_qwen4_uprog24_{}.dubu", std::process::id()));
    {
        let meta_json = serde_json::json!({ "config": cfg });
        let mut sw = ShardWriter::create(
            &shard_path,
            "qwen4",
            0,
            1,
            "tp",
            "qwen4-uprog24-hq",
            meta_json,
        )
        .unwrap();
        for (name, info) in &gguf.tensors {
            if info.dims.len() == 1 {
                let v = read_f32_vector(&gguf, name).unwrap();
                sw.add_tensor(
                    name,
                    DType::F32,
                    vec![v.len()],
                    v.len(),
                    None,
                    &[("data", bytemuck::cast_slice(&v))],
                )
                .unwrap();
            } else if info.dims.len() == 2 {
                let (rows, cols) = info.matrix_shape().unwrap();
                let mat = cpu_load_matrix(&gguf, name).unwrap();
                if cols.is_multiple_of(32) {
                    let mut raw_q8 = Vec::new();
                    for r in 0..rows {
                        raw_q8.extend_from_slice(
                            &quantize_q8_0_row(&mat[r * cols..(r + 1) * cols]).unwrap(),
                        );
                    }
                    let rep = repack_q8_0_multi_bytes(&[(&raw_q8, rows)], cols, false).unwrap();
                    sw.add_tensor(
                        name,
                        DType::Q8_0,
                        vec![rows, cols],
                        rows,
                        None,
                        &[
                            ("qs", bytemuck::cast_slice(&rep.qs)),
                            ("scales", bytemuck::cast_slice(&rep.scales)),
                        ],
                    )
                    .unwrap();
                } else {
                    sw.add_tensor(
                        name,
                        DType::F32,
                        vec![rows, cols],
                        rows,
                        None,
                        &[("data", bytemuck::cast_slice(&mat))],
                    )
                    .unwrap();
                }
            } else if info.dims.len() == 3 {
                let (n_e, sr, sc) = info.shape_3d().unwrap();
                let slices = cpu_load_3d_slices(&gguf, name).unwrap();
                let mut phi = Vec::new();
                let mut plo = Vec::new();
                let mut psc = Vec::new();
                let mut padded = 0;
                for s in &slices {
                    let rep = quantize_uprog24(s, sr, sc).unwrap();
                    padded = rep.padded_rows;
                    phi.extend_from_slice(&rep.plane_hi);
                    plo.extend_from_slice(&rep.plane_lo);
                    psc.extend_from_slice(&rep.scales);
                }
                sw.add_tensor(
                    name,
                    DType::DQ4,
                    vec![n_e, sr, sc],
                    padded,
                    None,
                    &[
                        ("plane_hi", bytemuck::cast_slice(&phi)),
                        ("plane_lo", bytemuck::cast_slice(&plo)),
                        ("scales", bytemuck::cast_slice(&psc)),
                    ],
                )
                .unwrap();
            }
        }
        sw.finish().unwrap();
    }

    let dev = gpu_device();
    let shard = dubu_core::core::ShardFile::open(&shard_path).unwrap();
    let gpu =
        TransformerModel::from_uma_shard_dist(dev.clone(), &shard, &LoadOptions::default(), None)
            .unwrap();
    assert_eq!(gpu.config.n_layers, n_trunk);
    let kv_cfg = gpu
        .config
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut scratch = ExecutionScratch::new(&dev, &gpu.config, 24);

    let mut seq = kv.new_sequence(&dev);
    let short_prompt = [1u32, 4, 7, 2, 11, 3];
    let (gpu_prefill, hc_state) = gpu
        .forward_qwen4_with_mtp_state(&short_prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (cpu_prefill, _) = cpu.forward_with_mtp(&short_prompt, None);
    let dot: f32 = gpu_prefill
        .iter()
        .zip(cpu_prefill.iter())
        .map(|(a, b)| a * b)
        .sum();
    let n1: f32 = gpu_prefill.iter().map(|v| v * v).sum::<f32>().sqrt();
    let n2: f32 = cpu_prefill.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos = dot / (n1 * n2).max(1e-6);
    assert!(cos > 0.96, "qwen4 shard uprog24 prefill cos={cos}");

    let nt = argmax(&gpu_prefill) as u32;
    let (gpu_mtp, _) = gpu
        .forward_mtp_logits_gpu(nt, &hc_state, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (_, cpu_mtp) = cpu.forward_with_mtp(&short_prompt, Some(nt));
    let cpu_mtp_v = cpu_mtp.unwrap();
    let dot_m: f32 = gpu_mtp
        .iter()
        .zip(cpu_mtp_v.iter())
        .map(|(a, b)| a * b)
        .sum();
    let m1: f32 = gpu_mtp.iter().map(|v| v * v).sum::<f32>().sqrt();
    let m2: f32 = cpu_mtp_v.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos_m = dot_m / (m1 * m2).max(1e-6);
    assert!(cos_m > 0.96, "qwen4 shard uprog24 mtp cos={cos_m}");
    kv.free_sequence(&mut seq);

    // Regression: batch = 3..=4 speculative verify + verify_ckpts rollback must match sequential decode.
    for verify_batch in [3usize, 4usize] {
        let verify_seq: Vec<u32> = (0..verify_batch)
            .map(|i| ((nt as usize + i * 5) % vocab) as u32)
            .collect();
        let mut seq_ref = kv.new_sequence(&dev);
        let mut seq_ver = kv.new_sequence(&dev);
        let mut seq_chk = kv.new_sequence(&dev);
        gpu.forward_tokens_gpu(&short_prompt, &mut kv, &mut seq_ref, 0, &mut scratch, false)
            .unwrap();
        gpu.forward_tokens_gpu(&short_prompt, &mut kv, &mut seq_ver, 0, &mut scratch, false)
            .unwrap();
        gpu.forward_tokens_gpu(&short_prompt, &mut kv, &mut seq_chk, 0, &mut scratch, false)
            .unwrap();

        let mut seq_toks = Vec::with_capacity(verify_batch);
        let mut seq_logits = Vec::with_capacity(verify_batch * vocab);
        for (i, &tok) in verify_seq.iter().enumerate() {
            gpu.forward_tokens_gpu(
                &[tok],
                &mut kv,
                &mut seq_ref,
                short_prompt.len() + i,
                &mut scratch,
                true,
            )
            .unwrap();
            let l = dev.read_f32(&scratch.logits).unwrap();
            seq_toks.push(argmax(&l) as u32);
            seq_logits.extend_from_slice(&l);
        }

        let mut ckpts: Vec<dubu_kv::kv::RecurrentStateSnapshot> =
            (0..verify_batch - 1).map(|_| Default::default()).collect();
        let got_ver_toks = gpu
            .forward_verify_last_k_with_ckpts(
                &verify_seq,
                &mut kv,
                &mut seq_ver,
                short_prompt.len(),
                &mut scratch,
                Some(&mut ckpts),
            )
            .unwrap();
        let ver_logits = dev.read_f32(&scratch.verify_logits).unwrap();
        let mad_v: f32 = ver_logits[..verify_batch * vocab]
            .iter()
            .zip(seq_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            mad_v < 0.1,
            "qwen4 verify batch={verify_batch} logit mad={mad_v}"
        );
        assert_eq!(
            got_ver_toks, seq_toks,
            "qwen4 verify batch={verify_batch} argmax mismatch"
        );

        // Rollback after accepting 1 draft token (kept verify_seq[0..=1]) and decode bonus token 17.
        seq_ver.restore_recurrent_states(&dev, &ckpts[1]);
        kv.rollback(&mut seq_ver, short_prompt.len() + 2);
        gpu.forward_tokens_gpu(
            &[17u32],
            &mut kv,
            &mut seq_ver,
            short_prompt.len() + 2,
            &mut scratch,
            true,
        )
        .unwrap();
        let resumed_logits = dev.read_f32(&scratch.logits).unwrap();

        for (i, &tok) in [verify_seq[0], verify_seq[1], 17u32].iter().enumerate() {
            gpu.forward_tokens_gpu(
                &[tok],
                &mut kv,
                &mut seq_chk,
                short_prompt.len() + i,
                &mut scratch,
                true,
            )
            .unwrap();
        }
        let chk_logits = dev.read_f32(&scratch.logits).unwrap();
        let mad_r: f32 = resumed_logits
            .iter()
            .zip(chk_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            mad_r < 0.05 && argmax(&resumed_logits) == argmax(&chk_logits),
            "qwen4 verify rollback resume mismatch batch={verify_batch} mad={mad_r}"
        );
        kv.free_sequence(&mut seq_ref);
        kv.free_sequence(&mut seq_ver);
        kv.free_sequence(&mut seq_chk);
    }

    let _ = std::fs::remove_file(&shard_path);
}
