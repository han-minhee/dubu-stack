use super::*;

use crate::models::arch::ling3::CpuLing3Model;
use crate::models::model::TransformerModel;
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::LoadOptions;
use dubu_core::gguf::GgufFile;
use dubu_kernels::kernels::deltanet;
use dubu_kv::kv::{KvDType, PagedKvCache};

fn build_synthetic_ling3_gguf(tag: &str, seed: u64) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(seed);
    let h = 64usize;
    let vocab = 32usize;
    let n_layers = 3usize;
    let n_heads = 2usize;
    let kda_d = 32usize;
    let kda_ch = n_heads * kda_d;
    let kda_ck = 4usize;
    let q_lora = 32usize;
    let kv_lora = 64usize;
    let qk_nope = 32usize;
    let rope_dim = 32usize;
    let key_mla = qk_nope + rope_dim;
    let v_dim = 32usize;
    let abs_dim = kv_lora + rope_dim;
    let idx_nh = 2usize;
    let idx_dim = 32usize;
    let ratio = 2usize;
    let index_topk = 4usize; // budget = 2 -> sparse activates at total >= 6
    let dense_inter = 64usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let exp_inter = 64usize;
    let shexp_inter = 64usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "ling3");
    w.add_u32("ling3.block_count", n_layers as u32);
    w.add_u32("ling3.context_length", 256);
    w.add_u32("ling3.embedding_length", h as u32);
    w.add_u32("ling3.feed_forward_length", dense_inter as u32);
    w.add_u32("ling3.leading_dense_block_count", 1);
    w.add_u32("ling3.attention.head_count", n_heads as u32);
    w.add_u32("ling3.attention.head_count_kv", n_heads as u32);
    w.add_u32("ling3.attention.key_length", kda_d as u32);
    w.add_f32("ling3.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("ling3.rope.freq_base", 10_000.0);
    w.add_bool_array("ling3.attention.is_csa", &[false, false, true]);
    w.add_f32_array("ling3.expert_swiglu_limits", &[0.0, 10.0, 10.0]);
    w.add_f32_array("ling3.shared_swiglu_limits", &[0.0, 10.0, 10.0]);
    w.add_u32("ling3.kda.conv_kernel", kda_ck as u32);
    w.add_u32("ling3.kda.head_dim", kda_d as u32);
    w.add_u32("ling3.kda.num_heads", n_heads as u32);
    w.add_bool("ling3.kda.safe_gate", true);
    w.add_f32("ling3.kda.lower_bound", -5.0);
    w.add_bool("ling3.kda.no_lora", true);
    w.add_u32("ling3.attention.q_lora_rank", q_lora as u32);
    w.add_u32("ling3.attention.kv_lora_rank", kv_lora as u32);
    w.add_u32("ling3.attention.qk_nope_head_dim", qk_nope as u32);
    w.add_u32("ling3.attention.qk_rope_head_dim", rope_dim as u32);
    w.add_u32("ling3.attention.v_head_dim", v_dim as u32);
    w.add_bool("ling3.attention.gated_head_wise", true);
    w.add_u32("ling3.attention.indexer.head_count", idx_nh as u32);
    w.add_u32("ling3.attention.indexer.key_length", idx_dim as u32);
    w.add_u32("ling3.attention.indexer.top_k", index_topk as u32);
    w.add_u32("ling3.attention.indexer.kpool", ratio as u32);
    w.add_bool("ling3.attention.indexer.weighted_pooling", true);
    w.add_f32("ling3.attention.indexer.k_norm_eps", 1e-6);
    w.add_bool("ling3.attention.indexer.rope_interleave", true);
    w.add_u32("ling3.expert_count", n_exp as u32);
    w.add_u32("ling3.expert_used_count", k_used as u32);
    w.add_u32("ling3.expert_feed_forward_length", exp_inter as u32);
    w.add_u32("ling3.expert_shared_count", 1);
    w.add_u32(
        "ling3.expert_shared_feed_forward_length",
        shexp_inter as u32,
    );
    w.add_u32("ling3.moe.n_group", 2);
    w.add_u32("ling3.moe.topk_group", 1);
    w.add_f32("ling3.expert_weights_scale", 2.5);
    w.add_bool("ling3.expert_weights_norm", true);

    w.add_mat_q8("token_embd.weight", h, vocab, &mut rng, 0.15);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_mat_q8("output.weight", h, vocab, &mut rng, 0.15);

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        w.add_vec(&format!("{p}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));

        if l < 2 {
            // KDA layer
            w.add_mat(&format!("{p}.attn_q.weight"), h, kda_ch, &mut rng, 0.12);
            w.add_mat(&format!("{p}.attn_k.weight"), h, kda_ch, &mut rng, 0.12);
            w.add_mat(&format!("{p}.attn_v.weight"), h, kda_ch, &mut rng, 0.12);
            w.add_mat(&format!("{p}.attn_f.weight"), h, kda_ch, &mut rng, 0.12);
            w.add_mat(&format!("{p}.attn_g.weight"), h, kda_ch, &mut rng, 0.12);
            w.add_mat(&format!("{p}.attn_b.weight"), h, n_heads, &mut rng, 0.12);
            w.add_mat(
                &format!("{p}.attn_output.weight"),
                kda_ch,
                h,
                &mut rng,
                0.12,
            );
            w.add_vec(
                &format!("{p}.attn_q_conv1d.weight"),
                &rng.vec(kda_ch * kda_ck, 0.2),
            );
            w.add_vec(
                &format!("{p}.attn_k_conv1d.weight"),
                &rng.vec(kda_ch * kda_ck, 0.2),
            );
            w.add_vec(
                &format!("{p}.attn_v_conv1d.weight"),
                &rng.vec(kda_ch * kda_ck, 0.2),
            );
            w.add_vec(&format!("{p}.attn_a_log.weight"), &rng.vec(n_heads, 0.3));
            w.add_vec(&format!("{p}.attn_dt_bias.weight"), &rng.vec(kda_ch, 0.2));
            w.add_vec(&format!("{p}.attn_o_norm.weight"), &rng.norm_vec(kda_d));
        } else {
            // CSA layer
            w.add_mat(&format!("{p}.attn_q_a.weight"), h, q_lora, &mut rng, 0.12);
            w.add_vec(&format!("{p}.attn_q_a_norm.weight"), &rng.norm_vec(q_lora));
            w.add_mat(
                &format!("{p}.attn_q_b.weight"),
                q_lora,
                n_heads * key_mla,
                &mut rng,
                0.12,
            );
            w.add_mat(
                &format!("{p}.attn_kv_a_mqa.weight"),
                h,
                abs_dim,
                &mut rng,
                0.12,
            );
            w.add_vec(
                &format!("{p}.attn_kv_a_norm.weight"),
                &rng.norm_vec(kv_lora),
            );
            w.add_mat_q8(
                &format!("{p}.attn_k_b.weight"),
                qk_nope,
                n_heads * kv_lora,
                &mut rng,
                0.12,
            );
            w.add_mat_q8(
                &format!("{p}.attn_v_b.weight"),
                kv_lora,
                n_heads * v_dim,
                &mut rng,
                0.12,
            );
            w.add_mat(&format!("{p}.attn_gate.weight"), h, n_heads, &mut rng, 0.12);
            w.add_mat(
                &format!("{p}.attn_output.weight"),
                n_heads * v_dim,
                h,
                &mut rng,
                0.12,
            );
            w.add_mat(
                &format!("{p}.indexer.attn_q_b.weight"),
                q_lora,
                idx_nh * idx_dim,
                &mut rng,
                0.12,
            );
            w.add_mat(
                &format!("{p}.indexer.attn_k.weight"),
                h,
                idx_dim,
                &mut rng,
                0.12,
            );
            w.add_mat(
                &format!("{p}.indexer.attn_k_gate.weight"),
                h,
                idx_dim,
                &mut rng,
                0.12,
            );
            w.add_vec(
                &format!("{p}.indexer.attn_k_gate_ape.weight"),
                &rng.vec(ratio * idx_dim, 0.1),
            );
            w.add_mat(
                &format!("{p}.indexer.proj.weight"),
                h,
                idx_nh,
                &mut rng,
                0.12,
            );
            w.add_vec(
                &format!("{p}.indexer.k_norm.weight"),
                &rng.norm_vec(idx_dim),
            );
            w.add_vec(&format!("{p}.indexer.k_norm.bias"), &rng.vec(idx_dim, 0.05));
        }

        if l == 0 {
            w.add_mat(
                &format!("{p}.ffn_gate.weight"),
                h,
                dense_inter,
                &mut rng,
                0.12,
            );
            w.add_mat(
                &format!("{p}.ffn_up.weight"),
                h,
                dense_inter,
                &mut rng,
                0.12,
            );
            w.add_mat(
                &format!("{p}.ffn_down.weight"),
                dense_inter,
                h,
                &mut rng,
                0.12,
            );
        } else {
            w.add_mat(&format!("{p}.ffn_gate_inp.weight"), h, n_exp, &mut rng, 0.4);
            w.add_vec(&format!("{p}.ffn_gate_inp.bias"), &rng.vec(n_exp, 0.2));
            w.add_3d_q8(
                &format!("{p}.ffn_gate_exps.weight"),
                h,
                exp_inter,
                n_exp,
                &mut rng,
                0.18,
            );
            w.add_3d_q8(
                &format!("{p}.ffn_up_exps.weight"),
                h,
                exp_inter,
                n_exp,
                &mut rng,
                0.18,
            );
            w.add_3d_q8(
                &format!("{p}.ffn_down_exps.weight"),
                exp_inter,
                h,
                n_exp,
                &mut rng,
                0.18,
            );
            w.add_mat(
                &format!("{p}.ffn_gate_shexp.weight"),
                h,
                shexp_inter,
                &mut rng,
                0.18,
            );
            w.add_mat(
                &format!("{p}.ffn_up_shexp.weight"),
                h,
                shexp_inter,
                &mut rng,
                0.18,
            );
            w.add_mat(
                &format!("{p}.ffn_down_shexp.weight"),
                shexp_inter,
                h,
                &mut rng,
                0.18,
            );
        }
    }

    w.open(tag)
}

#[test]
fn ling3_cpu_gpu_parity_kda_csa_dense_sparse_and_verify() {
    let (_tmp, gguf) = build_synthetic_ling3_gguf("ling3_parity", 0x51A7_3301);
    let cpu = CpuLing3Model::from_gguf(&gguf).unwrap();
    let dev = gpu_device();
    let model = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let cfg = &model.config;

    let mut kv = PagedKvCache::new(
        &dev,
        cfg.kv_cache_config_dist(&dev.profile, 64, KvDType::F16, None)
            .unwrap(),
    )
    .unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scr = ExecutionScratch::new(&dev, cfg, 16);

    // Prefill 5 tokens (CSA dense path: total=5 < (budget+1)*ratio=6).
    let prompt = [1u32, 3, 5, 2, 4];
    let cpu_pre = cpu.forward(&prompt);
    kv.ensure_capacity(&dev, &mut seq, prompt.len() + 8)
        .unwrap();
    model
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
        .unwrap();
    assert_eq!(seq.seq_len, prompt.len());
    let gpu_pre = model.read_logits(&scr).unwrap()[..cfg.vocab_size].to_vec();
    assert_logits_close("ling3 prefill (dense CSA)", &gpu_pre, &cpu_pre, 2e-2);

    // Decode 3 more tokens so CSA switches into sparse indexer path at total=6,7,8.
    let mut full_seq = prompt.to_vec();
    for (step, &tok) in [7u32, 11, 13].iter().enumerate() {
        let pos = seq.seq_len;
        full_seq.push(tok);
        let cpu_dec = cpu.forward(&full_seq);
        model
            .forward_logits_gpu(&[tok], &mut kv, &mut seq, pos, &mut scr)
            .unwrap();
        assert_eq!(seq.seq_len, full_seq.len());
        let gpu_dec = model.read_logits(&scr).unwrap()[..cfg.vocab_size].to_vec();
        assert_logits_close(
            &format!("ling3 decode step={step} total={}", full_seq.len()),
            &gpu_dec,
            &cpu_dec,
            3e-2,
        );
    }

    // Verify forward_verify_last_k matches CPU on last 2 tokens starting from a fresh KV sequence.
    let mut kv2 = PagedKvCache::new(
        &dev,
        cfg.kv_cache_config_dist(&dev.profile, 64, KvDType::F16, None)
            .unwrap(),
    )
    .unwrap();
    let mut seq2 = kv2.new_sequence(&dev);
    let mut scr2 = ExecutionScratch::new(&dev, cfg, 16);
    kv2.ensure_capacity(&dev, &mut seq2, full_seq.len() + 4)
        .unwrap();
    model
        .forward_logits_gpu(&full_seq[..6], &mut kv2, &mut seq2, 0, &mut scr2)
        .unwrap();
    let ver_top = model
        .forward_verify_last_k(&full_seq[6..], &mut kv2, &mut seq2, 6, &mut scr2)
        .unwrap();
    let cpu_last = cpu.forward(&full_seq);
    assert_eq!(ver_top.len(), 2);
    assert_eq!(
        ver_top[1],
        argmax(&cpu_last) as u32,
        "ling3 verify_last_k argmax mismatch"
    );
}

#[test]
fn kda_recurrent_step_128_w32_matches_cpu() {
    let dev = gpu_device();
    let mut rng = Rng::new(0x0DA1_2832);
    let batch = 3usize;
    let n_heads = 2usize;
    let d_k = 128usize;
    let d_v = 128usize;
    let q_scale = (d_k as f32).powf(-0.5);
    let lower_bound = -5.0f32;

    let q_h = rng.vec(batch * n_heads * d_k, 0.5);
    let k_h = rng.vec(batch * n_heads * d_k, 0.5);
    let v_h = rng.vec(batch * n_heads * d_v, 0.5);
    let f_h = rng.vec(batch * n_heads * d_k, 0.8);
    let b_h = rng.vec(batch * n_heads, 0.8);
    let a_log_h = rng.vec(n_heads, 0.3);
    let dt_bias_h = rng.vec(n_heads * d_k, 0.3);
    let init_state = rng.vec(n_heads * d_v * d_k, 0.1);

    // CPU reference
    let mut state = init_state.clone();
    let mut cpu_out = vec![0.0f32; batch * n_heads * d_v];
    for t in 0..batch {
        for h in 0..n_heads {
            let off_k = (t * n_heads + h) * d_k;
            let off_v = (t * n_heads + h) * d_v;
            let q_ss: f32 = q_h[off_k..off_k + d_k].iter().map(|z| z * z).sum();
            let k_ss: f32 = k_h[off_k..off_k + d_k].iter().map(|z| z * z).sum();
            let q_inv = q_scale / (q_ss + 1e-6).sqrt();
            let k_inv = 1.0 / (k_ss + 1e-6).sqrt();
            let qn: Vec<f32> = q_h[off_k..off_k + d_k].iter().map(|z| z * q_inv).collect();
            let kn: Vec<f32> = k_h[off_k..off_k + d_k].iter().map(|z| z * k_inv).collect();
            let a_exp = a_log_h[h].exp();
            let beta = 1.0 / (1.0 + (-b_h[t * n_heads + h]).exp());
            let decay: Vec<f32> = (0..d_k)
                .map(|i| {
                    let g_in = f_h[off_k + i] + dt_bias_h[h * d_k + i];
                    let sig = 1.0 / (1.0 + (-(a_exp * g_in)).exp());
                    (lower_bound * sig).exp()
                })
                .collect();
            let sb = h * d_v * d_k;
            for j in 0..d_v {
                let mut pred = 0.0f32;
                for i in 0..d_k {
                    let sv = state[sb + j * d_k + i] * decay[i];
                    state[sb + j * d_k + i] = sv;
                    pred += sv * kn[i];
                }
                let delta = beta * (v_h[off_v + j] - pred);
                let mut acc = 0.0f32;
                for i in 0..d_k {
                    let sv = state[sb + j * d_k + i] + kn[i] * delta;
                    state[sb + j * d_k + i] = sv;
                    acc += sv * qn[i];
                }
                cpu_out[off_v + j] = acc;
            }
        }
    }

    let q_b = dev.create_f32(&q_h);
    let k_b = dev.create_f32(&k_h);
    let v_b = dev.create_f32(&v_h);
    let f_b = dev.create_f32(&f_h);
    let b_b = dev.create_f32(&b_h);
    let a_b = dev.create_f32(&a_log_h);
    let dt_b = dev.create_f32(&dt_bias_h);
    let s_b = dev.create_f32(&init_state);
    let out_b = dev.zeros_f32(batch * n_heads * d_v);

    deltanet::kda_recurrent_step(
        &dev,
        &q_b,
        &k_b,
        &v_b,
        &f_b,
        &b_b,
        &a_b,
        &dt_b,
        &s_b,
        &out_b,
        batch,
        n_heads,
        d_k,
        d_v,
        q_scale,
        true,
        lower_bound,
    );
    let gpu_out = dev.read_f32(&out_b).unwrap();
    let gpu_state = dev.read_f32(&s_b).unwrap();
    let max_out = gpu_out
        .iter()
        .zip(&cpu_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_st = gpu_state
        .iter()
        .zip(&state)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_out < 1e-4, "kda 128 output max diff {max_out}");
    assert!(max_st < 1e-4, "kda 128 state max diff {max_st}");
}
