use super::*;

use crate::models::arch::inkling2::CpuInkling2Model;
use crate::models::config::{ModelArch, ModelConfig};
use crate::models::model::TransformerModel;
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::LoadOptions;
use dubu_kv::kv::{KvDType, PagedKvCache};

mod config_hf;
mod flat_tp2;
mod uma_shard;

#[test]
pub(super) fn synthetic_inkling2_loop_attnres_relpos_shortconv_situ_moe_parity() {
    let mut rng = Rng::new(4004);
    let h = 16usize;
    let emb_rows = 32usize;
    let vocab_unpadded = 22usize;
    let n_layers = 3usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 3usize;
    let n_experts = 4usize;
    let e_inter = 8usize;
    let loop_rank = 6usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2_loop");
    w.add_u32("inkling2_loop.block_count", n_layers as u32);
    w.add_u32("inkling2_loop.embedding_length", h as u32);
    w.add_u32("inkling2_loop.feed_forward_length", e_inter as u32);
    w.add_u32("inkling2_loop.expert_feed_forward_length", e_inter as u32);
    w.add_u32("inkling2_loop.expert_count", n_experts as u32);
    w.add_u32("inkling2_loop.expert_used_count", 2);
    w.add_u32("inkling2_loop.attention.head_count", nh as u32);
    w.add_u32("inkling2_loop.attention.head_count_kv", nkv as u32);
    w.add_u32("inkling2_loop.attention.key_length", hd as u32);
    w.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("inkling2_loop.sliding_window_pattern", &[true, false, true]);
    w.add_u32("inkling2_loop.attention.sliding_window", 4);
    w.add_u32("inkling2_loop.attention.relative_extent", rel_extent as u32);
    w.add_u32("inkling2_loop.attention_residual.block_size", 2);
    w.add_u32("inkling2_loop.shortconv.l_cache", k_conv as u32);
    w.add_u32("inkling2_loop.loop.start", 1);
    w.add_u32("inkling2_loop.loop.end", 2);
    w.add_u32("inkling2_loop.loop.count", 2);
    w.add_u32("inkling2_loop.vocab_size", vocab_unpadded as u32);
    w.add_f32("inkling2_loop.final_logit_softcapping", 25.0);

    w.add_mat("token_embd.weight", h, emb_rows, &mut rng, 0.25);
    w.add_mat("output.weight", h, emb_rows, &mut rng, 0.25);
    w.add_vec("tok_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_res_query.weight", &rng.vec(h, 0.2));

    for l in 0..n_layers {
        let is_swa = l % 2 == 0;
        w.add_mat(&format!("blk.{l}.attn_q.weight"), h, nh * hd, &mut rng, 0.2);
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_gate.weight"),
            h,
            nh * hd,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_sink_proj.weight"),
            h,
            nh,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_rel.weight"),
            h,
            nh * n_rel,
            &mut rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.attn_rel_bias.weight"),
            &rng.vec(n_rel * (rel_extent - 1), 0.2),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_v_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.ffn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );

        if is_swa {
            w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
            if l > 0 {
                w.add_vec(&format!("blk.{l}.attn_res_query.weight"), &rng.vec(h, 0.2));
            }
        } else {
            w.add_vec(&format!("blk.{l}.attn_q_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_k_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_v_inp_norm.weight"), &rng.norm_vec(h));
            w.add_mat(
                &format!("blk.{l}.attn_k_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.2,
            );
            w.add_mat(
                &format!("blk.{l}.attn_v_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.2,
            );
            w.add_vec(
                &format!("blk.{l}.attn_res_query.weight"),
                &rng.vec(3 * h, 0.2),
            );
        }

        w.add_vec(&format!("blk.{l}.ffn_res_query.weight"), &rng.vec(h, 0.2));
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.2,
        );
        // Exercise merged 3D `ffn_gate_up_exps.weight` path
        w.add_3d(
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            h,
            2 * e_inter,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.2,
        );
    }

    // Loop controller weights for core layer `il = 1`
    w.add_vec("blk.1.loop_msg_query.weight", &rng.vec(4 * h, 0.2));
    for nm in ["q", "k", "v", "ffn"] {
        w.add_mat(
            &format!("blk.1.loop_{nm}_ctrl_down.weight"),
            2 * h,
            loop_rank,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.1.loop_{nm}_ctrl_gain.weight"),
            loop_rank,
            h,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.1.loop_{nm}_ctrl_forget.weight"),
            loop_rank,
            h,
            &mut rng,
            0.2,
        );
    }

    let (_guard, mut gguf) = w.open("inkling2_loop");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Inkling2Loop);
    assert_eq!(cfg.frontier.inkling2.vocab_unpadded, vocab_unpadded);

    assert_eq!(cfg.frontier.inkling2.attn_res_block_size, 2);
    CpuInkling2Model::from_gguf(&gguf, cfg).unwrap();

    // The Mini export uses the padded vocabulary size alongside its valid token count.
    let norm = gguf.tensors.remove("tok_norm.weight").unwrap();
    gguf.tensors.insert("token_embd_norm.weight".into(), norm);
    let kv = &mut gguf.metadata.kv;
    kv.remove("inkling2_loop.attention_residual.block_size");
    kv.insert(
        "inkling2_loop.attn_res.block_size".into(),
        dubu_core::gguf::GgufValue::U32(2),
    );
    kv.insert(
        "inkling2_loop.vocab_size".into(),
        dubu_core::gguf::GgufValue::U32(emb_rows as u32),
    );
    kv.insert(
        "inkling2_loop.vocab_size_unpadded".into(),
        dubu_core::gguf::GgufValue::U32(vocab_unpadded as u32),
    );
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.frontier.inkling2.attn_res_block_size, 2);
    assert_eq!(cfg.frontier.inkling2.vocab_unpadded, vocab_unpadded);
    let cpu = CpuInkling2Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    let prompt = [1u32, 4, 2];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let logits = gpu.read_logits(&scratch).unwrap();
    assert!(
        logits[vocab_unpadded..emb_rows]
            .iter()
            .all(|&x| x == -1.0e30)
    );
    let gpu_prefill = logits[..vocab_unpadded].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("inkling2_loop prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    gpu.forward_logits_gpu(&[5u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..vocab_unpadded].to_vec();
    let cpu_dec = cpu.forward(&[1, 4, 2, 5]);
    assert_logits_close("inkling2_loop decode", &gpu_dec, &cpu_dec, 5e-2);
}

#[test]
pub(super) fn inkling2_single_node_q8_gguf_loads_packed_moe_and_matches_cpu() {
    let mut rng = Rng::new(4042);
    let h = 64usize;
    let emb_rows = 32usize;
    let vocab_unpadded = 24usize;
    let n_layers = 2usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 32usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 3usize;
    let n_experts = 4usize;
    let e_inter = 32usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2_loop");
    w.add_u32("inkling2_loop.block_count", n_layers as u32);
    w.add_u32("inkling2_loop.embedding_length", h as u32);
    w.add_u32("inkling2_loop.feed_forward_length", e_inter as u32);
    w.add_u32("inkling2_loop.expert_feed_forward_length", e_inter as u32);
    w.add_u32("inkling2_loop.expert_count", n_experts as u32);
    w.add_u32("inkling2_loop.expert_used_count", 2);
    w.add_u32("inkling2_loop.attention.head_count", nh as u32);
    w.add_u32("inkling2_loop.attention.head_count_kv", nkv as u32);
    w.add_u32("inkling2_loop.attention.key_length", hd as u32);
    w.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("inkling2_loop.sliding_window_pattern", &[true, false]);
    w.add_u32("inkling2_loop.attention.sliding_window", 4);
    w.add_u32("inkling2_loop.attention.relative_extent", rel_extent as u32);
    w.add_u32("inkling2_loop.attention_residual.block_size", 2);
    w.add_u32("inkling2_loop.shortconv.l_cache", k_conv as u32);
    w.add_u32("inkling2_loop.vocab_size", emb_rows as u32);
    w.add_u32("inkling2_loop.vocab_size_unpadded", vocab_unpadded as u32);
    w.add_f32("inkling2_loop.final_logit_softcapping", 25.0);

    w.add_mat("token_embd.weight", h, emb_rows, &mut rng, 0.2);
    w.add_mat("output.weight", h, emb_rows, &mut rng, 0.2);
    w.add_vec("token_embd_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_res_query.weight", &rng.vec(h, 0.2));

    for l in 0..n_layers {
        let is_swa = l == 0;
        w.add_mat(
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_gate.weight"),
            h,
            nh * hd,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_sink_proj.weight"),
            h,
            nh,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.attn_rel.weight"),
            h,
            nh * n_rel,
            &mut rng,
            0.15,
        );
        w.add_vec(
            &format!("blk.{l}.attn_rel_bias.weight"),
            &rng.vec(n_rel * (rel_extent - 1), 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_v_conv.weight"),
            &rng.vec(k_conv * nkv * hd, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.attn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        w.add_vec(
            &format!("blk.{l}.ffn_post_conv.weight"),
            &rng.vec(k_conv * h, 0.15),
        );
        if is_swa {
            w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        } else {
            w.add_vec(&format!("blk.{l}.attn_q_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_k_inp_norm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("blk.{l}.attn_v_inp_norm.weight"), &rng.norm_vec(h));
            w.add_mat(
                &format!("blk.{l}.attn_k_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.15,
            );
            w.add_mat(
                &format!("blk.{l}.attn_v_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.15,
            );
            w.add_vec(
                &format!("blk.{l}.attn_res_query.weight"),
                &rng.vec(3 * h, 0.15),
            );
        }
        w.add_vec(&format!("blk.{l}.ffn_res_query.weight"), &rng.vec(h, 0.15));
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.15,
        );
        w.add_3d_q8(
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            h,
            2 * e_inter,
            n_experts,
            &mut rng,
            0.15,
        );
        w.add_3d_q8(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.15,
        );
    }

    let (_guard, gguf) = w.open("inkling2_q8_single");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let cpu = CpuInkling2Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();

    let crate::models::ModelWeightsVariant::Inkling2(ref iw) = gpu.weights.variant else {
        panic!("expected Inkling2 weights");
    };
    for (l, layer) in iw.layers.iter().enumerate() {
        assert!(
            matches!(
                layer.ffn,
                crate::models::arch::inkling2::Inkling2FfnWeights::PackedMoe {
                    gate: crate::models::arch::PackedMoeProj::Q8_0SoA { .. },
                    up: crate::models::arch::PackedMoeProj::Q8_0SoA { .. },
                    down: crate::models::arch::PackedMoeProj::Q8_0SoA { .. },
                    ..
                }
            ),
            "layer {l} expected Q8_0SoA PackedMoe fast path"
        );
    }

    let kv_cfg = cfg.kv_cache_config(&dev.profile, 64, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    let prompt = [1u32, 4, 2];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = gpu.read_logits(&scratch).unwrap()[..vocab_unpadded].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close(
        "inkling2 q8 PackedMoe prefill",
        &gpu_prefill,
        &cpu_prefill,
        2e-2,
    );

    gpu.forward_logits_gpu(&[5u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..vocab_unpadded].to_vec();
    let cpu_dec = cpu.forward(&[1, 4, 2, 5]);
    assert_logits_close("inkling2 q8 PackedMoe decode", &gpu_dec, &cpu_dec, 2e-2);

    let n_layers = iw.layers.len();
    let k_used = cfg.n_experts_used;
    let tok_bytes = iw.tok_norm.as_ref().map_or(0, |b| b.byte_len()) as u64;
    let base_bytes = iw.gpu_bytes(k_used, 1, 0, n_layers);
    let one_exp_bytes = iw.gpu_bytes(1, 1, 0, n_layers);
    assert!(
        one_exp_bytes < base_bytes,
        "expected active gpu_bytes with 1 expert ({one_exp_bytes}) < {k_used} experts ({base_bytes})"
    );
    let two_pass_bytes = iw.gpu_bytes(k_used, 2, 0, n_layers);
    let ctrl_bytes: u64 = iw.loop_ctrls.iter().map(|c| c.gpu_bytes()).sum();
    assert_eq!(
        two_pass_bytes,
        base_bytes * 2 + ctrl_bytes - tok_bytes,
        "expected 2-pass gpu_bytes to count loop_ctrls once and core layers twice without duplicating tok_norm"
    );
}
