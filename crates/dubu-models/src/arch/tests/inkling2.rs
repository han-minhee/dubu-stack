#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::deepseek41::CpuDeepSeekV41Model;
#[allow(unused_imports)]
use crate::arch::gemma4::CpuGemma4Model;
#[allow(unused_imports)]
use crate::arch::hy4_flash::CpuHy4FlashModel;
#[allow(unused_imports)]
use crate::arch::inkling2::CpuInkling2Model;
#[allow(unused_imports)]
use crate::arch::minimax_m3::CpuMiniMaxM3Model;
#[allow(unused_imports)]
use crate::arch::qwen4::CpuQwen4Model;
#[allow(unused_imports)]
use crate::config::{ModelArch, ModelConfig};
#[allow(unused_imports)]
use crate::model::TransformerModel;
#[allow(unused_imports)]
use crate::scratch::ExecutionScratch;
#[allow(unused_imports)]
use crate::weights::LoadOptions;
#[allow(unused_imports)]
use dubu_gguf::{GgmlType, GgufFile, GgufValue, GgufWriter};
#[allow(unused_imports)]
use dubu_kernels::{BackendPreference, UmaDevice};
#[allow(unused_imports)]
use dubu_kv::{KvDType, PagedKvCache};
#[allow(unused_imports)]
use std::path::PathBuf;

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
        dubu_gguf::GgufValue::U32(2),
    );
    kv.insert(
        "inkling2_loop.vocab_size".into(),
        dubu_gguf::GgufValue::U32(emb_rows as u32),
    );
    kv.insert(
        "inkling2_loop.vocab_size_unpadded".into(),
        dubu_gguf::GgufValue::U32(vocab_unpadded as u32),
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

    let crate::ModelWeightsVariant::Inkling2(ref iw) = gpu.weights.variant else {
        panic!("expected Inkling2 weights");
    };
    for (l, layer) in iw.layers.iter().enumerate() {
        assert!(
            matches!(
                layer.ffn,
                crate::arch::inkling2::Inkling2FfnWeights::PackedMoe {
                    gate: crate::arch::PackedMoeProj::Q8_0SoA { .. },
                    up: crate::arch::PackedMoeProj::Q8_0SoA { .. },
                    down: crate::arch::PackedMoeProj::Q8_0SoA { .. },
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

#[test]
pub(super) fn inkling_packed_router_and_experts_match_cpu() {
    use dubu_core::DType;
    let (h, width, experts) = (256, 96, 4);
    let mut rng = Rng::new(1212);
    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2_loop");
    w.add_u32("inkling2_loop.block_count", 2);
    w.add_u32("inkling2_loop.embedding_length", h as u32);
    w.add_u32("inkling2_loop.attention.head_count", 4);
    w.add_u32("inkling2_loop.expert_feed_forward_length", width as u32);
    w.add_u32("inkling2_loop.expert_count", experts as u32);
    w.add_u32("inkling2_loop.expert_used_count", 2);
    w.add_f32("inkling2_loop.expert_weights_scale", 8.);
    w.add_mat("token_embd.weight", h, 32, &mut rng, 0.1);
    for (l, dt) in [DType::Q5_1, DType::Q8_0].into_iter().enumerate() {
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            experts,
            &mut rng,
            0.25,
        );
        w.add_vec(
            &format!("blk.{l}.exp_probs_b.bias"),
            &[0.2, -0.1, 0.1, 0.05],
        );
        make_raw_3d(
            DType::Q5_K,
            experts,
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            2 * width,
            h,
            11,
            &mut w,
        );
        make_raw_3d(
            dt,
            experts,
            &format!("blk.{l}.ffn_down_exps.weight"),
            h,
            width,
            37,
            &mut w,
        );
    }
    let (_guard, gguf) = w.open("inkling_packed");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let dev = gpu_device();
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 3);
    for l in 0..2 {
        let gpu = crate::arch::load_frontier_ffn_weights(
            &dev,
            &gguf,
            l,
            &cfg,
            &LoadOptions::default(),
            &mut 0,
        )
        .unwrap();
        assert!(matches!(
            gpu,
            crate::arch::FrontierFfnWeights::InklingPacked { .. }
        ));
        let cpu = crate::arch::cpu_load_frontier_ffn(&gguf, l, &cfg).unwrap();
        for batch in [1, 3] {
            let input = rng.vec(batch * h, 0.125);
            let expected = crate::arch::cpu_forward_ffn(&cfg, &cpu, &input, None, batch);
            let x = dev.create_f32(&input);
            let out = dev.empty_f32(batch * h);
            crate::arch::gpu_forward_ffn(&dev, &cfg, &gpu, &x, None, &out, batch, &mut scratch)
                .unwrap();
            let got = dev.read_f32(&out).unwrap();
            for (a, b) in got.iter().zip(&expected) {
                assert!(
                    (a - b).abs() < 0.002 + 0.001 * b.abs(),
                    "layer {l} batch {batch} got {a} expected {b}"
                );
            }
        }
    }
}

#[test]
pub(super) fn inkling2_flat_config_gguf_and_hf_and_q4h_reject() {
    let mut rng = Rng::new(4101);
    let h = 32usize;
    let emb_rows = 32usize;
    let vocab_unpadded = 22usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 32usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 4usize;
    let n_experts = 4usize;
    let e_inter = 16usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2");
    w.add_u32("inkling2.block_count", n_layers as u32);
    w.add_u32("inkling2.embedding_length", h as u32);
    w.add_u32("inkling2.feed_forward_length", e_inter as u32);
    w.add_u32("inkling2.expert_feed_forward_length", e_inter as u32);
    w.add_u32("inkling2.expert_count", n_experts as u32);
    w.add_u32("inkling2.expert_used_count", 2);
    w.add_u32("inkling2.attention.head_count", nh as u32);
    w.add_u32("inkling2.attention.head_count_kv", nkv as u32);
    w.add_u32("inkling2.attention.key_length", hd as u32);
    w.add_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("inkling2.sliding_window_pattern", &[true, false]);
    w.add_u32("inkling2.attention.sliding_window", 4);
    w.add_u32("inkling2.attention.relative_length", n_rel as u32);
    w.add_u32("inkling2.attention.relative_extent", rel_extent as u32);
    w.add_u32("inkling2.attn_res.block_size", 2);
    w.add_u32("inkling2.shortconv.l_cache", k_conv as u32);
    w.add_f32("inkling2.activation.situ_beta", 4.0);
    w.add_f32("inkling2.activation.situ_linear_beta", 25.0);
    w.add_f32("inkling2.expert_gating_scale", 8.0);
    w.add_u32("inkling2.vocab_size", emb_rows as u32);
    w.add_u32("inkling2.vocab_size_unpadded", vocab_unpadded as u32);
    w.add_f32("inkling2.final_logit_softcapping", 30.0);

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
        w.add_3d(
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            h,
            2 * e_inter,
            n_experts,
            &mut rng,
            0.15,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.15,
        );
    }

    let (_guard, mut gguf) = w.open("inkling2_flat_cfg");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Inkling2);
    assert_eq!(cfg.frontier.inkling2.n_passes, 1);
    assert_eq!(cfg.frontier.inkling2.core_start, 0);
    assert_eq!(cfg.frontier.inkling2.core_end, 0);
    assert_eq!(cfg.frontier.inkling2.attn_res_block_size, 2);
    assert_eq!(cfg.frontier.inkling2.shortconv_kernel, 4);
    assert!((cfg.frontier.inkling2.situ_beta - 4.0).abs() < 1e-6);
    assert!((cfg.frontier.inkling2.situ_linear_beta - 25.0).abs() < 1e-6);
    assert!((cfg.frontier.expert_weights_scale - 8.0).abs() < 1e-6);
    assert_eq!(cfg.frontier.inkling2.vocab_unpadded, vocab_unpadded);
    assert!((cfg.frontier.final_logit_softcap - 30.0).abs() < 1e-6);

    // Check Unsloth / alternate alias keys too.
    let kv = &mut gguf.metadata.kv;
    kv.remove("inkling2.attn_res.block_size");
    kv.remove("inkling2.attention.relative_length");
    kv.remove("inkling2.shortconv.l_cache");
    kv.remove("inkling2.activation.situ_beta");
    kv.remove("inkling2.activation.situ_linear_beta");
    kv.insert(
        "inkling2.attention_residual.block_size".into(),
        dubu_gguf::GgufValue::U32(6),
    );
    kv.insert("inkling2.d_rel".into(), dubu_gguf::GgufValue::U32(16));
    kv.insert(
        "inkling2.shortconv_kernel".into(),
        dubu_gguf::GgufValue::U32(4),
    );
    kv.insert(
        "inkling2.mlp_gate_softcap".into(),
        dubu_gguf::GgufValue::F32(4.0),
    );
    kv.insert(
        "inkling2.mlp_up_softcap".into(),
        dubu_gguf::GgufValue::F32(25.0),
    );
    let cfg_alias = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg_alias.arch, ModelArch::Inkling2);
    assert_eq!(cfg_alias.frontier.inkling2.attn_res_block_size, 6);
    assert_eq!(cfg_alias.frontier.inkling2.n_rel, 16);
    assert_eq!(cfg_alias.frontier.inkling2.shortconv_kernel, 4);
    assert!((cfg_alias.frontier.inkling2.situ_beta - 4.0).abs() < 1e-6);
    assert!((cfg_alias.frontier.inkling2.situ_linear_beta - 25.0).abs() < 1e-6);

    // Check HF config.json parsing for Inkling 2 Small.
    let hf_dir = std::env::temp_dir().join(format!("inkling2_hf_cfg_{}", std::process::id()));
    std::fs::create_dir_all(&hf_dir).unwrap();
    let local_ids: Vec<usize> = (0..48).filter(|l| l % 6 != 5).collect();
    let hf_json = serde_json::json!({
        "architectures": ["Inkling2ForConditionalGeneration"],
        "text_config": {
            "model_type": "inkling2",
            "num_hidden_layers": 48,
            "hidden_size": 4608,
            "intermediate_size": 2304,
            "n_routed_experts": 384,
            "num_experts_per_tok": 8,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window_size": 1024,
            "local_layer_ids": local_ids,
            "n_layers_per_attn_res_block": 6,
            "d_rel": 16,
            "rel_extent": 1024,
            "sconv_kernel_size": 4,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "final_logit_softcapping": 30.0,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058
        }
    });
    std::fs::write(hf_dir.join("config.json"), hf_json.to_string()).unwrap();
    let hf_cfg = ModelConfig::from_hf_dir(&hf_dir).unwrap();
    let _ = std::fs::remove_dir_all(&hf_dir);
    assert_eq!(hf_cfg.arch, ModelArch::Inkling2);
    assert_eq!(hf_cfg.n_layers, 48);
    assert_eq!(hf_cfg.hidden_size, 4608);
    assert_eq!(hf_cfg.expert_intermediate_size, 2304);
    assert_eq!(hf_cfg.n_experts, 384);
    assert_eq!(hf_cfg.n_experts_used, 8);
    assert_eq!(hf_cfg.n_heads, 48);
    assert_eq!(hf_cfg.n_kv_heads, 8);
    assert_eq!(hf_cfg.head_dim, 128);
    assert_eq!(
        hf_cfg
            .frontier
            .sliding_window_pattern
            .iter()
            .filter(|&&b| b)
            .count(),
        40
    );
    assert_eq!(hf_cfg.frontier.inkling2.attn_res_block_size, 6);
    assert_eq!(hf_cfg.frontier.inkling2.n_rel, 16);
    assert_eq!(hf_cfg.frontier.inkling2.rel_extent, 1024);
    assert_eq!(hf_cfg.frontier.inkling2.shortconv_kernel, 4);
    assert_eq!(hf_cfg.frontier.inkling2.vocab_unpadded, 200058);

    // Check Q4H KV cache rejection on Inkling2 runtime.
    let kv_cfg_q4h = cfg
        .kv_cache_config(&gpu_device().profile, 32, KvDType::Q4)
        .unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let mut kv_q4h = PagedKvCache::new(&dev, kv_cfg_q4h).unwrap();
    let mut seq = kv_q4h.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 4);
    let err = gpu
        .forward_logits_gpu(&[1u32, 2], &mut kv_q4h, &mut seq, 0, &mut scratch)
        .unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("Q4") && msg.contains("Q8"),
        "expected Q4 rejection mentioning Q8, got: {msg}"
    );
}

#[test]
pub(super) fn synthetic_inkling2_flat_tp2_pp2_and_verify_last_k_parity() {
    use dubu_dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
    use std::sync::Arc;

    let mut rng = Rng::new(4102);
    let h = 32usize;
    let emb_rows = 32usize;
    let vocab_unpadded = 22usize;
    let n_layers = 4usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 32usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 4usize;
    let n_experts = 4usize;
    let e_inter = 16usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "inkling2");
    w.add_u32("inkling2.block_count", n_layers as u32);
    w.add_u32("inkling2.embedding_length", h as u32);
    w.add_u32("inkling2.feed_forward_length", e_inter as u32);
    w.add_u32("inkling2.expert_feed_forward_length", e_inter as u32);
    w.add_u32("inkling2.expert_count", n_experts as u32);
    w.add_u32("inkling2.expert_used_count", 2);
    w.add_u32("inkling2.attention.head_count", nh as u32);
    w.add_u32("inkling2.attention.head_count_kv", nkv as u32);
    w.add_u32("inkling2.attention.key_length", hd as u32);
    w.add_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array(
        "inkling2.sliding_window_pattern",
        &[true, true, false, true],
    );
    w.add_u32("inkling2.attention.sliding_window", 4);
    w.add_u32("inkling2.attention.relative_length", n_rel as u32);
    w.add_u32("inkling2.attention.relative_extent", rel_extent as u32);
    w.add_u32("inkling2.attn_res.block_size", 2);
    w.add_u32("inkling2.shortconv.l_cache", k_conv as u32);
    w.add_f32("inkling2.activation.situ_beta", 4.0);
    w.add_f32("inkling2.activation.situ_linear_beta", 25.0);
    w.add_f32("inkling2.expert_gating_scale", 8.0);
    w.add_u32("inkling2.vocab_size", emb_rows as u32);
    w.add_u32("inkling2.vocab_size_unpadded", vocab_unpadded as u32);
    w.add_f32("inkling2.final_logit_softcapping", 25.0);

    w.add_mat("token_embd.weight", h, emb_rows, &mut rng, 0.2);
    w.add_mat("output.weight", h, emb_rows, &mut rng, 0.2);
    w.add_vec("token_embd_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("output_res_query.weight", &rng.vec(h, 0.2));

    for l in 0..n_layers {
        let is_swa = l != 2;
        w.add_mat(
            &format!("blk.{l}.attn_q.weight"),
            h,
            nh * hd,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            nkv * hd,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_gate.weight"),
            h,
            nh * hd,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_sink_proj.weight"),
            h,
            nh,
            &mut rng,
            0.18,
        );
        w.add_mat(
            &format!("blk.{l}.attn_rel.weight"),
            h,
            nh * n_rel,
            &mut rng,
            0.18,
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
                0.18,
            );
            w.add_mat(
                &format!("blk.{l}.attn_v_conv_proj.weight"),
                h,
                nkv * k_conv,
                &mut rng,
                0.18,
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
            0.18,
        );
        w.add_vec(
            &format!("blk.{l}.exp_probs_b.bias"),
            &rng.vec(n_experts, 0.05),
        );
        w.add_3d(
            &format!("blk.{l}.ffn_gate_up_exps.weight"),
            h,
            2 * e_inter,
            n_experts,
            &mut rng,
            0.18,
        );
        w.add_vec(
            &format!("blk.{l}.ffn_gate_up_exps.scale"),
            &[0.9, 1.1, 0.85, 1.15],
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            &mut rng,
            0.18,
        );
        w.add_vec(
            &format!("blk.{l}.ffn_down_exps.scale"),
            &[1.05, 0.95, 1.1, 0.9],
        );
    }

    let (_guard, gguf) = w.open("inkling2_flat_tp_pp");
    let dev = gpu_device();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = ref_model
        .config
        .kv_cache_config(&dev.profile, 32, KvDType::F16)
        .unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &ref_model.config, 16);

    let prompt = [1u32, 3, 2, 4, 5];
    let step_tok = [6u32];
    let verify_toks = [7u32, 8, 9];

    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_prefill = ref_model.read_logits(&ref_scr).unwrap()[..vocab_unpadded].to_vec();
    ref_model
        .forward_logits_gpu(
            &step_tok,
            &mut ref_kv,
            &mut ref_seq,
            prompt.len(),
            &mut ref_scr,
        )
        .unwrap();
    let ref_decode = ref_model.read_logits(&ref_scr).unwrap()[..vocab_unpadded].to_vec();
    let ref_verify: Vec<u32> = ref_model
        .forward_verify_last_k(
            &verify_toks,
            &mut ref_kv,
            &mut ref_seq,
            prompt.len() + 1,
            &mut ref_scr,
        )
        .unwrap();
    let argmax = |v: &[f32]| -> u32 {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    for wire in [WireDType::F32, WireDType::Bf16] {
        let comms = create_inproc_world(2, wire);
        let tp_res = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: Arc<dyn CommBackend> = comms[r].clone();
                    let dev_r = dev.clone();
                    let gguf_r = &gguf;
                    s.spawn(move || {
                        let model = TransformerModel::from_gguf_dist(
                            dev_r.clone(),
                            gguf_r,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let kv_cfg = model
                            .config
                            .kv_cache_config_dist(
                                &dev_r.profile,
                                32,
                                KvDType::F16,
                                model.dist.as_ref(),
                            )
                            .unwrap();
                        let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                        let mut seq = kv.new_sequence(&dev_r);
                        let mut scr = ExecutionScratch::new(&dev_r, &model.config, 16);

                        model
                            .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let pre = model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec();
                        model
                            .forward_logits_gpu(
                                &step_tok,
                                &mut kv,
                                &mut seq,
                                prompt.len(),
                                &mut scr,
                            )
                            .unwrap();
                        let dec = model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec();
                        let ver: Vec<u32> = model
                            .forward_verify_last_k(
                                &verify_toks,
                                &mut kv,
                                &mut seq,
                                prompt.len() + 1,
                                &mut scr,
                            )
                            .unwrap();
                        (pre, dec, ver)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });

        let tol = match wire {
            WireDType::F32 => 1e-2,
            WireDType::Bf16 => 5e-2,
        };
        for (rank, (pre, dec, ver)) in tp_res.iter().enumerate() {
            assert_logits_close(
                &format!("inkling2 TP=2 {wire:?} rank{rank} prefill"),
                pre,
                &ref_prefill,
                tol,
            );
            assert_logits_close(
                &format!("inkling2 TP=2 {wire:?} rank{rank} decode"),
                dec,
                &ref_decode,
                tol,
            );
            assert_eq!(argmax(pre), argmax(&ref_prefill));
            assert_eq!(argmax(dec), argmax(&ref_decode));
            assert_eq!(ver, &ref_verify, "inkling2 TP=2 {wire:?} rank{rank} verify");
        }
    }

    // PP=2 across multi-block DepthBank boundaries (layers 0..2 on rank 0, 2..4 on rank 1).
    let comms = create_inproc_world(2, WireDType::F32);
    let pp_res = std::thread::scope(|s| {
        let handles: Vec<_> = (0..2)
            .map(|r| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let dev_r = dev.clone();
                let gguf_r = &gguf;
                s.spawn(move || {
                    let model = TransformerModel::from_gguf_dist(
                        dev_r.clone(),
                        gguf_r,
                        &LoadOptions::default(),
                        Some((comm, ParallelMode::PipelineParallel, None)),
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
                        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
                        .unwrap();
                    let pre = if r == 1 {
                        Some(model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec())
                    } else {
                        None
                    };
                    model
                        .forward_logits_gpu(&step_tok, &mut kv, &mut seq, prompt.len(), &mut scr)
                        .unwrap();
                    let dec = if r == 1 {
                        Some(model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec())
                    } else {
                        None
                    };
                    (pre, dec)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    let pp_pre = pp_res[1].0.as_ref().unwrap();
    let pp_dec = pp_res[1].1.as_ref().unwrap();
    assert_logits_close("inkling2 PP=2 rank1 prefill", pp_pre, &ref_prefill, 1e-2);
    assert_logits_close("inkling2 PP=2 rank1 decode", pp_dec, &ref_decode, 1e-2);
    assert_eq!(argmax(pp_pre), argmax(&ref_prefill));
    assert_eq!(argmax(pp_dec), argmax(&ref_decode));
}

#[test]
pub(super) fn synthetic_inkling2_uma_shard_tp2_mixed_precision_parity() {
    use dubu_core::{
        DType, DubuShardWriter, quantize_q8_0_row, quantize_u2_i8_with_imatrix,
        quantize_u3_sliced_with_imatrix, quantize_uprog24, repack_q8_0_multi_bytes,
    };
    use dubu_dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
    use std::sync::Arc;

    let mut rng = Rng::new(4103);
    let h = 64usize;
    let emb_rows = 64usize;
    let vocab_unpadded = 50usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 32usize;
    let n_rel = 4usize;
    let rel_extent = 5usize;
    let k_conv = 4usize;
    let n_experts = 4usize;
    let e_inter = 128usize;

    let mut cfg_w = GgufBuilder::new();
    cfg_w.add_str("general.architecture", "inkling2");
    cfg_w.add_u32("inkling2.block_count", n_layers as u32);
    cfg_w.add_u32("inkling2.embedding_length", h as u32);
    cfg_w.add_u32("inkling2.feed_forward_length", e_inter as u32);
    cfg_w.add_u32("inkling2.expert_feed_forward_length", e_inter as u32);
    cfg_w.add_u32("inkling2.expert_count", n_experts as u32);
    cfg_w.add_u32("inkling2.expert_used_count", 2);
    cfg_w.add_u32("inkling2.attention.head_count", nh as u32);
    cfg_w.add_u32("inkling2.attention.head_count_kv", nkv as u32);
    cfg_w.add_u32("inkling2.attention.key_length", hd as u32);
    cfg_w.add_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6);
    cfg_w.add_bool_array("inkling2.sliding_window_pattern", &[true, false]);
    cfg_w.add_u32("inkling2.attention.sliding_window", 4);
    cfg_w.add_u32("inkling2.attention.relative_length", n_rel as u32);
    cfg_w.add_u32("inkling2.attention.relative_extent", rel_extent as u32);
    cfg_w.add_u32("inkling2.attn_res.block_size", 2);
    cfg_w.add_u32("inkling2.shortconv.l_cache", k_conv as u32);
    cfg_w.add_f32("inkling2.activation.situ_beta", 4.0);
    cfg_w.add_f32("inkling2.activation.situ_linear_beta", 25.0);
    cfg_w.add_f32("inkling2.expert_gating_scale", 8.0);
    cfg_w.add_u32("inkling2.vocab_size", emb_rows as u32);
    cfg_w.add_u32("inkling2.vocab_size_unpadded", vocab_unpadded as u32);
    cfg_w.add_f32("inkling2.final_logit_softcapping", 30.0);
    cfg_w.add_mat("token_embd.weight", h, emb_rows, &mut rng, 0.01);
    cfg_w.add_mat("output.weight", h, emb_rows, &mut rng, 0.01);
    cfg_w.add_vec("output_norm.weight", &vec![1.0f32; h]);
    let (_cfg_guard, cfg_gguf) = cfg_w.open("inkling2_shard_cfg");
    let cfg = ModelConfig::from_gguf(&cfg_gguf).unwrap();
    let meta_json = serde_json::json!({ "config": cfg });

    let slice_cols = |w: &[f32], rows: usize, total_cols: usize, c0: usize, c_len: usize| {
        let mut out = Vec::with_capacity(rows * c_len);
        for r in 0..rows {
            out.extend_from_slice(&w[r * total_cols + c0..r * total_cols + c0 + c_len]);
        }
        out
    };
    let add_encoded = |writer: &mut DubuShardWriter,
                       name: &str,
                       rows: usize,
                       cols: usize,
                       w: &[f32],
                       dt: DType,
                       axis: Option<u8>| match dt {
        DType::Q8_0 => {
            let mut raw = Vec::new();
            for r in 0..rows {
                raw.extend_from_slice(&quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap());
            }
            let packed = repack_q8_0_multi_bytes(&[(&raw, rows)], cols, false).unwrap();
            writer
                .add_tensor(
                    name,
                    dt,
                    vec![rows, cols],
                    rows,
                    axis,
                    &[
                        ("qs", bytemuck::cast_slice(&packed.qs)),
                        ("scales", bytemuck::cast_slice(&packed.scales)),
                    ],
                )
                .unwrap();
        }
        DType::F32 => {
            writer
                .add_tensor(
                    name,
                    dt,
                    vec![rows, cols],
                    rows,
                    axis,
                    &[("data", bytemuck::cast_slice(w))],
                )
                .unwrap();
        }
        other => panic!("unexpected test 2D dtype {other:?}"),
    };
    let write_2d = |writers: &mut [DubuShardWriter],
                    name: &str,
                    rows: usize,
                    cols: usize,
                    w: &[f32],
                    dt: DType,
                    axis: Option<u8>| {
        let tp = writers.len();
        for (rank, wr) in writers.iter_mut().enumerate() {
            match axis {
                None => add_encoded(wr, name, rows, cols, w, dt, None),
                Some(0) => {
                    let sr = rows / tp;
                    let r0 = rank * sr;
                    add_encoded(
                        wr,
                        name,
                        sr,
                        cols,
                        &w[r0 * cols..(r0 + sr) * cols],
                        dt,
                        Some(0),
                    );
                }
                Some(1) => {
                    let sc = cols / tp;
                    let c0 = rank * sc;
                    let sub = slice_cols(w, rows, cols, c0, sc);
                    add_encoded(wr, name, rows, sc, &sub, dt, Some(1));
                }
                _ => unreachable!(),
            }
        }
    };
    let write_1d_rep = |writers: &mut [DubuShardWriter], name: &str, v: &[f32]| {
        for wr in writers.iter_mut() {
            wr.add_tensor(
                name,
                DType::F32,
                vec![v.len()],
                v.len(),
                None,
                &[("data", bytemuck::cast_slice(v))],
            )
            .unwrap();
        }
    };
    let write_1d_sharded = |writers: &mut [DubuShardWriter], name: &str, v: &[f32]| {
        let tp = writers.len();
        let sl = v.len() / tp;
        for (rank, wr) in writers.iter_mut().enumerate() {
            wr.add_tensor(
                name,
                DType::F32,
                vec![sl],
                sl,
                if tp > 1 { Some(0) } else { None },
                &[("data", bytemuck::cast_slice(&v[rank * sl..(rank + 1) * sl]))],
            )
            .unwrap();
        }
    };

    let pid = std::process::id();
    let p_tp1 = std::env::temp_dir().join(format!("uma_ik2_tp1_{pid}.dubu"));
    let p_r0 = std::env::temp_dir().join(format!("uma_ik2_r0_{pid}.dubu"));
    let p_r1 = std::env::temp_dir().join(format!("uma_ik2_r1_{pid}.dubu"));

    let mut tp1_w = vec![
        DubuShardWriter::create(
            &p_tp1,
            "inkling2",
            0,
            1,
            "tp",
            "inkling2-small-2node-hq",
            meta_json.clone(),
        )
        .unwrap(),
    ];
    let mut tp2_w = vec![
        DubuShardWriter::create(
            &p_r0,
            "inkling2",
            0,
            2,
            "tp",
            "inkling2-small-2node-hq",
            meta_json.clone(),
        )
        .unwrap(),
        DubuShardWriter::create(
            &p_r1,
            "inkling2",
            1,
            2,
            "tp",
            "inkling2-small-2node-hq",
            meta_json.clone(),
        )
        .unwrap(),
    ];

    let tok_emb = rng.vec(emb_rows * h, 0.2);
    let out_w = rng.vec(emb_rows * h, 0.2);
    let tok_norm = rng.norm_vec(h);
    let out_norm = rng.norm_vec(h);
    let out_res = rng.vec(h, 0.2);
    for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
        let axis0 = if writers.len() > 1 { Some(0) } else { None };
        write_2d(
            writers,
            "token_embd.weight",
            emb_rows,
            h,
            &tok_emb,
            DType::Q8_0,
            axis0,
        );
        write_2d(
            writers,
            "output.weight",
            emb_rows,
            h,
            &out_w,
            DType::Q8_0,
            axis0,
        );
        write_1d_rep(writers, "token_embd_norm.weight", &tok_norm);
        write_1d_rep(writers, "output_norm.weight", &out_norm);
        write_1d_rep(writers, "output_res_query.weight", &out_res);
    }

    for l in 0..n_layers {
        let is_swa = l == 0;
        let wq = rng.vec(nh * hd * h, 0.15);
        let wk = rng.vec(nkv * hd * h, 0.15);
        let wv = rng.vec(nkv * hd * h, 0.15);
        let wo = rng.vec(h * nh * hd, 0.15);
        let wgate = rng.vec(nh * hd * h, 0.15);
        let wsink = rng.vec(nh * h, 0.15);
        let wrel = rng.vec(nh * n_rel * h, 0.15);
        let rel_bias = rng.vec(n_rel * (rel_extent - 1), 0.15);
        let k_conv_w = rng.vec(k_conv * nkv * hd, 0.15);
        let v_conv_w = rng.vec(k_conv * nkv * hd, 0.15);
        let attn_pc = rng.vec(k_conv * h, 0.15);
        let ffn_pc = rng.vec(k_conv * h, 0.15);
        let attn_norm = if is_swa { Some(rng.norm_vec(h)) } else { None };
        let q_inp = if !is_swa { Some(rng.norm_vec(h)) } else { None };
        let k_inp = if !is_swa { Some(rng.norm_vec(h)) } else { None };
        let v_inp = if !is_swa { Some(rng.norm_vec(h)) } else { None };
        let k_cproj = if !is_swa {
            Some(rng.vec(nkv * k_conv * h, 0.15))
        } else {
            None
        };
        let v_cproj = if !is_swa {
            Some(rng.vec(nkv * k_conv * h, 0.15))
        } else {
            None
        };
        let attn_res = if !is_swa {
            Some(rng.vec(3 * h, 0.2))
        } else {
            None
        };
        let ffn_res = rng.vec(h, 0.2);
        let ffn_norm = rng.norm_vec(h);
        let router = rng.vec(n_experts * h, 0.15);
        let bias = rng.vec(n_experts, 0.05);
        let ge = rng.vec(n_experts * e_inter * h, 0.15);
        let ue = rng.vec(n_experts * e_inter * h, 0.15);
        let de = rng.vec(n_experts * h * e_inter, 0.15);

        let (gu_dt, dn_dt) = if l == 0 {
            (DType::DQ3, DType::DQ4)
        } else {
            (DType::DQ2, DType::DQ3)
        };

        for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
            let tp = writers.len();
            let a0 = if tp > 1 { Some(0) } else { None };
            let a1 = if tp > 1 { Some(1) } else { None };
            write_2d(
                writers,
                &format!("blk.{l}.attn_q.weight"),
                nh * hd,
                h,
                &wq,
                DType::Q8_0,
                a0,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_k.weight"),
                nkv * hd,
                h,
                &wk,
                DType::Q8_0,
                a0,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_v.weight"),
                nkv * hd,
                h,
                &wv,
                DType::Q8_0,
                a0,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_output.weight"),
                h,
                nh * hd,
                &wo,
                DType::Q8_0,
                a1,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_gate.weight"),
                nh * hd,
                h,
                &wgate,
                DType::Q8_0,
                a0,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_sink_proj.weight"),
                nh,
                h,
                &wsink,
                DType::Q8_0,
                a0,
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_rel.weight"),
                nh * n_rel,
                h,
                &wrel,
                DType::Q8_0,
                a0,
            );
            write_1d_rep(writers, &format!("blk.{l}.attn_rel_bias.weight"), &rel_bias);
            write_1d_sharded(writers, &format!("blk.{l}.attn_k_conv.weight"), &k_conv_w);
            write_1d_sharded(writers, &format!("blk.{l}.attn_v_conv.weight"), &v_conv_w);
            write_1d_rep(writers, &format!("blk.{l}.attn_post_conv.weight"), &attn_pc);
            write_1d_rep(writers, &format!("blk.{l}.ffn_post_conv.weight"), &ffn_pc);
            if let Some(v) = &attn_norm {
                write_1d_rep(writers, &format!("blk.{l}.attn_norm.weight"), v);
            }
            if let Some(v) = &q_inp {
                write_1d_rep(writers, &format!("blk.{l}.attn_q_inp_norm.weight"), v);
            }
            if let Some(v) = &k_inp {
                write_1d_rep(writers, &format!("blk.{l}.attn_k_inp_norm.weight"), v);
            }
            if let Some(v) = &v_inp {
                write_1d_rep(writers, &format!("blk.{l}.attn_v_inp_norm.weight"), v);
            }
            if let Some(m) = &k_cproj {
                write_2d(
                    writers,
                    &format!("blk.{l}.attn_k_conv_proj.weight"),
                    nkv * k_conv,
                    h,
                    m,
                    DType::Q8_0,
                    a0,
                );
            }
            if let Some(m) = &v_cproj {
                write_2d(
                    writers,
                    &format!("blk.{l}.attn_v_conv_proj.weight"),
                    nkv * k_conv,
                    h,
                    m,
                    DType::Q8_0,
                    a0,
                );
            }
            if let Some(v) = &attn_res {
                write_1d_rep(writers, &format!("blk.{l}.attn_res_query.weight"), v);
            }
            write_1d_rep(writers, &format!("blk.{l}.ffn_res_query.weight"), &ffn_res);
            write_1d_rep(writers, &format!("blk.{l}.ffn_norm.weight"), &ffn_norm);
            write_2d(
                writers,
                &format!("blk.{l}.ffn_gate_inp.weight"),
                n_experts,
                h,
                &router,
                DType::F32,
                None,
            );
            write_1d_rep(writers, &format!("blk.{l}.exp_probs_b.bias"), &bias);

            for (tname, erows, ecols, data, axis, dt) in [
                (
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    e_inter,
                    h,
                    &ge,
                    0u8,
                    gu_dt,
                ),
                (
                    format!("blk.{l}.ffn_up_exps.weight"),
                    e_inter,
                    h,
                    &ue,
                    0u8,
                    gu_dt,
                ),
                (
                    format!("blk.{l}.ffn_down_exps.weight"),
                    h,
                    e_inter,
                    &de,
                    1u8,
                    dn_dt,
                ),
            ] {
                for (rank, wr) in writers.iter_mut().enumerate() {
                    let (sr, sc) = if axis == 0 {
                        (erows / tp, ecols)
                    } else {
                        (erows, ecols / tp)
                    };
                    let mut p0 = Vec::new();
                    let mut p1 = Vec::new();
                    let mut p2 = Vec::new();
                    let mut padded = 0;
                    for e in 0..n_experts {
                        let eslice = &data[e * erows * ecols..(e + 1) * erows * ecols];
                        let sub = if axis == 0 {
                            let r0 = rank * sr;
                            eslice[r0 * sc..(r0 + sr) * sc].to_vec()
                        } else {
                            let c0 = rank * sc;
                            slice_cols(eslice, sr, ecols, c0, sc)
                        };
                        match dt {
                            DType::DQ4 => {
                                let rep = quantize_uprog24(&sub, sr, sc).unwrap();
                                padded = rep.padded_rows;
                                p0.extend_from_slice(bytemuck::cast_slice(&rep.plane_hi));
                                p1.extend_from_slice(bytemuck::cast_slice(&rep.plane_lo));
                                p2.extend_from_slice(bytemuck::cast_slice(&rep.scales));
                            }
                            DType::DQ3 => {
                                let rep =
                                    quantize_u3_sliced_with_imatrix(&sub, sr, sc, None).unwrap();
                                padded = rep.padded_rows;
                                p0.extend_from_slice(bytemuck::cast_slice(&rep.plane_b2));
                                p1.extend_from_slice(bytemuck::cast_slice(&rep.plane_b1));
                                p2.extend_from_slice(bytemuck::cast_slice(&rep.scales));
                            }
                            DType::DQ2 => {
                                let rep = quantize_u2_i8_with_imatrix(&sub, sr, sc, None).unwrap();
                                padded = rep.padded_rows;
                                p0.extend_from_slice(bytemuck::cast_slice(&rep.plane_b2));
                                p1.extend_from_slice(bytemuck::cast_slice(&rep.scales));
                            }
                            other => panic!("unexpected expert test dtype {other:?}"),
                        }
                    }
                    let ax = if tp > 1 { Some(axis) } else { None };
                    match dt {
                        DType::DQ4 => {
                            wr.add_tensor(
                                &tname,
                                dt,
                                vec![n_experts, sr, sc],
                                padded,
                                ax,
                                &[("plane_hi", &p0), ("plane_lo", &p1), ("scales", &p2)],
                            )
                            .unwrap();
                        }
                        DType::DQ3 => {
                            wr.add_tensor(
                                &tname,
                                dt,
                                vec![n_experts, sr, sc],
                                padded,
                                ax,
                                &[("plane_b2", &p0), ("plane_b1", &p1), ("scales", &p2)],
                            )
                            .unwrap();
                        }
                        DType::DQ2 => {
                            wr.add_tensor(
                                &tname,
                                dt,
                                vec![n_experts, sr, sc],
                                padded,
                                ax,
                                &[("plane_b2", &p0), ("scales", &p1)],
                            )
                            .unwrap();
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
    }

    for wr in tp1_w.into_iter().chain(tp2_w) {
        wr.finish().unwrap();
    }

    let dev = gpu_device();
    let s1 = dubu_core::DubuShardFile::open(&p_tp1).unwrap();
    let m1 = TransformerModel::from_uma_shard_dist(dev.clone(), &s1, &LoadOptions::default(), None)
        .unwrap();
    let kv_cfg1 = m1
        .config
        .kv_cache_config_dist(&dev.profile, 32, KvDType::Q8, None)
        .unwrap();
    let mut kv1 = PagedKvCache::new(&dev, kv_cfg1).unwrap();
    let mut seq1 = kv1.new_sequence(&dev);
    let mut scr1 = ExecutionScratch::new(&dev, &m1.config, 8);
    m1.forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv1, &mut seq1, 0, &mut scr1)
        .unwrap();
    m1.forward_logits_gpu(&[6], &mut kv1, &mut seq1, 5, &mut scr1)
        .unwrap();
    let tp1_logits = m1.read_logits(&scr1).unwrap()[..vocab_unpadded].to_vec();
    let tp1_top = m1.argmax_next_token(&scr1).unwrap();

    for wire in [WireDType::F32, WireDType::Bf16] {
        let comms = create_inproc_world(2, wire);
        let paths = [&p_r0, &p_r1];
        let results: Vec<(Vec<f32>, u32)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: Arc<dyn CommBackend> = comms[r].clone();
                    let shard_path = paths[r];
                    let dev_r = dev.clone();
                    s.spawn(move || {
                        let sh = dubu_core::DubuShardFile::open(shard_path).unwrap();
                        let model = TransformerModel::from_uma_shard_dist(
                            dev_r.clone(),
                            &sh,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let kv_cfg = model
                            .config
                            .kv_cache_config_dist(
                                &dev_r.profile,
                                32,
                                KvDType::Q8,
                                model.dist.as_ref(),
                            )
                            .unwrap();
                        let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                        let mut seq = kv.new_sequence(&dev_r);
                        let mut scr = ExecutionScratch::new(&dev_r, &model.config, 8);
                        model
                            .forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let _ = model.argmax_next_token(&scr).unwrap();
                        model
                            .forward_logits_gpu(&[6], &mut kv, &mut seq, 5, &mut scr)
                            .unwrap();
                        let logits = model.read_logits(&scr).unwrap()[..vocab_unpadded].to_vec();
                        let top = model.argmax_next_token(&scr).unwrap();
                        (logits, top)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });

        assert_logits_close(
            "inkling2 shard tp2 r0 vs r1",
            &results[0].0,
            &results[1].0,
            1e-4,
        );
        assert_eq!(results[0].1, results[1].1);

        let dot: f32 = tp1_logits
            .iter()
            .zip(results[0].0.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        let n1: f32 = tp1_logits.iter().map(|&a| a * a).sum::<f32>().sqrt();
        let n2: f32 = results[0].0.iter().map(|&b| b * b).sum::<f32>().sqrt();
        let cos = if n1 > 0.0 && n2 > 0.0 {
            dot / (n1 * n2)
        } else {
            1.0
        };
        assert!(
            cos > 0.99,
            "inkling2 shard TP=2 {wire:?} vs TP=1 cosine {cos} too low (tp1_top={tp1_top}, tp2_top={})",
            results[0].1
        );
    }

    let _ = std::fs::remove_file(&p_tp1);
    let _ = std::fs::remove_file(&p_r0);
    let _ = std::fs::remove_file(&p_r1);
}
