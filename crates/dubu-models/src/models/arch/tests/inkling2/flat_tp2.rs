use super::*;

#[test]
pub(in super::super) fn synthetic_inkling2_flat_tp2_pp2_and_verify_last_k_parity() {
    use dubu_dist::dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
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
