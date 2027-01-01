use super::*;

#[test]
pub(in super::super) fn synthetic_inkling2_uma_shard_tp2_mixed_precision_parity() {
    use dubu_core::core::{
        DType, ShardWriter, quantize_q8_0_row, quantize_u2_i8_with_imatrix,
        quantize_u3_sliced_with_imatrix, quantize_uprog24, repack_q8_0_multi_bytes,
    };
    use dubu_dist::dist::{CommBackend, ParallelMode, WireDType, inproc::create_inproc_world};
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
    let add_encoded = |writer: &mut ShardWriter,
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
    let write_2d = |writers: &mut [ShardWriter],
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
    let write_1d_rep = |writers: &mut [ShardWriter], name: &str, v: &[f32]| {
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
    let write_1d_sharded = |writers: &mut [ShardWriter], name: &str, v: &[f32]| {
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
        ShardWriter::create(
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
        ShardWriter::create(
            &p_r0,
            "inkling2",
            0,
            2,
            "tp",
            "inkling2-small-2node-hq",
            meta_json.clone(),
        )
        .unwrap(),
        ShardWriter::create(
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
    let s1 = dubu_core::core::ShardFile::open(&p_tp1).unwrap();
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
                        let sh = dubu_core::core::ShardFile::open(shard_path).unwrap();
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
