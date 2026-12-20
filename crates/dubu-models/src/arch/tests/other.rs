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
pub(super) fn heterogeneous_3node_pp_standard_transformer_matches_single_node() {
    use dubu_dist::{
        NodeCapability, ParallelMode, WireDType, inproc::create_inproc_world_with_capabilities,
    };

    let mut rng = Rng::new(7777);
    let n_layers = 4usize;
    let h = 32usize;
    let inter = 64usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 8usize;
    let vocab = 32usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "qwen3");
    w.add_u32("qwen3.block_count", n_layers as u32);
    w.add_u32("qwen3.embedding_length", h as u32);
    w.add_u32("qwen3.feed_forward_length", inter as u32);
    w.add_u32("qwen3.attention.head_count", n_heads as u32);
    w.add_u32("qwen3.attention.head_count_kv", n_kv_heads as u32);
    w.add_u32("qwen3.attention.key_length", head_dim as u32);
    w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("qwen3.rope.freq_base", 1_000_000.0);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));

    for l in 0..n_layers {
        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.attn_q.weight"),
            h,
            n_heads * head_dim,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_k.weight"),
            h,
            n_kv_heads * head_dim,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_v.weight"),
            h,
            n_kv_heads * head_dim,
            &mut rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.attn_q_norm.weight"),
            &rng.norm_vec(head_dim),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_norm.weight"),
            &rng.norm_vec(head_dim),
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            n_heads * head_dim,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("blk.{l}.ffn_gate.weight"), h, inter, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.ffn_up.weight"), h, inter, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.ffn_down.weight"), inter, h, &mut rng, 0.2);
    }
    let (_tmp, gguf) = w.open("hetero_std_pp3");

    let dev = gpu_device();
    let prompt = [1u32, 4, 9];
    let dec_tok = 7u32;

    let single = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default())
        .expect("load single");
    let mut s_kv = PagedKvCache::new(
        &dev,
        single
            .config
            .kv_cache_config(&dev.profile, 64, KvDType::F16)
            .unwrap(),
    )
    .unwrap();
    let mut s_seq = s_kv.new_sequence(&dev);
    let mut s_scr = ExecutionScratch::new(&dev, &single.config, 8);
    s_kv.ensure_capacity(&dev, &mut s_seq, prompt.len() + 4)
        .unwrap();
    single
        .forward_logits_gpu(&prompt, &mut s_kv, &mut s_seq, 0, &mut s_scr)
        .unwrap();
    let ref_pre = single.read_logits(&s_scr).unwrap()[..vocab].to_vec();
    single
        .forward_logits_gpu(&[dec_tok], &mut s_kv, &mut s_seq, prompt.len(), &mut s_scr)
        .unwrap();
    let ref_dec = single.read_logits(&s_scr).unwrap()[..vocab].to_vec();

    let caps = vec![
        NodeCapability {
            node_name: "mac-ultra".into(),
            device_name: "Apple M5 Ultra".into(),
            backend: "metal-native".into(),
            family: "AppleSilicon".into(),
            allocatable_bytes: 128 << 30,
            bandwidth_gbs: 800.0,
            compute_tflops: 120.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
        NodeCapability {
            node_name: "linux-halo".into(),
            device_name: "AMD Strix Halo".into(),
            backend: "rocm-hip".into(),
            family: "AmdRdnaUma".into(),
            allocatable_bytes: 64 << 30,
            bandwidth_gbs: 256.0,
            compute_tflops: 59.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
        NodeCapability {
            node_name: "win-client".into(),
            device_name: "Qualcomm Adreno X2".into(),
            backend: "wgpu".into(),
            family: "QualcommAdreno".into(),
            allocatable_bytes: 32 << 30,
            bandwidth_gbs: 228.0,
            compute_tflops: 18.0,
            has_usb4_rdma: false,
            ..NodeCapability::default()
        },
    ];

    for (wire, tol) in [(WireDType::F32, 1e-3f32), (WireDType::Bf16, 1.5e-1f32)] {
        let comms = create_inproc_world_with_capabilities(3, wire, caps.clone());
        let results: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..3)
                .map(|r| {
                    let comm: std::sync::Arc<dyn dubu_dist::CommBackend> = comms[r].clone();
                    let d = dev.clone();
                    let gf = &gguf;
                    let pr = &prompt;
                    s.spawn(move || {
                        let model = TransformerModel::from_gguf_dist(
                            d.clone(),
                            gf,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::Auto, None)),
                        )
                        .unwrap();
                        let dist = model.dist.as_ref().expect("dist active");
                        assert_eq!(dist.mode, ParallelMode::PipelineParallel);
                        let plan = dist.hetero_plan.as_ref().expect("hetero plan");
                        assert_eq!(plan.counts.len(), 3);
                        assert_eq!(plan.counts.iter().sum::<usize>(), n_layers);
                        assert!(
                            plan.counts.iter().any(|&c| c != plan.counts[0]),
                            "expected unequal layer split for hetero cluster, got {:?}",
                            plan.counts
                        );

                        let mut kv = PagedKvCache::new(
                            &d,
                            model
                                .config
                                .kv_cache_config_dist(
                                    &d.profile,
                                    64,
                                    KvDType::F16,
                                    model.dist.as_ref(),
                                )
                                .unwrap(),
                        )
                        .unwrap();
                        let mut seq = kv.new_sequence(&d);
                        let mut scr = ExecutionScratch::new(&d, &model.config, 8);
                        kv.ensure_capacity(&d, &mut seq, pr.len() + 4).unwrap();
                        model
                            .forward_logits_gpu(pr, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let pre = model.read_logits(&scr).unwrap()[..vocab].to_vec();
                        model
                            .forward_logits_gpu(&[dec_tok], &mut kv, &mut seq, pr.len(), &mut scr)
                            .unwrap();
                        let dec = model.read_logits(&scr).unwrap()[..vocab].to_vec();
                        (pre, dec)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let (last_pre, last_dec) = &results[2];
        assert_logits_close(
            &format!("hetero 3-node PP {wire:?} prefill"),
            last_pre,
            &ref_pre,
            tol,
        );
        assert_logits_close(
            &format!("hetero 3-node PP {wire:?} decode"),
            last_dec,
            &ref_dec,
            tol,
        );
    }
}

#[test]
pub(super) fn synthetic_standard_tp2_and_batched_decode_parity() {
    use dubu_dist::{ParallelMode, WireDType, inproc::create_inproc_world};

    let mut rng = Rng::new(9021);
    let n_layers = 2usize;
    let h = 32usize;
    let inter = 64usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 8usize;
    let vocab = 64usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "qwen3");
    w.add_u32("qwen3.block_count", n_layers as u32);
    w.add_u32("qwen3.embedding_length", h as u32);
    w.add_u32("qwen3.feed_forward_length", inter as u32);
    w.add_u32("qwen3.attention.head_count", n_heads as u32);
    w.add_u32("qwen3.attention.head_count_kv", n_kv_heads as u32);
    w.add_u32("qwen3.attention.key_length", head_dim as u32);
    w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("qwen3.rope.freq_base", 1_000_000.0);

    // Tied embeddings (`output.weight` omitted) exercises vocab_sharded row slicing on tied models.
    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    for l in 0..n_layers {
        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("blk.{l}.attn_q.weight"), h, q_dim, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.attn_k.weight"), h, kv_dim, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.attn_v.weight"), h, kv_dim, &mut rng, 0.2);
        w.add_vec(&format!("blk.{l}.attn_q.bias"), &rng.vec(q_dim, 0.05));
        w.add_vec(&format!("blk.{l}.attn_k.bias"), &rng.vec(kv_dim, 0.05));
        w.add_vec(&format!("blk.{l}.attn_v.bias"), &rng.vec(kv_dim, 0.05));
        w.add_vec(
            &format!("blk.{l}.attn_q_norm.weight"),
            &rng.norm_vec(head_dim),
        );
        w.add_vec(
            &format!("blk.{l}.attn_k_norm.weight"),
            &rng.norm_vec(head_dim),
        );
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            q_dim,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("blk.{l}.ffn_gate.weight"), h, inter, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.ffn_up.weight"), h, inter, &mut rng, 0.2);
        w.add_mat(&format!("blk.{l}.ffn_down.weight"), inter, h, &mut rng, 0.2);
    }
    let (_tmp, gguf) = w.open("std_tp2_batch");
    let dev = gpu_device();

    let run_seq_and_batch = |model: &TransformerModel, d: &UmaDevice| {
        let mut kv = PagedKvCache::new(
            d,
            model
                .config
                .kv_cache_config_dist(&d.profile, 64, KvDType::F16, model.dist.as_ref())
                .unwrap(),
        )
        .unwrap();
        let mut scr = ExecutionScratch::new(d, &model.config, 8);
        let mut seq = kv.new_sequence(d);
        let prompt = [1u32, 4, 9];
        kv.ensure_capacity(d, &mut seq, prompt.len() + 8).unwrap();
        model
            .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
            .unwrap();
        let pre_logits = model.read_logits(&scr).unwrap()[..vocab].to_vec();
        let mut seq_toks = Vec::new();
        let mut tok = model.argmax_next_token(&scr).unwrap();
        seq_toks.push(tok);
        for step in 0..3 {
            model
                .forward_logits_gpu(&[tok], &mut kv, &mut seq, prompt.len() + step, &mut scr)
                .unwrap();
            tok = model.argmax_next_token(&scr).unwrap();
            seq_toks.push(tok);
        }
        kv.free_sequence(&mut seq);

        // Batched decode parity (B = 4, varying prompt lengths).
        let batch_prompts: [&[u32]; 4] = [&[1, 2], &[3, 4, 5], &[6, 7, 8, 9], &[10]];
        let mut b_seqs: Vec<_> = (0..4).map(|_| kv.new_sequence(d)).collect();
        let mut b_toks = Vec::with_capacity(4);
        for (i, bp) in batch_prompts.iter().enumerate() {
            kv.ensure_capacity(d, &mut b_seqs[i], bp.len() + 4).unwrap();
            model
                .forward_logits_gpu(bp, &mut kv, &mut b_seqs[i], 0, &mut scr)
                .unwrap();
            b_toks.push(model.argmax_next_token(&scr).unwrap());
        }
        let mut step1_refs: Vec<&mut _> = b_seqs.iter_mut().collect();
        let b_step1 = model
            .forward_decode_batch_gpu(&b_toks, &mut kv, &mut step1_refs, &mut scr)
            .unwrap();
        let mut step2_refs: Vec<&mut _> = b_seqs.iter_mut().collect();
        let b_step2 = model
            .forward_decode_batch_gpu(&b_step1, &mut kv, &mut step2_refs, &mut scr)
            .unwrap();
        for s in &mut b_seqs {
            kv.free_sequence(s);
        }
        (pre_logits, seq_toks, b_toks, b_step1, b_step2)
    };

    let single = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default())
        .expect("load single");
    let (ref_pre, ref_seq_toks, ref_b0, ref_b1, ref_b2) = run_seq_and_batch(&single, &dev);

    for (wire, tol) in [(WireDType::F32, 1e-4f32), (WireDType::Bf16, 1e-1f32)] {
        let comms = create_inproc_world(2, wire);
        let results: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: std::sync::Arc<dyn dubu_dist::CommBackend> = comms[r].clone();
                    let d = dev.clone();
                    let gf = &gguf;
                    s.spawn(move || {
                        let model = TransformerModel::from_gguf_dist(
                            d.clone(),
                            gf,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let dist = model.dist.as_ref().expect("dist active");
                        assert_eq!(dist.mode, ParallelMode::TensorParallel);
                        assert!(dist.vocab_sharded);
                        run_seq_and_batch(&model, &d)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (r, (pre, seq_toks, b0, b1, b2)) in results.iter().enumerate() {
            assert_logits_close(
                &format!("standard TP=2 {wire:?} rank={r} prefill"),
                pre,
                &ref_pre,
                tol,
            );
            assert_eq!(
                seq_toks, &ref_seq_toks,
                "standard TP=2 {wire:?} rank={r} seq decode tokens mismatch"
            );
            assert_eq!(
                b0, &ref_b0,
                "standard TP=2 {wire:?} rank={r} batch init tokens mismatch"
            );
            assert_eq!(
                b1, &ref_b1,
                "standard TP=2 {wire:?} rank={r} batch step1 mismatch"
            );
            assert_eq!(
                b2, &ref_b2,
                "standard TP=2 {wire:?} rank={r} batch step2 mismatch"
            );
        }
    }
}

#[test]
pub(super) fn host_spilled_moe_active_expert_gather_matches_gpu_resident() {
    use crate::arch::PackedMoeProj;
    use dubu_core::{
        quantize_q8_0_row, quantize_u3_sliced, quantize_uprog24, repack_q8_0_multi_bytes,
    };

    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let n_exp = 8usize;
    let in_dim = 256usize;
    let d_ff = 256usize;
    let k_used = 2usize;

    let cfg = ModelConfig {
        arch: ModelArch::Qwen4,
        n_layers: 1,
        hidden_size: in_dim,
        intermediate_size: d_ff,
        expert_intermediate_size: d_ff,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        vocab_size: 256,
        max_context_len: 128,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_neox: true,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: n_exp,
        n_experts_used: k_used,
        frontier: Default::default(),
    };

    let mut rng = Rng::new(777);
    let gate_f32 = rng.vec(n_exp * d_ff * in_dim, 0.12);
    let up_f32 = rng.vec(n_exp * d_ff * in_dim, 0.12);
    let down_f32 = rng.vec(n_exp * in_dim * d_ff, 0.12);

    let make_uprog = |src: &[f32], rpe: usize, c: usize, spill: bool| -> PackedMoeProj {
        let mut phi = Vec::new();
        let mut plo = Vec::new();
        let mut psc = Vec::new();
        let mut padded = 0usize;
        for e in 0..n_exp {
            let rep = quantize_uprog24(&src[e * rpe * c..(e + 1) * rpe * c], rpe, c).unwrap();
            padded = rep.padded_rows;
            phi.extend_from_slice(&rep.plane_hi);
            plo.extend_from_slice(&rep.plane_lo);
            psc.extend_from_slice(&rep.scales);
        }
        let b_hi: Vec<u8> = bytemuck::cast_slice(&phi).to_vec();
        let b_lo: Vec<u8> = bytemuck::cast_slice(&plo).to_vec();
        let b_sc: Vec<u8> = bytemuck::cast_slice(&psc).to_vec();
        if spill {
            PackedMoeProj::HostSpilled(Box::new(crate::arch::HostSpilledMoeProj {
                layout: crate::arch::HostMoeLayout::UProg24,
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: padded,
                planes: vec![b_hi, b_lo, b_sc],
            }))
        } else {
            PackedMoeProj::UProg24 {
                plane_hi: dev.create_u32_from_bytes(&b_hi),
                plane_lo: dev.create_u32_from_bytes(&b_lo),
                scales: dev.create_u32_from_bytes(&b_sc),
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: padded,
            }
        }
    };

    let make_u3_sliced = |src: &[f32], rpe: usize, c: usize, spill: bool| -> PackedMoeProj {
        let mut pb2 = Vec::new();
        let mut pb1 = Vec::new();
        let mut psc = Vec::new();
        let mut padded = 0usize;
        for e in 0..n_exp {
            let rep = quantize_u3_sliced(&src[e * rpe * c..(e + 1) * rpe * c], rpe, c).unwrap();
            padded = rep.padded_rows;
            pb2.extend_from_slice(&rep.plane_b2);
            pb1.extend_from_slice(&rep.plane_b1);
            psc.extend_from_slice(&rep.scales);
        }
        let b2: Vec<u8> = bytemuck::cast_slice(&pb2).to_vec();
        let b1: Vec<u8> = bytemuck::cast_slice(&pb1).to_vec();
        let sc: Vec<u8> = bytemuck::cast_slice(&psc).to_vec();
        if spill {
            PackedMoeProj::HostSpilled(Box::new(crate::arch::HostSpilledMoeProj {
                layout: crate::arch::HostMoeLayout::U3Sliced,
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: padded,
                planes: vec![b2, b1, sc],
            }))
        } else {
            PackedMoeProj::U3Sliced {
                plane_b2: dev.create_u32_from_bytes(&b2),
                plane_b1: dev.create_u32_from_bytes(&b1),
                scales: dev.create_u32_from_bytes(&sc),
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: padded,
            }
        }
    };

    let make_q8 = |src: &[f32], rpe: usize, c: usize, spill: bool| -> PackedMoeProj {
        let total_rows = n_exp * rpe;
        let mut raw_q8 = Vec::new();
        for r in 0..total_rows {
            raw_q8.extend_from_slice(&quantize_q8_0_row(&src[r * c..(r + 1) * c]).unwrap());
        }
        let rep = repack_q8_0_multi_bytes(&[(&raw_q8, total_rows)], c, false).unwrap();
        if spill {
            PackedMoeProj::HostSpilled(Box::new(crate::arch::HostSpilledMoeProj {
                layout: crate::arch::HostMoeLayout::Q8_0SoA {
                    qs_row_stride_u32: rep.qs_row_stride_u32,
                    scales_per_row_u32: rep.scales_per_row_u32,
                },
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: rpe,
                planes: vec![rep.qs, rep.scales],
            }))
        } else {
            PackedMoeProj::Q8_0SoA {
                qs: dev.create_u32_from_bytes(&rep.qs),
                scales: dev.create_u32_from_bytes(&rep.scales),
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                qs_row_stride_u32: rep.qs_row_stride_u32,
                scales_per_row_u32: rep.scales_per_row_u32,
            }
        }
    };

    let make_f32 = |src: &[f32], rpe: usize, c: usize, spill: bool| -> PackedMoeProj {
        let bytes: Vec<u8> = bytemuck::cast_slice(src).to_vec();
        if spill {
            PackedMoeProj::HostSpilled(Box::new(crate::arch::HostSpilledMoeProj {
                layout: crate::arch::HostMoeLayout::F32,
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
                padded_rows: rpe,
                planes: vec![bytes],
            }))
        } else {
            PackedMoeProj::F32 {
                buf: dev.create_u32_from_bytes(&bytes),
                n_experts: n_exp,
                rows_per_expert: rpe,
                cols: c,
            }
        }
    };

    for batch in [1usize, 2usize] {
        let x_host = rng.vec(batch * in_dim, 0.2);
        let x_gpu = dev.create_f32(&x_host);
        let mut scratch = ExecutionScratch::new(&dev, &cfg, batch);
        let mut top_idx = Vec::with_capacity(batch * k_used);
        let mut top_w = Vec::with_capacity(batch * k_used);
        for t in 0..batch {
            top_idx.push(((t * 3 + 1) % n_exp) as u32);
            top_idx.push(((t * 3 + 5) % n_exp) as u32);
            top_w.push(0.65);
            top_w.push(0.35);
        }
        scratch.q4_moe_top_idx = dev.create_u32(&top_idx);
        scratch.q4_moe_top_w = dev.create_f32(&top_w);

        let run_case = |g: &PackedMoeProj,
                        u: &PackedMoeProj,
                        d: &PackedMoeProj,
                        sc: &mut ExecutionScratch|
         -> Vec<f32> {
            let out = dev.empty_f32(batch * in_dim);
            crate::arch::gpu_forward_packed_moe_exec(
                &dev, g, u, d, &x_gpu, &out, batch, in_dim, d_ff, k_used, 0, // SwiGLU
                0.0, 0.0, None, None, None, sc,
            )
            .unwrap();
            dev.read_f32(&out).unwrap()
        };

        // 1. All-3 spilled for UProg24, Q8_0SoA, U3Sliced, F32
        let all_spilled_trios = [
            (
                "UProg24",
                (
                    make_uprog(&gate_f32, d_ff, in_dim, false),
                    make_uprog(&up_f32, d_ff, in_dim, false),
                    make_uprog(&down_f32, in_dim, d_ff, false),
                ),
                (
                    make_uprog(&gate_f32, d_ff, in_dim, true),
                    make_uprog(&up_f32, d_ff, in_dim, true),
                    make_uprog(&down_f32, in_dim, d_ff, true),
                ),
            ),
            (
                "Q8_0SoA",
                (
                    make_q8(&gate_f32, d_ff, in_dim, false),
                    make_q8(&up_f32, d_ff, in_dim, false),
                    make_q8(&down_f32, in_dim, d_ff, false),
                ),
                (
                    make_q8(&gate_f32, d_ff, in_dim, true),
                    make_q8(&up_f32, d_ff, in_dim, true),
                    make_q8(&down_f32, in_dim, d_ff, true),
                ),
            ),
            (
                "U3Sliced",
                (
                    make_u3_sliced(&gate_f32, d_ff, in_dim, false),
                    make_u3_sliced(&up_f32, d_ff, in_dim, false),
                    make_u3_sliced(&down_f32, in_dim, d_ff, false),
                ),
                (
                    make_u3_sliced(&gate_f32, d_ff, in_dim, true),
                    make_u3_sliced(&up_f32, d_ff, in_dim, true),
                    make_u3_sliced(&down_f32, in_dim, d_ff, true),
                ),
            ),
            (
                "F32",
                (
                    make_f32(&gate_f32, d_ff, in_dim, false),
                    make_f32(&up_f32, d_ff, in_dim, false),
                    make_f32(&down_f32, in_dim, d_ff, false),
                ),
                (
                    make_f32(&gate_f32, d_ff, in_dim, true),
                    make_f32(&up_f32, d_ff, in_dim, true),
                    make_f32(&down_f32, in_dim, d_ff, true),
                ),
            ),
        ];

        for (label, (gg, gu, gd), (hg, hu, hd)) in &all_spilled_trios {
            assert_eq!(hg.byte_size(), 0);
            assert!(hg.logical_bytes() > 0);
            let y_gpu = run_case(gg, gu, gd, &mut scratch);
            let y_host = run_case(hg, hu, hd, &mut scratch);
            let max_err = y_gpu
                .iter()
                .zip(y_host.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "{label} batch={batch} MoE HostSpilled parity error: {max_err}"
            );
        }

        // 2. Partial boundary spill: gate GPU-resident, up & down HostSpilled
        let (partial_g, partial_u, partial_d) = (
            make_uprog(&gate_f32, d_ff, in_dim, false),
            make_uprog(&up_f32, d_ff, in_dim, true),
            make_uprog(&down_f32, in_dim, d_ff, true),
        );
        let y_gpu = &all_spilled_trios[0].1;
        let ref_uprog = run_case(&y_gpu.0, &y_gpu.1, &y_gpu.2, &mut scratch);
        let got_partial = run_case(&partial_g, &partial_u, &partial_d, &mut scratch);
        let max_err = ref_uprog
            .iter()
            .zip(got_partial.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "partial boundary spill UProg24 batch={batch} parity error: {max_err}"
        );
    }
}
