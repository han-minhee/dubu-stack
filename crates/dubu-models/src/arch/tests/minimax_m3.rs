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
pub(super) fn synthetic_minimax_m3_msa_partial_rope_swiglu_oai_moe_parity() {
    let mut rng = Rng::new(4005);
    let h = 16usize;
    let vocab = 24usize;
    let n_layers = 2usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let rot_dim = 8usize;
    let idim = 8usize;
    let bsize = 2usize;
    let dense_inter = 12usize;
    let e_inter = 8usize;
    let s_inter = 8usize;
    let n_experts = 4usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "minimax-m3");
    w.add_u32("minimax-m3.block_count", n_layers as u32);
    w.add_u32("minimax-m3.embedding_length", h as u32);
    w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    w.add_u32("minimax-m3.expert_feed_forward_length", e_inter as u32);
    w.add_u32(
        "minimax-m3.expert_shared_feed_forward_length",
        s_inter as u32,
    );
    w.add_u32("minimax-m3.leading_dense_block_count", 1);
    w.add_u32("minimax-m3.expert_count", n_experts as u32);
    w.add_u32("minimax-m3.expert_used_count", 2);
    w.add_u32("minimax-m3.attention.head_count", nh as u32);
    w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    w.add_u32("minimax-m3.attention.key_length", hd as u32);
    w.add_u32("minimax-m3.rope.dimension_count", rot_dim as u32);
    w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("minimax-m3.attention.indexer.types", &[false, true]);
    w.add_u32("minimax-m3.attention.indexer.key_length", idim as u32);
    w.add_u32("minimax-m3.attention.indexer.block_size", bsize as u32);
    w.add_u32("minimax-m3.attention.indexer.local_blocks", 1);
    w.add_u32("minimax-m3.attention.indexer.top_k", 1);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));

    for l in 0..n_layers {
        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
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
        w.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        w.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        if l == 1 {
            w.add_mat("blk.1.index_q_proj.weight", h, nkv * idim, &mut rng, 0.2);
            w.add_mat("blk.1.index_k_proj.weight", h, idim, &mut rng, 0.2);
            w.add_vec("blk.1.index_q_norm.weight", &rng.norm_vec(idim));
            w.add_vec("blk.1.index_k_norm.weight", &rng.norm_vec(idim));
        }

        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        if l == 0 {
            w.add_mat("blk.0.ffn_gate.weight", h, dense_inter, &mut rng, 0.2);
            w.add_mat("blk.0.ffn_up.weight", h, dense_inter, &mut rng, 0.2);
            w.add_mat("blk.0.ffn_down.weight", dense_inter, h, &mut rng, 0.2);
        } else {
            w.add_mat("blk.1.ffn_gate_inp.weight", h, n_experts, &mut rng, 0.2);
            w.add_vec("blk.1.exp_probs_b.bias", &rng.vec(n_experts, 0.1));
            w.add_3d(
                "blk.1.ffn_gate_exps.weight",
                h,
                e_inter,
                n_experts,
                &mut rng,
                0.2,
            );
            w.add_3d(
                "blk.1.ffn_up_exps.weight",
                h,
                e_inter,
                n_experts,
                &mut rng,
                0.2,
            );
            w.add_3d(
                "blk.1.ffn_down_exps.weight",
                e_inter,
                h,
                n_experts,
                &mut rng,
                0.2,
            );
            w.add_mat("blk.1.ffn_gate_shexp.weight", h, s_inter, &mut rng, 0.2);
            w.add_mat("blk.1.ffn_up_shexp.weight", h, s_inter, &mut rng, 0.2);
            w.add_mat("blk.1.ffn_down_shexp.weight", s_inter, h, &mut rng, 0.2);
        }
    }

    let (_guard, gguf) = w.open("minimax_m3");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::MiniMaxM3);

    let cpu = CpuMiniMaxM3Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    // 4 tokens -> 2 MSA blocks of size 2; then 1 decode step.
    let prompt = [1u32, 3, 2, 4];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("minimax-m3 prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    gpu.forward_logits_gpu(&[5u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_dec = cpu.forward(&[1, 3, 2, 4, 5]);
    assert_logits_close("minimax-m3 decode", &gpu_dec, &cpu_dec, 5e-2);
}

#[test]
pub(super) fn synthetic_minimax_m3_q4h_indexer_dense_and_sparse_parity() {
    let mut rng = Rng::new(4006);
    let h = 64usize;
    let vocab = 32usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let idim = 64usize;
    let bsize = 4usize;
    let dense_inter = 64usize;
    let e_inter = 64usize;
    let s_inter = 64usize;
    let n_experts = 4usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "minimax-m3");
    w.add_u32("minimax-m3.block_count", n_layers as u32);
    w.add_u32("minimax-m3.embedding_length", h as u32);
    w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    w.add_u32("minimax-m3.expert_feed_forward_length", e_inter as u32);
    w.add_u32(
        "minimax-m3.expert_shared_feed_forward_length",
        s_inter as u32,
    );
    w.add_u32("minimax-m3.leading_dense_block_count", 1);
    w.add_u32("minimax-m3.expert_count", n_experts as u32);
    w.add_u32("minimax-m3.expert_used_count", 2);
    w.add_u32("minimax-m3.attention.head_count", nh as u32);
    w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    w.add_u32("minimax-m3.attention.key_length", hd as u32);
    w.add_u32("minimax-m3.rope.dimension_count", rot_dim as u32);
    w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_bool_array("minimax-m3.attention.indexer.types", &[false, true]);
    w.add_u32("minimax-m3.attention.indexer.head_count", nkv as u32);
    w.add_u32("minimax-m3.attention.indexer.key_length", idim as u32);
    w.add_u32("minimax-m3.attention.indexer.block_size", bsize as u32);
    w.add_u32("minimax-m3.attention.indexer.local_blocks", 1);
    w.add_u32("minimax-m3.attention.indexer.top_k", 1);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));

    for l in 0..n_layers {
        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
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
        w.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        w.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        if l == 1 {
            w.add_mat("blk.1.indexer.q_proj.weight", h, nkv * idim, &mut rng, 0.15);
            w.add_mat("blk.1.indexer.k_proj.weight", h, idim, &mut rng, 0.15);
            w.add_vec("blk.1.indexer.q_norm.weight", &rng.norm_vec(idim));
            w.add_vec("blk.1.indexer.k_norm.weight", &rng.norm_vec(idim));
        }

        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        if l == 0 {
            w.add_mat("blk.0.ffn_gate.weight", h, dense_inter, &mut rng, 0.15);
            w.add_mat("blk.0.ffn_up.weight", h, dense_inter, &mut rng, 0.15);
            w.add_mat("blk.0.ffn_down.weight", dense_inter, h, &mut rng, 0.15);
        } else {
            w.add_mat("blk.1.ffn_gate_inp.weight", h, n_experts, &mut rng, 0.2);
            w.add_vec("blk.1.exp_probs_b.bias", &rng.vec(n_experts, 0.05));
            w.add_3d(
                "blk.1.ffn_gate_exps.weight",
                h,
                e_inter,
                n_experts,
                &mut rng,
                0.15,
            );
            w.add_3d(
                "blk.1.ffn_up_exps.weight",
                h,
                e_inter,
                n_experts,
                &mut rng,
                0.15,
            );
            w.add_3d(
                "blk.1.ffn_down_exps.weight",
                e_inter,
                h,
                n_experts,
                &mut rng,
                0.15,
            );
            w.add_mat("blk.1.ffn_gate_shexp.weight", h, s_inter, &mut rng, 0.15);
            w.add_mat("blk.1.ffn_up_shexp.weight", h, s_inter, &mut rng, 0.15);
            w.add_mat("blk.1.ffn_down_shexp.weight", s_inter, h, &mut rng, 0.15);
        }
    }

    let (_guard, gguf) = w.open("minimax_m3_q4h");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let cpu = CpuMiniMaxM3Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();

    for kv_dt in [KvDType::F16, KvDType::Q4] {
        let kv_cfg = cfg.kv_cache_config(&dev.profile, 32, kv_dt).unwrap();
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut seq = kv.new_sequence(&dev);
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

        // Dense shortcut: total_tokens = 3 <= top_k * bsize = 4
        let p0 = [1u32, 3, 2];
        gpu.forward_logits_gpu(&p0, &mut kv, &mut seq, 0, &mut scratch)
            .unwrap();
        let gpu_dense = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        let cpu_dense = cpu.forward(&p0);

        // Sparse MSA path: total_tokens = 6 > top_k * bsize = 4, then decode step 7
        gpu.forward_logits_gpu(&[4u32, 5, 6], &mut kv, &mut seq, 3, &mut scratch)
            .unwrap();
        let gpu_sparse = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        let cpu_sparse = cpu.forward(&[1, 3, 2, 4, 5, 6]);

        gpu.forward_logits_gpu(&[7u32], &mut kv, &mut seq, 6, &mut scratch)
            .unwrap();
        let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        let cpu_dec = cpu.forward(&[1, 3, 2, 4, 5, 6, 7]);

        if kv_dt == KvDType::F16 {
            assert_logits_close("minimax-m3 F16 dense", &gpu_dense, &cpu_dense, 5e-2);
            assert_logits_close("minimax-m3 F16 sparse", &gpu_sparse, &cpu_sparse, 5e-2);
            assert_logits_close("minimax-m3 F16 decode", &gpu_dec, &cpu_dec, 5e-2);
        } else {
            for (tag, g, c) in [
                ("Q4H dense", &gpu_dense, &cpu_dense),
                ("Q4H sparse", &gpu_sparse, &cpu_sparse),
                ("Q4H decode", &gpu_dec, &cpu_dec),
            ] {
                let dot: f32 = g.iter().zip(c.iter()).map(|(a, b)| a * b).sum();
                let ng: f32 = g.iter().map(|v| v * v).sum::<f32>().sqrt();
                let nc: f32 = c.iter().map(|v| v * v).sum::<f32>().sqrt();
                let cos = dot / (ng * nc).max(1e-6);
                let max_d = g
                    .iter()
                    .zip(c.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("{tag}: cos={cos:.5}, max_abs_diff={max_d:.5}");
                assert!(cos > 0.985, "{tag} cosine similarity too low: {cos}");
                assert!(max_d < 0.85, "{tag} max_abs_diff too high: {max_d}");
            }
        }
    }

    // Regression test: Q4H MSA prefix-cache reuse + multi-token batch prefill tail
    // (ensures `seq.gpu_table` prefix slots are synced before `msa_score_blocks_q4h_kernel`).
    {
        let kv_cfg = cfg.kv_cache_config(&dev.profile, 128, KvDType::Q4).unwrap();
        let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 32);
        let cold: Vec<u32> = (0..20)
            .map(|i| ((i * 7 + 3) % cfg.vocab_size) as u32)
            .collect();
        let mut seq_cold = kv.new_sequence(&dev);
        kv.prepare_for_tokens(&dev, &mut seq_cold, &cold).unwrap();
        gpu.forward_logits_gpu(&cold, &mut kv, &mut seq_cold, 0, &mut scratch)
            .unwrap();
        kv.commit_prefix_blocks(&mut seq_cold, &cold);
        kv.free_sequence(&mut seq_cold);

        let mut warm = cold[..16].to_vec();
        warm.extend_from_slice(&[5u32, 6, 7, 1]);
        let mut seq_warm = kv.new_sequence(&dev);
        let reused = kv.prepare_for_tokens(&dev, &mut seq_warm, &warm).unwrap();
        assert_eq!(reused, 16);
        gpu.forward_logits_gpu(
            &warm[reused..],
            &mut kv,
            &mut seq_warm,
            reused,
            &mut scratch,
        )
        .unwrap();
        let gpu_warm = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        kv.free_sequence(&mut seq_warm);

        // Compare against uncached GPU full-prompt run (identical Q4H quantization path).
        let mut seq_nocache = kv.new_sequence(&dev);
        kv.ensure_capacity(&dev, &mut seq_nocache, warm.len())
            .unwrap();
        gpu.forward_logits_gpu(&warm, &mut kv, &mut seq_nocache, 0, &mut scratch)
            .unwrap();
        let gpu_nocache = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        assert_logits_close(
            "Q4H prefix reuse vs uncached",
            &gpu_warm,
            &gpu_nocache,
            1e-3,
        );
        kv.free_sequence(&mut seq_nocache);
    }
}

#[test]
pub(super) fn synthetic_minimax_m3_uma_shard_tp2_inproc_parity() {
    use dubu_core::{DType, DubuShardWriter, quantize_u3_sliced_with_imatrix, quantize_uprog24};
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{CommBackend, ParallelMode, WireDType};
    use half::bf16;
    use std::sync::Arc;

    let mut rng = Rng::new(4007);
    let h = 64usize;
    let vocab = 32usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let idim = 64usize;
    let bsize = 4usize;
    let dense_inter = 128usize;
    let e_inter = 128usize;
    let s_inter = 128usize;
    let n_experts = 4usize;

    // Build ModelConfig via GgufBuilder metadata so config mirrors real MiniMax M3.1-Flash fields.
    let mut cfg_w = GgufBuilder::new();
    cfg_w.add_str("general.architecture", "minimax-m3");
    cfg_w.add_u32("minimax-m3.block_count", n_layers as u32);
    cfg_w.add_u32("minimax-m3.embedding_length", h as u32);
    cfg_w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    cfg_w.add_u32("minimax-m3.expert_feed_forward_length", e_inter as u32);
    cfg_w.add_u32(
        "minimax-m3.expert_shared_feed_forward_length",
        s_inter as u32,
    );
    cfg_w.add_u32("minimax-m3.leading_dense_block_count", 1);
    cfg_w.add_u32("minimax-m3.expert_count", n_experts as u32);
    cfg_w.add_u32("minimax-m3.expert_used_count", 2);
    cfg_w.add_u32("minimax-m3.attention.head_count", nh as u32);
    cfg_w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    cfg_w.add_u32("minimax-m3.attention.key_length", hd as u32);
    cfg_w.add_u32("minimax-m3.rope.dimension_count", rot_dim as u32);
    cfg_w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    cfg_w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);
    cfg_w.add_bool_array("minimax-m3.attention.indexer.types", &[false, true]);
    cfg_w.add_u32("minimax-m3.attention.indexer.head_count", nkv as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.key_length", idim as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.block_size", bsize as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.local_blocks", 1);
    cfg_w.add_u32("minimax-m3.attention.indexer.top_k", 1);
    cfg_w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.01);
    cfg_w.add_mat("output.weight", h, vocab, &mut rng, 0.01);
    cfg_w.add_vec("output_norm.weight", &vec![1.0f32; h]);
    let (_cfg_guard, cfg_gguf) = cfg_w.open("minimax_m3_shard_cfg");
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
                       axis: Option<u8>| {
        match dt {
            DType::DQ4 => {
                let rep = quantize_uprog24(w, rows, cols).unwrap();
                writer
                    .add_tensor(
                        name,
                        dt,
                        vec![rows, cols],
                        rep.padded_rows,
                        axis,
                        &[
                            ("plane_hi", bytemuck::cast_slice(&rep.plane_hi)),
                            ("plane_lo", bytemuck::cast_slice(&rep.plane_lo)),
                            ("scales", bytemuck::cast_slice(&rep.scales)),
                        ],
                    )
                    .unwrap();
            }
            DType::BF16 => {
                let mut bytes = Vec::with_capacity(w.len() * 2);
                for &v in w {
                    bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                writer
                    .add_tensor(name, dt, vec![rows, cols], rows, axis, &[("data", &bytes)])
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
            other => panic!("unexpected test dtype {other:?}"),
        }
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
    let write_1d = |writers: &mut [DubuShardWriter], name: &str, v: &[f32]| {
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

    let token_embd = rng.vec(vocab * h, 0.25);
    let output_w = rng.vec(vocab * h, 0.25);
    let output_norm = rng.norm_vec(h);

    let pid = std::process::id();
    let p_tp1 = std::env::temp_dir().join(format!("uma_m3_tp1_{pid}.dubu"));
    let p_r0 = std::env::temp_dir().join(format!("uma_m3_r0_{pid}.dubu"));
    let p_r1 = std::env::temp_dir().join(format!("uma_m3_r1_{pid}.dubu"));

    let mut tp1_w = vec![
        DubuShardWriter::create(
            &p_tp1,
            "minimax-m3",
            0,
            1,
            "tp",
            "m31-maxctx",
            meta_json.clone(),
        )
        .unwrap(),
    ];
    let mut tp2_w = vec![
        DubuShardWriter::create(
            &p_r0,
            "minimax-m3",
            0,
            2,
            "tp",
            "m31-maxctx",
            meta_json.clone(),
        )
        .unwrap(),
        DubuShardWriter::create(
            &p_r1,
            "minimax-m3",
            1,
            2,
            "tp",
            "m31-maxctx",
            meta_json.clone(),
        )
        .unwrap(),
    ];

    for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
        write_2d(
            writers,
            "token_embd.weight",
            vocab,
            h,
            &token_embd,
            DType::BF16,
            Some(0),
        );
        write_2d(
            writers,
            "output.weight",
            vocab,
            h,
            &output_w,
            DType::DQ4,
            Some(0),
        );
        write_1d(writers, "output_norm.weight", &output_norm);
    }

    for l in 0..n_layers {
        let an = rng.norm_vec(h);
        let fnm = rng.norm_vec(h);
        let qn = rng.norm_vec(hd);
        let kn = rng.norm_vec(hd);
        let wq = rng.vec(nh * hd * h, 0.12);
        let wk = rng.vec(nkv * hd * h, 0.12);
        let wv = rng.vec(nkv * hd * h, 0.12);
        let wo = rng.vec(h * nh * hd, 0.12);
        for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
            write_1d(writers, &format!("blk.{l}.attn_norm.weight"), &an);
            write_1d(writers, &format!("blk.{l}.ffn_norm.weight"), &fnm);
            write_1d(writers, &format!("blk.{l}.attn_q_norm.weight"), &qn);
            write_1d(writers, &format!("blk.{l}.attn_k_norm.weight"), &kn);
            write_2d(
                writers,
                &format!("blk.{l}.attn_q.weight"),
                nh * hd,
                h,
                &wq,
                DType::DQ4,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_k.weight"),
                nkv * hd,
                h,
                &wk,
                DType::DQ4,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_v.weight"),
                nkv * hd,
                h,
                &wv,
                DType::DQ4,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_output.weight"),
                h,
                nh * hd,
                &wo,
                DType::DQ4,
                Some(1),
            );
        }
        if l == 1 {
            let iqp = rng.vec(nkv * idim * h, 0.15);
            let ikp = rng.vec(idim * h, 0.15);
            let iqn = rng.norm_vec(idim);
            let ikn = rng.norm_vec(idim);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.1.indexer.q_proj.weight",
                    nkv * idim,
                    h,
                    &iqp,
                    DType::BF16,
                    None,
                );
                write_2d(
                    writers,
                    "blk.1.indexer.k_proj.weight",
                    idim,
                    h,
                    &ikp,
                    DType::BF16,
                    None,
                );
                write_1d(writers, "blk.1.indexer.q_norm.weight", &iqn);
                write_1d(writers, "blk.1.indexer.k_norm.weight", &ikn);
            }
        }
        if l == 0 {
            let fg = rng.vec(dense_inter * h, 0.12);
            let fu = rng.vec(dense_inter * h, 0.12);
            let fd = rng.vec(h * dense_inter, 0.12);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.0.ffn_gate.weight",
                    dense_inter,
                    h,
                    &fg,
                    DType::DQ4,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.0.ffn_up.weight",
                    dense_inter,
                    h,
                    &fu,
                    DType::DQ4,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.0.ffn_down.weight",
                    h,
                    dense_inter,
                    &fd,
                    DType::DQ4,
                    Some(1),
                );
            }
        } else {
            let router = rng.vec(n_experts * h, 0.2);
            let bias = rng.vec(n_experts, 0.05);
            let sg = rng.vec(s_inter * h, 0.12);
            let su = rng.vec(s_inter * h, 0.12);
            let sd = rng.vec(h * s_inter, 0.12);
            let ge = rng.vec(n_experts * e_inter * h, 0.12);
            let ue = rng.vec(n_experts * e_inter * h, 0.12);
            let de = rng.vec(n_experts * h * e_inter, 0.12);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.1.ffn_gate_inp.weight",
                    n_experts,
                    h,
                    &router,
                    DType::F32,
                    None,
                );
                write_1d(writers, "blk.1.exp_probs_b.bias", &bias);
                write_2d(
                    writers,
                    "blk.1.ffn_gate_shexp.weight",
                    s_inter,
                    h,
                    &sg,
                    DType::DQ4,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.1.ffn_up_shexp.weight",
                    s_inter,
                    h,
                    &su,
                    DType::DQ4,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.1.ffn_down_shexp.weight",
                    h,
                    s_inter,
                    &sd,
                    DType::DQ4,
                    Some(1),
                );

                let tp = writers.len();
                for (tname, erows, ecols, data, axis) in [
                    ("blk.1.ffn_gate_exps.weight", e_inter, h, &ge, 0u8),
                    ("blk.1.ffn_up_exps.weight", e_inter, h, &ue, 0u8),
                    ("blk.1.ffn_down_exps.weight", h, e_inter, &de, 1u8),
                ] {
                    for (rank, wr) in writers.iter_mut().enumerate() {
                        let mut all_b2 = Vec::new();
                        let mut all_b1 = Vec::new();
                        let mut all_sc = Vec::new();
                        let (sr, sc) = if axis == 0 {
                            (erows / tp, ecols)
                        } else {
                            (erows, ecols / tp)
                        };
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
                            let rep = quantize_u3_sliced_with_imatrix(&sub, sr, sc, None).unwrap();
                            padded = rep.padded_rows;
                            all_b2.extend_from_slice(&rep.plane_b2);
                            all_b1.extend_from_slice(&rep.plane_b1);
                            all_sc.extend_from_slice(&rep.scales);
                        }
                        wr.add_tensor(
                            tname,
                            DType::DQ3,
                            vec![n_experts, sr, sc],
                            padded,
                            Some(axis),
                            &[
                                ("plane_b2", bytemuck::cast_slice(&all_b2)),
                                ("plane_b1", bytemuck::cast_slice(&all_b1)),
                                ("scales", bytemuck::cast_slice(&all_sc)),
                            ],
                        )
                        .unwrap();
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
        .kv_cache_config_dist(&dev.profile, 32, KvDType::Q4, None)
        .unwrap();
    let mut kv1 = PagedKvCache::new(&dev, kv_cfg1).unwrap();
    let mut seq1 = kv1.new_sequence(&dev);
    let mut scr1 = ExecutionScratch::new(&dev, &m1.config, 8);
    m1.forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv1, &mut seq1, 0, &mut scr1)
        .unwrap();
    m1.forward_logits_gpu(&[6], &mut kv1, &mut seq1, 5, &mut scr1)
        .unwrap();
    let tp1_logits = m1.read_logits(&scr1).unwrap()[..vocab].to_vec();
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
                                KvDType::Q4,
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
                        let logits = model.read_logits(&scr).unwrap();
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

        // Rank 0 and Rank 1 must produce identical logits and identical greedy token ID.
        assert_logits_close("tp2 r0 vs r1", &results[0].0, &results[1].0, 1e-4);
        assert_eq!(results[0].1, results[1].1);

        // Compare TP=2 vs TP=1 (cosine similarity / top-1 sanity; slightly different quantization noise due to split cols).
        let dot: f32 = tp1_logits
            .iter()
            .zip(results[0].0.iter())
            .map(|(a, b)| a * b)
            .sum();
        let n1: f32 = tp1_logits.iter().map(|v| v * v).sum::<f32>().sqrt();
        let n2: f32 = results[0].0.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cos = dot / (n1 * n2).max(1e-6);
        assert!(
            cos > 0.90,
            "TP=2 {wire:?} vs TP=1 cosine similarity too low: {cos} (tp1_top={tp1_top}, tp2_top={})",
            results[0].1
        );
    }

    let _ = std::fs::remove_file(&p_tp1);
    let _ = std::fs::remove_file(&p_r0);
    let _ = std::fs::remove_file(&p_r1);
}

#[test]
pub(super) fn synthetic_minimax_m3_uma_shard_heterogeneous_moe_parity() {
    use dubu_core::{DType, DubuShardWriter, quantize_u3_sliced_with_imatrix, quantize_uprog24};
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{CommBackend, ParallelMode, WireDType};
    use half::bf16;
    use std::sync::Arc;

    let mut rng = Rng::new(4008);
    let h = 64usize;
    let vocab = 32usize;
    let n_layers = 2usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let idim = 64usize;
    let bsize = 4usize;
    let dense_inter = 128usize;
    let e_inter = 128usize;
    let s_inter = 128usize;
    let n_experts = 4usize;

    let mut cfg_w = GgufBuilder::new();
    cfg_w.add_str("general.architecture", "minimax-m3");
    cfg_w.add_u32("minimax-m3.block_count", n_layers as u32);
    cfg_w.add_u32("minimax-m3.embedding_length", h as u32);
    cfg_w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    cfg_w.add_u32("minimax-m3.expert_feed_forward_length", e_inter as u32);
    cfg_w.add_u32(
        "minimax-m3.expert_shared_feed_forward_length",
        s_inter as u32,
    );
    cfg_w.add_u32("minimax-m3.leading_dense_block_count", 1);
    cfg_w.add_u32("minimax-m3.expert_count", n_experts as u32);
    cfg_w.add_u32("minimax-m3.expert_used_count", 2);
    cfg_w.add_u32("minimax-m3.attention.head_count", nh as u32);
    cfg_w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    cfg_w.add_u32("minimax-m3.attention.key_length", hd as u32);
    cfg_w.add_u32("minimax-m3.rope.dimension_count", rot_dim as u32);
    cfg_w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    cfg_w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);
    cfg_w.add_bool_array("minimax-m3.attention.indexer.types", &[false, true]);
    cfg_w.add_u32("minimax-m3.attention.indexer.head_count", nkv as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.key_length", idim as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.block_size", bsize as u32);
    cfg_w.add_u32("minimax-m3.attention.indexer.local_blocks", 1);
    cfg_w.add_u32("minimax-m3.attention.indexer.top_k", 1);
    cfg_w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.01);
    cfg_w.add_mat("output.weight", h, vocab, &mut rng, 0.01);
    cfg_w.add_vec("output_norm.weight", &vec![1.0f32; h]);
    let (_cfg_guard, cfg_gguf) = cfg_w.open("minimax_m3_het_cfg");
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
        DType::DQ4 => {
            let rep = quantize_uprog24(w, rows, cols).unwrap();
            writer
                .add_tensor(
                    name,
                    dt,
                    vec![rows, cols],
                    rep.padded_rows,
                    axis,
                    &[
                        ("plane_hi", bytemuck::cast_slice(&rep.plane_hi)),
                        ("plane_lo", bytemuck::cast_slice(&rep.plane_lo)),
                        ("scales", bytemuck::cast_slice(&rep.scales)),
                    ],
                )
                .unwrap();
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(w.len() * 2);
            for &v in w {
                bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            writer
                .add_tensor(name, dt, vec![rows, cols], rows, axis, &[("data", &bytes)])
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
        other => panic!("unexpected test dtype {other:?}"),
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
                    add_encoded(
                        wr,
                        name,
                        rows,
                        sc,
                        &slice_cols(w, rows, cols, c0, sc),
                        dt,
                        Some(1),
                    );
                }
                _ => unreachable!(),
            }
        }
    };
    let write_1d = |writers: &mut [DubuShardWriter], name: &str, v: &[f32]| {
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

    let pid = std::process::id();
    let p_tp1 = std::env::temp_dir().join(format!("uma_m3_het_tp1_{pid}.dubu"));
    let p_r0 = std::env::temp_dir().join(format!("uma_m3_het_r0_{pid}.dubu"));
    let p_r1 = std::env::temp_dir().join(format!("uma_m3_het_r1_{pid}.dubu"));
    let mut tp1_w = vec![
        DubuShardWriter::create(
            &p_tp1,
            "minimax-m3",
            0,
            1,
            "tp",
            "m31-quality-2node",
            meta_json.clone(),
        )
        .unwrap(),
    ];
    let mut tp2_w = vec![
        DubuShardWriter::create(
            &p_r0,
            "minimax-m3",
            0,
            2,
            "tp",
            "m31-quality-2node",
            meta_json.clone(),
        )
        .unwrap(),
        DubuShardWriter::create(
            &p_r1,
            "minimax-m3",
            1,
            2,
            "tp",
            "m31-quality-2node",
            meta_json,
        )
        .unwrap(),
    ];

    let token_embd = rng.vec(vocab * h, 0.25);
    let output_w = rng.vec(vocab * h, 0.25);
    let output_norm = rng.norm_vec(h);
    for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
        write_2d(
            writers,
            "token_embd.weight",
            vocab,
            h,
            &token_embd,
            DType::BF16,
            Some(0),
        );
        write_2d(
            writers,
            "output.weight",
            vocab,
            h,
            &output_w,
            DType::DQ4,
            Some(0),
        );
        write_1d(writers, "output_norm.weight", &output_norm);
    }
    for l in 0..n_layers {
        let an = rng.norm_vec(h);
        let fnm = rng.norm_vec(h);
        let qn = rng.norm_vec(hd);
        let kn = rng.norm_vec(hd);
        let wq = rng.vec(nh * hd * h, 0.12);
        let wk = rng.vec(nkv * hd * h, 0.12);
        let wv = rng.vec(nkv * hd * h, 0.12);
        let wo = rng.vec(h * nh * hd, 0.12);
        for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
            write_1d(writers, &format!("blk.{l}.attn_norm.weight"), &an);
            write_1d(writers, &format!("blk.{l}.ffn_norm.weight"), &fnm);
            write_1d(writers, &format!("blk.{l}.attn_q_norm.weight"), &qn);
            write_1d(writers, &format!("blk.{l}.attn_k_norm.weight"), &kn);
            write_2d(
                writers,
                &format!("blk.{l}.attn_q.weight"),
                nh * hd,
                h,
                &wq,
                DType::DQ4,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_k.weight"),
                nkv * hd,
                h,
                &wk,
                DType::DQ4,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_v.weight"),
                nkv * hd,
                h,
                &wv,
                DType::DQ4,
                Some(0),
            );
            write_2d(
                writers,
                &format!("blk.{l}.attn_output.weight"),
                h,
                nh * hd,
                &wo,
                DType::DQ4,
                Some(1),
            );
        }
        if l == 1 {
            let iqp = rng.vec(nkv * idim * h, 0.15);
            let ikp = rng.vec(idim * h, 0.15);
            let iqn = rng.norm_vec(idim);
            let ikn = rng.norm_vec(idim);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.1.indexer.q_proj.weight",
                    nkv * idim,
                    h,
                    &iqp,
                    DType::BF16,
                    None,
                );
                write_2d(
                    writers,
                    "blk.1.indexer.k_proj.weight",
                    idim,
                    h,
                    &ikp,
                    DType::BF16,
                    None,
                );
                write_1d(writers, "blk.1.indexer.q_norm.weight", &iqn);
                write_1d(writers, "blk.1.indexer.k_norm.weight", &ikn);
            }
        }
        if l == 0 {
            let fg = rng.vec(dense_inter * h, 0.12);
            let fu = rng.vec(dense_inter * h, 0.12);
            let fd = rng.vec(h * dense_inter, 0.12);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.0.ffn_gate.weight",
                    dense_inter,
                    h,
                    &fg,
                    DType::DQ4,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.0.ffn_up.weight",
                    dense_inter,
                    h,
                    &fu,
                    DType::DQ4,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.0.ffn_down.weight",
                    h,
                    dense_inter,
                    &fd,
                    DType::DQ4,
                    Some(1),
                );
            }
        } else {
            let router = rng.vec(n_experts * h, 0.2);
            let bias = rng.vec(n_experts, 0.05);
            let sg = rng.vec(s_inter * h, 0.12);
            let su = rng.vec(s_inter * h, 0.12);
            let sd = rng.vec(h * s_inter, 0.12);
            let ge = rng.vec(n_experts * e_inter * h, 0.12);
            let ue = rng.vec(n_experts * e_inter * h, 0.12);
            let de = rng.vec(n_experts * h * e_inter, 0.12);
            for writers in [&mut tp1_w[..], &mut tp2_w[..]] {
                write_2d(
                    writers,
                    "blk.1.ffn_gate_inp.weight",
                    n_experts,
                    h,
                    &router,
                    DType::F32,
                    None,
                );
                write_1d(writers, "blk.1.exp_probs_b.bias", &bias);
                write_2d(
                    writers,
                    "blk.1.ffn_gate_shexp.weight",
                    s_inter,
                    h,
                    &sg,
                    DType::DQ4,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.1.ffn_up_shexp.weight",
                    s_inter,
                    h,
                    &su,
                    DType::DQ4,
                    Some(0),
                );
                write_2d(
                    writers,
                    "blk.1.ffn_down_shexp.weight",
                    h,
                    s_inter,
                    &sd,
                    DType::DQ4,
                    Some(1),
                );

                // Heterogeneous MoE: U3_SLICED for gate_exps + up_exps, U_PROG24 for down_exps
                let tp = writers.len();
                for (tname, erows, ecols, data, axis, is_down) in [
                    ("blk.1.ffn_gate_exps.weight", e_inter, h, &ge, 0u8, false),
                    ("blk.1.ffn_up_exps.weight", e_inter, h, &ue, 0u8, false),
                    ("blk.1.ffn_down_exps.weight", h, e_inter, &de, 1u8, true),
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
                            if is_down {
                                let rep = quantize_uprog24(&sub, sr, sc).unwrap();
                                padded = rep.padded_rows;
                                p0.extend_from_slice(bytemuck::cast_slice(&rep.plane_hi));
                                p1.extend_from_slice(bytemuck::cast_slice(&rep.plane_lo));
                                p2.extend_from_slice(bytemuck::cast_slice(&rep.scales));
                            } else {
                                let rep =
                                    quantize_u3_sliced_with_imatrix(&sub, sr, sc, None).unwrap();
                                padded = rep.padded_rows;
                                p0.extend_from_slice(bytemuck::cast_slice(&rep.plane_b2));
                                p1.extend_from_slice(bytemuck::cast_slice(&rep.plane_b1));
                                p2.extend_from_slice(bytemuck::cast_slice(&rep.scales));
                            }
                        }
                        if is_down {
                            wr.add_tensor(
                                tname,
                                DType::DQ4,
                                vec![n_experts, sr, sc],
                                padded,
                                Some(axis),
                                &[("plane_hi", &p0), ("plane_lo", &p1), ("scales", &p2)],
                            )
                            .unwrap();
                        } else {
                            wr.add_tensor(
                                tname,
                                DType::DQ3,
                                vec![n_experts, sr, sc],
                                padded,
                                Some(axis),
                                &[("plane_b2", &p0), ("plane_b1", &p1), ("scales", &p2)],
                            )
                            .unwrap();
                        }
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
        .kv_cache_config_dist(&dev.profile, 32, KvDType::Q4, None)
        .unwrap();
    let mut kv1 = PagedKvCache::new(&dev, kv_cfg1).unwrap();
    let mut seq1 = kv1.new_sequence(&dev);
    let mut scr1 = ExecutionScratch::new(&dev, &m1.config, 8);
    m1.forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv1, &mut seq1, 0, &mut scr1)
        .unwrap();
    m1.forward_logits_gpu(&[6], &mut kv1, &mut seq1, 5, &mut scr1)
        .unwrap();
    let tp1_logits = m1.read_logits(&scr1).unwrap()[..vocab].to_vec();

    let comms = create_inproc_world(2, WireDType::Bf16);
    let paths = [&p_r0, &p_r1];
    let results: Vec<Vec<f32>> = std::thread::scope(|s| {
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
                        .kv_cache_config_dist(&dev_r.profile, 32, KvDType::Q4, model.dist.as_ref())
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev_r, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev_r);
                    let mut scr = ExecutionScratch::new(&dev_r, &model.config, 8);
                    model
                        .forward_logits_gpu(&[1, 3, 2, 4, 5], &mut kv, &mut seq, 0, &mut scr)
                        .unwrap();
                    model
                        .forward_logits_gpu(&[6], &mut kv, &mut seq, 5, &mut scr)
                        .unwrap();
                    model.read_logits(&scr).unwrap()[..vocab].to_vec()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_logits_close("het tp2 r0 vs r1", &results[0], &results[1], 1e-4);
    let dot: f32 = tp1_logits
        .iter()
        .zip(results[0].iter())
        .map(|(a, b)| a * b)
        .sum();
    let n1: f32 = tp1_logits.iter().map(|v| v * v).sum::<f32>().sqrt();
    let n2: f32 = results[0].iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos = dot / (n1 * n2).max(1e-6);
    assert!(cos > 0.90, "heterogeneous TP=2 vs TP=1 cos too low: {cos}");

    let _ = std::fs::remove_file(&p_tp1);
    let _ = std::fs::remove_file(&p_r0);
    let _ = std::fs::remove_file(&p_r1);
}
