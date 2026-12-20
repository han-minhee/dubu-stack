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
pub(super) fn synthetic_gemma4_swa_shared_kv_ple_moe_softcap_parity() {
    assert_eq!(
        ModelArch::from_gguf_arch("gemma4", false).unwrap(),
        ModelArch::Gemma4
    );
    assert_eq!(
        ModelArch::from_gguf_arch("gemini4", false).unwrap(),
        ModelArch::Gemma4
    );

    let mut rng = Rng::new(4002);
    let h = 16usize;
    let vocab = 24usize;
    let n_layers = 4usize;
    let nh = 2usize;
    let nkv_swa = 2usize;
    let nkv_glob = 1usize;
    let hd_swa = 16usize;
    let hd_glob = 32usize;
    let rot_glob = 16usize;
    let ple_dim = 8usize;
    let dense_inter = 12usize;
    let e_inter = 8usize;
    let n_experts = 4usize;

    let mut w = GgufBuilder::new();
    // Explicitly test the "gemini4" alias with "gemini4.*" metadata keys.
    w.add_str("general.architecture", "gemini4");
    w.add_u32("gemini4.block_count", n_layers as u32);
    w.add_u32("gemini4.embedding_length", h as u32);
    w.add_u32("gemini4.feed_forward_length", dense_inter as u32);
    w.add_u32("gemini4.expert_feed_forward_length", e_inter as u32);
    w.add_u32("gemini4.expert_count", n_experts as u32);
    w.add_u32("gemini4.expert_used_count", 2);
    w.add_u32("gemini4.attention.head_count", nh as u32);
    w.add_u32("gemini4.attention.head_count_kv", nkv_swa as u32);
    w.add_u32("gemini4.attention.head_count_kv_global", nkv_glob as u32);
    w.add_u32("gemini4.attention.key_length", hd_glob as u32);
    w.add_u32("gemini4.attention.key_length_swa", hd_swa as u32);
    w.add_u32("gemini4.rope.dimension_count", rot_glob as u32);
    w.add_f32("gemini4.rope.freq_base", 1_000_000.0);
    w.add_f32("gemini4.rope.freq_base_swa", 10_000.0);
    w.add_f32("gemini4.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("gemini4.attention.scale", 1.0);
    w.add_f32("gemini4.final_logit_softcapping", 30.0);
    w.add_bool_array(
        "gemini4.attention.sliding_window_pattern",
        &[true, false, true, false],
    );
    w.add_u32("gemini4.attention.sliding_window", 4);
    w.add_u32("gemini4.attention.shared_kv_layers", 1);
    w.add_u32("gemini4.embedding_length_per_layer", ple_dim as u32);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("rope_freqs.weight", &vec![1.0f32; rot_glob / 2]);
    w.add_mat(
        "per_layer_tok_embd.weight",
        n_layers * ple_dim,
        vocab,
        &mut rng,
        0.2,
    );
    w.add_mat(
        "per_layer_model_proj.weight",
        h,
        n_layers * ple_dim,
        &mut rng,
        0.2,
    );
    w.add_vec("per_layer_proj_norm.weight", &rng.norm_vec(ple_dim));

    for l in 0..n_layers {
        let is_swa = l % 2 == 0;
        let hd = if is_swa { hd_swa } else { hd_glob };
        let nkv = if is_swa { nkv_swa } else { nkv_glob };
        let has_kv_write = l < n_layers - 1;

        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("blk.{l}.attn_q.weight"), h, nh * hd, &mut rng, 0.2);
        if has_kv_write {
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
            w.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        }
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        w.add_vec(&format!("blk.{l}.attn_post_norm.weight"), &rng.norm_vec(h));

        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate.weight"),
            h,
            dense_inter,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_up.weight"),
            h,
            dense_inter,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_down.weight"),
            dense_inter,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(&format!("blk.{l}.ffn_post_norm.weight"), &rng.norm_vec(h));

        // Parallel Dense + MoE branch with dedicated pre/post/router norms
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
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
        w.add_vec(&format!("blk.{l}.ffn_pre_norm_2.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("blk.{l}.ffn_post_norm_1.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("blk.{l}.ffn_post_norm_2.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("blk.{l}.ffn_gate_inp_s.weight"), &rng.norm_vec(h));

        w.add_mat(
            &format!("blk.{l}.per_layer_inp_gate.weight"),
            h,
            ple_dim,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.per_layer_proj.weight"),
            ple_dim,
            h,
            &mut rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.per_layer_post_norm.weight"),
            &rng.norm_vec(h),
        );
        w.add_vec(&format!("blk.{l}.out_scale.weight"), &[0.9]);
    }

    let (_guard, gguf) = w.open("gemma4");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Gemma4);

    let cpu = CpuGemma4Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    let prompt = [2u32, 5, 1];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("gemma4/gemini4 prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    gpu.forward_logits_gpu(&[7u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_dec = cpu.forward(&[2, 5, 1, 7]);
    assert_logits_close("gemma4/gemini4 decode", &gpu_dec, &cpu_dec, 5e-2);
    kv.free_sequence(&mut seq);

    // Wave 3: batched multi-slot Gemma4 decode (`B = 3` varying lengths) & verify_last_k parity
    {
        let mut s0 = kv.new_sequence(&dev);
        let mut s1 = kv.new_sequence(&dev);
        let mut s2 = kv.new_sequence(&dev);
        let p0 = [2u32, 5];
        let p1 = [1u32, 7, 3];
        let p2 = [6u32, 2, 4, 8];
        gpu.forward_logits_gpu(&p0, &mut kv, &mut s0, 0, &mut scratch)
            .unwrap();
        gpu.forward_logits_gpu(&p1, &mut kv, &mut s1, 0, &mut scratch)
            .unwrap();
        gpu.forward_logits_gpu(&p2, &mut kv, &mut s2, 0, &mut scratch)
            .unwrap();
        let next_toks = [1u32, 4, 0];
        let mut slot_refs = [&mut s0, &mut s1, &mut s2];
        let got = gpu
            .forward_decode_batch_gpu(&next_toks, &mut kv, &mut slot_refs, &mut scratch)
            .unwrap();
        let exp0 = argmax(&cpu.forward(&[2, 5, 1])) as u32;
        let exp1 = argmax(&cpu.forward(&[1, 7, 3, 4])) as u32;
        let exp2 = argmax(&cpu.forward(&[6, 2, 4, 8, 0])) as u32;
        assert_eq!(
            got,
            vec![exp0, exp1, exp2],
            "gemma4 batched decode mismatch"
        );
        kv.free_sequence(&mut s0);
        kv.free_sequence(&mut s1);
        kv.free_sequence(&mut s2);

        let mut sv = kv.new_sequence(&dev);
        let vtoks = [2u32, 5, 1, 7];
        let vgot = gpu
            .forward_verify_last_k(&vtoks, &mut kv, &mut sv, 0, &mut scratch)
            .unwrap();
        assert_eq!(vgot[3], argmax(&cpu_dec) as u32);
        kv.free_sequence(&mut sv);
    }

    // SSD-offloaded PLE + overlapped model_proj parity
    let gpu_ssd = TransformerModel::from_gguf(
        dev.clone(),
        &gguf,
        &LoadOptions {
            ssd_offload: dubu_core::SsdOffloadConfig {
                mode: dubu_core::SsdOffloadMode::ForceSsd,
                dram_cache_bytes: 256,
                io_threads: 2,
                ..dubu_core::SsdOffloadConfig::default()
            },
            ..LoadOptions::default()
        },
    )
    .unwrap();
    assert!(gpu_ssd.weights.ssd_offload_bytes() > 0);
    let mut seq_ssd = kv.new_sequence(&dev);
    gpu_ssd
        .forward_logits_gpu(&prompt, &mut kv, &mut seq_ssd, 0, &mut scratch)
        .unwrap();
    let ssd_prefill = gpu_ssd.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    assert_logits_close("gemma4 ssd prefill", &ssd_prefill, &cpu_prefill, 5e-2);
    assert!(gpu_ssd.weights.ssd_offload_stats().unwrap().ssd_reads > 0);
}

#[test]
pub(super) fn synthetic_gemma4_dense_tp2_and_batched_decode_parity() {
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{CommBackend, ParallelMode, WireDType};
    use std::sync::Arc;

    let mut rng = Rng::new(4099);
    let h = 32usize;
    let vocab = 32usize;
    let n_layers = 4usize;
    let nh = 4usize;
    let nkv_swa = 2usize;
    let nkv_glob = 2usize;
    let hd_swa = 16usize;
    let hd_glob = 32usize;
    let rot_glob = 16usize;
    let dense_inter = 64usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "gemma4");
    w.add_u32("gemma4.block_count", n_layers as u32);
    w.add_u32("gemma4.embedding_length", h as u32);
    w.add_u32("gemma4.feed_forward_length", dense_inter as u32);
    w.add_u32("gemma4.attention.head_count", nh as u32);
    w.add_u32("gemma4.attention.head_count_kv", nkv_swa as u32);
    w.add_u32("gemma4.attention.head_count_kv_global", nkv_glob as u32);
    w.add_u32("gemma4.attention.key_length", hd_glob as u32);
    w.add_u32("gemma4.attention.key_length_swa", hd_swa as u32);
    w.add_u32("gemma4.rope.dimension_count", rot_glob as u32);
    w.add_f32("gemma4.rope.freq_base", 1_000_000.0);
    w.add_f32("gemma4.rope.freq_base_swa", 10_000.0);
    w.add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("gemma4.attention.scale", 1.0);
    w.add_f32("gemma4.final_logit_softcapping", 30.0);
    w.add_bool_array(
        "gemma4.attention.sliding_window_pattern",
        &[true, false, true, false],
    );
    w.add_u32("gemma4.attention.sliding_window", 4);
    w.add_u32("gemma4.attention.shared_kv_layers", 0);

    // Tied embeddings (no separate output.weight), matching Gemma-4-31B-it.
    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.2);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_vec("rope_freqs.weight", &vec![1.0f32; rot_glob / 2]);

    for l in 0..n_layers {
        let is_swa = l % 2 == 0;
        let hd = if is_swa { hd_swa } else { hd_glob };
        let nkv = if is_swa { nkv_swa } else { nkv_glob };
        let has_v = is_swa; // tie_k_v=true on global attention layers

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
        if has_v {
            w.add_mat(
                &format!("blk.{l}.attn_v.weight"),
                h,
                nkv * hd,
                &mut rng,
                0.15,
            );
        }
        w.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        w.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        w.add_mat(
            &format!("blk.{l}.attn_output.weight"),
            nh * hd,
            h,
            &mut rng,
            0.15,
        );
        w.add_vec(&format!("blk.{l}.attn_post_norm.weight"), &rng.norm_vec(h));

        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate.weight"),
            h,
            dense_inter,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_up.weight"),
            h,
            dense_inter,
            &mut rng,
            0.15,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_down.weight"),
            dense_inter,
            h,
            &mut rng,
            0.15,
        );
        w.add_vec(&format!("blk.{l}.ffn_post_norm.weight"), &rng.norm_vec(h));
    }

    let (_guard, gguf) = w.open("gemma4_dense_tp2");
    let dev = gpu_device();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    assert!(gpu.supports_decode_batch());

    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let prompt = [2u32, 5, 1, 7];
    let step_tok = [3u32];
    let verify_toks = [4u32, 6, 8];

    // 1. Single-node reference logits, verify_last_k, and sequential vs batched decode
    let mut kv_ref = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq_ref = kv_ref.new_sequence(&dev);
    let mut scratch_ref = ExecutionScratch::new(&dev, &cfg, 8);
    gpu.forward_logits_gpu(&prompt, &mut kv_ref, &mut seq_ref, 0, &mut scratch_ref)
        .unwrap();
    let ref_prefill = gpu.read_logits(&scratch_ref).unwrap()[..vocab].to_vec();

    gpu.forward_logits_gpu(
        &step_tok,
        &mut kv_ref,
        &mut seq_ref,
        prompt.len(),
        &mut scratch_ref,
    )
    .unwrap();
    let ref_dec = gpu.read_logits(&scratch_ref).unwrap()[..vocab].to_vec();

    let ref_verify = gpu
        .forward_verify_last_k(
            &verify_toks,
            &mut kv_ref,
            &mut seq_ref,
            prompt.len() + 1,
            &mut scratch_ref,
        )
        .unwrap();

    // Sequential 2-slot reference vs batched decode (batch = 2)
    let p_a = [2u32, 5];
    let p_b = [1u32, 7, 3];
    let n_ab = [4u32, 6];
    let mut seq_a_ref = kv_ref.new_sequence(&dev);
    let mut seq_b_ref = kv_ref.new_sequence(&dev);
    gpu.forward_logits_gpu(&p_a, &mut kv_ref, &mut seq_a_ref, 0, &mut scratch_ref)
        .unwrap();
    gpu.forward_logits_gpu(
        &[n_ab[0]],
        &mut kv_ref,
        &mut seq_a_ref,
        p_a.len(),
        &mut scratch_ref,
    )
    .unwrap();
    let ref_slot0 = gpu.read_logits(&scratch_ref).unwrap()[..vocab].to_vec();
    gpu.forward_logits_gpu(&p_b, &mut kv_ref, &mut seq_b_ref, 0, &mut scratch_ref)
        .unwrap();
    gpu.forward_logits_gpu(
        &[n_ab[1]],
        &mut kv_ref,
        &mut seq_b_ref,
        p_b.len(),
        &mut scratch_ref,
    )
    .unwrap();
    let ref_slot1 = gpu.read_logits(&scratch_ref).unwrap()[..vocab].to_vec();

    let mut seq_a = kv_ref.new_sequence(&dev);
    let mut seq_b = kv_ref.new_sequence(&dev);
    gpu.forward_logits_gpu(&p_a, &mut kv_ref, &mut seq_a, 0, &mut scratch_ref)
        .unwrap();
    gpu.forward_logits_gpu(&p_b, &mut kv_ref, &mut seq_b, 0, &mut scratch_ref)
        .unwrap();
    let mut slots = [&mut seq_a, &mut seq_b];
    let batch_ids = gpu
        .forward_decode_batch_gpu(&n_ab, &mut kv_ref, &mut slots, &mut scratch_ref)
        .unwrap();
    let batch_logits = gpu.read_batch_logits(&scratch_ref, 2).unwrap();
    assert_logits_close(
        "gemma4 batch slot0",
        &batch_logits[..vocab],
        &ref_slot0,
        1e-2,
    );
    assert_logits_close(
        "gemma4 batch slot1",
        &batch_logits[vocab..2 * vocab],
        &ref_slot1,
        1e-2,
    );
    assert_eq!(
        batch_ids,
        vec![argmax(&ref_slot0) as u32, argmax(&ref_slot1) as u32]
    );

    // 2. TP=2 inproc parity (prefill, decode, verify_last_k, supports_decode_batch == false)
    let comms = create_inproc_world(2, WireDType::F32);
    let tp_results = std::thread::scope(|s| {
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
                    let batch_flag = model.supports_decode_batch();
                    let kv_cfg_r = model
                        .config
                        .kv_cache_config_dist(&dev_r.profile, 32, KvDType::F16, model.dist.as_ref())
                        .unwrap();
                    let mut kv_r = PagedKvCache::new(&dev_r, kv_cfg_r).unwrap();
                    let mut seq_r = kv_r.new_sequence(&dev_r);
                    let mut scr_r = ExecutionScratch::new(&dev_r, &model.config, 8);
                    model
                        .forward_logits_gpu(&prompt, &mut kv_r, &mut seq_r, 0, &mut scr_r)
                        .unwrap();
                    let pre = model.read_logits(&scr_r).unwrap()[..vocab].to_vec();
                    model
                        .forward_logits_gpu(
                            &step_tok,
                            &mut kv_r,
                            &mut seq_r,
                            prompt.len(),
                            &mut scr_r,
                        )
                        .unwrap();
                    let dec = model.read_logits(&scr_r).unwrap()[..vocab].to_vec();
                    let ver = model
                        .forward_verify_last_k(
                            &verify_toks,
                            &mut kv_r,
                            &mut seq_r,
                            prompt.len() + 1,
                            &mut scr_r,
                        )
                        .unwrap();
                    (pre, dec, ver, batch_flag)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });

    for (rank, (pre, dec, ver, batch_flag)) in tp_results.iter().enumerate() {
        assert!(
            !batch_flag,
            "rank {rank}: TP Gemma4 must report supports_decode_batch() == false"
        );
        assert_logits_close(
            &format!("gemma4 tp2 rank{rank} prefill"),
            pre,
            &ref_prefill,
            1e-2,
        );
        assert_logits_close(
            &format!("gemma4 tp2 rank{rank} decode"),
            dec,
            &ref_dec,
            1e-2,
        );
        assert_eq!(argmax(pre), argmax(&ref_prefill));
        assert_eq!(argmax(dec), argmax(&ref_dec));
        assert_eq!(ver, &ref_verify);
    }
}
