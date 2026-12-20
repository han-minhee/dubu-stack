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

pub(super) fn build_synthetic_ernie55_gguf(tag: &str, seed: u64) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(seed);
    let n_layers = 3usize; // L0 dense+HCA, L1 MoE+HCA, L2 MoE+MLA-DSA
    let h = 64usize;
    let inter = 64usize;
    let n_heads = 4usize;
    let o_groups = 2usize;
    let o_lora = 32usize;
    let q_lora = 32usize;
    let kv_lora = 64usize;
    let rot_dim = 32usize;
    let mla_qk_nope = 32usize;
    let mla_qk_head = mla_qk_nope + rot_dim;
    let mla_v = 32usize;
    let hca_hd = 64usize;
    let ratio = 4usize;
    let swa = 4usize;
    let hc = 4usize;
    let hc_mix_dim = (2 + hc) * hc;
    let idx_nh = 2usize;
    let idx_dim = 64usize;
    let idx_topk = 4usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let moe_lat = 64usize;
    let moe_inter = 64usize;
    let vocab = 32usize;

    let mut b = GgufBuilder::new();
    b.add_str("general.architecture", "ernie5_5");
    b.add_str("general.name", "ernie55-synthetic");
    b.add_u32("ernie5_5.block_count", n_layers as u32);
    b.add_u32("ernie5_5.embedding_length", h as u32);
    b.add_u32("ernie5_5.feed_forward_length", inter as u32);
    b.add_u32("ernie5_5.expert_feed_forward_length", moe_inter as u32);
    b.add_u32(
        "ernie5_5.expert_shared_feed_forward_length",
        moe_inter as u32,
    );
    b.add_u32("ernie5_5.expert_latent_length", moe_lat as u32);
    b.add_u32("ernie5_5.expert_shared_count", 1);
    b.add_u32("ernie5_5.leading_dense_block_count", 1);
    b.add_u32("ernie5_5.attention.head_count", n_heads as u32);
    b.add_u32("ernie5_5.attention.head_count_kv", 1);
    b.add_u32("ernie5_5.attention.key_length", (kv_lora + rot_dim) as u32);
    b.add_u32("ernie5_5.attention.value_length", kv_lora as u32);
    b.add_u32("ernie5_5.attention.key_length_swa", hca_hd as u32);
    b.add_u32("ernie5_5.attention.key_length_mla", mla_qk_head as u32);
    b.add_u32("ernie5_5.attention.value_length_mla", mla_v as u32);
    b.add_u32("ernie5_5.attention.q_lora_rank", q_lora as u32);
    b.add_u32("ernie5_5.attention.kv_lora_rank", kv_lora as u32);
    b.add_u32("ernie5_5.attention.output_group_count", o_groups as u32);
    b.add_u32("ernie5_5.attention.output_lora_rank", o_lora as u32);
    b.add_u32("ernie5_5.attention.sliding_window", swa as u32);
    b.add_i32_array(
        "ernie5_5.attention.compress_ratios",
        &[ratio as i32, ratio as i32, 0],
    );
    b.add_f32("ernie5_5.attention.compress_rope_freq_base", 160_000.0);
    b.add_u32("ernie5_5.attention.indexer.head_count", idx_nh as u32);
    b.add_u32("ernie5_5.attention.indexer.key_length", idx_dim as u32);
    b.add_u32("ernie5_5.attention.indexer.top_k", idx_topk as u32);
    b.add_u32("ernie5_5.rope.dimension_count", rot_dim as u32);
    b.add_f32("ernie5_5.rope.freq_base", 8_000_000.0);
    b.add_f32("ernie5_5.rope.scaling.factor", 4.0);
    b.add_u32("ernie5_5.rope.scaling.original_context_length", 128);
    b.add_u32("ernie5_5.hyper_connection.count", hc as u32);
    b.add_u32("ernie5_5.hyper_connection.sinkhorn_iterations", 10);
    b.add_f32("ernie5_5.hyper_connection.epsilon", 1e-6);
    b.add_f32("ernie5_5.activation.situ_beta", 4.0);
    b.add_f32("ernie5_5.activation.situ_linear_beta", 25.0);
    b.add_u32("ernie5_5.context_length", 64);
    b.add_u32("ernie5_5.vocab_size", vocab as u32);
    b.add_u32("ernie5_5.expert_count", n_exp as u32);
    b.add_u32("ernie5_5.expert_used_count", k_used as u32);
    b.add_f32("ernie5_5.attention.layer_norm_rms_epsilon", 1e-6);
    b.add_f32_array(
        "ernie5_5.logit_multimax",
        &[-2.0, 2.0, -5.0, 5.0, 0.2, -0.1, 0.05, -0.02],
    );

    b.add_mat("token_embd.weight", h, vocab, &mut rng, 0.2);
    b.add_vec("output_norm.weight", &rng.norm_vec(h));
    b.add_mat("output.weight", h, vocab, &mut rng, 0.2);
    b.add_mat("output_hc_fn.weight", hc * h, hc, &mut rng, 0.1);
    b.add_vec("output_hc_base.weight", &rng.vec(hc, 0.1));
    b.add_vec("output_hc_scale.weight", &[0.2]);

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        b.add_vec(&format!("{p}.attn_norm.weight"), &rng.norm_vec(h));
        b.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));
        b.add_mat(
            &format!("{p}.hc_attn_fn.weight"),
            hc * h,
            hc_mix_dim,
            &mut rng,
            0.1,
        );
        b.add_vec(
            &format!("{p}.hc_attn_base.weight"),
            &rng.vec(hc_mix_dim, 0.1),
        );
        b.add_vec(&format!("{p}.hc_attn_scale.weight"), &[0.1, 0.1, 0.1]);
        b.add_mat(
            &format!("{p}.hc_ffn_fn.weight"),
            hc * h,
            hc_mix_dim,
            &mut rng,
            0.1,
        );
        b.add_vec(
            &format!("{p}.hc_ffn_base.weight"),
            &rng.vec(hc_mix_dim, 0.1),
        );
        b.add_vec(&format!("{p}.hc_ffn_scale.weight"), &[0.1, 0.1, 0.1]);
        b.add_vec(&format!("{p}.attn_sinks.weight"), &rng.vec(n_heads, 0.2));
        b.add_mat(
            &format!("{p}.attn_vha.weight"),
            n_heads,
            n_heads,
            &mut rng,
            0.15,
        );
        b.add_mat(&format!("{p}.attn_q_a.weight"), h, q_lora, &mut rng, 0.15);
        b.add_vec(&format!("{p}.attn_q_a_norm.weight"), &rng.norm_vec(q_lora));

        if l < 2 {
            b.add_mat(
                &format!("{p}.attn_q_b.weight"),
                q_lora,
                n_heads * hca_hd,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.attn_gate.weight"),
                q_lora,
                o_groups * o_lora,
                &mut rng,
                0.15,
            );
            b.add_mat(&format!("{p}.attn_kv.weight"), h, hca_hd, &mut rng, 0.15);
            b.add_vec(&format!("{p}.attn_kv_a_norm.weight"), &rng.norm_vec(hca_hd));
            b.add_3d(
                &format!("{p}.attn_output_a.weight"),
                (n_heads * hca_hd) / o_groups,
                o_lora,
                o_groups,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.attn_output_b.weight"),
                o_groups * o_lora,
                h,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.attn_compressor_kv.weight"),
                h,
                hca_hd,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.attn_compressor_gate.weight"),
                h,
                hca_hd,
                &mut rng,
                0.15,
            );
            b.add_vec(
                &format!("{p}.attn_compressor_ape.weight"),
                &rng.vec(ratio * hca_hd, 0.1),
            );
            b.add_vec(
                &format!("{p}.attn_compressor_norm.weight"),
                &rng.norm_vec(hca_hd),
            );
        } else {
            b.add_mat(
                &format!("{p}.attn_q_b.weight"),
                q_lora,
                n_heads * mla_qk_head,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.attn_gate.weight"),
                q_lora,
                n_heads * mla_v,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.attn_kv_a_mqa.weight"),
                h,
                kv_lora + rot_dim,
                &mut rng,
                0.15,
            );
            b.add_vec(
                &format!("{p}.attn_kv_a_norm.weight"),
                &rng.norm_vec(kv_lora),
            );
            b.add_3d(
                &format!("{p}.attn_k_b.weight"),
                mla_qk_nope,
                kv_lora,
                n_heads,
                &mut rng,
                0.1,
            );
            b.add_3d(
                &format!("{p}.attn_v_b.weight"),
                kv_lora,
                mla_v,
                n_heads,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.attn_output.weight"),
                n_heads * mla_v,
                h,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.indexer.attn_k.weight"),
                h,
                idx_dim,
                &mut rng,
                0.15,
            );
            b.add_vec(
                &format!("{p}.indexer.k_norm.weight"),
                &rng.norm_vec(idx_dim),
            );
            b.add_vec(&format!("{p}.indexer.k_norm.bias"), &rng.vec(idx_dim, 0.1));
            b.add_mat(
                &format!("{p}.indexer.attn_q_b.weight"),
                q_lora,
                idx_nh * idx_dim,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.indexer.proj.weight"),
                h,
                idx_nh,
                &mut rng,
                0.2,
            );
        }

        if l == 0 {
            b.add_mat(&format!("{p}.ffn_gate.weight"), h, inter, &mut rng, 0.12);
            b.add_mat(&format!("{p}.ffn_up.weight"), h, inter, &mut rng, 0.12);
            b.add_mat(&format!("{p}.ffn_down.weight"), inter, h, &mut rng, 0.12);
        } else {
            b.add_mat(
                &format!("{p}.ffn_gate_inp.weight"),
                h,
                2 * n_exp,
                &mut rng,
                0.25,
            );
            b.add_vec(&format!("{p}.exp_probs_b.bias"), &rng.vec(n_exp, 0.05));
            b.add_vec(&format!("{p}.exp_scale.weight"), &rng.norm_vec(n_exp));
            b.add_mat(
                &format!("{p}.ffn_routed_down.weight"),
                h,
                moe_lat,
                &mut rng,
                0.12,
            );
            b.add_vec(
                &format!("{p}.ffn_routed_norm.weight"),
                &rng.norm_vec(moe_lat),
            );
            b.add_mat(
                &format!("{p}.ffn_routed_up.weight"),
                moe_lat,
                h,
                &mut rng,
                0.12,
            );
            b.add_3d(
                &format!("{p}.ffn_gate_exps.weight"),
                moe_lat,
                moe_inter,
                n_exp,
                &mut rng,
                0.1,
            );
            b.add_3d(
                &format!("{p}.ffn_up_exps.weight"),
                moe_lat,
                moe_inter,
                n_exp,
                &mut rng,
                0.1,
            );
            b.add_3d(
                &format!("{p}.ffn_down_exps.weight"),
                moe_inter,
                moe_lat,
                n_exp,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.ffn_gate_shexp.weight"),
                h,
                moe_inter,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.ffn_up_shexp.weight"),
                h,
                moe_inter,
                &mut rng,
                0.1,
            );
            b.add_mat(
                &format!("{p}.ffn_down_shexp.weight"),
                moe_inter,
                h,
                &mut rng,
                0.1,
            );
        }
    }
    b.open(tag)
}

#[test]
pub(super) fn ernie55_synthetic_cpu_gpu_parity() {
    let (_tmp, gguf) = build_synthetic_ernie55_gguf("ernie55_parity", 20261214);
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Ernie55);

    let cpu_w = crate::arch::ernie55::cpu_load_ernie55_weights(&gguf, &cfg).unwrap();
    let model = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config_dist(&dev.profile, 32, KvDType::F16, None)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scr = ExecutionScratch::new(&dev, &cfg, 16);
    let mut cpu_kv = crate::arch::ernie55::Ernie55CpuKvCache::default();

    let prompt = [1u32, 3, 5, 7, 9, 11];
    model
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
        .unwrap();
    let gpu_p = model.read_logits(&scr).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_p = crate::arch::ernie55::cpu_forward_ernie55(&cfg, &cpu_w, &prompt, &mut cpu_kv);
    assert_logits_close("ernie55 prefill", &gpu_p, &cpu_p, 5e-3);

    for (idx, tok) in [2u32, 4, 6].into_iter().enumerate() {
        let pos = prompt.len() + idx;
        model
            .forward_logits_gpu(&[tok], &mut kv, &mut seq, pos, &mut scr)
            .unwrap();
        let gpu_d = model.read_logits(&scr).unwrap()[..cfg.vocab_size].to_vec();
        let cpu_d = crate::arch::ernie55::cpu_forward_ernie55(&cfg, &cpu_w, &[tok], &mut cpu_kv);
        assert_logits_close(&format!("ernie55 decode pos={pos}"), &gpu_d, &cpu_d, 5e-3);
    }
}

#[test]
pub(super) fn ernie55_tp2_inproc_parity() {
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{ParallelMode, WireDType};
    use std::sync::Arc;

    let (_tmp, gguf) = build_synthetic_ernie55_gguf("ernie55_tp2", 90909);
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let cfg = ref_model.config.clone();
    let mut ref_kv = PagedKvCache::new(
        &dev,
        cfg.kv_cache_config_dist(&dev.profile, 32, KvDType::F16, None)
            .unwrap(),
    )
    .unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scr = ExecutionScratch::new(&dev, &cfg, 16);
    let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8];
    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scr)
        .unwrap();
    let ref_pre = ref_model.read_logits(&ref_scr).unwrap()[..cfg.vocab_size].to_vec();
    ref_model
        .forward_logits_gpu(&[9], &mut ref_kv, &mut ref_seq, prompt.len(), &mut ref_scr)
        .unwrap();
    let ref_dec = ref_model.read_logits(&ref_scr).unwrap()[..cfg.vocab_size].to_vec();

    // TP-sharded GGUF `token_embd.weight` is converted to BF16 during loading (`weights.rs`),
    // so TP=2 vs TP=1 F32 carries ~1 BF16 ULP (~3e-3..7e-3 after MultiMax), while rank0 == rank1.
    for wire in [WireDType::F32, WireDType::Bf16] {
        let tol = if wire == WireDType::F32 { 1.5e-2 } else { 3e-2 };
        let comms = create_inproc_world(2, wire);
        let tp_results = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: Arc<dyn dubu_dist::CommBackend> = comms[r].clone();
                    let d = dev.clone();
                    let gf = &gguf;
                    let pr = &prompt;
                    s.spawn(move || {
                        let model = TransformerModel::from_gguf_dist(
                            d.clone(),
                            gf,
                            &LoadOptions::default(),
                            Some((comm, ParallelMode::TensorParallel, None)),
                        )
                        .unwrap();
                        let mut kv = PagedKvCache::new(
                            &d,
                            model
                                .config
                                .kv_cache_config_dist(
                                    &d.profile,
                                    32,
                                    KvDType::F16,
                                    model.dist.as_ref(),
                                )
                                .unwrap(),
                        )
                        .unwrap();
                        let mut seq = kv.new_sequence(&d);
                        let mut scr = ExecutionScratch::new(&d, &model.config, 16);
                        model
                            .forward_logits_gpu(pr, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let pre =
                            model.read_logits(&scr).unwrap()[..model.config.vocab_size].to_vec();
                        model
                            .forward_logits_gpu(&[9], &mut kv, &mut seq, pr.len(), &mut scr)
                            .unwrap();
                        let dec =
                            model.read_logits(&scr).unwrap()[..model.config.vocab_size].to_vec();
                        (pre, dec)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_logits_close(
            &format!("ernie55 tp2 {wire:?} r0 vs r1 pre"),
            &tp_results[0].0,
            &tp_results[1].0,
            1e-4,
        );
        assert_logits_close(
            &format!("ernie55 tp2 {wire:?} r0 vs r1 dec"),
            &tp_results[0].1,
            &tp_results[1].1,
            1e-4,
        );
        assert_eq!(argmax(&tp_results[0].0), argmax(&ref_pre));
        assert_eq!(argmax(&tp_results[0].1), argmax(&ref_dec));
        for (rank, (pre, dec)) in tp_results.iter().enumerate() {
            assert_logits_close(
                &format!("ernie55 tp2 {wire:?} r{rank} pre"),
                pre,
                &ref_pre,
                tol,
            );
            assert_logits_close(
                &format!("ernie55 tp2 {wire:?} r{rank} dec"),
                dec,
                &ref_dec,
                tol,
            );
        }
    }
}

#[test]
pub(super) fn ernie55_gguf_config_and_kv_sizing() {
    let (_tmp, gguf) = build_synthetic_ernie55_gguf("ernie55_cfg", 12345);
    let mut cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Ernie55);
    assert_eq!(cfg.frontier.ernie55.compress_ratios, vec![4, 4, 0]);
    assert_eq!(cfg.frontier.sliding_window_pattern, vec![true, true, false]);
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    let kv_cfg = cfg
        .kv_cache_config_dist(&dev.profile, 1024, KvDType::F16, None)
        .unwrap();
    assert_eq!(kv_cfg.layer_specs.len(), 3);
    assert!(
        kv_cfg
            .layer_specs
            .iter()
            .all(|l| l.kv_tied_k_v && l.n_kv_heads == 1 && l.head_dim == 96)
    );
    assert_eq!(kv_cfg.layer_specs[0].window_size, 4);
    assert_eq!(kv_cfg.layer_specs[2].window_size, 0);
    cfg.truncate_layers(2);
    assert_eq!(cfg.frontier.ernie55.compress_ratios.len(), 2);
}
