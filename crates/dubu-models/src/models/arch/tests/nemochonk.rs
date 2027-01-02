use super::*;

use crate::models::config::{ModelArch, ModelConfig};
use crate::models::model::TransformerModel;
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::LoadOptions;
use dubu_core::gguf::GgufFile;
use dubu_kernels::kernels::{BackendPreference, Device};
use dubu_kv::kv::{KvDType, PagedKvCache};

pub(super) fn build_synthetic_nemochonk_gguf(tag: &str, seed: u64) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(seed);
    let n_layers = 3usize; // L0: GDP+Dense, L1: GDP+None, L2: MQA+DSA+LatentMoE(MXFP4)
    let h = 64usize;
    let dense_inter = 64usize;
    let n_heads = 4usize;
    let head_dim = 64usize;
    let ssm_nh = 4usize;
    let ssm_dk = 128usize;
    let ssm_dv = 64usize;
    let ssm_r = 3usize;
    let conv_k = 4usize;
    let hc = 3usize;
    let idx_nh = 2usize;
    let idx_dim = 32usize;
    let idx_topk = 4usize;
    let n_exp = 8usize;
    let k_used = 2usize;
    let moe_lat = 64usize;
    let moe_inter = 64usize;
    let vocab = 32usize;

    let mut b = GgufBuilder::new();
    b.add_str("general.architecture", "nemochonk");
    b.add_str("general.name", "nemochonk-synthetic");
    b.add_u32("nemochonk.block_count", n_layers as u32);
    b.add_u32("nemochonk.embedding_length", h as u32);
    b.add_u32_array("nemochonk.feed_forward_length", &[dense_inter as u32, 0, 0]);
    b.add_u32_array(
        "nemochonk.expert_feed_forward_length",
        &[0, 0, moe_inter as u32],
    );
    b.add_u32("nemochonk.moe_latent_size", moe_lat as u32);
    b.add_u32("nemochonk.expert_shared_count", 1);
    b.add_u32("nemochonk.expert_count", n_exp as u32);
    b.add_u32("nemochonk.expert_used_count", k_used as u32);
    b.add_u32("nemochonk.expert_gating_func", 2);
    b.add_f32("nemochonk.expert_weights_scale", 3.16);
    b.add_bool("nemochonk.expert_weights_norm", true);
    b.add_str("nemochonk.router_bias_space", "score");
    b.add_u32("nemochonk.attention.head_count", n_heads as u32);
    b.add_u32_array("nemochonk.attention.head_count_kv", &[0, 0, 1]);
    b.add_u32("nemochonk.attention.key_length", head_dim as u32);
    b.add_u32("nemochonk.attention.value_length", head_dim as u32);
    b.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    b.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-6);
    b.add_u32("nemochonk.attention.indexer.head_count", idx_nh as u32);
    b.add_u32("nemochonk.attention.indexer.key_length", idx_dim as u32);
    b.add_u32("nemochonk.attention.indexer.top_k", idx_topk as u32);
    b.add_u32("nemochonk.ssm.conv_kernel", conv_k as u32);
    b.add_u32("nemochonk.ssm.state_size", ssm_dk as u32);
    b.add_u32("nemochonk.ssm.group_count", ssm_nh as u32);
    b.add_u32("nemochonk.ssm.time_step_rank", ssm_nh as u32);
    b.add_u32("nemochonk.ssm.inner_size", (ssm_nh * ssm_dv) as u32);
    b.add_f32("nemochonk.ssm.decay_min", -2.0);
    b.add_u32("nemochonk.hyper_connection.count", hc as u32);
    b.add_u32("nemochonk.context_length", 64);

    b.add_mat("token_embd.weight", h, vocab, &mut rng, 0.2);
    b.add_vec("output_norm.weight", &rng.norm_vec(h));
    b.add_mat("output.weight", h, vocab, &mut rng, 0.2);
    b.add_vec("hc_head_read.weight", &[0.4, 0.35, 0.25]);

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        b.add_vec(&format!("{p}.attn_norm.weight"), &rng.norm_vec(h));
        b.add_vec(&format!("{p}.hc_attn_read.weight"), &[0.5, 0.3, 0.2]);
        b.add_vec(&format!("{p}.hc_attn_write.weight"), &[0.6, 0.2, 0.2]);
        b.add_mat(&format!("{p}.hc_attn_mix.weight"), hc, hc, &mut rng, 0.25);

        if l < 2 {
            let d_tot = ssm_nh * ssm_dk;
            let v_tot = ssm_nh * ssm_dv;
            let channels = ssm_nh * (ssm_dk + ssm_r * (ssm_dk + ssm_dv));
            b.add_mat(&format!("{p}.attn_q.weight"), h, d_tot, &mut rng, 0.12);
            b.add_mat(
                &format!("{p}.attn_k.weight"),
                h,
                ssm_r * d_tot,
                &mut rng,
                0.12,
            );
            b.add_mat(
                &format!("{p}.attn_v.weight"),
                h,
                ssm_r * v_tot,
                &mut rng,
                0.12,
            );
            b.add_mat(&format!("{p}.attn_gate.weight"), h, v_tot, &mut rng, 0.12);
            b.add_mat(&format!("{p}.attn_output.weight"), v_tot, h, &mut rng, 0.12);
            b.add_mat(
                &format!("{p}.ssm_conv1d.weight"),
                conv_k,
                channels,
                &mut rng,
                0.15,
            );
            b.add_mat(&format!("{p}.ssm_alpha.weight"), h, ssm_nh, &mut rng, 0.15);
            b.add_mat(
                &format!("{p}.ssm_beta.weight"),
                h,
                ssm_r * ssm_nh,
                &mut rng,
                0.15,
            );
            let ssm_a_vals: Vec<f32> = (0..ssm_nh).map(|i| -0.4 - i as f32 * 0.1).collect();
            b.add_vec(&format!("{p}.ssm_a.weight"), &ssm_a_vals);
            b.add_vec(&format!("{p}.ssm_dt.bias"), &rng.vec(ssm_nh, 0.2));
            b.add_vec(&format!("{p}.ssm_norm.weight"), &rng.norm_vec(v_tot));
        } else {
            b.add_mat(
                &format!("{p}.attn_q.weight"),
                h,
                n_heads * head_dim,
                &mut rng,
                0.15,
            );
            b.add_mat(&format!("{p}.attn_k.weight"), h, head_dim, &mut rng, 0.15);
            b.add_mat(&format!("{p}.attn_v.weight"), h, head_dim, &mut rng, 0.15);
            b.add_mat(
                &format!("{p}.attn_output.weight"),
                n_heads * head_dim,
                h,
                &mut rng,
                0.15,
            );
            b.add_vec(&format!("{p}.indexer.q_norm.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("{p}.indexer.q_norm.bias"), &rng.vec(h, 0.05));
            b.add_vec(
                &format!("{p}.indexer.k_norm.weight"),
                &rng.norm_vec(idx_dim),
            );
            b.add_vec(&format!("{p}.indexer.k_norm.bias"), &rng.vec(idx_dim, 0.05));
            b.add_mat(
                &format!("{p}.indexer.attn_q_b.weight"),
                h,
                idx_nh * idx_dim,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.indexer.attn_k.weight"),
                h,
                idx_dim,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.indexer.proj.weight"),
                h,
                idx_nh,
                &mut rng,
                0.15,
            );
        }

        if l == 0 {
            b.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("{p}.hc_ffn_read.weight"), &[0.3, 0.4, 0.3]);
            b.add_vec(&format!("{p}.hc_ffn_write.weight"), &[0.2, 0.5, 0.3]);
            b.add_mat(&format!("{p}.hc_ffn_mix.weight"), hc, hc, &mut rng, 0.25);
            b.add_mat(
                &format!("{p}.ffn_up.weight"),
                h,
                dense_inter,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.ffn_down.weight"),
                dense_inter,
                h,
                &mut rng,
                0.15,
            );
        } else if l == 2 {
            b.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("{p}.hc_ffn_read.weight"), &[0.3, 0.4, 0.3]);
            b.add_vec(&format!("{p}.hc_ffn_write.weight"), &[0.2, 0.5, 0.3]);
            b.add_mat(&format!("{p}.hc_ffn_mix.weight"), hc, hc, &mut rng, 0.25);
            b.add_vec(&format!("{p}.hc_moe_read.weight"), &[0.45, 0.35, 0.2]);
            b.add_vec(&format!("{p}.ffn_pre_exp_norm.weight"), &rng.norm_vec(h));
            b.add_mat(&format!("{p}.ffn_gate_inp.weight"), h, n_exp, &mut rng, 0.2);
            b.add_vec(&format!("{p}.exp_probs_b.bias"), &rng.vec(n_exp, 0.1));
            b.add_mat(
                &format!("{p}.ffn_latent_down.weight"),
                h,
                moe_lat,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.ffn_latent_up.weight"),
                moe_lat,
                h,
                &mut rng,
                0.15,
            );
            b.add_vec(
                &format!("{p}.ffn_routed_norm.weight"),
                &rng.norm_vec(moe_lat),
            );
            b.add_3d_mxfp4(
                &format!("{p}.ffn_up_exps.weight"),
                moe_lat,
                moe_inter,
                n_exp,
                &mut rng,
            );
            b.add_3d_mxfp4(
                &format!("{p}.ffn_down_exps.weight"),
                moe_inter,
                moe_lat,
                n_exp,
                &mut rng,
            );
            b.add_mat(
                &format!("{p}.ffn_up_shexp.weight"),
                h,
                moe_inter,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.ffn_down_shexp.weight"),
                moe_inter,
                h,
                &mut rng,
                0.15,
            );
        }
    }

    b.open(tag)
}

#[test]
pub(super) fn nemochonk_synthetic_cpu_gpu_parity() {
    let (_tmp, gguf) = build_synthetic_nemochonk_gguf("nemochonk_parity", 20261218);
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::NemoChonk);
    assert_eq!(cfg.frontier.nemochonk.is_gdp, vec![true, true, false]);
    assert_eq!(cfg.frontier.nemochonk.ssm_r_steps, 3);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let kv_cfg = cfg
        .kv_cache_config_dist(&dev.profile, 64, KvDType::Q8, None)
        .unwrap();
    assert_eq!(kv_cfg.layer_specs.len(), 3);
    assert!(kv_cfg.layer_specs[0].is_recurrent);
    assert!(kv_cfg.layer_specs[1].is_recurrent);
    assert!(!kv_cfg.layer_specs[2].is_recurrent);
    assert_eq!(kv_cfg.layer_specs[2].n_kv_heads, 1);
    assert_eq!(kv_cfg.layer_specs[2].indexer_k_dim, 32);

    let model = TransformerModel::from_gguf(
        dev,
        &gguf,
        &LoadOptions {
            repack_soa: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut kv = PagedKvCache::new(&model.dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&model.dev);
    let mut scratch = ExecutionScratch::new(&model.dev, &cfg, 16);

    let cpu_w = crate::models::arch::nemochonk::cpu_load_nemochonk_weights(&gguf, &cfg).unwrap();
    let mut cpu_st = crate::models::arch::nemochonk::CpuNemoChonkState::default();

    // Prefill 6 tokens (> indexer_top_k = 4) to exercise both sparse DSA top-k and chunked/step GDP.
    let prompt = [1u32, 3, 5, 7, 11, 13];
    model
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill =
        crate::models::arch::nemochonk::cpu_forward_nemochonk(&cfg, &cpu_w, &prompt, &mut cpu_st);
    let cpu_last = &cpu_prefill[(prompt.len() - 1) * cfg.vocab_size..];
    assert_logits_close("nemochonk prefill", &gpu_prefill, cpu_last, 1e-2);

    // Two sequential decode steps.
    for (step, &tok) in [4u32, 9u32].iter().enumerate() {
        let pos = prompt.len() + step;
        model
            .forward_logits_gpu(&[tok], &mut kv, &mut seq, pos, &mut scratch)
            .unwrap();
        let gpu_d = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        let cpu_d = crate::models::arch::nemochonk::cpu_forward_nemochonk(
            &cfg,
            &cpu_w,
            &[tok],
            &mut cpu_st,
        );
        assert_logits_close(
            &format!("nemochonk decode step {step}"),
            &gpu_d,
            &cpu_d,
            1e-2,
        );
    }
}

#[test]
pub(super) fn nemochonk_forward_allocates_multiple_kv_blocks_without_pre_ensure_capacity() {
    let (_tmp, gguf) = build_synthetic_nemochonk_gguf("nemochonk_multiblk", 20261219);
    let mut cfg = ModelConfig::from_gguf(&gguf).unwrap();
    // Exercise dense flash attention (total_kv <= indexer_top_k) across >1 KV block (block_size=16).
    cfg.frontier.nemochonk.indexer_top_k = 32;

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let kv_cfg = cfg
        .kv_cache_config_dist(&dev.profile, 64, KvDType::F16, None)
        .unwrap();
    assert_eq!(kv_cfg.block_size, 16);

    let model = TransformerModel::from_gguf(
        dev,
        &gguf,
        &LoadOptions {
            repack_soa: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut kv = PagedKvCache::new(&model.dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&model.dev);
    assert_eq!(seq.block_table.len(), 0);
    assert_eq!(seq.seq_len, 0);
    let mut scratch = ExecutionScratch::new(&model.dev, &cfg, 32);

    let cpu_w = crate::models::arch::nemochonk::cpu_load_nemochonk_weights(&gguf, &cfg).unwrap();
    let mut cpu_st = crate::models::arch::nemochonk::CpuNemoChonkState::default();

    let prompt: Vec<u32> = (0..24u32).map(|i| (i * 5 + 1) % 31 + 1).collect();
    // Explicitly skip pre-calling `kv.ensure_capacity` — `gpu_forward_nemochonk_core` must allocate.
    crate::models::arch::nemochonk::gpu_forward_nemochonk_into_scratch_dist(
        &model.dev,
        &cfg,
        match &model.weights.variant {
            crate::models::weights::ModelWeightsVariant::NemoChonk(w) => w,
            _ => unreachable!(),
        },
        &model.weights.token_embd,
        &model.weights.output_norm,
        model
            .weights
            .output
            .as_ref()
            .unwrap_or(&model.weights.token_embd),
        &prompt,
        &mut kv,
        &mut seq,
        0,
        &mut scratch,
        None,
    )
    .unwrap();
    assert_eq!(seq.seq_len, prompt.len());
    assert_eq!(seq.block_table.len(), 2);

    let gpu_prefill = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill =
        crate::models::arch::nemochonk::cpu_forward_nemochonk(&cfg, &cpu_w, &prompt, &mut cpu_st);
    let cpu_last = &cpu_prefill[(prompt.len() - 1) * cfg.vocab_size..];
    assert_logits_close(
        "nemochonk multi-block prefill",
        &gpu_prefill,
        cpu_last,
        1e-2,
    );
}

#[test]
pub(super) fn nemochonk_flash_features_and_gguf_tp2_parity() {
    use dubu_dist::dist::inproc::create_inproc_world;
    use dubu_dist::dist::{CommBackend, ParallelMode, WireDType};
    use std::sync::Arc;

    let mut rng = Rng::new(20261222);
    let n_layers = 3usize; // L0: GDP+Dense, L1: GDP+None, L2: MQA+DSA+LatentMoE(MXFP4)
    let h = 64usize;
    let dense_inter = 64usize;
    let n_heads = 4usize;
    let head_dim = 64usize;
    let ssm_nh = 4usize;
    let ssm_dk = 128usize;
    let ssm_dv = 64usize;
    let ssm_r = 3usize;
    let conv_k = 4usize;
    let hc = 3usize;
    let idx_nh = 2usize;
    let idx_dim = 32usize;
    let idx_topk = 4usize;
    let n_exp = 8usize;
    let k_used = 2usize;
    let moe_lat = 64usize;
    let moe_inter = 64usize;
    let vocab = 64usize;

    let mut b = GgufBuilder::new();
    b.add_str("general.architecture", "nemochonk");
    b.add_str("general.name", "nemochonk-flash-synthetic");
    b.add_u32("nemochonk.block_count", n_layers as u32);
    b.add_u32("nemochonk.embedding_length", h as u32);
    b.add_u32_array("nemochonk.feed_forward_length", &[dense_inter as u32, 0, 0]);
    b.add_u32_array(
        "nemochonk.expert_feed_forward_length",
        &[0, 0, moe_inter as u32],
    );
    b.add_u32("nemochonk.moe_latent_size", moe_lat as u32);
    b.add_u32("nemochonk.expert_shared_count", 1);
    b.add_u32("nemochonk.expert_count", n_exp as u32);
    b.add_u32("nemochonk.expert_used_count", k_used as u32);
    b.add_u32("nemochonk.expert_gating_func", 2);
    b.add_f32("nemochonk.expert_weights_scale", 3.16);
    b.add_bool("nemochonk.expert_weights_norm", true);
    b.add_str("nemochonk.router_bias_space", "logit");
    b.add_u32("nemochonk.attention.head_count", n_heads as u32);
    b.add_u32_array("nemochonk.attention.head_count_kv", &[0, 0, 1]);
    b.add_u32("nemochonk.attention.key_length", head_dim as u32);
    b.add_u32("nemochonk.attention.value_length", head_dim as u32);
    b.add_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    b.add_f32("nemochonk.attention.layer_norm_epsilon", 1e-6);
    b.add_u32("nemochonk.attention.indexer.head_count", idx_nh as u32);
    b.add_u32("nemochonk.attention.indexer.key_length", idx_dim as u32);
    b.add_u32("nemochonk.attention.indexer.top_k", idx_topk as u32);
    b.add_u32("nemochonk.ssm.conv_kernel", conv_k as u32);
    b.add_u32("nemochonk.ssm.state_size", ssm_dk as u32);
    b.add_u32("nemochonk.ssm.group_count", ssm_nh as u32);
    b.add_u32("nemochonk.ssm.time_step_rank", ssm_nh as u32);
    b.add_u32("nemochonk.ssm.inner_size", (ssm_nh * ssm_dv) as u32);
    b.add_f32("nemochonk.ssm.decay_min", -20.0);
    b.add_u32("nemochonk.hyper_connection.count", hc as u32);
    b.add_u32("nemochonk.context_length", 64);

    b.add_mat("token_embd.weight", h, vocab, &mut rng, 0.2);
    b.add_vec("output_norm.weight", &rng.norm_vec(h));
    b.add_mat("output.weight", h, vocab, &mut rng, 0.2);
    b.add_vec("hc_head_read.weight", &[0.4, 0.35, 0.25]);

    for l in 0..n_layers {
        let p = format!("blk.{l}");
        b.add_vec(&format!("{p}.attn_norm.weight"), &rng.norm_vec(h));
        b.add_vec(&format!("{p}.hc_attn_read.weight"), &[0.5, 0.3, 0.2]);
        b.add_vec(&format!("{p}.hc_attn_write.weight"), &[0.6, 0.2, 0.2]);
        b.add_mat(&format!("{p}.hc_attn_mix.weight"), hc, hc, &mut rng, 0.25);

        if l < 2 {
            let d_tot = ssm_nh * ssm_dk;
            let v_tot = ssm_nh * ssm_dv;
            let channels = ssm_nh * (ssm_dk + ssm_r * (ssm_dk + ssm_dv));
            b.add_mat(&format!("{p}.attn_q.weight"), h, d_tot, &mut rng, 0.12);
            b.add_mat(
                &format!("{p}.attn_k.weight"),
                h,
                ssm_r * d_tot,
                &mut rng,
                0.12,
            );
            b.add_mat(
                &format!("{p}.attn_v.weight"),
                h,
                ssm_r * v_tot,
                &mut rng,
                0.12,
            );
            b.add_mat(&format!("{p}.attn_gate.weight"), h, v_tot, &mut rng, 0.12);
            b.add_mat(&format!("{p}.attn_output.weight"), v_tot, h, &mut rng, 0.12);
            b.add_mat(
                &format!("{p}.ssm_conv1d.weight"),
                conv_k,
                channels,
                &mut rng,
                0.15,
            );
            b.add_mat(&format!("{p}.ssm_alpha.weight"), h, ssm_nh, &mut rng, 0.15);
            b.add_mat(
                &format!("{p}.ssm_beta.weight"),
                h,
                ssm_r * ssm_nh,
                &mut rng,
                0.15,
            );
            let ssm_a_vals: Vec<f32> = (0..ssm_nh).map(|i| -0.4 - i as f32 * 0.25).collect();
            b.add_vec(&format!("{p}.ssm_a.weight"), &ssm_a_vals);
            b.add_vec(&format!("{p}.ssm_dt.bias"), &rng.vec(ssm_nh, 0.2));
            b.add_vec(&format!("{p}.ssm_norm.weight"), &rng.norm_vec(v_tot));
        } else {
            b.add_mat(
                &format!("{p}.attn_q.weight"),
                h,
                n_heads * head_dim,
                &mut rng,
                0.15,
            );
            b.add_mat(&format!("{p}.attn_k.weight"), h, head_dim, &mut rng, 0.15);
            b.add_mat(&format!("{p}.attn_v.weight"), h, head_dim, &mut rng, 0.15);
            b.add_mat(
                &format!("{p}.attn_output.weight"),
                n_heads * head_dim,
                h,
                &mut rng,
                0.15,
            );
            b.add_vec(&format!("{p}.indexer.q_norm.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("{p}.indexer.q_norm.bias"), &rng.vec(h, 0.05));
            b.add_vec(
                &format!("{p}.indexer.k_norm.weight"),
                &rng.norm_vec(idx_dim),
            );
            b.add_vec(&format!("{p}.indexer.k_norm.bias"), &rng.vec(idx_dim, 0.05));
            b.add_mat(
                &format!("{p}.indexer.attn_q_b.weight"),
                h,
                idx_nh * idx_dim,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.indexer.attn_k.weight"),
                h,
                idx_dim,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.indexer.proj.weight"),
                h,
                idx_nh,
                &mut rng,
                0.15,
            );
        }

        if l == 0 {
            b.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("{p}.hc_ffn_read.weight"), &[0.3, 0.4, 0.3]);
            b.add_vec(&format!("{p}.hc_ffn_write.weight"), &[0.2, 0.5, 0.3]);
            b.add_mat(&format!("{p}.hc_ffn_mix.weight"), hc, hc, &mut rng, 0.25);
            b.add_mat(
                &format!("{p}.ffn_up.weight"),
                h,
                dense_inter,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.ffn_down.weight"),
                dense_inter,
                h,
                &mut rng,
                0.15,
            );
        } else if l == 2 {
            b.add_vec(&format!("{p}.ffn_norm.weight"), &rng.norm_vec(h));
            b.add_vec(&format!("{p}.hc_ffn_read.weight"), &[0.3, 0.4, 0.3]);
            b.add_vec(&format!("{p}.hc_ffn_write.weight"), &[0.2, 0.5, 0.3]);
            b.add_mat(&format!("{p}.hc_ffn_mix.weight"), hc, hc, &mut rng, 0.25);
            b.add_vec(&format!("{p}.hc_moe_read.weight"), &[0.45, 0.35, 0.2]);
            b.add_vec(&format!("{p}.ffn_pre_exp_norm.weight"), &rng.norm_vec(h));
            b.add_mat(&format!("{p}.ffn_gate_inp.weight"), h, n_exp, &mut rng, 0.2);
            b.add_vec(&format!("{p}.exp_probs_b.bias"), &rng.vec(n_exp, 0.25));
            b.add_mat(
                &format!("{p}.ffn_latent_down.weight"),
                h,
                moe_lat,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.ffn_latent_up.weight"),
                moe_lat,
                h,
                &mut rng,
                0.15,
            );
            b.add_vec(
                &format!("{p}.ffn_routed_norm.weight"),
                &rng.norm_vec(moe_lat),
            );
            b.add_3d_mxfp4(
                &format!("{p}.ffn_up_exps.weight"),
                moe_lat,
                moe_inter,
                n_exp,
                &mut rng,
            );
            b.add_3d_mxfp4(
                &format!("{p}.ffn_down_exps.weight"),
                moe_inter,
                moe_lat,
                n_exp,
                &mut rng,
            );
            b.add_mat(
                &format!("{p}.ffn_up_shexp.weight"),
                h,
                moe_inter,
                &mut rng,
                0.15,
            );
            b.add_mat(
                &format!("{p}.ffn_down_shexp.weight"),
                moe_inter,
                h,
                &mut rng,
                0.15,
            );
        }
    }

    let (_tmp, gguf) = b.open("nemochonk_flash_tp2");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::NemoChonk);
    assert!(cfg.frontier.nemochonk.router_bias_on_logits);
    assert_eq!(cfg.frontier.nemochonk.ssm_decay_min, -20.0);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let opts = LoadOptions {
        repack_soa: true,
        ..Default::default()
    };
    let model = TransformerModel::from_gguf(dev.clone(), &gguf, &opts).unwrap();
    let kv_cfg = cfg
        .kv_cache_config_dist(&dev.profile, 64, KvDType::Q8, None)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 16);

    let cpu_w = crate::models::arch::nemochonk::cpu_load_nemochonk_weights(&gguf, &cfg).unwrap();
    let mut cpu_st = crate::models::arch::nemochonk::CpuNemoChonkState::default();

    let prompt = [1u32, 3, 5, 7, 11, 13];
    let decode_toks = [4u32, 9u32];

    model
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let tp1_prefill = model.read_logits(&scratch).unwrap()[..vocab].to_vec();
    let cpu_prefill =
        crate::models::arch::nemochonk::cpu_forward_nemochonk(&cfg, &cpu_w, &prompt, &mut cpu_st);
    assert_logits_close(
        "nemochonk flash prefill cpu vs gpu",
        &tp1_prefill,
        &cpu_prefill[(prompt.len() - 1) * vocab..],
        2e-2,
    );

    let mut tp1_decodes = Vec::new();
    for (step, &tok) in decode_toks.iter().enumerate() {
        model
            .forward_logits_gpu(&[tok], &mut kv, &mut seq, prompt.len() + step, &mut scratch)
            .unwrap();
        let gpu_d = model.read_logits(&scratch).unwrap()[..vocab].to_vec();
        let cpu_d = crate::models::arch::nemochonk::cpu_forward_nemochonk(
            &cfg,
            &cpu_w,
            &[tok],
            &mut cpu_st,
        );
        assert_logits_close(
            &format!("nemochonk flash decode {step} cpu vs gpu"),
            &gpu_d,
            &cpu_d,
            2e-2,
        );
        tp1_decodes.push(gpu_d);
    }

    // Run TP=2 over InProcessComm with vocab_sharded = true.
    let comms = create_inproc_world(2, WireDType::F32);
    let mut rank_outputs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(2);
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..2)
            .map(|r| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let dev = dev.clone();
                let gguf = &gguf;
                let opts = &opts;
                sc.spawn(move || {
                    let m = TransformerModel::from_gguf_dist(
                        dev.clone(),
                        gguf,
                        opts,
                        Some((comm, ParallelMode::TensorParallel, None)),
                    )
                    .unwrap();
                    assert!(m.dist.as_ref().unwrap().vocab_sharded);
                    let kv_cfg = m
                        .config
                        .kv_cache_config_dist(&dev.profile, 64, KvDType::Q8, m.dist.as_ref())
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev);
                    let mut scr = ExecutionScratch::new(&dev, &m.config, 16);
                    let mut outs = Vec::with_capacity(1 + decode_toks.len());
                    m.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
                        .unwrap();
                    outs.push(m.read_logits(&scr).unwrap()[..vocab].to_vec());
                    for (step, &tok) in decode_toks.iter().enumerate() {
                        m.forward_logits_gpu(
                            &[tok],
                            &mut kv,
                            &mut seq,
                            prompt.len() + step,
                            &mut scr,
                        )
                        .unwrap();
                        outs.push(m.read_logits(&scr).unwrap()[..vocab].to_vec());
                    }
                    outs
                })
            })
            .collect();
        for handle in handles {
            rank_outputs.push(handle.join().unwrap());
        }
    });

    for (i, ref_vec) in std::iter::once(&tp1_prefill)
        .chain(tp1_decodes.iter())
        .enumerate()
    {
        let r0 = &rank_outputs[0][i];
        let r1 = &rank_outputs[1][i];
        let max_diff = r0
            .iter()
            .zip(r1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "nemochonk flash GGUF TP=2 step {i} rank0 vs rank1 diff={max_diff}"
        );
        // TP-sharded GGUF `token_embd.weight` is packed to BF16 during loading (`weights/gguf.rs`),
        // matching `ernie55.rs` (~1 BF16 ULP, amplified slightly by Q8 KV and 3.16 MoE scale).
        assert_eq!(
            argmax(r0),
            argmax(ref_vec),
            "nemochonk flash GGUF TP=2 vs TP=1 argmax step {i}"
        );
        assert_logits_close(
            &format!("nemochonk flash GGUF TP=2 vs TP=1 step {i}"),
            r0,
            ref_vec,
            3e-2,
        );
    }
}

#[test]
fn nemochonk_pp2_gdp_on_stage1_matches_single_node() {
    use dubu_dist::dist::inproc::create_inproc_world;
    use dubu_dist::dist::{CommBackend, ParallelMode, WireDType};
    use std::sync::Arc;

    let (_tmp, gguf) = build_synthetic_nemochonk_gguf("nemochonk_pp2_gdp", 0x95B0_2027);
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let vocab = cfg.vocab_size;
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let opts = LoadOptions {
        repack_soa: true,
        ..Default::default()
    };

    let model = TransformerModel::from_gguf(dev.clone(), &gguf, &opts).unwrap();
    let kv_cfg = cfg
        .kv_cache_config_dist(&dev.profile, 64, KvDType::Q8, None)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 16);

    let prompt = [1u32, 3, 5, 7];
    let decode_toks = [4u32, 9u32];
    let mut ref_outs = Vec::with_capacity(1 + decode_toks.len());
    model
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    ref_outs.push(model.read_logits(&scratch).unwrap()[..vocab].to_vec());
    for (step, &tok) in decode_toks.iter().enumerate() {
        model
            .forward_logits_gpu(&[tok], &mut kv, &mut seq, prompt.len() + step, &mut scratch)
            .unwrap();
        ref_outs.push(model.read_logits(&scratch).unwrap()[..vocab].to_vec());
    }

    // Split [1, 2] puts GDP layer 1 (with ssm_a/ssm_dt_b/ssm_norm) on PP stage 1.
    let comms = create_inproc_world(2, WireDType::F32);
    let mut stage1_outs = Vec::new();
    std::thread::scope(|sc| {
        let handles: Vec<_> = (0..2)
            .map(|r| {
                let comm: Arc<dyn CommBackend> = comms[r].clone();
                let dev = dev.clone();
                let gguf = &gguf;
                let opts = &opts;
                sc.spawn(move || {
                    let split = [1usize, 2usize];
                    let m = TransformerModel::from_gguf_dist(
                        dev.clone(),
                        gguf,
                        opts,
                        Some((comm, ParallelMode::PipelineParallel, Some(split.to_vec()))),
                    )
                    .unwrap();
                    let d = m.dist.as_ref().unwrap();
                    assert!(d.is_pp());
                    let kv_cfg = m
                        .config
                        .kv_cache_config_dist(&dev.profile, 64, KvDType::Q8, Some(d))
                        .unwrap();
                    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
                    let mut seq = kv.new_sequence(&dev);
                    let mut scr = ExecutionScratch::new(&dev, &m.config, 16);
                    let mut outs = Vec::with_capacity(1 + decode_toks.len());
                    m.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scr)
                        .unwrap();
                    if r == 1 {
                        outs.push(m.read_logits(&scr).unwrap()[..vocab].to_vec());
                    }
                    for (step, &tok) in decode_toks.iter().enumerate() {
                        m.forward_logits_gpu(
                            &[tok],
                            &mut kv,
                            &mut seq,
                            prompt.len() + step,
                            &mut scr,
                        )
                        .unwrap();
                        if r == 1 {
                            outs.push(m.read_logits(&scr).unwrap()[..vocab].to_vec());
                        }
                    }
                    outs
                })
            })
            .collect();
        for (r, h) in handles.into_iter().enumerate() {
            let outs = h.join().unwrap();
            if r == 1 {
                stage1_outs = outs;
            }
        }
    });

    for (i, (got, expected)) in stage1_outs.iter().zip(ref_outs.iter()).enumerate() {
        assert_eq!(
            argmax(got),
            argmax(expected),
            "nemochonk PP2 vs single-node argmax step {i}"
        );
        assert_logits_close(
            &format!("nemochonk PP2 vs single-node step {i}"),
            got,
            expected,
            1e-3,
        );
    }
}
