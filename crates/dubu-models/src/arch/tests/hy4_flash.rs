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

pub(super) fn build_synthetic_hy4_flash_gguf(tag: &str, seed: u64) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(seed);
    let h = 64usize;
    let vocab = 32usize;
    let n_layers = 3usize;
    let head_counts = [4u32, 8, 4, 4];
    let swa_pattern = [false, true, false, false];
    let idx_types = [true, false, true];
    let q_lora = 64usize;
    let kv_lora = 64usize;
    let rdim = 32usize;
    let key_mla = 96usize;
    let qk_nope = key_mla - rdim;
    let v_mla = 64usize;
    let abs_dim = kv_lora + rdim;
    let hc = 4usize;
    let idx_h = 2usize;
    let idx_d = 64usize;
    let kpool = 4usize;
    let top_k = 8usize;
    let dense_inter = 64usize;
    let latent = 512usize;
    let d_ff_exp = 512usize;
    let n_exp = 4usize;
    let k_used = 2usize;
    let shexp_inter = 64usize;
    let p_heads_per_ngram = 4usize;
    let p_ngram = 3usize;
    let p_cols = (p_ngram - 1) * p_heads_per_ngram;
    let p_dim = 32usize;
    let p_vocab = 64usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "hy_v4_flash");
    w.add_u32("hy_v4_flash.block_count", (n_layers + 1) as u32);
    w.add_u32("hy_v4_flash.context_length", 256);
    w.add_u32("hy_v4_flash.embedding_length", h as u32);
    w.add_u32("hy_v4_flash.feed_forward_length", dense_inter as u32);
    w.add_u32("hy_v4_flash.leading_dense_block_count", 1);
    w.add_u32_array("hy_v4_flash.attention.head_count", &head_counts);
    w.add_u32("hy_v4_flash.attention.head_count_kv", 1);
    w.add_u32("hy_v4_flash.attention.q_lora_rank", q_lora as u32);
    w.add_u32("hy_v4_flash.attention.kv_lora_rank", kv_lora as u32);
    w.add_u32("hy_v4_flash.attention.key_length", abs_dim as u32);
    w.add_u32("hy_v4_flash.attention.value_length", kv_lora as u32);
    w.add_u32("hy_v4_flash.attention.key_length_mla", key_mla as u32);
    w.add_u32("hy_v4_flash.attention.value_length_mla", v_mla as u32);
    w.add_u32("hy_v4_flash.rope.dimension_count", rdim as u32);
    w.add_f32("hy_v4_flash.rope.freq_base", 1_000_000.0);
    w.add_f32("hy_v4_flash.rope.freq_base_swa", 10_000.0);
    w.add_f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("hy_v4_flash.attention.sliding_window", 4);
    w.add_bool_array("hy_v4_flash.attention.sliding_window_pattern", &swa_pattern);
    w.add_u32("hy_v4_flash.attention.indexer.head_count", idx_h as u32);
    w.add_u32("hy_v4_flash.attention.indexer.key_length", idx_d as u32);
    w.add_u32("hy_v4_flash.attention.indexer.top_k", top_k as u32);
    w.add_u32("hy_v4_flash.attention.indexer.kpool", kpool as u32);
    w.kvs.push((
        "hy_v4_flash.attention.indexer.kpool_select_tail".to_owned(),
        GgufValue::Bool(true),
    ));
    w.add_bool_array("hy_v4_flash.attention.indexer.types", &idx_types);
    w.add_u32("hy_v4_flash.hyper_connection.count", hc as u32);
    w.add_f32("hy_v4_flash.hyper_connection.epsilon", 1e-6);
    w.add_f32("hy_v4_flash.hyper_connection.magnitude", 2.0);
    w.add_u32("hy_v4_flash.expert_count", n_exp as u32);
    w.add_u32("hy_v4_flash.expert_used_count", k_used as u32);
    w.add_u32("hy_v4_flash.expert_feed_forward_length", d_ff_exp as u32);
    w.add_u32("hy_v4_flash.expert_latent_length", latent as u32);
    w.add_u32("hy_v4_flash.expert_shared_count", 1);
    w.add_u32(
        "hy_v4_flash.expert_shared_feed_forward_length",
        shexp_inter as u32,
    );
    w.add_f32("hy_v4_flash.expert_weights_scale", 2.0);
    w.kvs.push((
        "hy_v4_flash.expert_weights_norm".to_owned(),
        GgufValue::Bool(true),
    ));
    w.add_u32("hy_v4_flash.expert_gating_func", 2);
    w.add_f32("hy_v4_flash.swiglu_clamp_exp", 0.5);
    w.add_u32_array("hy_v4_flash.ple.layers", &[0]);
    w.add_u32("hy_v4_flash.ple.ngram_size", p_ngram as u32);
    w.add_u32("hy_v4_flash.ple.heads_per_ngram", p_heads_per_ngram as u32);
    w.add_u32("hy_v4_flash.embedding_length_per_layer_input", p_dim as u32);
    w.add_u32("hy_v4_flash.engram.pad_token_id", (vocab - 1) as u32);
    let tmap: Vec<i32> = (0..vocab as i32).collect();
    w.add_i32_array("hy_v4_flash.engram.token_map", &tmap);
    w.add_u64_array("hy_v4_flash.ple.layer_multipliers", &[13, 97, 193]);
    w.add_u64_array(
        "hy_v4_flash.ple.head_offsets",
        &[0, 8, 16, 24, 32, 40, 48, 56],
    );
    w.add_u64_array("hy_v4_flash.ple.head_vocab_sizes", &[8; 8]);

    w.add_mat_q8("token_embd.weight", h, vocab, &mut rng, 0.05);
    w.add_mat_q8("output.weight", h, vocab, &mut rng, 0.10);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_mat("output_hc_fn.weight", hc * h, hc, &mut rng, 0.04);
    w.add_vec("output_hc_base.weight", &rng.vec(hc, 0.05));
    w.add_vec("output_hc_scale.weight", &[0.5]);
    w.add_mat_q8(
        "per_layer_token_embd.weight",
        p_dim,
        p_vocab,
        &mut rng,
        0.05,
    );

    let add_3d_q4k = |wb: &mut GgufBuilder,
                      name: &str,
                      cols: usize,
                      rows: usize,
                      slices: usize,
                      r: &mut Rng,
                      scale: f32| {
        let mut raw = Vec::new();
        for _ in 0..slices * rows {
            let row = r.vec(cols, scale);
            raw.extend_from_slice(&dubu_core::quantize_q4_k_row(&row).unwrap());
        }
        wb.tensors.push((
            name.to_owned(),
            vec![cols, rows, slices],
            GgmlType::Q4_K,
            raw,
        ));
    };

    for (l, &nh_u) in head_counts.iter().enumerate() {
        let nh = nh_u as usize;
        let is_nextn = l == n_layers;
        let pfx = format!("blk.{l}");
        if !is_nextn {
            w.add_mat(
                &format!("{pfx}.hc_attn_fn.weight"),
                hc * h,
                2 * hc,
                &mut rng,
                0.04,
            );
            w.add_vec(
                &format!("{pfx}.hc_attn_base.weight"),
                &rng.vec(2 * hc, 0.05),
            );
            w.add_vec(&format!("{pfx}.hc_attn_scale.weight"), &[0.5, 0.5]);
            w.add_mat(
                &format!("{pfx}.hc_ffn_fn.weight"),
                hc * h,
                2 * hc,
                &mut rng,
                0.04,
            );
            w.add_vec(&format!("{pfx}.hc_ffn_base.weight"), &rng.vec(2 * hc, 0.05));
            w.add_vec(&format!("{pfx}.hc_ffn_scale.weight"), &[0.5, 0.5]);
        } else {
            w.add_vec(&format!("{pfx}.nextn.enorm.weight"), &rng.norm_vec(h));
            w.add_vec(&format!("{pfx}.nextn.hnorm.weight"), &rng.norm_vec(h));
            w.add_mat(
                &format!("{pfx}.nextn.eh_proj.weight"),
                2 * h,
                h,
                &mut rng,
                0.04,
            );
            w.add_vec(
                &format!("{pfx}.nextn.shared_head_norm.weight"),
                &rng.norm_vec(h),
            );
        }

        if !is_nextn && l == 0 {
            w.add_mat_q8(
                &format!("{pfx}.engram_kv.weight"),
                p_cols * p_dim,
                (hc + 1) * h,
                &mut rng,
                0.04,
            );
            w.add_vec(
                &format!("{pfx}.engram_kv_b.weight"),
                &rng.vec((hc + 1) * h, 0.03),
            );
            w.add_vec(&format!("{pfx}.engram_gate.weight"), &rng.vec(hc * h, 0.05));
            w.add_vec(
                &format!("{pfx}.engram_lookup_norm.weight"),
                &rng.norm_vec(p_cols * p_dim),
            );
            w.add_vec(&format!("{pfx}.engram_pre_gamma.weight"), &rng.norm_vec(h));
            w.add_vec(
                &format!("{pfx}.engram_hc_scale.weight"),
                &rng.vec(hc * h, 0.04),
            );
        }

        w.add_vec(&format!("{pfx}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("{pfx}.attn_sinks.weight"), &rng.vec(nh, 0.1));
        w.add_mat_q8(&format!("{pfx}.attn_q_a.weight"), h, q_lora, &mut rng, 0.05);
        w.add_vec(
            &format!("{pfx}.attn_q_a_norm.weight"),
            &rng.norm_vec(q_lora),
        );
        w.add_mat_q8(
            &format!("{pfx}.attn_q_b.weight"),
            q_lora,
            nh * key_mla,
            &mut rng,
            0.05,
        );
        w.add_mat_q8(
            &format!("{pfx}.attn_kv_a_mqa.weight"),
            h,
            abs_dim,
            &mut rng,
            0.05,
        );
        w.add_vec(
            &format!("{pfx}.attn_kv_a_norm.weight"),
            &rng.norm_vec(kv_lora),
        );
        w.add_3d_q8(
            &format!("{pfx}.attn_k_b.weight"),
            qk_nope,
            kv_lora,
            nh,
            &mut rng,
            0.05,
        );
        w.add_3d_q8(
            &format!("{pfx}.attn_v_b.weight"),
            kv_lora,
            v_mla,
            nh,
            &mut rng,
            0.05,
        );
        w.add_mat_q8(
            &format!("{pfx}.attn_output.weight"),
            nh * v_mla,
            h,
            &mut rng,
            0.05,
        );
        w.add_mat_q8(
            &format!("{pfx}.attn_gate.weight"),
            h,
            nh * v_mla,
            &mut rng,
            0.05,
        );
        w.add_vec(
            &format!("{pfx}.post_attention_norm.weight"),
            &rng.norm_vec(h),
        );

        if is_nextn || idx_types[l] {
            w.add_mat_q8(
                &format!("{pfx}.indexer.attn_k.weight"),
                h,
                idx_d,
                &mut rng,
                0.05,
            );
            w.add_vec(
                &format!("{pfx}.indexer.k_norm.weight"),
                &rng.norm_vec(idx_d),
            );
            w.add_mat_q8(
                &format!("{pfx}.indexer_compressor_value.weight"),
                idx_d,
                idx_d,
                &mut rng,
                0.05,
            );
            w.add_mat_q8(
                &format!("{pfx}.indexer_compressor_gate.weight"),
                idx_d,
                idx_d,
                &mut rng,
                0.05,
            );
            w.add_vec(
                &format!("{pfx}.indexer_compressor_ape.weight"),
                &rng.vec(kpool * idx_d, 0.05),
            );
            w.add_vec(
                &format!("{pfx}.indexer_compressor_norm.weight"),
                &rng.norm_vec(idx_d),
            );
            w.add_mat_q8(
                &format!("{pfx}.indexer.attn_q_b.weight"),
                q_lora,
                idx_h * idx_d,
                &mut rng,
                0.05,
            );
            w.add_mat(
                &format!("{pfx}.indexer.proj.weight"),
                h,
                idx_h,
                &mut rng,
                0.05,
            );
        }

        w.add_vec(&format!("{pfx}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("{pfx}.post_ffw_norm.weight"), &rng.norm_vec(h));
        if !is_nextn && l == 0 {
            w.add_mat_q8(
                &format!("{pfx}.ffn_gate.weight"),
                h,
                dense_inter,
                &mut rng,
                0.05,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_up.weight"),
                h,
                dense_inter,
                &mut rng,
                0.05,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_down.weight"),
                dense_inter,
                h,
                &mut rng,
                0.05,
            );
        } else {
            w.add_mat(
                &format!("{pfx}.ffn_gate_inp.weight"),
                h,
                n_exp,
                &mut rng,
                0.1,
            );
            w.add_vec(
                &format!("{pfx}.exp_probs_b.bias"),
                &[0.30, 0.10, -0.10, -0.30],
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_routed_down.weight"),
                h,
                latent,
                &mut rng,
                0.04,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_routed_up.weight"),
                latent,
                h,
                &mut rng,
                0.04,
            );
            add_3d_q4k(
                &mut w,
                &format!("{pfx}.ffn_gate_exps.weight"),
                latent,
                d_ff_exp,
                n_exp,
                &mut rng,
                0.25,
            );
            add_3d_q4k(
                &mut w,
                &format!("{pfx}.ffn_up_exps.weight"),
                latent,
                d_ff_exp,
                n_exp,
                &mut rng,
                0.25,
            );
            add_3d_q4k(
                &mut w,
                &format!("{pfx}.ffn_down_exps.weight"),
                d_ff_exp,
                latent,
                n_exp,
                &mut rng,
                0.05,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_gate_shexp.weight"),
                h,
                shexp_inter,
                &mut rng,
                0.04,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_up_shexp.weight"),
                h,
                shexp_inter,
                &mut rng,
                0.04,
            );
            w.add_mat_q8(
                &format!("{pfx}.ffn_down_shexp.weight"),
                shexp_inter,
                h,
                &mut rng,
                0.04,
            );
        }
    }
    w.open(tag)
}

#[test]
pub(super) fn synthetic_hy4_flash_mla_swa_kpool_engram_latent_moe_parity() {
    let dev = gpu_device();
    let (_guard, gguf) = build_synthetic_hy4_flash_gguf("hy4_flash_parity", 7001);
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Hy4Flash);
    assert_eq!(cfg.n_layers, 3);
    assert!(cfg.frontier.hy4.has_mtp);

    let cpu = CpuHy4FlashModel::from_gguf(&gguf, cfg.clone()).unwrap();
    let model = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    assert!(model.has_mtp());

    let kv_cfg = cfg.kv_cache_config(&dev.profile, 64, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 16);

    // Prefill 10 tokens (> top_k=8) to trigger pooled indexer + sparse attention + SWA + Engram + HC + LatentMoE.
    let prompt: Vec<u32> = vec![1, 5, 2, 9, 3, 12, 4, 7, 15, 6];
    kv.ensure_capacity(&dev, &mut seq, prompt.len() + 6)
        .unwrap();
    model
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let (cpu_prefill, _) = cpu.forward_sequence(&prompt);
    assert_logits_close("hy4 prefill", &gpu_prefill, &cpu_prefill, 2e-2);

    // Single-token decode step at pos=10.
    let next_tok = 8u32;
    model
        .forward_logits_gpu(&[next_tok], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let mut full = prompt.clone();
    full.push(next_tok);
    let (cpu_dec, mut cpu_h_nextn) = cpu.forward_sequence(&full);
    assert_logits_close("hy4 decode", &gpu_dec, &cpu_dec, 2e-2);

    // Multi-token verify_last_k (K=3) after decode.
    let ver_toks = vec![2u32, 11, 14];
    let gpu_ver = model
        .forward_verify_last_k(&ver_toks, &mut kv, &mut seq, full.len(), &mut scratch)
        .unwrap();
    let mut cpu_ver_argmax = Vec::new();
    for step in 0..ver_toks.len() {
        let mut p = full.clone();
        p.extend_from_slice(&ver_toks[..=step]);
        let (l, _) = cpu.forward_sequence(&p);
        cpu_ver_argmax.push(argmax(&l) as u32);
    }
    assert_eq!(gpu_ver, cpu_ver_argmax);

    // MTP NextN 2-step draft parity (following single decode step).
    kv.rollback(&mut seq, prompt.len());
    model
        .forward_logits_gpu(&[next_tok], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let mut mtp_kv_hist = Vec::new();
    let mut mtp_idx_hist = Vec::new();
    let mut draft_tok = 3u32;
    for mtp_pos in 0..2usize {
        let gpu_dt = model
            .forward_mtp_token_gpu(draft_tok, &mut kv, &mut seq, mtp_pos, &mut scratch)
            .unwrap();
        let (cpu_mtp_logits, next_h) = cpu
            .mtp_step(
                draft_tok,
                &cpu_h_nextn,
                mtp_pos,
                &mut mtp_kv_hist,
                &mut mtp_idx_hist,
            )
            .unwrap();
        let gpu_mtp_logits = model.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
        // Allow minor Q8_1 activation rounding under native SPIR-V DP4A; argmax parity remains strict.
        assert_logits_close(
            &format!("hy4 mtp step {mtp_pos}"),
            &gpu_mtp_logits,
            &cpu_mtp_logits,
            3e-2,
        );
        assert_eq!(gpu_dt, argmax(&cpu_mtp_logits) as u32);
        cpu_h_nextn = next_h;
        draft_tok = gpu_dt;
    }
}

#[test]
pub(super) fn synthetic_hy4_flash_tp2_parity() {
    use dubu_dist::inproc::create_inproc_world;
    use dubu_dist::{ParallelMode, WireDType};
    use std::sync::Arc;

    let dev = gpu_device();
    let (_guard, gguf) = build_synthetic_hy4_flash_gguf("hy4_flash_tp2", 7002);
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();

    // TP=1 baseline
    let ref_model =
        TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let ref_kv_cfg = cfg.kv_cache_config(&dev.profile, 64, KvDType::Q8).unwrap();
    let mut ref_kv = PagedKvCache::new(&dev, ref_kv_cfg).unwrap();
    let mut ref_seq = ref_kv.new_sequence(&dev);
    let mut ref_scratch = ExecutionScratch::new(&dev, &cfg, 16);

    let prompt: Vec<u32> = vec![1, 4, 9, 2, 7, 13, 3, 6, 10, 5];
    let dec_tok = 11u32;
    let verify_toks = vec![2u32, 8, 12];
    ref_kv
        .ensure_capacity(&dev, &mut ref_seq, prompt.len() + 8)
        .unwrap();
    ref_model
        .forward_logits_gpu(&prompt, &mut ref_kv, &mut ref_seq, 0, &mut ref_scratch)
        .unwrap();
    let ref_pre = ref_model.read_logits(&ref_scratch).unwrap()[..cfg.vocab_size].to_vec();
    ref_model
        .forward_logits_gpu(
            &[dec_tok],
            &mut ref_kv,
            &mut ref_seq,
            prompt.len(),
            &mut ref_scratch,
        )
        .unwrap();
    let ref_dec = ref_model.read_logits(&ref_scratch).unwrap()[..cfg.vocab_size].to_vec();
    let ref_mtp0 = ref_model
        .forward_mtp_token_gpu(4, &mut ref_kv, &mut ref_seq, 0, &mut ref_scratch)
        .unwrap();
    let ref_ver = ref_model
        .forward_verify_last_k(
            &verify_toks,
            &mut ref_kv,
            &mut ref_seq,
            prompt.len() + 1,
            &mut ref_scratch,
        )
        .unwrap();

    for wire in [WireDType::F32, WireDType::Bf16] {
        let tol = if wire == WireDType::F32 { 2e-2 } else { 5e-2 };
        let comms = create_inproc_world(2, wire);
        let tp_results = std::thread::scope(|s| {
            let handles: Vec<_> = (0..2)
                .map(|r| {
                    let comm: Arc<dyn dubu_dist::CommBackend> = comms[r].clone();
                    let d = dev.clone();
                    let gf = &gguf;
                    let pr = &prompt;
                    let vt = &verify_toks;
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
                                    64,
                                    KvDType::Q8,
                                    model.dist.as_ref(),
                                )
                                .unwrap(),
                        )
                        .unwrap();
                        let mut seq = kv.new_sequence(&d);
                        let mut scr = ExecutionScratch::new(&d, &model.config, 16);
                        kv.ensure_capacity(&d, &mut seq, pr.len() + 8).unwrap();
                        model
                            .forward_logits_gpu(pr, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let pre =
                            model.read_logits(&scr).unwrap()[..model.config.vocab_size].to_vec();
                        model
                            .forward_logits_gpu(&[dec_tok], &mut kv, &mut seq, pr.len(), &mut scr)
                            .unwrap();
                        let dec =
                            model.read_logits(&scr).unwrap()[..model.config.vocab_size].to_vec();
                        let mtp0 = model
                            .forward_mtp_token_gpu(4, &mut kv, &mut seq, 0, &mut scr)
                            .unwrap();
                        let ver = model
                            .forward_verify_last_k(vt, &mut kv, &mut seq, pr.len() + 1, &mut scr)
                            .unwrap();
                        (pre, dec, mtp0, ver)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });

        for (rank, (pre, dec, mtp0, ver)) in tp_results.iter().enumerate() {
            assert_logits_close(
                &format!("hy4 tp2 {wire:?} rank{rank} prefill"),
                pre,
                &ref_pre,
                tol,
            );
            assert_logits_close(
                &format!("hy4 tp2 {wire:?} rank{rank} decode"),
                dec,
                &ref_dec,
                tol,
            );
            assert_eq!(*mtp0, ref_mtp0);
            assert_eq!(ver, &ref_ver);
        }
    }
}
