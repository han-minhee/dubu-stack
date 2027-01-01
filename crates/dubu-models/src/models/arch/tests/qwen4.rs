use super::*;

use crate::models::arch::qwen4::CpuQwen4Model;
use crate::models::config::{ModelArch, ModelConfig};
use crate::models::model::TransformerModel;
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::LoadOptions;
use dubu_core::gguf::GgufFile;
use dubu_kv::kv::{KvDType, PagedKvCache};

mod mixed_moe;
mod uma_shard;

pub(super) fn build_synthetic_qwen4_hybrid_gguf(tag: &str) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(4001);
    let h = 16usize;
    let vocab = 24usize;
    let n_layers = 2usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let rot_dim = 8usize;
    let hc = 2usize;
    let hc_rank = 4usize;
    let dk = 8usize;
    let dv = 8usize;
    let nkh = 2usize;
    let nvh = 2usize;
    let d_conv = 3usize;
    let conv_ch = dk * nkh * 2 + dv * nvh;
    let val_dim = dv * nvh;
    let idx_h = 2usize;
    let idx_d = 8usize;
    let kpool = 2usize;
    let n_experts = 4usize;
    let n_used = 2usize;
    let e_inter = 12usize;
    let s_inter = 8usize;
    let p_heads = 2usize;
    let p_dim = 8usize;
    let p_vocab = 16usize;
    let ple_kern = 2usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", n_layers as u32);
    w.add_u32("qwen4exp.embedding_length", h as u32);
    w.add_u32("qwen4exp.feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", s_inter as u32);
    w.add_u32("qwen4exp.expert_count", n_experts as u32);
    w.add_u32("qwen4exp.expert_used_count", n_used as u32);
    w.add_u32("qwen4exp.attention.head_count", nh as u32);
    w.add_u32("qwen4exp.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen4exp.attention.key_length", hd as u32);
    w.add_u32("qwen4exp.rope.dimension_count", rot_dim as u32);
    w.add_f32("qwen4exp.rope.freq_base", 10_000.0);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("qwen4exp.dsv4.hc_mult", hc as u32);
    w.add_u32("qwen4exp.full_attention_interval", 2);
    w.add_u32("qwen4exp.ssm.conv_kernel", d_conv as u32);
    w.add_u32("qwen4exp.ssm.group_count", nkh as u32);
    w.add_u32("qwen4exp.ssm.time_step_rank", nvh as u32);
    w.add_u32("qwen4exp.ssm.state_size", dk as u32);
    w.add_u32("qwen4exp.attention.indexer.head_count", idx_h as u32);
    w.add_u32("qwen4exp.attention.indexer.key_length", idx_d as u32);
    w.add_u32("qwen4exp.attention.indexer.kpool", kpool as u32);
    w.add_u32("qwen4exp.attention.indexer.top_k", 4);
    w.add_u32_array("qwen4exp.ple.layers", &[0]);
    w.add_u32("qwen4exp.ple.ngram_size", 2);
    w.add_u32("qwen4exp.ple.n_heads", p_heads as u32);
    w.add_u32("qwen4exp.ple.heads_per_ngram", p_heads as u32);
    w.add_u64_array("qwen4exp.ple.layer_multipliers", &[131, 257]);
    w.add_u64_array("qwen4exp.ple.head_vocab_sizes", &[8, 8]);
    w.add_u64_array("qwen4exp.ple.head_offsets", &[0, 8]);
    w.add_u32("qwen4exp.ple.eos_token_id", 0);
    w.add_u32("qwen4exp.ple.conv_kernel", ple_kern as u32);
    w.add_u32("qwen4exp.nextn_predict_layers", 1);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("per_layer_tok_embd.weight", p_dim, p_vocab, &mut rng, 0.2);
    w.add_vec("hc_head_norm.weight", &rng.norm_vec(h));
    w.add_mat("hc_head_down.weight", hc * h, hc_rank, &mut rng, 0.2);
    w.add_mat("hc_head_up.weight", hc_rank, hc, &mut rng, 0.2);

    let add_hc = |w: &mut GgufBuilder, pfx: &str, rng: &mut Rng| {
        w.add_vec(&format!("{pfx}_norm.weight"), &rng.norm_vec(h));
        w.add_mat(&format!("{pfx}_down.weight"), hc * h, hc_rank, rng, 0.2);
        w.add_mat(&format!("{pfx}_up.weight"), hc_rank, hc, rng, 0.2);
        w.add_mat(&format!("{pfx}_inject.weight"), hc * h, hc, rng, 0.15);
    };
    let add_qsa = |w: &mut GgufBuilder, l: usize, rng: &mut Rng| {
        w.add_mat(&format!("blk.{l}.attn_q.weight"), h, 2 * nh * hd, rng, 0.2);
        w.add_mat(&format!("blk.{l}.attn_k.weight"), h, nkv * hd, rng, 0.2);
        w.add_mat(&format!("blk.{l}.attn_v.weight"), h, nkv * hd, rng, 0.2);
        w.add_mat(&format!("blk.{l}.attn_output.weight"), nh * hd, h, rng, 0.2);
        w.add_vec(&format!("blk.{l}.attn_q_norm.weight"), &rng.norm_vec(hd));
        w.add_vec(&format!("blk.{l}.attn_k_norm.weight"), &rng.norm_vec(hd));
        w.add_mat(
            &format!("blk.{l}.attn_indexer_q.weight"),
            h,
            idx_h * idx_d,
            rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_indexer_k.weight"),
            h,
            idx_d,
            rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.attn_indexer_q_norm.weight"),
            &rng.norm_vec(idx_d),
        );
        w.add_vec(
            &format!("blk.{l}.attn_indexer_k_norm.weight"),
            &rng.norm_vec(idx_d),
        );
    };
    let add_moe = |w: &mut GgufBuilder, l: usize, rng: &mut Rng| {
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_experts,
            rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_experts,
            rng,
            0.2,
        );
        w.add_3d(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
            rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
            rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_up_shexp.weight"),
            h,
            s_inter,
            rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
            rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            h,
            1,
            rng,
            0.2,
        );
    };

    // Layer 0: Gated DeltaNet + PLE
    add_hc(&mut w, "blk.0.hc_attn", &mut rng);
    add_hc(&mut w, "blk.0.hc_ffn", &mut rng);
    w.add_mat("blk.0.attn_qkv.weight", h, conv_ch, &mut rng, 0.2);
    w.add_mat("blk.0.attn_gate.weight", h, val_dim, &mut rng, 0.2);
    w.add_mat("blk.0.ssm_beta.weight", h, nvh, &mut rng, 0.2);
    w.add_mat("blk.0.ssm_alpha.weight", h, nvh, &mut rng, 0.2);
    w.add_vec("blk.0.ssm_dt.bias", &rng.vec(nvh, 0.2));
    w.add_vec("blk.0.ssm_a", &rng.norm_vec(nvh));
    w.add_vec("blk.0.ssm_conv1d.weight", &rng.vec(d_conv * conv_ch, 0.15));
    w.add_vec("blk.0.ssm_norm.weight", &rng.norm_vec(dv));
    w.add_mat("blk.0.ssm_out.weight", val_dim, h, &mut rng, 0.2);
    w.add_mat(
        "blk.0.ple_key.weight",
        p_heads * p_dim,
        hc * h,
        &mut rng,
        0.15,
    );
    w.add_mat("blk.0.ple_value.weight", p_heads * p_dim, h, &mut rng, 0.15);
    w.add_vec("blk.0.ple_norm_key.weight", &rng.norm_vec(h));
    w.add_vec("blk.0.ple_norm_query.weight", &rng.norm_vec(h));
    w.add_vec("blk.0.ple_norm_conv.weight", &rng.norm_vec(h));
    w.add_vec("blk.0.ple_conv1d.weight", &rng.vec(ple_kern * hc * h, 0.15));
    add_moe(&mut w, 0, &mut rng);

    // Layer 1: QSA
    add_hc(&mut w, "blk.1.hc_attn", &mut rng);
    add_hc(&mut w, "blk.1.hc_ffn", &mut rng);
    add_qsa(&mut w, 1, &mut rng);
    add_moe(&mut w, 1, &mut rng);

    // Layer 2: Embedded MTP head
    w.add_vec("blk.2.nextn.enorm.weight", &rng.norm_vec(h));
    w.add_vec("blk.2.nextn.hnorm.weight", &rng.norm_vec(h));
    w.add_mat("blk.2.nextn.eh_proj.weight", 2 * h, h, &mut rng, 0.2);
    add_hc(&mut w, "blk.2.hc_attn", &mut rng);
    add_qsa(&mut w, 2, &mut rng);
    add_hc(&mut w, "blk.2.hc_ffn", &mut rng);
    add_moe(&mut w, 2, &mut rng);

    w.open(tag)
}

#[test]
pub(super) fn synthetic_qwen4_hybrid_deltanet_qsa_hc_ple_moe_mtp_parity() {
    let (_guard, gguf) = build_synthetic_qwen4_hybrid_gguf("qwen4");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Qwen4);

    let cpu = CpuQwen4Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    // Prefill 3 tokens + verify MTP head
    let prompt = [1u32, 2, 3];
    let (gpu_prefill, hc_state) = gpu
        .forward_qwen4_with_mtp_state(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (cpu_prefill, _) = cpu.forward_with_mtp(&prompt, None);
    assert_logits_close("qwen4 prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    let next_tok = argmax(&gpu_prefill) as u32;
    let (gpu_mtp, _) = gpu
        .forward_mtp_logits_gpu(next_tok, &hc_state, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (_, cpu_mtp) = cpu.forward_with_mtp(&prompt, Some(next_tok));
    assert_logits_close("qwen4 mtp", &gpu_mtp, &cpu_mtp.unwrap(), 5e-2);

    // Zero-alloc GPU MTP token parity & verify_last_k parity
    {
        let mut kv_v = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut seq_v = kv_v.new_sequence(&dev);
        let mut scratch_v = ExecutionScratch::new(&dev, &cfg, 8);
        let ids_v = gpu
            .forward_verify_last_k(&prompt, &mut kv_v, &mut seq_v, 0, &mut scratch_v)
            .unwrap();
        assert_eq!(ids_v.len(), prompt.len());
        assert_eq!(
            ids_v[prompt.len() - 1],
            next_tok,
            "qwen4 verify_last_k final argmax mismatch"
        );
        gpu.copy_qwen4_hc_stream_to_mtp(&scratch_v, prompt.len() - 1);
        let draft0 = gpu
            .forward_mtp_token_gpu(next_tok, &mut kv_v, &mut seq_v, 0, &mut scratch_v)
            .unwrap();
        assert_eq!(
            draft0,
            argmax(&gpu_mtp) as u32,
            "qwen4 zero-alloc mtp token mismatch"
        );
    }

    // Next-token decode parity on a fresh sequence: prefill [1, 2, 3] then step [4]
    let mut seq2 = kv.new_sequence(&dev);
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq2, 0, &mut scratch)
        .unwrap();
    gpu.forward_logits_gpu(&[4u32], &mut kv, &mut seq2, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let (cpu_dec, _) = cpu.forward_with_mtp(&[1, 2, 3, 4], None);
    assert_logits_close("qwen4 decode", &gpu_dec, &cpu_dec, 5e-2);

    // SSD-offloaded PLE + async prefetch parity
    let gpu_ssd = TransformerModel::from_gguf(
        dev.clone(),
        &gguf,
        &LoadOptions {
            ssd_offload: dubu_core::core::SsdOffloadConfig {
                mode: dubu_core::core::SsdOffloadMode::Always,
                dram_cache_bytes: 128,
                io_threads: 2,
                ..dubu_core::core::SsdOffloadConfig::default()
            },
            ..LoadOptions::default()
        },
    )
    .unwrap();
    assert!(gpu_ssd.weights.ssd_offload_bytes() > 0);
    let mut seq3 = kv.new_sequence(&dev);
    gpu_ssd
        .forward_logits_gpu(&prompt, &mut kv, &mut seq3, 0, &mut scratch)
        .unwrap();
    gpu_ssd
        .forward_logits_gpu(&[4u32], &mut kv, &mut seq3, prompt.len(), &mut scratch)
        .unwrap();
    let ssd_dec = gpu_ssd.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    assert_logits_close("qwen4 ssd decode", &ssd_dec, &cpu_dec, 5e-2);
    assert!(gpu_ssd.weights.ssd_offload_stats().unwrap().ssd_reads > 0);
}

#[test]
pub(super) fn synthetic_qwen4_real_layout_q8_0_moe_parity() {
    let n_trunk = 2usize;
    let total_blocks = 3usize; // 2 trunk + 1 MTP (`blk.2.nextn.*`)
    let h = 128usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let rot_dim = 32usize;
    let hc = 4usize;
    let hc_lr = 32usize;
    let d_conv = 4usize;
    let nkh = 2usize;
    let nvh = 4usize;
    let dk = 128usize;
    let dv = 128usize;
    let conv_ch = nkh * dk * 2 + nvh * dv;
    let val_dim = nvh * dv;
    let idx_h = 2usize;
    let idx_d = 64usize;
    let kpool = 4usize;
    let n_exp = 4usize;
    let n_used = 2usize;
    let e_inter = 64usize;
    let s_inter = 64usize;
    let vocab = 64usize;
    let ple_vocab = 24usize;
    let ple_dim = 32usize;
    let ple_ngram = 3usize;
    let ple_hpn = 2usize;
    let p_heads = (ple_ngram - 1) * ple_hpn;
    let ple_kern = 4usize;

    let mut rng = Rng::new(0x9E4A_B10Cu64);
    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", total_blocks as u32);
    w.add_u32("qwen4exp.nextn_predict_layers", 1);
    w.add_u32("qwen4exp.embedding_length", h as u32);
    w.add_u32("qwen4exp.feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", s_inter as u32);
    w.add_u32("qwen4exp.expert_count", n_exp as u32);
    w.add_u32("qwen4exp.expert_used_count", n_used as u32);
    w.add_u32("qwen4exp.attention.head_count", nh as u32);
    w.add_u32("qwen4exp.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen4exp.attention.key_length", hd as u32);
    w.add_u32("qwen4exp.rope.dimension_count", rot_dim as u32);
    w.add_f32("qwen4exp.rope.freq_base", 10_000_000.0);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("qwen4exp.hyper_connection.count", hc as u32);
    w.add_u32("qwen4exp.hyper_connection.low_rank", hc_lr as u32);
    w.add_u32_array("qwen4exp.attention.recurrent_layers", &[1, 0, 0]);
    w.add_u32_array(
        "qwen4exp.attention.compress_ratios",
        &[0, kpool as u32, kpool as u32],
    );
    w.add_u32("qwen4exp.ssm.conv_kernel", d_conv as u32);
    w.add_u32("qwen4exp.ssm.group_count", nkh as u32);
    w.add_u32("qwen4exp.ssm.time_step_rank", nvh as u32);
    w.add_u32("qwen4exp.ssm.state_size", dk as u32);
    w.add_u32("qwen4exp.attention.indexer.head_count", idx_h as u32);
    w.add_u32("qwen4exp.attention.indexer.key_length", idx_d as u32);
    w.add_u32("qwen4exp.attention.indexer.top_k", 8);
    w.add_u32_array("qwen4exp.ple.layers", &[1]);
    w.add_u32("qwen4exp.ple.ngram_size", ple_ngram as u32);
    w.add_u32("qwen4exp.ple.heads_per_ngram", ple_hpn as u32);
    w.add_u64_array("qwen4exp.ple.layer_multipliers", &[13, 97, 193]);
    w.add_u64_array("qwen4exp.ple.head_vocab_sizes", &[6, 6, 6, 6]);
    w.add_u64_array("qwen4exp.ple.head_offsets", &[0, 6, 12, 18]);
    w.add_u32("qwen4exp.ple.eos_token_id", 2);
    w.add_u32("qwen4exp.ple.image_token_id", 5);
    w.add_u32("qwen4exp.ple.conv_kernel", ple_kern as u32);

    w.add_mat_q8("token_embd.weight", h, vocab, &mut rng, 0.2);
    w.add_mat_q8("output.weight", h, vocab, &mut rng, 0.2);
    w.add_vec("output_hc_norm.weight", &rng.norm_vec(hc * h));
    w.add_mat_q8("output_hc_down.weight", hc * h, hc_lr, &mut rng, 0.15);
    w.add_mat_q8("output_hc_up.weight", hc_lr, hc * h, &mut rng, 0.15);
    w.add_mat_q8(
        "per_layer_token_embd.weight",
        ple_dim,
        ple_vocab,
        &mut rng,
        0.2,
    );
    w.add_vec("per_layer_token_embd.scale", &[0.75]);

    let add_real_hc = |wb: &mut GgufBuilder, prefix: &str, r: &mut Rng| {
        wb.add_vec(&format!("{prefix}_norm.weight"), &r.norm_vec(hc * h));
        wb.add_mat_q8(
            &format!("{prefix}_down_inject.weight"),
            hc * h,
            hc_lr + hc,
            r,
            0.15,
        );
        wb.add_mat_q8(&format!("{prefix}_up.weight"), hc_lr, hc * h, r, 0.15);
    };

    let add_real_moe = |wb: &mut GgufBuilder, l: usize, r: &mut Rng| {
        wb.add_mat(&format!("blk.{l}.ffn_gate_inp.weight"), h, n_exp, r, 0.25);
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_exp,
            r,
            0.2,
        );
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_exp,
            r,
            0.2,
        );
        wb.add_3d_q8(
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_exp,
            r,
            0.2,
        );
        wb.add_mat_q8(
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
            r,
            0.2,
        );
        wb.add_mat_q8(&format!("blk.{l}.ffn_up_shexp.weight"), h, s_inter, r, 0.2);
        wb.add_mat_q8(
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
            r,
            0.2,
        );
        wb.add_vec(
            &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            &r.vec(h, 0.15),
        );
    };

    // Layer 0: Gated DeltaNet with merged attn_qkv_gate & ssm_beta_alpha, nkh != nvh, dk=128
    add_real_hc(&mut w, "blk.0.hc_attn", &mut rng);
    w.add_mat_q8(
        "blk.0.attn_qkv_gate.weight",
        h,
        conv_ch + val_dim,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.0.ssm_beta_alpha.weight", h, 2 * nvh, &mut rng, 0.15);
    w.add_vec("blk.0.ssm_dt.bias", &rng.vec(nvh, 0.1));
    let mut sa = rng.vec(nvh, 0.05);
    for x in &mut sa {
        *x = -x.abs() - 0.02;
    }
    w.add_vec("blk.0.ssm_a", &sa);
    w.add_vec("blk.0.ssm_conv1d.weight", &rng.vec(conv_ch * d_conv, 0.15));
    w.add_vec("blk.0.ssm_norm.weight", &rng.norm_vec(dv));
    w.add_mat_q8("blk.0.ssm_out.weight", val_dim, h, &mut rng, 0.15);
    add_real_hc(&mut w, "blk.0.hc_ffn", &mut rng);
    add_real_moe(&mut w, 0, &mut rng);

    // Layer 1: QSA + PLE
    add_real_hc(&mut w, "blk.1.hc_attn", &mut rng);
    w.add_mat_q8("blk.1.attn_q.weight", h, 2 * nh * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_k.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_v.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.1.attn_output.weight", nh * hd, h, &mut rng, 0.15);
    w.add_vec("blk.1.attn_q_norm.weight", &rng.norm_vec(hd));
    w.add_vec("blk.1.attn_k_norm.weight", &rng.norm_vec(hd));
    w.add_mat_q8(
        "blk.1.indexer.q_proj.weight",
        h,
        idx_h * idx_d,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.1.indexer.k_proj.weight", h, idx_d, &mut rng, 0.15);
    w.add_vec("blk.1.indexer.q_norm.weight", &rng.norm_vec(idx_d));
    w.add_vec("blk.1.indexer.k_norm.weight", &rng.norm_vec(idx_d));
    w.add_mat_q8(
        "blk.1.ple_key.weight",
        p_heads * ple_dim,
        hc * h,
        &mut rng,
        0.15,
    );
    w.add_mat_q8(
        "blk.1.ple_value.weight",
        p_heads * ple_dim,
        h,
        &mut rng,
        0.15,
    );
    w.add_vec("blk.1.ple_norm_key.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_norm_query.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_norm_conv.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.1.ple_conv1d.weight", &rng.vec(ple_kern * hc * h, 0.1));
    add_real_hc(&mut w, "blk.1.hc_ffn", &mut rng);
    add_real_moe(&mut w, 1, &mut rng);

    // Layer 2: NextN MTP inside block_count
    w.add_mat_q8("blk.2.nextn.eh_proj.weight", 2 * h, h, &mut rng, 0.15);
    w.add_vec("blk.2.nextn.enorm.weight", &rng.norm_vec(h));
    w.add_vec("blk.2.nextn.hnorm.weight", &rng.norm_vec(hc * h));
    w.add_vec("blk.2.nextn.hc_head_norm.weight", &rng.norm_vec(hc * h));
    w.add_mat_q8(
        "blk.2.nextn.hc_head_down.weight",
        hc * h,
        hc_lr,
        &mut rng,
        0.15,
    );
    w.add_mat_q8(
        "blk.2.nextn.hc_head_up.weight",
        hc_lr,
        hc * h,
        &mut rng,
        0.15,
    );
    add_real_hc(&mut w, "blk.2.nextn.hc_attn", &mut rng);
    w.add_mat_q8("blk.2.attn_q.weight", h, 2 * nh * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_k.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_v.weight", h, nkv * hd, &mut rng, 0.15);
    w.add_mat_q8("blk.2.attn_output.weight", nh * hd, h, &mut rng, 0.15);
    w.add_vec("blk.2.attn_q_norm.weight", &rng.norm_vec(hd));
    w.add_vec("blk.2.attn_k_norm.weight", &rng.norm_vec(hd));
    w.add_mat_q8(
        "blk.2.indexer.q_proj.weight",
        h,
        idx_h * idx_d,
        &mut rng,
        0.15,
    );
    w.add_mat_q8("blk.2.indexer.k_proj.weight", h, idx_d, &mut rng, 0.15);
    w.add_vec("blk.2.indexer.q_norm.weight", &rng.norm_vec(idx_d));
    w.add_vec("blk.2.indexer.k_norm.weight", &rng.norm_vec(idx_d));
    add_real_hc(&mut w, "blk.2.nextn.hc_ffn", &mut rng);
    add_real_moe(&mut w, 2, &mut rng);

    let (_guard, gguf) = w.open("qwen4_real");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::Qwen4);
    assert_eq!(cfg.n_layers, n_trunk);
    assert!(cfg.frontier.qwen4.has_mtp);

    let cpu = CpuQwen4Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg.kv_cache_config(&dev.profile, 64, KvDType::F16).unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 24);

    // 1. Short dense prefill (total_len = 6 <= top_k = 8) + decode + MTP
    let mut seq = kv.new_sequence(&dev);
    let short_prompt = [1u32, 4, 7, 2, 11, 3];
    let (gpu_prefill, hc_state) = gpu
        .forward_qwen4_with_mtp_state(&short_prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (cpu_prefill, _) = cpu.forward_with_mtp(&short_prompt, None);
    assert_logits_close("qwen4_real short prefill", &gpu_prefill, &cpu_prefill, 1e-1);

    let nt = argmax(&gpu_prefill) as u32;
    let (gpu_mtp, _) = gpu
        .forward_mtp_logits_gpu(nt, &hc_state, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (_, cpu_mtp) = cpu.forward_with_mtp(&short_prompt, Some(nt));
    assert_logits_close("qwen4_real mtp", &gpu_mtp, &cpu_mtp.unwrap(), 1e-1);

    // 2. Bucket-sorted prefill (batch = 20 > top_k = 8 AND > 16) + subsequent decode step
    let mut seq2 = kv.new_sequence(&dev);
    let long_prompt: Vec<u32> = (0..20).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
    gpu.forward_logits_gpu(&long_prompt, &mut kv, &mut seq2, 0, &mut scratch)
        .unwrap();
    let gpu_long = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let (cpu_long, _) = cpu.forward_with_mtp(&long_prompt, None);
    assert_logits_close("qwen4_real grouped batch=20", &gpu_long, &cpu_long, 1.5e-1);

    gpu.forward_logits_gpu(&[9u32], &mut kv, &mut seq2, long_prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let mut full = long_prompt;
    full.push(9u32);
    let (cpu_dec, _) = cpu.forward_with_mtp(&full, None);
    assert_logits_close(
        "qwen4_real decode after batch=20",
        &gpu_dec,
        &cpu_dec,
        1.5e-1,
    );
}
