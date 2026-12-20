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

    // Wave 3 zero-alloc GPU MTP token parity & verify_last_k parity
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
            ssd_offload: dubu_core::SsdOffloadConfig {
                mode: dubu_core::SsdOffloadMode::ForceSsd,
                dram_cache_bytes: 128,
                io_threads: 2,
                ..dubu_core::SsdOffloadConfig::default()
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

#[test]
pub(super) fn synthetic_qwen4_uma_shard_uprog24_q8_ple_parity() {
    use crate::arch::{cpu_load_3d_slices, cpu_load_matrix};
    use crate::weights::read_f32_vector;
    use dubu_core::{
        DType, DubuShardWriter, quantize_q8_0_row, quantize_uprog24, repack_q8_0_multi_bytes,
    };

    let n_trunk = 2usize;
    let total_blocks = 3usize;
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

    let (_guard, gguf) = w.open("qwen4_shard_src");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let cpu = CpuQwen4Model::from_gguf(&gguf, cfg.clone()).unwrap();

    let shard_path =
        std::env::temp_dir().join(format!("uma_qwen4_uprog24_{}.dubu", std::process::id()));
    {
        let meta_json = serde_json::json!({ "config": cfg });
        let mut sw = DubuShardWriter::create(
            &shard_path,
            "qwen4",
            0,
            1,
            "tp",
            "qwen4-uprog24-hq",
            meta_json,
        )
        .unwrap();
        for (name, info) in &gguf.tensors {
            if info.dims.len() == 1 {
                let v = read_f32_vector(&gguf, name).unwrap();
                sw.add_tensor(
                    name,
                    DType::F32,
                    vec![v.len()],
                    v.len(),
                    None,
                    &[("data", bytemuck::cast_slice(&v))],
                )
                .unwrap();
            } else if info.dims.len() == 2 {
                let (rows, cols) = info.matrix_shape().unwrap();
                let mat = cpu_load_matrix(&gguf, name).unwrap();
                if cols.is_multiple_of(32) {
                    let mut raw_q8 = Vec::new();
                    for r in 0..rows {
                        raw_q8.extend_from_slice(
                            &quantize_q8_0_row(&mat[r * cols..(r + 1) * cols]).unwrap(),
                        );
                    }
                    let rep = repack_q8_0_multi_bytes(&[(&raw_q8, rows)], cols, false).unwrap();
                    sw.add_tensor(
                        name,
                        DType::Q8_0,
                        vec![rows, cols],
                        rows,
                        None,
                        &[
                            ("qs", bytemuck::cast_slice(&rep.qs)),
                            ("scales", bytemuck::cast_slice(&rep.scales)),
                        ],
                    )
                    .unwrap();
                } else {
                    sw.add_tensor(
                        name,
                        DType::F32,
                        vec![rows, cols],
                        rows,
                        None,
                        &[("data", bytemuck::cast_slice(&mat))],
                    )
                    .unwrap();
                }
            } else if info.dims.len() == 3 {
                let (n_e, sr, sc) = info.shape_3d().unwrap();
                let slices = cpu_load_3d_slices(&gguf, name).unwrap();
                let mut phi = Vec::new();
                let mut plo = Vec::new();
                let mut psc = Vec::new();
                let mut padded = 0;
                for s in &slices {
                    let rep = quantize_uprog24(s, sr, sc).unwrap();
                    padded = rep.padded_rows;
                    phi.extend_from_slice(&rep.plane_hi);
                    plo.extend_from_slice(&rep.plane_lo);
                    psc.extend_from_slice(&rep.scales);
                }
                sw.add_tensor(
                    name,
                    DType::DQ4,
                    vec![n_e, sr, sc],
                    padded,
                    None,
                    &[
                        ("plane_hi", bytemuck::cast_slice(&phi)),
                        ("plane_lo", bytemuck::cast_slice(&plo)),
                        ("scales", bytemuck::cast_slice(&psc)),
                    ],
                )
                .unwrap();
            }
        }
        sw.finish().unwrap();
    }

    let dev = gpu_device();
    let shard = dubu_core::DubuShardFile::open(&shard_path).unwrap();
    let gpu =
        TransformerModel::from_uma_shard_dist(dev.clone(), &shard, &LoadOptions::default(), None)
            .unwrap();
    assert_eq!(gpu.config.n_layers, n_trunk);
    let kv_cfg = gpu
        .config
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut scratch = ExecutionScratch::new(&dev, &gpu.config, 24);

    let mut seq = kv.new_sequence(&dev);
    let short_prompt = [1u32, 4, 7, 2, 11, 3];
    let (gpu_prefill, hc_state) = gpu
        .forward_qwen4_with_mtp_state(&short_prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (cpu_prefill, _) = cpu.forward_with_mtp(&short_prompt, None);
    let dot: f32 = gpu_prefill
        .iter()
        .zip(cpu_prefill.iter())
        .map(|(a, b)| a * b)
        .sum();
    let n1: f32 = gpu_prefill.iter().map(|v| v * v).sum::<f32>().sqrt();
    let n2: f32 = cpu_prefill.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos = dot / (n1 * n2).max(1e-6);
    assert!(cos > 0.96, "qwen4 shard uprog24 prefill cos={cos}");

    let nt = argmax(&gpu_prefill) as u32;
    let (gpu_mtp, _) = gpu
        .forward_mtp_logits_gpu(nt, &hc_state, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let (_, cpu_mtp) = cpu.forward_with_mtp(&short_prompt, Some(nt));
    let cpu_mtp_v = cpu_mtp.unwrap();
    let dot_m: f32 = gpu_mtp
        .iter()
        .zip(cpu_mtp_v.iter())
        .map(|(a, b)| a * b)
        .sum();
    let m1: f32 = gpu_mtp.iter().map(|v| v * v).sum::<f32>().sqrt();
    let m2: f32 = cpu_mtp_v.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos_m = dot_m / (m1 * m2).max(1e-6);
    assert!(cos_m > 0.96, "qwen4 shard uprog24 mtp cos={cos_m}");
    kv.free_sequence(&mut seq);

    // Regression: batch = 3..=4 speculative verify + verify_ckpts rollback must match sequential decode.
    for verify_batch in [3usize, 4usize] {
        let verify_seq: Vec<u32> = (0..verify_batch)
            .map(|i| ((nt as usize + i * 5) % vocab) as u32)
            .collect();
        let mut seq_ref = kv.new_sequence(&dev);
        let mut seq_ver = kv.new_sequence(&dev);
        let mut seq_chk = kv.new_sequence(&dev);
        gpu.forward_tokens_gpu(&short_prompt, &mut kv, &mut seq_ref, 0, &mut scratch, false)
            .unwrap();
        gpu.forward_tokens_gpu(&short_prompt, &mut kv, &mut seq_ver, 0, &mut scratch, false)
            .unwrap();
        gpu.forward_tokens_gpu(&short_prompt, &mut kv, &mut seq_chk, 0, &mut scratch, false)
            .unwrap();

        let mut seq_toks = Vec::with_capacity(verify_batch);
        let mut seq_logits = Vec::with_capacity(verify_batch * vocab);
        for (i, &tok) in verify_seq.iter().enumerate() {
            gpu.forward_tokens_gpu(
                &[tok],
                &mut kv,
                &mut seq_ref,
                short_prompt.len() + i,
                &mut scratch,
                true,
            )
            .unwrap();
            let l = dev.read_f32(&scratch.logits).unwrap();
            seq_toks.push(argmax(&l) as u32);
            seq_logits.extend_from_slice(&l);
        }

        let mut ckpts: Vec<dubu_kv::RecurrentStateSnapshot> =
            (0..verify_batch - 1).map(|_| Default::default()).collect();
        let got_ver_toks = gpu
            .forward_verify_last_k_with_ckpts(
                &verify_seq,
                &mut kv,
                &mut seq_ver,
                short_prompt.len(),
                &mut scratch,
                Some(&mut ckpts),
            )
            .unwrap();
        let ver_logits = dev.read_f32(&scratch.verify_logits).unwrap();
        let mad_v: f32 = ver_logits[..verify_batch * vocab]
            .iter()
            .zip(seq_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            mad_v < 0.1,
            "qwen4 verify batch={verify_batch} logit mad={mad_v}"
        );
        assert_eq!(
            got_ver_toks, seq_toks,
            "qwen4 verify batch={verify_batch} argmax mismatch"
        );

        // Rollback after accepting 1 draft token (kept verify_seq[0..=1]) and decode bonus token 17.
        seq_ver.restore_recurrent_states(&dev, &ckpts[1]);
        kv.rollback(&mut seq_ver, short_prompt.len() + 2);
        gpu.forward_tokens_gpu(
            &[17u32],
            &mut kv,
            &mut seq_ver,
            short_prompt.len() + 2,
            &mut scratch,
            true,
        )
        .unwrap();
        let resumed_logits = dev.read_f32(&scratch.logits).unwrap();

        for (i, &tok) in [verify_seq[0], verify_seq[1], 17u32].iter().enumerate() {
            gpu.forward_tokens_gpu(
                &[tok],
                &mut kv,
                &mut seq_chk,
                short_prompt.len() + i,
                &mut scratch,
                true,
            )
            .unwrap();
        }
        let chk_logits = dev.read_f32(&scratch.logits).unwrap();
        let mad_r: f32 = resumed_logits
            .iter()
            .zip(chk_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            mad_r < 0.05 && argmax(&resumed_logits) == argmax(&chk_logits),
            "qwen4 verify rollback resume mismatch batch={verify_batch} mad={mad_r}"
        );
        kv.free_sequence(&mut seq_ref);
        kv.free_sequence(&mut seq_ver);
        kv.free_sequence(&mut seq_chk);
    }

    let _ = std::fs::remove_file(&shard_path);
}

#[test]
pub(super) fn qwen4_mixed_moe_and_ggml_raw_parity() {
    use dubu_core::DType;
    check_qwen4_mixed_moe(DType::Q5_K, DType::Q6_K, 2, "qwen4_mixed_moe");
}

#[test]
pub(super) fn flash_next_grouped_iq_moe_parity() {
    use dubu_core::DType;
    check_qwen4_mixed_moe(DType::IQ3_XXS, DType::IQ4_NL, 11, "flash_next_iq");
}

pub(super) fn check_qwen4_mixed_moe(
    gate_dt: dubu_core::DType,
    down_dt: dubu_core::DType,
    batch: usize,
    tag: &str,
) {
    use crate::arch::qwen4::{Qwen4FfnWeights, gpu_run_qwen4_ffn_into_scratch};
    use crate::arch::{PackedMoeProj, copy_slice, load_matrix, load_packed_moe_proj};
    use dubu_core::{cpu_matvec_f32, quantize_uprog24};

    let h = 256usize;
    let d_ff = 256usize;
    let n_exp = 4usize;
    let k_used = 2usize;

    let mut rng = Rng::new(0x51E4_0042u64);
    let mut wb = GgufBuilder::new();
    wb.add_str("general.architecture", "qwen4exp");
    wb.add_u32("qwen4exp.block_count", 1);
    wb.add_u32("qwen4exp.embedding_length", h as u32);
    wb.add_u32("qwen4exp.feed_forward_length", d_ff as u32);
    wb.add_u32("qwen4exp.expert_feed_forward_length", d_ff as u32);
    wb.add_u32("qwen4exp.expert_count", n_exp as u32);
    wb.add_u32("qwen4exp.expert_used_count", k_used as u32);
    wb.add_u32("qwen4exp.attention.head_count", 4);
    wb.add_u32("qwen4exp.attention.head_count_kv", 2);
    wb.add_u32("qwen4exp.attention.key_length", 64);

    wb.add_mat_q8("token_embd.weight", h, 32, &mut rng, 0.1);
    wb.add_mat("blk.0.ffn_gate_inp.weight", h, n_exp, &mut rng, 0.2);
    wb.add_3d_q8("blk.0.ffn_down_exps.weight", d_ff, h, n_exp, &mut rng, 0.05);
    let gate_f32 = make_raw_3d(
        gate_dt,
        n_exp,
        "blk.1.ffn_gate_exps.weight",
        d_ff,
        h,
        13,
        &mut wb,
    );
    let up_f32 = make_raw_3d(
        gate_dt,
        n_exp,
        "blk.1.ffn_up_exps.weight",
        d_ff,
        h,
        29,
        &mut wb,
    );
    let down_f32 = make_raw_3d(
        down_dt,
        n_exp,
        "blk.1.ffn_down_exps.weight",
        h,
        d_ff,
        41,
        &mut wb,
    );

    let (_guard, gguf) = wb.open(tag);
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let dev = gpu_device();
    let scratch = ExecutionScratch::new(&dev, &cfg, batch);

    let x_host = rng.vec(batch * h, 0.35);
    let x_gpu = dev.create_f32(&x_host);
    copy_slice(&dev, &x_gpu, &scratch.q4_cur, 0, 0, batch * h);

    let mut bytes_out = 0u64;
    let router = load_matrix(
        &dev,
        &gguf,
        "blk.0.ffn_gate_inp.weight",
        &LoadOptions::default(),
        &mut bytes_out,
    )
    .unwrap();

    // Case 1: U_PROG24 gate/up + Q8_0SoA down
    let gu_f32: Vec<f32> = rng.vec(n_exp * d_ff * h, 0.15);
    let uu_f32: Vec<f32> = rng.vec(n_exp * d_ff * h, 0.15);
    let pack_uprog = |src: &[f32]| -> PackedMoeProj {
        let mut phi = Vec::new();
        let mut plo = Vec::new();
        let mut psc = Vec::new();
        let mut padded = 0usize;
        for e in 0..n_exp {
            let rep = quantize_uprog24(&src[e * d_ff * h..(e + 1) * d_ff * h], d_ff, h).unwrap();
            padded = rep.padded_rows;
            phi.extend_from_slice(&rep.plane_hi);
            plo.extend_from_slice(&rep.plane_lo);
            psc.extend_from_slice(&rep.scales);
        }
        PackedMoeProj::UProg24 {
            plane_hi: dev.create_u32(&phi),
            plane_lo: dev.create_u32(&plo),
            scales: dev.create_u32(&psc),
            n_experts: n_exp,
            rows_per_expert: d_ff,
            cols: h,
            padded_rows: padded,
        }
    };
    let down_q8_proj = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_down",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    assert!(matches!(down_q8_proj, PackedMoeProj::Q8_0SoA { .. }));
    let down_q8_f32 = {
        let slices = crate::arch::cpu_load_3d_slices(&gguf, "blk.0.ffn_down_exps.weight").unwrap();
        slices.concat()
    };

    let ffn_uprog_q8 = Qwen4FfnWeights {
        router,
        gate_exps: pack_uprog(&gu_f32),
        up_exps: pack_uprog(&uu_f32),
        down_exps: down_q8_proj,
        shared: None,
        router_has_shared_gate: false,
    };
    gpu_run_qwen4_ffn_into_scratch(
        &dev,
        &cfg,
        &ffn_uprog_q8,
        batch,
        false,
        false,
        None,
        &scratch,
        0,
        None,
    );
    let top_idx = dev.read_u32(&scratch.q4_moe_top_idx).unwrap();
    let top_w = dev.read_f32(&scratch.q4_moe_top_w).unwrap();
    let got_mixed = dev.read_f32(&scratch.q4_block_out).unwrap();

    let cpu_moe_ref = |gf: &[f32], uf: &[f32], df: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; batch * h];
        for t in 0..batch {
            let xr = &x_host[t * h..(t + 1) * h];
            for s in 0..k_used {
                let w = top_w[t * k_used + s];
                if w == 0.0 {
                    continue;
                }
                let e = top_idx[t * k_used + s] as usize;
                let gv = cpu_matvec_f32(&gf[e * d_ff * h..(e + 1) * d_ff * h], xr, d_ff, h, 1);
                let uv = cpu_matvec_f32(&uf[e * d_ff * h..(e + 1) * d_ff * h], xr, d_ff, h, 1);
                let act: Vec<f32> = gv
                    .iter()
                    .zip(uv.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let dv = cpu_matvec_f32(&df[e * h * d_ff..(e + 1) * h * d_ff], &act, h, d_ff, 1);
                for r in 0..h {
                    out[t * h + r] += w * dv[r];
                }
            }
        }
        out
    };
    let ref_mixed = cpu_moe_ref(&gu_f32, &uu_f32, &down_q8_f32);
    let dot1: f32 = got_mixed[..batch * h]
        .iter()
        .zip(ref_mixed.iter())
        .map(|(a, b)| a * b)
        .sum();
    let n1: f32 = got_mixed[..batch * h]
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    let n2: f32 = ref_mixed.iter().map(|v| v * v).sum::<f32>().sqrt();
    let cos1 = dot1 / (n1 * n2).max(1e-6);
    assert!(cos1 > 0.96, "uprog24+q8_0_soa mixed MoE cos={cos1}");

    // Case 2: Mixed raw projections loaded directly from GGUF
    let ggml_gate = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_gate",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    let ggml_up = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_up",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    let ggml_down = load_packed_moe_proj(
        &dev,
        &gguf,
        "blk.1.ffn_down_exps.weight",
        "blk.1.ffn_down",
        n_exp,
        &mut bytes_out,
    )
    .unwrap();
    assert!(matches!(
        ggml_gate,
        PackedMoeProj::GgmlRaw {
            dtype,
            ..
        } if dtype == gate_dt
    ));
    assert!(matches!(
        ggml_down,
        PackedMoeProj::GgmlRaw {
            dtype,
            ..
        } if dtype == down_dt
    ));
    let router2 = load_matrix(
        &dev,
        &gguf,
        "blk.0.ffn_gate_inp.weight",
        &LoadOptions::default(),
        &mut bytes_out,
    )
    .unwrap();
    let ffn_ggml = Qwen4FfnWeights {
        router: router2,
        gate_exps: ggml_gate,
        up_exps: ggml_up,
        down_exps: ggml_down,
        shared: None,
        router_has_shared_gate: false,
    };
    gpu_run_qwen4_ffn_into_scratch(
        &dev, &cfg, &ffn_ggml, batch, false, false, None, &scratch, 0, None,
    );
    let got_ggml = dev.read_f32(&scratch.q4_block_out).unwrap();
    let ref_ggml = cpu_moe_ref(&gate_f32, &up_f32, &down_f32);
    let mad = got_ggml[..batch * h]
        .iter()
        .zip(ref_ggml.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        mad < 5e-2,
        "qwen4 ggml_raw {gate_dt:?}+{down_dt:?} MoE mad={mad}"
    );
}

#[test]
pub(super) fn synthetic_qwen4_batched_decode_and_multi_lora_parity() {
    use crate::lora::{
        LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext, LoraTargetPreset,
        generate_synthetic_lora_gguf,
    };

    let (guard, gguf) = build_synthetic_qwen4_hybrid_gguf("qwen4_batch_lora");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    assert!(gpu.supports_decode_batch());

    let kv_cfg = cfg.kv_cache_config(&dev.profile, 64, KvDType::F16).unwrap();
    let prompts: [Vec<u32>; 4] = [
        vec![1, 2, 3],
        vec![4, 5, 6, 7, 8],
        vec![9, 10],
        vec![11, 12, 13, 14, 15, 16, 17],
    ];
    let step1 = [18u32, 19, 20, 21];
    let step2 = [22u32, 23, 1, 2];
    let vocab = cfg.vocab_size;

    // 1. Base B=4 batched decode parity across 2 steps vs 4 independent B=1 decodes.
    let mut base_ref_s1 = Vec::new();
    let mut base_ref_s2 = Vec::new();
    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        for b in 0..4 {
            let mut seq = kv.new_sequence(&dev);
            gpu.forward_logits_gpu(&prompts[b], &mut kv, &mut seq, 0, &mut scratch)
                .unwrap();
            gpu.forward_logits_gpu(
                &[step1[b]],
                &mut kv,
                &mut seq,
                prompts[b].len(),
                &mut scratch,
            )
            .unwrap();
            base_ref_s1.push(gpu.read_logits(&scratch).unwrap()[..vocab].to_vec());
            gpu.forward_logits_gpu(
                &[step2[b]],
                &mut kv,
                &mut seq,
                prompts[b].len() + 1,
                &mut scratch,
            )
            .unwrap();
            base_ref_s2.push(gpu.read_logits(&scratch).unwrap()[..vocab].to_vec());
        }
    }

    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        let mut s0 = kv.new_sequence(&dev);
        let mut s1 = kv.new_sequence(&dev);
        let mut s2 = kv.new_sequence(&dev);
        let mut s3 = kv.new_sequence(&dev);
        {
            let seqs_mut = [&mut s0, &mut s1, &mut s2, &mut s3];
            for (b, seq) in seqs_mut.into_iter().enumerate() {
                gpu.forward_logits_gpu(&prompts[b], &mut kv, seq, 0, &mut scratch)
                    .unwrap();
            }
        }

        let mut seqs_ref = [&mut s0, &mut s1, &mut s2, &mut s3];
        gpu.forward_decode_batch_logits_gpu_with_lora(
            &step1,
            &mut kv,
            &mut seqs_ref,
            &mut scratch,
            None,
        )
        .unwrap();
        let got_s1 = gpu.read_batch_logits(&scratch, 4).unwrap();
        let argmax_s1 = gpu.argmax_batch_logits(&scratch, 4).unwrap();
        for b in 0..4 {
            let row = &got_s1[b * vocab..(b + 1) * vocab];
            assert_logits_close(
                &format!("qwen4_b4_base_s1_slot{b}"),
                row,
                &base_ref_s1[b],
                1e-3,
            );
            assert_eq!(argmax_s1[b] as usize, argmax(&base_ref_s1[b]));
        }

        gpu.forward_decode_batch_logits_gpu_with_lora(
            &step2,
            &mut kv,
            &mut seqs_ref,
            &mut scratch,
            None,
        )
        .unwrap();
        let got_s2 = gpu.read_batch_logits(&scratch, 4).unwrap();
        let argmax_s2 = gpu.argmax_batch_logits(&scratch, 4).unwrap();
        for b in 0..4 {
            let row = &got_s2[b * vocab..(b + 1) * vocab];
            assert_logits_close(
                &format!("qwen4_b4_base_s2_slot{b}"),
                row,
                &base_ref_s2[b],
                1e-3,
            );
            assert_eq!(argmax_s2[b] as usize, argmax(&base_ref_s2[b]));
        }
    }

    // 2. Heterogeneous MultiLoraBgmv parity across B=4 mixed lengths & adapters.
    let pid = std::process::id();
    let lora_a_path = std::env::temp_dir().join(format!("uma_qwen4_batch_lora_a_{pid}.gguf"));
    let lora_b_path = std::env::temp_dir().join(format!("uma_qwen4_batch_lora_b_{pid}.gguf"));
    generate_synthetic_lora_gguf(
        Some(&guard.0),
        Some(&gpu.config),
        &lora_a_path,
        4,
        8.0,
        LoraDtype::Bf16,
        LoraTargetPreset::AttnDnShared,
        0.25,
        11,
        None,
    )
    .unwrap();
    generate_synthetic_lora_gguf(
        Some(&guard.0),
        Some(&gpu.config),
        &lora_b_path,
        4,
        8.0,
        LoraDtype::Bf16,
        LoraTargetPreset::Attn,
        0.25,
        22,
        None,
    )
    .unwrap();

    let adapter_a = LoraAdapter::from_gguf(
        &dev,
        &lora_a_path,
        "a".into(),
        1.0,
        LoraExecMode::FusedWave32,
        Some(LoraDtype::Bf16),
    )
    .unwrap();
    let adapter_b = LoraAdapter::from_gguf(
        &dev,
        &lora_b_path,
        "b".into(),
        1.0,
        LoraExecMode::FusedWave32,
        Some(LoraDtype::Bf16),
    )
    .unwrap();
    let mut reg = LoraRegistry::new();
    reg.insert(&dev, adapter_a).unwrap();
    reg.insert(&dev, adapter_b).unwrap();

    let slot_names: [Option<String>; 4] =
        [None, Some("a".into()), Some("b".into()), Some("a".into())];
    let mut lora_ref = Vec::new();
    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        for b in 0..4 {
            let mut seq = kv.new_sequence(&dev);
            let ctx = slot_names[b]
                .as_deref()
                .and_then(|n| reg.get(n))
                .map(LoraRuntimeContext::Single);
            gpu.forward_tokens_gpu_with_lora(
                &prompts[b],
                &mut kv,
                &mut seq,
                0,
                &mut scratch,
                true,
                ctx,
            )
            .unwrap();
            gpu.forward_tokens_gpu_with_lora(
                &[step1[b]],
                &mut kv,
                &mut seq,
                prompts[b].len(),
                &mut scratch,
                true,
                ctx,
            )
            .unwrap();
            lora_ref.push(gpu.read_logits(&scratch).unwrap()[..vocab].to_vec());
        }
    }

    let delta_vs_base: f32 = lora_ref[1]
        .iter()
        .zip(base_ref_s1[1].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        delta_vs_base > 1e-3,
        "expected synthetic LoRA to measurably alter logits, got max_diff={delta_vs_base}"
    );

    {
        let mut kv = PagedKvCache::new(&dev, kv_cfg).unwrap();
        let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);
        let mut s0 = kv.new_sequence(&dev);
        let mut s1 = kv.new_sequence(&dev);
        let mut s2 = kv.new_sequence(&dev);
        let mut s3 = kv.new_sequence(&dev);
        {
            let seqs_mut = [&mut s0, &mut s1, &mut s2, &mut s3];
            for (b, seq) in seqs_mut.into_iter().enumerate() {
                let ctx = slot_names[b]
                    .as_deref()
                    .and_then(|n| reg.get(n))
                    .map(LoraRuntimeContext::Single);
                gpu.forward_tokens_gpu_with_lora(
                    &prompts[b],
                    &mut kv,
                    seq,
                    0,
                    &mut scratch,
                    true,
                    ctx,
                )
                .unwrap();
            }
        }
        let mut seqs_ref = [&mut s0, &mut s1, &mut s2, &mut s3];
        let ctx = LoraRuntimeContext::BatchBgmv {
            registry: &reg,
            slot_adapters: &slot_names,
        };
        gpu.forward_decode_batch_logits_gpu_with_lora(
            &step1,
            &mut kv,
            &mut seqs_ref,
            &mut scratch,
            Some(ctx),
        )
        .unwrap();
        let got = gpu.read_batch_logits(&scratch, 4).unwrap();
        for b in 0..4 {
            let row = &got[b * vocab..(b + 1) * vocab];
            assert_logits_close(&format!("qwen4_b4_bgmv_slot{b}"), row, &lora_ref[b], 1e-3);
        }
    }

    let _ = std::fs::remove_file(lora_a_path);
    let _ = std::fs::remove_file(lora_b_path);
}
