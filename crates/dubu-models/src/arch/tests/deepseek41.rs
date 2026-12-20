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

pub(super) fn build_synthetic_deepseek41_gguf(
    engram_layer: usize,
    engram_tensor_name: &str,
    tag: &str,
) -> (TempGguf, GgufFile) {
    let mut rng = Rng::new(4003);
    let h = 16usize;
    let vocab = 24usize;
    let n_layers = 2usize;
    let hc = 2usize;
    let nh = 2usize;
    let hd = 24usize; // 16 nope + 8 rope
    let rot_dim = 8usize;
    let q_rank = 12usize;
    let ng = 2usize;
    let o_rank = 6usize;
    let idim = 8usize;
    let n_ih = 2usize;
    let n_experts = 4usize;
    let e_inter = 8usize;
    let s_inter = 8usize;
    let p_heads = 2usize;
    let p_dim = 8usize;
    let p_vocab = 16usize;

    let mut w = GgufBuilder::new();
    w.add_str("general.architecture", "deepseek41");
    w.add_u32("deepseek41.block_count", n_layers as u32);
    w.add_u32("deepseek41.embedding_length", h as u32);
    w.add_u32("deepseek41.feed_forward_length", e_inter as u32);
    w.add_u32("deepseek41.expert_feed_forward_length", e_inter as u32);
    w.add_u32(
        "deepseek41.expert_shared_feed_forward_length",
        s_inter as u32,
    );
    w.add_u32("deepseek41.expert_count", n_experts as u32);
    w.add_u32("deepseek41.expert_used_count", 2);
    w.add_u32("deepseek41.attention.head_count", nh as u32);
    w.add_u32("deepseek41.attention.head_count_kv", 1);
    w.add_u32("deepseek41.attention.key_length", hd as u32);
    w.add_u32("deepseek41.attention.kv_lora_rank", hd as u32);
    w.add_u32("deepseek41.attention.q_lora_rank", q_rank as u32);
    w.add_u32("deepseek41.attention.o_groups", ng as u32);
    w.add_u32("deepseek41.attention.o_group_rank", o_rank as u32);
    w.add_u32("deepseek41.attention.sliding_window", 4);
    w.add_u32("deepseek41.rope.dimension_count", rot_dim as u32);
    w.add_f32("deepseek41.rope.freq_base", 10_000.0);
    w.add_f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("deepseek41.dsv4.hc_mult", hc as u32);
    w.add_u32("deepseek41.dsv4.hc_sinkhorn_iters", 4);
    w.add_u32("deepseek41.attention.indexer.head_count", n_ih as u32);
    w.add_u32("deepseek41.attention.indexer.key_length", idim as u32);
    w.add_u32("deepseek41.attention.indexer.top_k", 2);
    w.add_u32_array("deepseek41.attention.indexer.kpool", &[2]);
    w.add_i32_array("deepseek41.attention.kv_source_layers", &[-1, 0]);
    w.add_i32_array("deepseek41.attention.indexer.source_layers", &[-1, 0]);
    w.add_u32_array("deepseek41.ple.layers", &[engram_layer as u32]);
    w.add_i32_array(
        "deepseek41.engram.token_map",
        &(0..vocab as i32).collect::<Vec<_>>(),
    );
    w.add_u32("deepseek41.ple.ngram_size", 2);
    w.add_u32("deepseek41.ple.n_heads", p_heads as u32);
    w.add_u32("deepseek41.ple.heads_per_ngram", p_heads as u32);
    w.add_u64_array("deepseek41.ple.layer_multipliers", &[131, 257]);
    w.add_u64_array("deepseek41.ple.head_vocab_sizes", &[8, 8]);
    w.add_u64_array("deepseek41.ple.head_offsets", &[0, 8]);
    w.add_u32("deepseek41.ple.eos_token_id", 0);
    w.add_u32("deepseek41.ple.conv_kernel", 2);

    w.add_mat("token_embd.weight", h, vocab, &mut rng, 0.25);
    w.add_mat("output.weight", h, vocab, &mut rng, 0.25);
    w.add_vec("output_norm.weight", &rng.norm_vec(h));
    w.add_mat(engram_tensor_name, p_dim, p_vocab, &mut rng, 0.2);

    let mhc_out = (2 + hc) * hc;
    for l in 0..n_layers {
        for pfx in [format!("blk.{l}.hc_attn"), format!("blk.{l}.hc_ffn")] {
            w.add_mat(&format!("{pfx}_fn.weight"), hc * h, mhc_out, &mut rng, 0.15);
            w.add_vec(&format!("{pfx}_base.weight"), &rng.vec(mhc_out, 0.15));
            w.add_vec(&format!("{pfx}_scale.weight"), &[0.2, 0.2, 0.2]);
        }
        w.add_vec(&format!("blk.{l}.attn_norm.weight"), &rng.norm_vec(h));
        w.add_vec(&format!("blk.{l}.attn_sinks.weight"), &rng.vec(nh, 0.1));
        w.add_mat(
            &format!("blk.{l}.attn_q_a.weight"),
            h,
            q_rank,
            &mut rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.attn_q_a_norm.weight"),
            &rng.norm_vec(q_rank),
        );
        w.add_mat(
            &format!("blk.{l}.attn_q_b.weight"),
            q_rank,
            nh * hd,
            &mut rng,
            0.2,
        );
        w.add_mat(&format!("blk.{l}.attn_kv.weight"), h, hd, &mut rng, 0.2);
        w.add_vec(&format!("blk.{l}.attn_kv_norm.weight"), &rng.norm_vec(hd));
        w.add_3d(
            &format!("blk.{l}.attn_out_a.weight"),
            (nh / ng) * hd,
            o_rank,
            ng,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.attn_out_b.weight"),
            ng * o_rank,
            h,
            &mut rng,
            0.2,
        );

        if l == 0 {
            w.add_mat("blk.0.attn_comp_wkv.weight", h, hd, &mut rng, 0.2);
            w.add_vec("blk.0.attn_comp_norm.weight", &rng.norm_vec(hd));
            w.add_mat("blk.0.attn_comp_wgate.weight", h, 4, &mut rng, 0.2);
            w.add_mat("blk.0.indexer_attn_k.weight", hd, idim, &mut rng, 0.2);
            w.add_vec("blk.0.indexer_k_norm.weight", &rng.norm_vec(idim));
        }
        if l == engram_layer {
            w.add_mat(
                &format!("blk.{l}.engram_kv.weight"),
                p_heads * p_dim,
                (hc + 1) * h,
                &mut rng,
                0.15,
            );
            w.add_vec(
                &format!("blk.{l}.engram_gate.weight"),
                &rng.norm_vec(hc * h),
            );
        }
        w.add_mat(
            &format!("blk.{l}.indexer_attn_q_b.weight"),
            q_rank,
            n_ih * idim,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.indexer_proj.weight"),
            h,
            n_ih,
            &mut rng,
            0.2,
        );

        w.add_vec(&format!("blk.{l}.ffn_norm.weight"), &rng.norm_vec(h));
        w.add_mat(
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
            &mut rng,
            0.2,
        );
        w.add_vec(
            &format!("blk.{l}.exp_probs_b.bias"),
            &rng.vec(n_experts, 0.1),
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
        w.add_mat(
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_up_shexp.weight"),
            h,
            s_inter,
            &mut rng,
            0.2,
        );
        w.add_mat(
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
            &mut rng,
            0.2,
        );
    }

    w.open(tag)
}

#[test]
pub(super) fn synthetic_deepseek41_mhc_csa2_mla_engram_moe_parity() {
    let (_guard, gguf) =
        build_synthetic_deepseek41_gguf(0, "per_layer_tok_embd.weight", "deepseek41");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    assert_eq!(cfg.arch, ModelArch::DeepSeekV41);

    let cpu = CpuDeepSeekV41Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();
    let gpu = TransformerModel::from_gguf(dev.clone(), &gguf, &LoadOptions::default()).unwrap();
    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    // Prefill 4 tokens so CSA2 compression produces 2 compressed blocks, then decode step.
    let prompt = [1u32, 3, 5, 2];
    gpu.forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("deepseek41 prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    gpu.forward_logits_gpu(&[6u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = gpu.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_dec = cpu.forward(&[1, 3, 5, 2, 6]);
    assert_logits_close("deepseek41 decode", &gpu_dec, &cpu_dec, 5e-2);
}

#[test]
pub(super) fn synthetic_deepseek41_engram_ssd_offload_and_prefetch_parity() {
    use dubu_core::{SsdOffloadConfig, SsdOffloadMode};

    let (_guard, gguf) =
        build_synthetic_deepseek41_gguf(1, "per_layer_token_embd.weight", "deepseek41_ssd");
    let cfg = ModelConfig::from_gguf(&gguf).unwrap();
    let cpu = CpuDeepSeekV41Model::from_gguf(&gguf, cfg.clone()).unwrap();
    let dev = gpu_device();

    let resident = TransformerModel::from_gguf(
        dev.clone(),
        &gguf,
        &LoadOptions {
            ssd_offload: SsdOffloadConfig {
                mode: SsdOffloadMode::Resident,
                ..SsdOffloadConfig::default()
            },
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let offloaded = TransformerModel::from_gguf(
        dev.clone(),
        &gguf,
        &LoadOptions {
            ssd_offload: SsdOffloadConfig {
                mode: SsdOffloadMode::ForceSsd,
                dram_cache_bytes: 128, // 4 slots x 32 B -> forces evictions across 16 rows
                io_threads: 2,
                ..SsdOffloadConfig::default()
            },
            ..LoadOptions::default()
        },
    )
    .unwrap();

    assert!(offloaded.weights.total_gpu_bytes < resident.weights.total_gpu_bytes);
    assert!(offloaded.weights.ssd_offload_bytes() > 0);
    assert!(offloaded.weights.host_resident_bytes() < offloaded.weights.ssd_offload_bytes());

    let kv_cfg = cfg
        .kv_cache_config(&dev.profile, 128, KvDType::F16)
        .unwrap();
    let mut kv = PagedKvCache::new(&dev, kv_cfg.clone()).unwrap();
    let mut seq = kv.new_sequence(&dev);
    let mut scratch = ExecutionScratch::new(&dev, &cfg, 8);

    let prompt = [1u32, 3, 5, 2];
    offloaded
        .forward_logits_gpu(&prompt, &mut kv, &mut seq, 0, &mut scratch)
        .unwrap();
    let gpu_prefill = offloaded.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_prefill = cpu.forward(&prompt);
    assert_logits_close("deepseek41 ssd prefill", &gpu_prefill, &cpu_prefill, 5e-2);

    offloaded
        .forward_logits_gpu(&[6u32], &mut kv, &mut seq, prompt.len(), &mut scratch)
        .unwrap();
    let gpu_dec = offloaded.read_logits(&scratch).unwrap()[..cfg.vocab_size].to_vec();
    let cpu_dec = cpu.forward(&[1, 3, 5, 2, 6]);
    assert_logits_close("deepseek41 ssd decode", &gpu_dec, &cpu_dec, 5e-2);

    let st = offloaded.weights.ssd_offload_stats().unwrap();
    assert!(st.ssd_reads > 0);
    assert!(st.prefetch_calls >= 2);
}
