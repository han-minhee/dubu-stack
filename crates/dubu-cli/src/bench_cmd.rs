use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use dubu_core::{
    DType, HardwareCalibration, NpuCapability, StackConfig, quantize_q4_k_row, quantize_q8_0_row,
    repack_q4_k, repack_q8_0,
};
use dubu_dist::DistConfig;
use dubu_engine::{Engine, EngineConfig, GenerateParams};
use dubu_kernels::{
    UmaDevice, activation, attention, deltanet, gemm, gemv, hyperconn, indexer, norm, shortconv,
    uma_quant_kernels,
};
use dubu_kv::KvDType;
use dubu_models::LoadOptions;

use crate::{cmd_info, npu_bench, quant_lab, run_if_worker_rank};

#[allow(clippy::too_many_arguments)]
pub fn cmd_bench(
    dev: UmaDevice,
    model: Option<PathBuf>,
    synthetic: bool,
    run_npu: bool,
    save_calibration: bool,
    quant_lab: bool,
    profile: bool,
    repack_soa: bool,
    iters: usize,
    stack: &StackConfig,
    npu_probe: &NpuCapability,
    kv_dtype: KvDType,
    batch_decode: usize,
    prompt_len: Option<usize>,
    gen_len: Option<usize>,
    speculative_ngram: bool,
    speculative_mtp: bool,
    speculative_self_draft: bool,
    speculative_k: usize,
    moe_spec_expert_budget: Option<usize>,
    dist_cfg: DistConfig,
    loras: Vec<dubu_engine::LoraLoadSpec>,
) -> Result<()> {
    cmd_info(&dev, Some(stack), Some(npu_probe))?;
    println!();
    if run_npu {
        npu_bench::run_npu_bench(&dev, stack, npu_probe, save_calibration, iters)?;
        if !synthetic && !quant_lab && model.is_none() {
            return Ok(());
        }
        println!();
    }
    if quant_lab {
        quant_lab::run_quant_lab(&dev, iters)?;
        if !synthetic && model.is_none() {
            return Ok(());
        }
    }
    if synthetic || (model.is_none() && !quant_lab && !run_npu) {
        let (read_gbs, copy_gbs) = run_synthetic_bench(&dev, iters)?;
        if save_calibration {
            let cal = HardwareCalibration {
                schema_version: HardwareCalibration::CURRENT_SCHEMA_VERSION,
                fingerprint: dev.fingerprint.clone(),
                adapter_name: dev.profile.name.clone(),
                measured_stream_read_gbs: read_gbs,
                measured_stream_copy_gbs: copy_gbs,
                dense_gemv_max_batch: Some(dev.profile.dense_gemv_max_batch),
                q4k_ksplit: Some(dev.profile.q4k_ksplit),
                kv_row_pad_bytes: Some(dev.profile.kv_row_pad_bytes),
            };
            let path = cal.save_cached()?;
            println!("Saved hardware calibration to {}", path.display());
        }
    }
    if let Some(model_path) = model {
        println!(
            "\n=== End-to-End GGUF Benchmark ({}) ===",
            model_path.display()
        );
        let is_amd_uma = dev.profile.is_high_throughput_gpu();
        let t_load = Instant::now();
        let engine = Engine::load_dist(
            dev,
            &model_path,
            EngineConfig {
                load_options: LoadOptions {
                    repack_soa,
                    use_cache: true,
                    ssd_offload: stack.ssd.clone(),
                    ..LoadOptions::default()
                },
                max_context_len: stack.engine.default_context_len,
                kv_dtype,
                max_batch: stack.engine.default_max_batch,
                loras,
                npu_offload: stack.npu.clone(),
                reserve_ram_fraction: stack.engine.reserve_ram_fraction,
                moe_spec_expert_budget,
            },
            &dist_cfg,
        )?;
        if run_if_worker_rank(&engine, &dist_cfg)? {
            return Ok(());
        }
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let gib = 1024.0 * 1024.0 * 1024.0;
        println!(
            "load: {load_ms:.1} ms | GPU resident: {:.2} MiB | host PLE: {:.2} MiB | SSD offload: {:.2} GiB | KV: {:.2} MiB | scratch: {:.2} MiB | UMA: {:.2}/{:.2} GiB | arch: {:?}",
            engine.model.weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.host_weights_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.ssd_offload_bytes as f64 / gib,
            engine.budget.kv_cache_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.scratch_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.allocated_bytes() as f64 / gib,
            engine.budget.allocatable_bytes() as f64 / gib,
            engine.model.config.arch
        );

        let custom_case;
        let cases: &[(usize, usize)] = if prompt_len.is_some() || gen_len.is_some() {
            custom_case = [(prompt_len.unwrap_or(512), gen_len.unwrap_or(64))];
            &custom_case
        } else if is_amd_uma {
            &[(64, 32), (128, 64), (512, 64)]
        } else {
            &[(64, 32), (128, 64)]
        };

        let vocab = engine.tokenizer.vocab_size().max(1);
        // Warmup shader pipelines & allocator across the target prefill regime (e.g. 128/192+ WMMA tiles).
        let warmup_gen = if speculative_mtp || speculative_ngram || speculative_self_draft {
            speculative_k.max(2) + 4
        } else {
            2
        };
        let target_pp = cases.iter().map(|&(pp, _)| pp).max().unwrap_or(64);
        let warmup_max_ctx = engine
            .max_context_len()
            .saturating_sub(warmup_gen + 1)
            .max(1);
        let warmup_len = if is_amd_uma {
            target_pp.clamp(64, 512)
        } else {
            target_pp.clamp(1, 16)
        }
        .min(warmup_max_ctx);
        let warmup_ids: Vec<u32> = (0..warmup_len)
            .map(|i| ((i * 5 + 3) % vocab) as u32)
            .collect();
        let _ = engine.generate_tokens_isolated(
            &warmup_ids,
            &GenerateParams {
                max_tokens: warmup_gen,
                temperature: 0.0,
                stop_tokens: vec![],
                speculative_ngram,
                speculative_mtp,
                speculative_self_draft,
                speculative_draft_k: speculative_k,
                moe_spec_expert_budget,
                ..GenerateParams::default()
            },
            None,
        )?;
        for (idx, &(pp, tg)) in cases.iter().enumerate() {
            // Use disjoint prompt sequences so longer runs do not reuse earlier prefix KV blocks.
            let prompt_ids: Vec<u32> = (0..pp)
                .map(|i| ((i * (7 + idx * 4) + idx * 1009 + 1) % vocab) as u32)
                .collect();
            let params = GenerateParams {
                max_tokens: tg,
                temperature: 0.0,
                stop_tokens: vec![],
                speculative_ngram,
                speculative_mtp,
                speculative_self_draft,
                speculative_draft_k: speculative_k,
                moe_spec_expert_budget,
                ..GenerateParams::default()
            };
            let (_out, stats) = engine.generate_tokens_isolated(&prompt_ids, &params, None)?;
            println!(
                "pp{pp}: {:.2} tok/s (TTFT {:.1} ms) | tg{tg}: {:.2} tok/s | eff BW: {:.2} GB/s ({:.1}% peak) | launches: {} | comm: {:.1} ms ({} AR)",
                stats.prefill_tok_s,
                stats.ttft_ms,
                stats.decode_tok_s,
                stats.effective_bandwidth_gbs,
                stats.peak_bandwidth_pct,
                stats.kernel_launches,
                stats.comm_ms,
                stats.allreduce_calls,
            );
            if let Some(ref npu_st) = stats.npu
                && (npu_st.gemm_ops_offloaded > 0
                    || npu_st.draft_steps > 0
                    || npu_st.fallback_count > 0)
            {
                println!(
                    "  npu: backend={} mode={} gemm_ops={} concurrent={} shared_exp={} npu_prefill={:.1} ms fallbacks={}",
                    npu_st.backend,
                    npu_st.mode.as_str(),
                    npu_st.gemm_ops_offloaded,
                    npu_st.concurrent_branch_ops,
                    npu_st.shared_expert_ops,
                    npu_st.prefill_ms,
                    npu_st.fallback_count,
                );
            }
            if stats.draft_proposed_tokens > 0 {
                println!(
                    "  speculative: accepted {}/{} draft tokens ({:.1}% accept)",
                    stats.draft_accepted_tokens,
                    stats.draft_proposed_tokens,
                    (stats.draft_accepted_tokens as f64 / stats.draft_proposed_tokens as f64)
                        * 100.0,
                );
            }
        }

        if batch_decode > 1 {
            let b_slots = batch_decode.min(dubu_models::MAX_SPEC_VERIFY_K);
            let b_prompts: Vec<Vec<u32>> = (0..b_slots)
                .map(|slot| {
                    (0..64 + slot * 7)
                        .map(|i| ((i * 11 + slot * 97 + 5) % vocab) as u32)
                        .collect()
                })
                .collect();
            let (_outs, bst) = engine.generate_batch_greedy(&b_prompts, 32)?;
            println!(
                "batch-decode B={}: {} total decode tok | agg_decode: {:.2} tok/s ({:.2} tok/s/slot) | agg_eff BW: {:.2} GB/s | prefill: {:.2} tok/s",
                bst.slots,
                bst.total_decode_tokens,
                bst.aggregate_decode_tok_s,
                bst.per_slot_decode_tok_s,
                bst.effective_bandwidth_gbs,
                bst.prefill_tok_s,
            );
        }

        if profile {
            if engine.model.config.arch == dubu_models::ModelArch::MiniMaxM3 {
                let print_m3_profile = |title: &str, p: dubu_models::MiniMaxM3DecodeProfile| {
                    println!("\n--- {title} ---");
                    let pct = |v: f64| 100.0 * v / p.total_ms.max(1e-6);
                    println!(
                        "  Embed / PP recv  : {:7.2} ms ({:5.1}%)",
                        p.embed_ms,
                        pct(p.embed_ms)
                    );
                    println!(
                        "  Attn norm + QKV  : {:7.2} ms ({:5.1}%)",
                        p.attn_norm_qkv_ms,
                        pct(p.attn_norm_qkv_ms)
                    );
                    println!(
                        "  RoPE + KV Q4     : {:7.2} ms ({:5.1}%)",
                        p.rope_kv_write_ms,
                        pct(p.rope_kv_write_ms)
                    );
                    println!(
                        "  MSA Indexer      : {:7.2} ms ({:5.1}%)",
                        p.indexer_ms,
                        pct(p.indexer_ms)
                    );
                    println!(
                        "  FlashAttention   : {:7.2} ms ({:5.1}%)",
                        p.attn_ms,
                        pct(p.attn_ms)
                    );
                    println!(
                        "  O proj           : {:7.2} ms ({:5.1}%)",
                        p.o_proj_ms,
                        pct(p.o_proj_ms)
                    );
                    println!(
                        "  RDMA AllRed Attn : {:7.2} ms ({:5.1}%)",
                        p.comm_attn_ms,
                        pct(p.comm_attn_ms)
                    );
                    println!(
                        "  FFN norm + FWHT  : {:7.2} ms ({:5.1}%)",
                        p.ffn_norm_ms,
                        pct(p.ffn_norm_ms)
                    );
                    println!(
                        "  Dense / Shared   : {:7.2} ms ({:5.1}%)",
                        p.shared_ffn_ms,
                        pct(p.shared_ffn_ms)
                    );
                    println!(
                        "  MoE router+topK  : {:7.2} ms ({:5.1}%)",
                        p.moe_router_ms,
                        pct(p.moe_router_ms)
                    );
                    println!(
                        "  MoE experts      : {:7.2} ms ({:5.1}%)",
                        p.moe_experts_ms,
                        pct(p.moe_experts_ms)
                    );
                    println!(
                        "  RDMA AllRed FFN  : {:7.2} ms ({:5.1}%)",
                        p.comm_ffn_ms,
                        pct(p.comm_ffn_ms)
                    );
                    println!(
                        "  LM head [V={}] : {:7.2} ms ({:5.1}%)",
                        engine.model.config.vocab_size,
                        p.lm_head_ms,
                        pct(p.lm_head_ms)
                    );
                    println!(
                        "  Synced total     : {:7.2} ms ({} kernel launches, {:.2} MiB comm)",
                        p.total_ms,
                        p.kernel_launches,
                        p.comm_bytes as f64 / (1024.0 * 1024.0)
                    );
                };
                if let Some(p) = engine.profile_minimax_m3_decode()? {
                    print_m3_profile("Synced Decode Operator Profile (1 tok)", p);
                }
                if let Some(p) = engine.profile_minimax_m3_prefill(64)? {
                    print_m3_profile("Synced Prefill Operator Profile (64 tok)", p);
                }
                if is_amd_uma && let Some(p) = engine.profile_minimax_m3_prefill(512)? {
                    print_m3_profile("Synced Prefill Operator Profile (512 tok)", p);
                }
            } else if engine.model.config.arch == dubu_models::ModelArch::Qwen4 {
                let print_q4_profile = |title: &str, p: dubu_models::Qwen4DecodeProfile| {
                    println!("\n--- {title} ---");
                    println!(
                        "  Embed            : {:7.2} ms ({:5.1}%)",
                        p.embed_ms,
                        100.0 * p.embed_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  PLE              : {:7.2} ms ({:5.1}%)",
                        p.ple_ms,
                        100.0 * p.ple_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  HC mix/inject    : {:7.2} ms ({:5.1}%)",
                        p.hc_ms,
                        100.0 * p.hc_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  DeltaNet         : {:7.2} ms ({:5.1}%)",
                        p.deltanet_ms,
                        100.0 * p.deltanet_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  QSA              : {:7.2} ms ({:5.1}%)",
                        p.qsa_ms,
                        100.0 * p.qsa_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  MoE router       : {:7.2} ms ({:5.1}%)",
                        p.moe_router_ms,
                        100.0 * p.moe_router_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  MoE shared       : {:7.2} ms ({:5.1}%)",
                        p.moe_shared_ms,
                        100.0 * p.moe_shared_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  MoE experts      : {:7.2} ms ({:5.1}%)",
                        p.moe_experts_ms,
                        100.0 * p.moe_experts_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  LM head [V={}] : {:7.2} ms ({:5.1}%)",
                        engine.model.config.vocab_size,
                        p.lm_head_ms,
                        100.0 * p.lm_head_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  Synced total     : {:7.2} ms ({} kernel launches)",
                        p.total_ms, p.kernel_launches
                    );
                };
                if let Some(p) = engine.profile_qwen4_decode()? {
                    print_q4_profile("Synced Decode Operator Profile (1 tok)", p);
                }
                if let Some(p) = engine.profile_qwen4_prefill(64)? {
                    print_q4_profile("Synced Prefill Operator Profile (64 tok)", p);
                }
                if is_amd_uma && let Some(p) = engine.profile_qwen4_prefill(512)? {
                    print_q4_profile("Synced Prefill Operator Profile (512 tok)", p);
                }
            } else if engine.model.config.arch == dubu_models::ModelArch::Hy4Flash {
                let print_hy4_profile = |title: &str, p: dubu_models::Hy4FlashDecodeProfile| {
                    println!("\n--- {title} ---");
                    let t = p.total_ms.max(1e-6);
                    println!(
                        "  Engram           : {:7.2} ms ({:5.1}%)",
                        p.engram_ms,
                        100.0 * p.engram_ms / t
                    );
                    println!(
                        "  HC mix/pre/post  : {:7.2} ms ({:5.1}%)",
                        p.hc_ms,
                        100.0 * p.hc_ms / t
                    );
                    println!(
                        "  MLA Q/KV proj    : {:7.2} ms ({:5.1}%)",
                        p.mla_proj_ms,
                        100.0 * p.mla_proj_ms / t
                    );
                    println!(
                        "  RoPE + KV write  : {:7.2} ms ({:5.1}%)",
                        p.rope_kv_ms,
                        100.0 * p.rope_kv_ms / t
                    );
                    println!(
                        "  Indexer (kpool)  : {:7.2} ms ({:5.1}%)",
                        p.indexer_ms,
                        100.0 * p.indexer_ms / t
                    );
                    println!(
                        "  FlashMLA attn    : {:7.2} ms ({:5.1}%)",
                        p.attn_ms,
                        100.0 * p.attn_ms / t
                    );
                    println!(
                        "  MLA O/gate/V_b   : {:7.2} ms ({:5.1}%)",
                        p.attn_out_ms,
                        100.0 * p.attn_out_ms / t
                    );
                    println!(
                        "  MoE router       : {:7.2} ms ({:5.1}%)",
                        p.moe_router_ms,
                        100.0 * p.moe_router_ms / t
                    );
                    println!(
                        "  MoE latent proj  : {:7.2} ms ({:5.1}%)",
                        p.moe_latent_ms,
                        100.0 * p.moe_latent_ms / t
                    );
                    println!(
                        "  MoE experts      : {:7.2} ms ({:5.1}%)",
                        p.moe_experts_ms,
                        100.0 * p.moe_experts_ms / t
                    );
                    println!(
                        "  MoE shared       : {:7.2} ms ({:5.1}%)",
                        p.moe_shared_ms,
                        100.0 * p.moe_shared_ms / t
                    );
                    println!(
                        "  FFN dense+shared : {:7.2} ms ({:5.1}%)",
                        p.ffn_ms,
                        100.0 * p.ffn_ms / t
                    );
                    println!(
                        "  TP AllReduce     : {:7.2} ms ({:5.1}%)",
                        p.comm_ms,
                        100.0 * p.comm_ms / t
                    );
                    println!(
                        "  LM head [V={}] : {:7.2} ms ({:5.1}%)",
                        engine.model.config.vocab_size,
                        p.lm_head_ms,
                        100.0 * p.lm_head_ms / t
                    );
                    println!(
                        "  Synced total     : {:7.2} ms ({} kernel launches)",
                        p.total_ms, p.launches
                    );
                };
                if let Some(p) = engine.profile_hy4_flash_decode()? {
                    print_hy4_profile("Synced Decode Operator Profile (1 tok)", p);
                }
                if let Some(p) = engine.profile_hy4_flash_prefill(64)? {
                    print_hy4_profile("Synced Prefill Operator Profile (64 tok)", p);
                }
                if is_amd_uma && let Some(p) = engine.profile_hy4_flash_prefill(512)? {
                    print_hy4_profile("Synced Prefill Operator Profile (512 tok)", p);
                }
            } else if matches!(
                engine.model.config.arch,
                dubu_models::ModelArch::MuseGlimmer | dubu_models::ModelArch::NemoChonk
            ) {
                let print_scoped = |title: &str, p: dubu_models::ScopedForwardProfile| {
                    let sum_ms: f64 = p.layers.iter().map(|l| l.total_ms).sum();
                    println!("\n--- {title} ---");
                    println!("  Embed            : {:7.2} ms", p.embed_ms);
                    println!(
                        "  Layers ({:2}) total : {:7.2} ms ({} launches)",
                        p.layers.len(),
                        sum_ms,
                        p.total_kernel_launches
                    );
                    for (idx, l) in p.layers.iter().enumerate() {
                        if idx < 4
                            || idx + 1 == p.layers.len()
                            || l.total_ms >= sum_ms / (p.layers.len().max(1) as f64) * 1.5
                        {
                            println!(
                                "    L{:02} {:20} : {:6.2} ms ({:4} launches, qkv={:.2} attn={:.2} ffn={:.2})",
                                l.layer_idx,
                                l.layer_kind,
                                l.total_ms,
                                l.kernel_launches,
                                l.attn_norm_qkv_ms,
                                l.attn_ms,
                                l.ffn_or_moe_ms
                            );
                        }
                    }
                    println!("  LM head          : {:7.2} ms", p.lm_head_ms);
                    println!(
                        "  Total            : {:7.2} ms ({} launches)",
                        p.total_ms, p.total_kernel_launches
                    );
                };
                print_scoped(
                    "Scoped Decode Operator Profile (1 tok)",
                    engine.profile_scoped_decode()?,
                );
                print_scoped(
                    "Scoped Prefill Operator Profile (512 tok)",
                    engine.profile_scoped_prefill(512)?,
                );
            } else {
                let print_profile = |title: &str, p: dubu_models::Gemma4DecodeProfile| {
                    println!("\n--- {title} ---");
                    println!(
                        "  Embed + PLE init : {:7.2} ms ({:5.1}%)",
                        p.embed_and_ple_init_ms,
                        100.0 * p.embed_and_ple_init_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  Q/K/V proj       : {:7.2} ms ({:5.1}%)",
                        p.qkv_proj_ms,
                        100.0 * p.qkv_proj_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  RoPE + KV write  : {:7.2} ms ({:5.1}%)",
                        p.rope_kv_ms,
                        100.0 * p.rope_kv_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  FlashAttention   : {:7.2} ms ({:5.1}%)",
                        p.flash_attn_ms,
                        100.0 * p.flash_attn_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  O proj + post    : {:7.2} ms ({:5.1}%)",
                        p.o_proj_ms,
                        100.0 * p.o_proj_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  FFN GeGLU + post : {:7.2} ms ({:5.1}%)",
                        p.ffn_ms,
                        100.0 * p.ffn_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  PLE gate + proj  : {:7.2} ms ({:5.1}%)",
                        p.ple_layer_ms,
                        100.0 * p.ple_layer_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  LM head [V={}] : {:7.2} ms ({:5.1}%)",
                        engine.model.config.vocab_size,
                        p.lm_head_ms,
                        100.0 * p.lm_head_ms / p.total_ms.max(1e-6)
                    );
                    println!(
                        "  Synced total     : {:7.2} ms ({} kernel launches)",
                        p.total_ms, p.kernel_launches
                    );
                };
                if let Some(p) = engine.profile_decode()? {
                    print_profile("Synced Decode Operator Profile (1 tok)", p);
                }
                if let Some(p) = engine.profile_prefill(64)? {
                    print_profile("Synced Prefill Operator Profile (64 tok)", p);
                }
                if is_amd_uma && let Some(p) = engine.profile_prefill(512)? {
                    print_profile("Synced Prefill Operator Profile (512 tok)", p);
                }
            }
        }
        if let Some(st) = engine.ssd_offload_stats() {
            println!(
                "ssd offload: table {:.2} GiB | dram cache {:.1} MiB | hit {:.1}% (hits={}, misses={}, dedup={}) | reads={} ({:.2} MiB) | direct_io={} | stall={:.2}ms | backend={:?}",
                st.ssd_table_bytes as f64 / gib,
                st.dram_cache_bytes as f64 / (1024.0 * 1024.0),
                st.hit_rate() * 100.0,
                st.cache_hits,
                st.cache_misses,
                st.batch_dedup_hits,
                st.ssd_reads,
                st.ssd_bytes_read as f64 / (1024.0 * 1024.0),
                st.direct_io_active,
                st.ssd_stall_us as f64 / 1000.0,
                st.ssd_backend,
            );
        }
        let kv_st = engine.kv_offload_stats();
        if kv_st.ssd_spills > 0 || kv_st.ssd_restores > 0 {
            println!(
                "kv spill: evictions={} | spills={} ({:.2} MiB) | restores={} ({:.2} MiB, batches={}, inflight_hits={}) | direct_io={}",
                kv_st.prefix_evictions,
                kv_st.ssd_spills,
                kv_st.ssd_bytes_written as f64 / (1024.0 * 1024.0),
                kv_st.ssd_restores,
                kv_st.ssd_bytes_read as f64 / (1024.0 * 1024.0),
                kv_st.ssd_batch_restores,
                kv_st.ssd_inflight_hits,
                kv_st.ssd_direct_io_active,
            );
        }
        let _ = engine.shutdown_workers();
    }
    Ok(())
}

pub fn run_synthetic_bench(dev: &UmaDevice, iters: usize) -> Result<(f64, f64)> {
    println!("=== UMA Roofline Microbenchmarks (iters={iters}) ===");
    let peak_bw = dev.profile.estimated_bandwidth_gbs;

    // 0. STREAM DRAM Bandwidth Ceiling (128 MiB buffer > all LLC/MALL caches)
    let (stream_read_gbs, stream_copy_gbs) = {
        let stream_bytes = 128usize * 1024 * 1024;
        let stream_len = stream_bytes / 4;
        let g_src = dev.empty_f32(stream_len);
        let g_dst = dev.empty_f32(stream_len);
        let g_red = dev.empty_f32(262_144);

        dubu_kernels::stream_read_vec4(dev, &g_src, &g_red, stream_len);
        dev.sync()?;
        let t_r = Instant::now();
        for _ in 0..iters {
            dubu_kernels::stream_read_vec4(dev, &g_src, &g_red, stream_len);
        }
        dev.sync()?;
        let read_ms = t_r.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let read_gbs = (stream_bytes as f64 / (read_ms / 1000.0)) / 1e9;

        dubu_kernels::stream_copy_vec4(dev, &g_src, &g_dst, stream_len);
        dev.sync()?;
        let t_c = Instant::now();
        for _ in 0..iters {
            dubu_kernels::stream_copy_vec4(dev, &g_src, &g_dst, stream_len);
        }
        dev.sync()?;
        let copy_ms = t_c.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let copy_gbs = ((stream_bytes * 2) as f64 / (copy_ms / 1000.0)) / 1e9;

        println!(
            "STREAM 128MiB (>LLC)         | Read: {read_ms:6.3} ms ({read_gbs:6.1} GB/s, {:.1}% peak) | Copy: {copy_ms:6.3} ms ({copy_gbs:6.1} GB/s, {:.1}% peak)",
            (read_gbs / peak_bw) * 100.0,
            (copy_gbs / peak_bw) * 100.0,
        );
        (read_gbs, copy_gbs)
    };

    // 1. Q4_K Direct vs Q4_K SoA GEMV across real LLM layer shapes
    // Including 14336x6144 (Qwen/Llama-27B MLP down/gate = 47.25 MiB > Strix Halo 32 MiB MALL!)
    for (rows, cols, label) in [
        (4096usize, 4096usize, "Attn Q/O [4096x4096]"),
        (14336usize, 4096usize, "MLP Gate/Up [14336x4096]"),
        (14336usize, 6144usize, "27B MLP >MALL [14336x6144]"),
    ] {
        let mut raw_q4k = Vec::with_capacity(rows * DType::Q4_K.row_bytes(cols)?);
        let row_pattern: Vec<f32> = (0..cols)
            .map(|c| ((c as f32) * 0.017).sin() * 0.5)
            .collect();
        let q_row = quantize_q4_k_row(&row_pattern)?;
        for _ in 0..rows {
            raw_q4k.extend_from_slice(&q_row);
        }
        let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.023).cos()).collect();
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(rows);
        let g_direct = dev.create_u32_from_bytes(&raw_q4k);

        // Warmup + Direct Q4_K
        gemv::gemv_q4k_direct(dev, &g_direct, &gx, &gout, rows, cols, 1);
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_direct(dev, &g_direct, &gx, &gout, rows, cols, 1);
        }
        dev.sync()?;
        let direct_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let direct_bytes = (raw_q4k.len() + cols * 4 + rows * 4) as f64;
        let direct_gbs = (direct_bytes / (direct_ms / 1000.0)) / 1e9;

        // Repack SoA
        let rep = repack_q4_k(&raw_q4k, rows, cols)?;
        let g_qs = dev.create_u32(&rep.qs);
        let g_sm = dev.create_u32(&rep.scales_mins);
        let soa_bytes = ((rep.qs.len() + rep.scales_mins.len()) * 4 + cols * 4 + rows * 4) as f64;

        gemv::gemv_q4k_soa(dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, 1, 1);
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_soa(dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, 1, 1);
        }
        dev.sync()?;
        let soa1_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let soa1_gbs = (soa_bytes / (soa1_ms / 1000.0)) / 1e9;

        let partial = dev.empty_f32(rows * 2);
        gemv::gemv_q4k_soa(
            dev,
            &g_qs,
            &g_sm,
            &gx,
            &gout,
            Some(&partial),
            rows,
            cols,
            1,
            2,
        );
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_soa(
                dev,
                &g_qs,
                &g_sm,
                &gx,
                &gout,
                Some(&partial),
                rows,
                cols,
                1,
                2,
            );
        }
        dev.sync()?;
        let soa2_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let soa2_gbs = (soa_bytes / (soa2_ms / 1000.0)) / 1e9;

        println!(
            "{label:<28} | Direct Q4_K: {direct_ms:6.3} ms ({direct_gbs:6.1} GB/s) | SoA k=1: {soa1_ms:6.3} ms ({soa1_gbs:6.1} GB/s, {:.1}% peak, {:.2}x) | SoA k=2: {soa2_ms:6.3} ms ({soa2_gbs:6.1} GB/s)",
            (soa1_gbs / peak_bw) * 100.0,
            direct_ms / soa1_ms
        );

        if rows == 4096 && cols == 4096 {
            gemv::gemv_q4k_soa_row_pair(dev, &g_qs, &g_sm, &gx, &gout, rows, cols, 1);
            dev.sync()?;
            let t_rp = Instant::now();
            for _ in 0..iters {
                gemv::gemv_q4k_soa_row_pair(dev, &g_qs, &g_sm, &gx, &gout, rows, cols, 1);
            }
            dev.sync()?;
            let rp_ms = t_rp.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let rp_gbs = (soa_bytes / (rp_ms / 1000.0)) / 1e9;
            println!(
                "GEMV Q4_K Row-Pair [4096x4096]| {rp_ms:6.3} ms ({rp_gbs:6.1} GB/s, {:.1}% peak, {:.2}x vs Direct)",
                (rp_gbs / peak_bw) * 100.0,
                direct_ms / rp_ms
            );
        }

        // Prefill Q4_K SoA GEMM (B=64) on [4096x4096]
        if rows == 4096 && cols == 4096 {
            let batch = 64usize;
            let gx_b = dev.empty_f32(batch * cols);
            let gout_b = dev.empty_f32(batch * rows);
            gemm::gemm_q4k_soa(dev, &g_qs, &g_sm, &gx_b, &gout_b, batch, rows, cols);
            dev.sync()?;
            let tg = Instant::now();
            for _ in 0..iters {
                gemm::gemm_q4k_soa(dev, &g_qs, &g_sm, &gx_b, &gout_b, batch, rows, cols);
            }
            dev.sync()?;
            let gemm_ms = tg.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let tflops =
                (2.0 * (batch as f64) * (rows as f64) * (cols as f64) / (gemm_ms / 1000.0)) / 1e12;
            println!("Prefill GEMM Q4_K SoA B=64   | {gemm_ms:6.3} ms ({tflops:.2} eff TFLOPS)");
        }
    }

    // 2. Q8_0 SoA GEMV [4096x4096]
    {
        let rows = 4096usize;
        let cols = 4096usize;
        let row_pattern: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.013).sin()).collect();
        let q_row = quantize_q8_0_row(&row_pattern)?;
        let mut raw_q8 = Vec::with_capacity(rows * q_row.len());
        for _ in 0..rows {
            raw_q8.extend_from_slice(&q_row);
        }
        let rep8 = repack_q8_0(&raw_q8, rows, cols)?;
        let g_q = dev.create_u32(&rep8.qs);
        let g_s = dev.create_u32(&rep8.scales);
        let gx = dev.empty_f32(cols);
        let gout = dev.empty_f32(rows);
        gemv::gemv_q8_0_soa(
            dev,
            &g_q,
            &g_s,
            &gx,
            &gout,
            rows,
            cols,
            rep8.scales_per_row_u32,
            1,
        );
        dev.sync()?;
        let t = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q8_0_soa(
                dev,
                &g_q,
                &g_s,
                &gx,
                &gout,
                rows,
                cols,
                rep8.scales_per_row_u32,
                1,
            );
        }
        dev.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let bytes = ((rep8.qs.len() + rep8.scales.len()) * 4 + cols * 4 + rows * 4) as f64;
        let gbs = (bytes / (ms / 1000.0)) / 1e9;
        println!(
            "GEMV Q8_0 SoA [4096x4096]    | {ms:6.3} ms ({gbs:6.1} GB/s, {:.1}% peak)",
            (gbs / peak_bw) * 100.0
        );
    }

    // 3. Fused Add + RMSNorm & SwiGLU
    {
        let res = dev.empty_f32(4096);
        let delta = dev.empty_f32(4096);
        let w = dev.empty_f32(4096);
        let normed = dev.empty_f32(4096);
        norm::fused_add_rms_norm(dev, &res, &delta, &w, &normed, 1, 4096, 1e-6);
        dev.sync()?;
        let t = Instant::now();
        for _ in 0..iters {
            norm::fused_add_rms_norm(dev, &res, &delta, &w, &normed, 1, 4096, 1e-6);
        }
        dev.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        println!("Fused Add+RMSNorm [1x4096]   | {ms:6.3} ms");

        let g = dev.empty_f32(14336);
        let u = dev.empty_f32(14336);
        let o = dev.empty_f32(14336);
        activation::fused_swiglu(dev, &g, &u, &o, 14336);
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            activation::fused_swiglu(dev, &g, &u, &o, 14336);
        }
        dev.sync()?;
        let ms2 = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        println!("Fused SwiGLU [1x14336]       | {ms2:6.3} ms");
    }

    // 4. FlashAttention Decode ctx=2048 (F16 vs Q8_0 KV)
    {
        let n_heads = 32usize;
        let n_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let ctx_len = 2048usize;
        let n_blocks = ctx_len / block_size;
        let table: Vec<u32> = (0..n_blocks as u32).collect();
        let g_table = dev.create_u32(&table);
        let g_q = dev.empty_f32(n_heads * head_dim);
        let g_out = dev.empty_f32(n_heads * head_dim);
        let g_split = dev.empty_f32(n_heads * 16 * (head_dim + 2));

        for kv_q8 in [false, true] {
            let stride_u32 = if kv_q8 {
                (head_dim / 32) * 9
            } else {
                head_dim / 2
            };
            let words = n_blocks * block_size * n_kv_heads * stride_u32;
            let k_c = dev.empty_u32(words);
            let v_c = dev.empty_u32(words);
            attention::flash_attention_with_split(
                dev,
                &g_q,
                &g_table,
                &k_c,
                &v_c,
                &g_out,
                Some(&g_split),
                ctx_len - 1,
                1,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                stride_u32,
                kv_q8,
            );
            dev.sync()?;
            let t = Instant::now();
            for _ in 0..iters {
                attention::flash_attention_with_split(
                    dev,
                    &g_q,
                    &g_table,
                    &k_c,
                    &v_c,
                    &g_out,
                    Some(&g_split),
                    ctx_len - 1,
                    1,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    block_size,
                    stride_u32,
                    kv_q8,
                );
            }
            dev.sync()?;
            let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let kv_bytes = (2 * ctx_len * n_kv_heads * stride_u32 * 4) as f64;
            let gbs = (kv_bytes / (ms / 1000.0)) / 1e9;
            println!(
                "FlashAttn Decode ctx={ctx_len} {} | {ms:6.3} ms ({gbs:6.1} GB/s)",
                if kv_q8 { "Q8  " } else { "F16 " }
            );
        }
    }

    // 5. Frontier Activations (GeGLU, SwiGLU-OAI, SiTU)
    {
        let n = 14336usize;
        let g = dev.zeros_f32(n);
        let u = dev.zeros_f32(n);
        let o = dev.zeros_f32(n);

        activation::fused_geglu(dev, &g, &u, &o, n);
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            activation::fused_geglu(dev, &g, &u, &o, n);
        }
        dev.sync()?;
        let geglu_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        activation::fused_swiglu_oai(dev, &g, &u, &o, n, 1.702, 7.0);
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            activation::fused_swiglu_oai(dev, &g, &u, &o, n, 1.702, 7.0);
        }
        dev.sync()?;
        let oai_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        activation::fused_situ(dev, &g, &u, &o, n, 2.0, 2.0);
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            activation::fused_situ(dev, &g, &u, &o, n, 2.0, 2.0);
        }
        dev.sync()?;
        let situ_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        println!(
            "Frontier Acts [1x14336]      | GeGLU: {geglu_ms:6.3} ms | SwiGLU-OAI: {oai_ms:6.3} ms | SiTU: {situ_ms:6.3} ms"
        );
    }

    // 6. Frontier Recurrent & Hyper-Connection Ops
    {
        let nkh = 16usize;
        let nvh = 32usize;
        let dk = 128usize;
        let dv = 128usize;
        let q = dev.zeros_f32(nkh * dk);
        let k = dev.zeros_f32(nkh * dk);
        let v = dev.zeros_f32(nvh * dv);
        let beta = dev.create_f32(&vec![0.1; nvh]);
        let g = dev.create_f32(&vec![-0.1; nvh]);
        let state = dev.zeros_f32(nvh * dk * dv);
        let out = dev.zeros_f32(nvh * dv);
        deltanet::gated_delta_rule_step(
            dev, &q, &k, &v, &beta, &g, &state, &out, 1, nkh, nvh, dk, dv, 0.0884,
        );
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            deltanet::gated_delta_rule_step(
                dev, &q, &k, &v, &beta, &g, &state, &out, 1, nkh, nvh, dk, dv, 0.0884,
            );
        }
        dev.sync()?;
        let dn_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let sc_x = dev.zeros_f32(8 * 128);
        let sc_state = dev.zeros_f32(3 * 8 * 128);
        let sc_w = dev.zeros_f32(4 * 8 * 128);
        let sc_out = dev.zeros_f32(8 * 128);
        shortconv::causal_shortconv(
            dev, &sc_x, &sc_state, &sc_w, None, &sc_out, 1, 8, 128, 4, true, 0.5,
        );
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            shortconv::causal_shortconv(
                dev, &sc_x, &sc_state, &sc_w, None, &sc_out, 1, 8, 128, 4, true, 0.5,
            );
        }
        dev.sync()?;
        let sc_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let hc = 4usize;
        let raw = dev.zeros_f32((2 + hc) * hc);
        let sc = dev.create_f32(&[0.2, 0.2, 0.2]);
        let base = dev.zeros_f32((2 + hc) * hc);
        let pre = dev.zeros_f32(hc);
        let post = dev.zeros_f32(hc);
        let comb = dev.zeros_f32(hc * hc);
        hyperconn::dsv41_mhc_split_sinkhorn(
            dev, &raw, &sc, &base, &pre, &post, &comb, 1, hc, 1e-6, 4,
        );
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            hyperconn::dsv41_mhc_split_sinkhorn(
                dev, &raw, &sc, &base, &pre, &post, &comb, 1, hc, 1e-6, 4,
            );
        }
        dev.sync()?;
        let mhc_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        println!(
            "Frontier Recurrent & mHC     | DeltaNet: {dn_ms:6.3} ms | ShortConv: {sc_ms:6.3} ms | Sinkhorn mHC: {mhc_ms:6.3} ms"
        );
    }

    // 7. Plane-Reduced QSA/MSA Sparse Attention & Block Indexer
    {
        let n_heads = 32usize;
        let n_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let ctx_len = 2048usize;
        let n_blocks = ctx_len / block_size;
        let top_k = 256usize;
        let table: Vec<u32> = (0..n_blocks as u32).collect();
        let g_table = dev.create_u32(&table);
        let g_q = dev.zeros_f32(n_heads * head_dim);
        let g_out = dev.zeros_f32(n_heads * head_dim);
        let stride_u32 = head_dim / 2;
        let words = n_blocks * block_size * n_kv_heads * stride_u32;
        let k_c = dev.zeros_u32(words);
        let v_c = dev.zeros_u32(words);
        let sel_pos: Vec<u32> = (0..top_k as u32).map(|i| i * 8).collect();
        let g_sel = dev.create_u32(&sel_pos);
        let g_cnt = dev.create_u32(&[top_k as u32]);
        let attn_cfg = attention::AttnConfig {
            scale: 1.0 / (head_dim as f32).sqrt(),
            window_size: 0,
            sinks: None,
        };
        attention::sparse_flash_attention(
            dev, &g_q, &g_table, &k_c, &v_c, &g_sel, &g_cnt, &g_out, 1, n_heads, n_kv_heads, 1,
            head_dim, block_size, stride_u32, top_k, false, attn_cfg,
        );
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            attention::sparse_flash_attention(
                dev, &g_q, &g_table, &k_c, &v_c, &g_sel, &g_cnt, &g_out, 1, n_heads, n_kv_heads, 1,
                head_dim, block_size, stride_u32, top_k, false, attn_cfg,
            );
        }
        dev.sync()?;
        let sparse_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let n_ih = 4usize;
        let idim = 64usize;
        let n_pools = 128usize;
        let iq = dev.zeros_f32(n_ih * idim);
        let ik_pool = dev.zeros_f32(n_pools * idim);
        let s_out = dev.zeros_f32(n_pools);
        indexer::qsa_score_blocks(
            dev,
            &iq,
            &ik_pool,
            &s_out,
            1,
            ctx_len - 1,
            n_ih,
            idim,
            n_pools,
            16,
        );
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            indexer::qsa_score_blocks(
                dev,
                &iq,
                &ik_pool,
                &s_out,
                1,
                ctx_len - 1,
                n_ih,
                idim,
                n_pools,
                16,
            );
        }
        dev.sync()?;
        let idx_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        println!(
            "SparseAttn & Indexer         | SparseAttn k={top_k}: {sparse_ms:6.3} ms | QSA Indexer ({n_pools} pools): {idx_ms:6.3} ms"
        );
        // Also measure U_PROG24_full [12288x6144] B=128 (shared/dense/attn prefill proxy)
        let pr = 12288usize;
        let pc = 6144usize;
        let p_u32 = (pr.div_ceil(2) * 2) * (pc / 32) * 2;
        let p_sc_u32 = pr.div_ceil(2) * (pc / 32);
        let p_hi = dev.empty_u32(p_u32);
        let p_lo = dev.empty_u32(p_u32);
        let p_sc = dev.empty_u32(p_sc_u32);
        let p_gx = dev.empty_f32(128 * pc);
        let p_go = dev.empty_f32(128 * pr);
        let use_dp4a_gemm = dev.supports_native_dp4a && !dev.supports_cmma_f16_f32;
        let p_xq8_qs = dev.empty_u32((128 * pc / 4).max(4));
        let p_xq8_sc = dev.empty_f32((128 * pc / 32).max(1));
        if use_dp4a_gemm {
            uma_quant_kernels::fwht_rows_block32_q8_1(dev, &p_gx, &p_xq8_qs, &p_xq8_sc, 128 * pc);
            uma_quant_kernels::gemm_uprog24_full_q8_1_dp4a(
                dev, &p_hi, &p_lo, &p_sc, &p_xq8_qs, &p_xq8_sc, &p_go, 128, pr, pc,
            );
        } else {
            uma_quant_kernels::gemm_uprog24_full(
                dev, &p_hi, &p_lo, &p_sc, &p_gx, &p_go, 128, pr, pc,
            );
        }
        dev.sync()?;
        let tp = Instant::now();
        for _ in 0..iters {
            if use_dp4a_gemm {
                uma_quant_kernels::fwht_rows_block32_q8_1(
                    dev,
                    &p_gx,
                    &p_xq8_qs,
                    &p_xq8_sc,
                    128 * pc,
                );
                uma_quant_kernels::gemm_uprog24_full_q8_1_dp4a(
                    dev, &p_hi, &p_lo, &p_sc, &p_xq8_qs, &p_xq8_sc, &p_go, 128, pr, pc,
                );
            } else {
                uma_quant_kernels::gemm_uprog24_full(
                    dev, &p_hi, &p_lo, &p_sc, &p_gx, &p_go, 128, pr, pc,
                );
            }
        }
        dev.sync()?;
        let tp_ms = tp.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let tp_bytes = ((p_u32 * 2 + p_sc_u32) * 4) as f64;
        println!(
            "  dq4_full [12288x6144] B=128 | {tp_ms:6.3} ms | eff_bw={:6.1} GB/s ({:5.1} tok/s eq)",
            (tp_bytes / (tp_ms / 1000.0)) / 1e9,
            128.0 / (tp_ms / 1000.0)
        );
    }

    Ok((stream_read_gbs, stream_copy_gbs))
}
