use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use dubu_core::core::DubuConfig;
use dubu_dist::dist::DistConfig;
use dubu_engine::engine::{Engine, EngineConfig, GenerateParams, LoraLoadSpec, SpeculativeConfig};
use dubu_kernels::kernels::Device;
use dubu_kv::kv::KvDType;
use dubu_models::models::LoadOptions;

use super::run_if_worker_rank;

#[derive(Debug, Clone)]
pub struct ModelBenchRequest {
    pub model_path: PathBuf,
    pub repack_soa: bool,
    pub profile: bool,
    pub kv_dtype: KvDType,
    pub batch_decode: usize,
    pub prompt_len: Option<usize>,
    pub gen_len: Option<usize>,
    pub speculative: SpeculativeConfig,
    pub dist_cfg: DistConfig,
    pub loras: Vec<LoraLoadSpec>,
}

pub fn run_model_bench(dev: Device, req: &ModelBenchRequest, stack: &DubuConfig) -> Result<()> {
    let model_path = req.model_path.clone();
    let repack_soa = req.repack_soa;
    let profile = req.profile;
    let kv_dtype = req.kv_dtype;
    let batch_decode = req.batch_decode;
    let prompt_len = req.prompt_len;
    let gen_len = req.gen_len;
    let speculative = req.speculative.clone();
    let speculative_k = speculative.draft_k();
    let speculative_mtp = speculative.is_mtp();
    let speculative_ngram = speculative.is_ngram();
    let speculative_self_draft = speculative.is_self_draft();
    let moe_spec_expert_budget = speculative.expert_budget();
    let dist_cfg = req.dist_cfg.clone();
    let loras = req.loras.clone();
    let _ = (speculative_ngram, speculative_self_draft);
    {
        println!(
            "\n=== End-to-End GGUF Benchmark ({}) ===",
            model_path.display()
        );
        let is_amd_uma = dev.profile.is_high_throughput_gpu();
        let (q4k_blocks_before, q4k_saved_before) = dubu_core::core::q4k_compact_stats();
        let t_load = Instant::now();
        let engine = Engine::load_dist(
            dev,
            &model_path,
            EngineConfig {
                load_options: LoadOptions {
                    repack_soa,
                    ssd_offload: stack.ssd.clone(),
                    ..LoadOptions::default()
                },
                max_context_len: stack.engine.ctx,
                kv_dtype,
                max_batch: stack.engine.max_batch,
                loras,
                npu_offload: stack.npu.clone(),
                memory_tiers: stack.memory.clone(),
                reserve_ram_fraction: stack.engine.reserve_ram_fraction,
                moe_spec_expert_budget,
                recipe: stack.engine.recipe.clone(),
                custom_recipes: stack.recipes.clone(),
                kv_dtype_explicit: false,
            },
            &dist_cfg,
        )?;
        if run_if_worker_rank(&engine, &dist_cfg)? {
            return Ok(());
        }
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let gib = 1024.0 * 1024.0 * 1024.0;
        println!(
            "load: {load_ms:.1} ms | GPU resident: {:.2} MiB | host PLE: {:.2} MiB | SSD offload: {:.2} GiB | KV: {:.2} MiB | scratch: {:.2} MiB | UMA: {:.2}/{:.2} GiB | arch: {:?} | recipe: {} ({})",
            engine.model.weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.host_weights_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.ssd_offload_bytes as f64 / gib,
            engine.budget.kv_cache_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.scratch_bytes as f64 / (1024.0 * 1024.0),
            engine.budget.allocated_bytes() as f64 / gib,
            engine.budget.allocatable_bytes() as f64 / gib,
            engine.model.config.arch,
            engine.execution_recipe().name,
            engine.execution_recipe().source.as_str()
        );
        let (q4k_blocks_after, q4k_saved_after) = dubu_core::core::q4k_compact_stats();
        let compact_blocks = q4k_blocks_after.saturating_sub(q4k_blocks_before);
        if compact_blocks > 0 {
            let compact_bytes =
                compact_blocks * dubu_core::core::Q4K_COMPACT_BYTES_PER_BLOCK as u64;
            let legacy_bytes = compact_blocks * dubu_core::core::Q4K_LEGACY_BYTES_PER_BLOCK as u64;
            let saved = q4k_saved_after.saturating_sub(q4k_saved_before);
            println!(
                "q4k compact: {compact_blocks} blocks | repacked {:.2} MiB (148 B/block) vs legacy {:.2} MiB (160 B/block) | saved {:.2} MiB ({:.2}%)",
                compact_bytes as f64 / (1024.0 * 1024.0),
                legacy_bytes as f64 / (1024.0 * 1024.0),
                saved as f64 / (1024.0 * 1024.0),
                (saved as f64 / legacy_bytes as f64) * 100.0
            );
        }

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
                speculative: speculative.clone(),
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
                speculative: speculative.clone(),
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
            let b_slots = batch_decode.min(dubu_models::models::MAX_SPEC_VERIFY_K);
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
            #[cfg(feature = "model-minimax-m3")]
            let handled_m3 = if engine.model.config.arch
                == dubu_models::models::ModelArch::MiniMaxM3
            {
                let print_m3_profile =
                    |title: &str, p: dubu_models::models::MiniMaxM3DecodeProfile| {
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
                true
            } else {
                false
            };
            #[cfg(not(feature = "model-minimax-m3"))]
            let handled_m3 = false;
            #[cfg(feature = "model-qwen4")]
            let handled_q4 = if !handled_m3
                && engine.model.config.arch == dubu_models::models::ModelArch::Qwen4
            {
                let print_q4_profile = |title: &str, p: dubu_models::models::Qwen4DecodeProfile| {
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
                true
            } else {
                false
            };
            #[cfg(not(feature = "model-qwen4"))]
            let handled_q4 = false;
            #[cfg(feature = "model-hy4-flash")]
            let handled_hy4 = if !handled_m3
                && !handled_q4
                && engine.model.config.arch == dubu_models::models::ModelArch::Hy4Flash
            {
                let print_hy4_profile =
                    |title: &str, p: dubu_models::models::Hy4FlashDecodeProfile| {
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
                true
            } else {
                false
            };
            #[cfg(not(feature = "model-hy4-flash"))]
            let handled_hy4 = false;
            if !handled_m3
                && !handled_q4
                && !handled_hy4
                && matches!(
                    engine.model.config.arch,
                    dubu_models::models::ModelArch::MuseGlimmer
                        | dubu_models::models::ModelArch::NemoChonk
                )
            {
                let print_scoped = |title: &str, p: dubu_models::models::ScopedForwardProfile| {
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
            } else if !handled_m3 && !handled_q4 && !handled_hy4 {
                #[cfg(feature = "model-gemma4")]
                {
                    let print_profile =
                        |title: &str, p: dubu_models::models::Gemma4DecodeProfile| {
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
