use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use dubu_core::DubuConfig;
use dubu_dist::{DistConfig, ParallelMode};
use dubu_engine::{Engine, EngineConfig, GenerateParams};
use dubu_gguf::GgufFile;
use dubu_kernels::Device;
use dubu_kv::KvDType;
use dubu_models::{LoadOptions, TransformerWeights};

#[allow(clippy::too_many_arguments)]
pub(crate) fn cmd_run(
    dev: Device,
    model_path: PathBuf,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    stack: &DubuConfig,
    kv_dtype: KvDType,
    repack_soa: bool,
    speculative_ngram: bool,
    speculative_mtp: bool,
    speculative_self_draft: bool,
    speculative_k: usize,
    moe_spec_expert_budget: Option<usize>,
    dist_cfg: DistConfig,
    loras: Vec<dubu_engine::LoraLoadSpec>,
) -> Result<()> {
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
            max_context_len: stack.engine.ctx,
            kv_dtype,
            max_batch: stack.engine.max_batch,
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

    let params = GenerateParams {
        max_tokens,
        temperature,
        speculative: dubu_engine::SpeculativeConfig {
            strategy: if speculative_mtp {
                dubu_engine::DraftStrategyKind::Mtp
            } else if speculative_ngram {
                dubu_engine::DraftStrategyKind::Ngram
            } else if speculative_self_draft {
                dubu_engine::DraftStrategyKind::SelfDraft
            } else {
                dubu_engine::DraftStrategyKind::Off
            },
            k: speculative_k,
            expert_budget: moe_spec_expert_budget,
        },
        ..GenerateParams::default()
    };
    let (text, _ids, stats) = engine.generate_text(prompt, &params)?;
    let _ = engine.shutdown_workers();
    println!("{text}");
    eprintln!(
        "\n--- dubu-engine stats (load {:.1} ms) ---\nprompt: {} tok (reused {}), prefill: {:.2} tok/s (TTFT {:.1} ms)\ndecode: {} tok, {:.2} tok/s | eff BW: {:.2} GB/s ({:.1}% peak) | launches: {}",
        load_ms,
        stats.prompt_tokens,
        stats.prefix_reused_tokens,
        stats.prefill_tok_s,
        stats.ttft_ms,
        stats.generated_tokens,
        stats.decode_tok_s,
        stats.effective_bandwidth_gbs,
        stats.peak_bandwidth_pct,
        stats.kernel_launches
    );
    if stats.draft_proposed_tokens > 0 {
        eprintln!(
            "speculative: accepted {}/{} draft tokens ({:.1}% accept)",
            stats.draft_accepted_tokens,
            stats.draft_proposed_tokens,
            (stats.draft_accepted_tokens as f64 / stats.draft_proposed_tokens as f64) * 100.0,
        );
    }
    if let Some(st) = engine.ssd_offload_stats() {
        eprintln!(
            "ssd offload: table {:.2} GiB, dram cache {:.1} MiB, hit {:.1}% (hits={}, misses={}, dedup={}), reads={} ({:.2} MiB), direct_io={}, stall={:.2}ms, backend={:?}",
            st.ssd_table_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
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
        eprintln!(
            "kv spill: evictions={}, spills={} ({:.2} MiB), restores={} ({:.2} MiB, batches={}, inflight_hits={}), direct_io={}",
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
    if stats.allreduce_calls > 0 || stats.comm_ms > 0.0 {
        eprintln!(
            "dist comm: {:.2} ms | allreduce: {} | rdma tx/rx: {:.2} / {:.2} MiB",
            stats.comm_ms,
            stats.allreduce_calls,
            stats.rdma_tx_bytes as f64 / (1024.0 * 1024.0),
            stats.rdma_rx_bytes as f64 / (1024.0 * 1024.0),
        );
    }
    if let Some(ref npu) = stats.npu
        && (npu.gemm_ops_offloaded > 0
            || npu.prefill_chunks_offloaded > 0
            || npu.draft_steps > 0
            || npu.fallback_count > 0)
    {
        eprintln!(
            "npu offload: backend={} mode={} gemm_ops={} concurrent={} shared_exp={} prefill_chunks={} ({:.2} ms) draft={}/{} ({:.2} ms) fallbacks={}",
            npu.backend,
            npu.mode.as_str(),
            npu.gemm_ops_offloaded,
            npu.concurrent_branch_ops,
            npu.shared_expert_ops,
            npu.prefill_chunks_offloaded,
            npu.prefill_ms,
            npu.draft_tokens_accepted,
            npu.draft_tokens_proposed,
            npu.draft_ms,
            npu.fallback_count,
        );
    }
    Ok(())
}

pub(crate) fn run_if_worker_rank(engine: &Engine, dist_cfg: &DistConfig) -> Result<bool> {
    if dist_cfg.mode != ParallelMode::None && dist_cfg.world_size > 1 && dist_cfg.rank > 0 {
        eprintln!(
            "dubu worker rank {}/{} ready (GPU resident: {:.2} MiB)",
            dist_cfg.rank,
            dist_cfg.world_size,
            engine.model.weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
        );
        engine.run_worker_loop()?;
        return Ok(true);
    }
    Ok(false)
}

pub(crate) fn cmd_repack(dev: Device, model_path: PathBuf) -> Result<()> {
    let t0 = Instant::now();
    let gguf = GgufFile::open(&model_path)?;
    let cfg = dubu_models::ModelConfig::from_gguf(&gguf)?;
    let weights = TransformerWeights::load(
        &dev,
        &gguf,
        &cfg,
        &LoadOptions {
            repack_soa: true,
            use_cache: true,
            ..LoadOptions::default()
        },
    )?;
    println!(
        "Repacked {:?} ({} layers, {:.2} MiB GPU resident) in {:.2} s",
        cfg.arch,
        cfg.n_layers,
        weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
