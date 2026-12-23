use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use dubu_core::DubuConfig;
use dubu_dist::{DistConfig, ParallelMode};
use dubu_engine::{Engine, EngineConfig, GenerateParams, SpeculativeConfig};
use dubu_kernels::Device;
use dubu_kv::KvDType;
use dubu_models::LoadOptions;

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
    speculative: SpeculativeConfig,
    dist_cfg: DistConfig,
    loras: Vec<dubu_engine::LoraLoadSpec>,
    engram_graft: Option<dubu_engine::EngramGraftSpec>,
) -> Result<()> {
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
            engram_graft,
            npu_offload: stack.npu.clone(),
            memory_tiers: stack.memory.clone(),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            moe_spec_expert_budget: speculative.expert_budget(),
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
        speculative,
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
