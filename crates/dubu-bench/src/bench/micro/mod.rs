pub mod autotune;
pub mod lora;
pub mod model;
pub mod npu;
pub mod quant_lab;
pub mod rdma;
pub mod sim_ablation;
pub mod synthetic;

use anyhow::Result;
use dubu_dist::dist::{DistConfig, ParallelMode};
use dubu_engine::engine::Engine;

pub use autotune::run_hardware_autotune;
pub use lora::{LoraBenchRequest, SynthLoraRequest, generate_synthetic_lora, run_lora_bench};
pub use model::{ModelBenchRequest, run_model_bench};
pub use npu::run_npu_bench;
pub use quant_lab::run_quant_lab;
pub use rdma::run_rdma_bench;
pub use sim_ablation::run_sim_ablations;
pub use synthetic::{
    HardwareBenchRequest, run_hardware_bench, run_hardware_bench_report, run_synthetic_bench,
};

pub fn run_if_worker_rank(engine: &Engine, dist_cfg: &DistConfig) -> Result<bool> {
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
