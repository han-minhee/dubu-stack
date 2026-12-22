use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use dubu_gguf::GgufFile;
use dubu_kernels::Device;
use dubu_models::{LoadOptions, ModelArch, ModelConfig, TransformerWeights};

pub struct RepackSummary {
    pub arch: ModelArch,
    pub n_layers: usize,
    pub total_gpu_bytes: u64,
    pub elapsed_secs: f64,
}

/// Loads a GGUF model and populates the SoA repacked tensor cache on disk.
pub fn repack_model(dev: &Device, model_path: &Path) -> Result<RepackSummary> {
    let t0 = Instant::now();
    let gguf = GgufFile::open(model_path)?;
    let cfg = ModelConfig::from_gguf(&gguf)?;
    let weights = TransformerWeights::load(
        dev,
        &gguf,
        &cfg,
        &LoadOptions {
            repack_soa: true,
            use_cache: true,
            ..LoadOptions::default()
        },
    )?;
    Ok(RepackSummary {
        arch: cfg.arch,
        n_layers: cfg.n_layers,
        total_gpu_bytes: weights.total_gpu_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}
