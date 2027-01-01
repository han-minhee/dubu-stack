use super::*;

use crate::models::weights::{
    load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec, load_shard_packed_moe,
    load_shard_vec,
};

pub(in super::super) fn read_shard_f32_vec(shard: &ShardFile, name: &str) -> Result<Vec<f32>> {
    let entry = shard.tensor(name)?;
    let raw = shard.plane_bytes(entry, "data")?;
    match entry.dtype {
        dubu_core::core::DType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        dubu_core::core::DType::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_le_bytes(*c).to_f32())
            .collect()),
        dubu_core::core::DType::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_le_bytes(*c).to_f32())
            .collect()),
        other => Err(ModelError::Unsupported(format!(
            "unsupported 1D dubu dtype {other:?} for {name}"
        ))),
    }
}

pub(in super::super) fn load_shard_matrix_advise(
    dev: &Device,
    shard: &ShardFile,
    name: &str,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    let wm = load_shard_matrix(dev, shard, name, bytes)?;
    shard.advise_dontneed_tensor(name);
    Ok(wm)
}

pub(in super::super) fn load_shard_opt_matrix_advise(
    dev: &Device,
    shard: &ShardFile,
    name: &str,
    bytes: &mut u64,
) -> Result<Option<WeightMatrix>> {
    let opt = load_shard_opt_matrix(dev, shard, name, bytes)?;
    if opt.is_some() {
        shard.advise_dontneed_tensor(name);
    }
    Ok(opt)
}

struct ShardSource<'a> {
    shard: &'a ShardFile,
    opts: &'a LoadOptions,
}

impl Qwen4TensorSource for ShardSource<'_> {
    fn has_tensor(&self, name: &str) -> bool {
        self.shard.has_tensor(name)
    }

    fn tensor_is_1d(&self, name: &str) -> Result<bool> {
        Ok(self.shard.tensor(name)?.shape.len() == 1)
    }

    fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        read_shard_f32_vec(self.shard, name)
    }

    fn load_matrix(&self, dev: &Device, name: &str, bytes: &mut u64) -> Result<WeightMatrix> {
        load_shard_matrix_advise(dev, self.shard, name, bytes)
    }

    fn load_opt_matrix(
        &self,
        dev: &Device,
        name: &str,
        bytes: &mut u64,
    ) -> Result<Option<WeightMatrix>> {
        load_shard_opt_matrix_advise(dev, self.shard, name, bytes)
    }

    fn load_vec(&self, dev: &Device, name: &str, bytes: &mut u64) -> Result<GpuBuffer> {
        load_shard_vec(dev, self.shard, name, bytes)
    }

    fn load_opt_vec(&self, dev: &Device, name: &str, bytes: &mut u64) -> Result<Option<GpuBuffer>> {
        load_shard_opt_vec(dev, self.shard, name, bytes)
    }

    fn load_packed_moe(
        &self,
        dev: &Device,
        weight_name: &str,
        _prefix: &str,
        _n_exp: usize,
        bytes: &mut u64,
    ) -> Result<PackedMoeProj> {
        let proj = load_shard_packed_moe(dev, self.shard, weight_name, bytes)?;
        self.shard.advise_dontneed_tensor(weight_name);
        Ok(proj)
    }

    fn load_ple_table(
        &self,
        bytes: &mut u64,
        allocatable_uma: u64,
        topo: &dubu_core::core::MemoryTopology,
        names: &[&str],
    ) -> Result<Option<HostEmbeddingTable>> {
        HostEmbeddingTable::load_shard_opt_any_with_policy(
            self.shard,
            names,
            &self.opts.ssd_offload,
            self.opts.memory_policy,
            *bytes,
            allocatable_uma,
            Some(topo),
        )
    }

    fn missing_required(&self, kind: &str, names: &[&str]) -> ModelError {
        ModelError::Unsupported(format!(
            "missing required dubu {kind}: {}",
            names.join(" | ")
        ))
    }
}

pub fn load_qwen4_weights_shard(
    dev: &Device,
    shard: &ShardFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Qwen4Weights> {
    dev.with_persistent_allocations(|| -> Result<Qwen4Weights> {
        let source = ShardSource { shard, opts };
        load_qwen4_weights_from(dev, &source, cfg, opts, dist, bytes)
    })
}
