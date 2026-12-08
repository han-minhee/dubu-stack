use std::ops::Range;
use std::sync::Arc;

use dubu_dist::{CommBackend, ParallelMode};

use crate::config::{ModelConfig, ModelError, Result};

/// Distributed execution topology and shard assignment for `TransformerModel`.
#[derive(Clone)]
pub struct DistContext {
    pub comm: Arc<dyn CommBackend>,
    pub mode: ParallelMode,
    pub layer_range: Range<usize>,
    pub vocab_offset: usize,
    pub local_vocab: usize,
    pub vocab_sharded: bool,
}

impl DistContext {
    pub fn new(
        comm: Arc<dyn CommBackend>,
        mode: ParallelMode,
        cfg: &ModelConfig,
        layer_split: Option<&[usize]>,
    ) -> Result<Self> {
        let rank = comm.rank();
        let ws = comm.world_size();
        if ws <= 1 || mode == ParallelMode::None {
            return Ok(Self {
                comm,
                mode: ParallelMode::None,
                layer_range: 0..cfg.n_layers,
                vocab_offset: 0,
                local_vocab: cfg.vocab_size,
                vocab_sharded: false,
            });
        }

        match mode {
            ParallelMode::TensorParallel => {
                if cfg.arch == crate::config::ModelArch::Hy4Flash {
                    let hy = &cfg.frontier.hy4;
                    if !cfg.n_heads.is_multiple_of(ws)
                        || hy.head_counts.iter().any(|&nh| !nh.is_multiple_of(ws))
                        || (hy.has_mtp
                            && hy.nextn_head_count > 0
                            && !hy.nextn_head_count.is_multiple_of(ws))
                    {
                        return Err(ModelError::Unsupported(format!(
                            "TP={ws} Hy4Flash requires all layer head counts divisible by {ws}"
                        )));
                    }
                } else if !cfg.n_heads.is_multiple_of(ws) || !cfg.n_kv_heads.is_multiple_of(ws) {
                    return Err(ModelError::Unsupported(format!(
                        "TP={ws} requires n_heads ({}) and n_kv_heads ({}) divisible by {ws}",
                        cfg.n_heads, cfg.n_kv_heads
                    )));
                }
                if cfg.arch == crate::config::ModelArch::Gemma4 {
                    let g4 = &cfg.frontier.gemma4;
                    if !g4.n_kv_heads_swa.is_multiple_of(ws)
                        || !g4.n_kv_heads_global.is_multiple_of(ws)
                    {
                        return Err(ModelError::Unsupported(format!(
                            "TP={ws} Gemma4 requires n_kv_heads_swa ({}) and n_kv_heads_global ({}) divisible by {ws}",
                            g4.n_kv_heads_swa, g4.n_kv_heads_global
                        )));
                    }
                }
                let vocab_sharded = (!cfg.tie_word_embeddings
                    || cfg.arch == crate::config::ModelArch::Gemma4)
                    && cfg.vocab_size.is_multiple_of(ws);
                let local_vocab = if vocab_sharded {
                    cfg.vocab_size / ws
                } else {
                    cfg.vocab_size
                };
                let vocab_offset = if vocab_sharded { rank * local_vocab } else { 0 };
                Ok(Self {
                    comm,
                    mode,
                    layer_range: 0..cfg.n_layers,
                    vocab_offset,
                    local_vocab,
                    vocab_sharded,
                })
            }
            ParallelMode::PipelineParallel => {
                let range = compute_layer_range(cfg.n_layers, rank, ws, layer_split)?;
                Ok(Self {
                    comm,
                    mode,
                    layer_range: range,
                    vocab_offset: 0,
                    local_vocab: cfg.vocab_size,
                    vocab_sharded: false,
                })
            }
            ParallelMode::None => unreachable!(),
        }
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.comm.rank()
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.comm.world_size()
    }

    #[inline]
    pub fn is_tp(&self) -> bool {
        self.mode == ParallelMode::TensorParallel && self.world_size() > 1
    }

    #[inline]
    pub fn is_pp(&self) -> bool {
        self.mode == ParallelMode::PipelineParallel && self.world_size() > 1
    }
}

pub fn compute_layer_range(
    n_layers: usize,
    rank: usize,
    world_size: usize,
    layer_split: Option<&[usize]>,
) -> Result<Range<usize>> {
    if let Some(counts) = layer_split {
        if counts.len() != world_size || counts.iter().sum::<usize>() != n_layers {
            return Err(ModelError::Unsupported(format!(
                "layer_split {counts:?} must have {world_size} entries summing to {n_layers}"
            )));
        }
        let start: usize = counts[..rank].iter().sum();
        return Ok(start..start + counts[rank]);
    }
    let base = n_layers / world_size;
    let rem = n_layers % world_size;
    let start = rank * base + rank.min(rem);
    let len = base + usize::from(rank < rem);
    Ok(start..start + len)
}
