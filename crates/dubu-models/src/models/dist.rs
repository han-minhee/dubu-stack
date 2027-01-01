use std::ops::Range;
use std::sync::Arc;

use dubu_dist::dist::{
    CommBackend, HeteroPolicy, LayerSplitPlan, ParallelMode, compute_heterogeneous_layer_split,
    recommend_parallel_mode,
};

use crate::models::config::{ModelConfig, ModelError, Result};

/// Distributed execution topology and shard assignment for `TransformerModel`.
#[derive(Clone)]
pub struct DistContext {
    pub comm: Arc<dyn CommBackend>,
    pub mode: ParallelMode,
    pub layer_range: Range<usize>,
    pub vocab_offset: usize,
    pub local_vocab: usize,
    pub vocab_sharded: bool,
    pub hetero_plan: Option<LayerSplitPlan>,
}

fn tp_heads_supported(cfg: &ModelConfig, ws: usize) -> bool {
    if cfg.arch == crate::models::config::ModelArch::Hy4Flash {
        let hy = &cfg.frontier.hy4;
        cfg.n_heads.is_multiple_of(ws)
            && hy.head_counts.iter().all(|&nh| nh.is_multiple_of(ws))
            && (!hy.has_mtp || hy.nextn_head_count == 0 || hy.nextn_head_count.is_multiple_of(ws))
    } else if cfg.arch == crate::models::config::ModelArch::Ernie55 {
        let e55 = &cfg.frontier.ernie55;
        cfg.n_heads.is_multiple_of(ws)
            && e55.o_groups.is_multiple_of(ws)
            && (cfg.n_experts == 0 || cfg.expert_intermediate_size.is_multiple_of(ws))
            && (cfg.frontier.n_layer_dense_lead == 0 || cfg.intermediate_size.is_multiple_of(ws))
    } else if cfg.arch == crate::models::config::ModelArch::NemoChonk {
        let nc = &cfg.frontier.nemochonk;
        cfg.n_heads.is_multiple_of(ws)
            && nc.ssm_n_heads.is_multiple_of(ws)
            && nc
                .layer_ffn_len
                .iter()
                .all(|&n| n == 0 || n.is_multiple_of(ws))
            && nc
                .layer_expert_ffn_len
                .iter()
                .all(|&n| n == 0 || n.is_multiple_of(ws))
    } else if !cfg.n_heads.is_multiple_of(ws) || !cfg.n_kv_heads.is_multiple_of(ws) {
        false
    } else if cfg.arch == crate::models::config::ModelArch::Gemma4 {
        let g4 = &cfg.frontier.gemma4;
        g4.n_kv_heads_swa.is_multiple_of(ws) && g4.n_kv_heads_global.is_multiple_of(ws)
    } else if matches!(
        cfg.arch,
        crate::models::config::ModelArch::Inkling2 | crate::models::config::ModelArch::Inkling2Loop
    ) {
        cfg.n_experts == 0 || cfg.expert_intermediate_size.is_multiple_of(ws)
    } else if !cfg.arch.is_frontier() {
        cfg.n_experts == 0 && cfg.intermediate_size.is_multiple_of(ws)
    } else {
        true
    }
}

impl DistContext {
    pub fn new(
        comm: Arc<dyn CommBackend>,
        mode: ParallelMode,
        cfg: &ModelConfig,
        layer_split: Option<&[usize]>,
    ) -> Result<Self> {
        Self::new_with_policy(
            comm,
            mode,
            cfg,
            layer_split,
            HeteroPolicy::Balanced,
            cfg.max_context_len.clamp(512, 8192),
        )
    }

    pub fn new_with_policy(
        comm: Arc<dyn CommBackend>,
        mode: ParallelMode,
        cfg: &ModelConfig,
        layer_split: Option<&[usize]>,
        policy: HeteroPolicy,
        kv_context_len: usize,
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
                hetero_plan: None,
            });
        }

        let resolved_mode = match mode {
            ParallelMode::Auto => {
                let est = cfg.estimate_memory_for_pp(kv_context_len);
                let total_bytes = est
                    .embed_bytes
                    .saturating_add(est.lm_head_bytes)
                    .saturating_add(
                        (est.n_layers as u64)
                            .saturating_mul(est.per_layer_weight_bytes + est.kv_bytes_per_layer),
                    );
                let caps = comm.peer_capabilities();
                let rec = if caps.len() == ws {
                    recommend_parallel_mode(caps, total_bytes)
                } else {
                    ParallelMode::PipelineParallel
                };
                if rec == ParallelMode::TensorParallel && tp_heads_supported(cfg, ws) {
                    ParallelMode::TensorParallel
                } else {
                    ParallelMode::PipelineParallel
                }
            }
            other => other,
        };

        match resolved_mode {
            ParallelMode::TensorParallel => {
                if cfg.arch == crate::models::config::ModelArch::Hy4Flash {
                    let hy = &cfg.frontier.hy4;
                    if !cfg.n_heads.is_multiple_of(ws)
                        || !hy.head_counts.iter().all(|&nh| nh.is_multiple_of(ws))
                        || (hy.has_mtp
                            && hy.nextn_head_count > 0
                            && !hy.nextn_head_count.is_multiple_of(ws))
                    {
                        return Err(ModelError::Unsupported(format!(
                            "TP={ws} Hy4Flash requires all layer head counts divisible by {ws}"
                        )));
                    }
                } else if cfg.arch == crate::models::config::ModelArch::Ernie55 {
                    let e55 = &cfg.frontier.ernie55;
                    if !cfg.n_heads.is_multiple_of(ws)
                        || !e55.o_groups.is_multiple_of(ws)
                        || (cfg.n_experts > 0 && !cfg.expert_intermediate_size.is_multiple_of(ws))
                        || (cfg.frontier.n_layer_dense_lead > 0
                            && !cfg.intermediate_size.is_multiple_of(ws))
                    {
                        return Err(ModelError::Unsupported(format!(
                            "TP={ws} Ernie55 requires n_heads ({}), o_groups ({}), intermediate ({}), and expert_intermediate ({}) divisible by {ws}",
                            cfg.n_heads,
                            e55.o_groups,
                            cfg.intermediate_size,
                            cfg.expert_intermediate_size
                        )));
                    }
                } else if cfg.arch == crate::models::config::ModelArch::Ling3 {
                    let l3 = &cfg.frontier.ling3;
                    if !cfg.n_heads.is_multiple_of(ws)
                        || !l3.kda_num_heads.is_multiple_of(ws)
                        || (cfg.n_experts > 0 && !cfg.expert_intermediate_size.is_multiple_of(ws))
                        || (cfg.frontier.n_layer_dense_lead > 0
                            && !cfg.intermediate_size.is_multiple_of(ws))
                        || (cfg.frontier.has_shared_expert
                            && !cfg.frontier.shared_intermediate_size.is_multiple_of(ws))
                    {
                        return Err(ModelError::Unsupported(format!(
                            "TP={ws} Ling3 requires n_heads ({}), kda_num_heads ({}), dense ({}), shared ({}), and expert_intermediate ({}) divisible by {ws}",
                            cfg.n_heads,
                            l3.kda_num_heads,
                            cfg.intermediate_size,
                            cfg.frontier.shared_intermediate_size,
                            cfg.expert_intermediate_size
                        )));
                    }
                } else if cfg.arch == crate::models::config::ModelArch::NemoChonk {
                    let nc = &cfg.frontier.nemochonk;
                    if !cfg.n_heads.is_multiple_of(ws)
                        || !nc.ssm_n_heads.is_multiple_of(ws)
                        || !nc
                            .layer_ffn_len
                            .iter()
                            .all(|&n| n == 0 || n.is_multiple_of(ws))
                        || !nc
                            .layer_expert_ffn_len
                            .iter()
                            .all(|&n| n == 0 || n.is_multiple_of(ws))
                    {
                        return Err(ModelError::Unsupported(format!(
                            "TP={ws} NemoChonk requires n_heads ({}), ssm_n_heads ({}), and layer FFN widths divisible by {ws}",
                            cfg.n_heads, nc.ssm_n_heads
                        )));
                    }
                } else if cfg.arch == crate::models::config::ModelArch::DeepSeekV41 {
                    let ds = &cfg.frontier.deepseek41;
                    if !cfg.n_heads.is_multiple_of(ws)
                        || !ds.o_groups.max(1).is_multiple_of(ws)
                        || (cfg.n_experts > 0 && !cfg.expert_intermediate_size.is_multiple_of(ws))
                    {
                        return Err(ModelError::Unsupported(format!(
                            "TP={ws} DeepSeekV41 requires n_heads ({}), o_groups ({}), and expert_intermediate ({}) divisible by {ws}",
                            cfg.n_heads, ds.o_groups, cfg.expert_intermediate_size
                        )));
                    }
                } else if !cfg.n_heads.is_multiple_of(ws) || !cfg.n_kv_heads.is_multiple_of(ws) {
                    return Err(ModelError::Unsupported(format!(
                        "TP={ws} requires n_heads ({}) and n_kv_heads ({}) divisible by {ws}",
                        cfg.n_heads, cfg.n_kv_heads
                    )));
                }
                if cfg.arch == crate::models::config::ModelArch::Gemma4 {
                    let g4 = &cfg.frontier.gemma4;
                    if !g4.n_kv_heads_swa.is_multiple_of(ws)
                        || !g4.n_kv_heads_global.is_multiple_of(ws)
                    {
                        return Err(ModelError::Unsupported(format!(
                            "TP={ws} Gemma4 requires n_kv_heads_swa ({}) and n_kv_heads_global ({}) divisible by {ws}",
                            g4.n_kv_heads_swa, g4.n_kv_heads_global
                        )));
                    }
                } else if !cfg.arch.is_frontier() {
                    if cfg.n_experts > 0 {
                        return Err(ModelError::Unsupported(
                            "TP for Standard MoE models is not yet supported".to_owned(),
                        ));
                    }
                    if !cfg.intermediate_size.is_multiple_of(ws) {
                        return Err(ModelError::Unsupported(format!(
                            "TP={ws} requires intermediate_size ({}) divisible by {ws}",
                            cfg.intermediate_size
                        )));
                    }
                } else if matches!(
                    cfg.arch,
                    crate::models::config::ModelArch::Inkling2
                        | crate::models::config::ModelArch::Inkling2Loop
                ) && cfg.n_experts > 0
                    && !cfg.expert_intermediate_size.is_multiple_of(ws)
                {
                    return Err(ModelError::Unsupported(format!(
                        "TP={ws} Inkling2 requires expert_intermediate_size ({}) divisible by {ws}",
                        cfg.expert_intermediate_size
                    )));
                }
                let vocab_sharded = (!cfg.tie_word_embeddings
                    || cfg.arch == crate::models::config::ModelArch::Gemma4
                    || !cfg.arch.is_frontier())
                    && cfg.arch != crate::models::config::ModelArch::DeepSeekV41
                    && cfg.vocab_size.is_multiple_of(ws);
                let local_vocab = if vocab_sharded {
                    cfg.vocab_size / ws
                } else {
                    cfg.vocab_size
                };
                let vocab_offset = if vocab_sharded { rank * local_vocab } else { 0 };
                Ok(Self {
                    comm,
                    mode: resolved_mode,
                    layer_range: 0..cfg.n_layers,
                    vocab_offset,
                    local_vocab,
                    vocab_sharded,
                    hetero_plan: None,
                })
            }
            ParallelMode::PipelineParallel => {
                let (range, hetero_plan) = if let Some(split) = layer_split {
                    (
                        compute_layer_range(cfg.n_layers, rank, ws, Some(split))?,
                        None,
                    )
                } else if comm.peer_capabilities().len() == ws {
                    let est = cfg.estimate_memory_for_pp(kv_context_len);
                    let plan =
                        compute_heterogeneous_layer_split(&est, comm.peer_capabilities(), policy)
                            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
                    let range = compute_layer_range(cfg.n_layers, rank, ws, Some(&plan.counts))?;
                    (range, Some(plan))
                } else {
                    (compute_layer_range(cfg.n_layers, rank, ws, None)?, None)
                };
                Ok(Self {
                    comm,
                    mode: resolved_mode,
                    layer_range: range,
                    vocab_offset: 0,
                    local_vocab: cfg.vocab_size,
                    vocab_sharded: false,
                    hetero_plan,
                })
            }
            ParallelMode::None | ParallelMode::Auto => unreachable!(),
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
