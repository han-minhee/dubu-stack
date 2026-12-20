#![allow(clippy::assign_op_pattern, clippy::unnecessary_cast)]

use std::sync::Arc;
use std::time::Instant;

use cubecl::prelude::*;
use dubu_dist::{CommBackend, ParallelMode};
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, gemv, norm, rope, sampling, uma_quant_kernels,
};
use dubu_kv::{PagedKvCache, SequenceKv};

use crate::config::{ModelConfig, Result};
use crate::dist::DistContext;
use crate::lora::{LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext};
use crate::scope::{
    LayerOpBreakdown, LayerSpec, ScopedForwardOptions, ScopedForwardOutput, ScopedRunControl,
};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{FfnWeights, LoadOptions, ModelWeightsVariant, TransformerWeights};

fn try_fused_dense_gate_up_swiglu(
    dev: &UmaDevice,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    normed: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
) -> bool {
    if dev.supports_f16
        && batch == 1
        && let (
            WeightMatrix::Q4KSoA {
                qs: g_qs,
                scales_mins: g_sm,
                rows: g_rows,
                cols: g_cols,
            },
            WeightMatrix::Q4KSoA {
                qs: u_qs,
                scales_mins: u_sm,
                rows: u_rows,
                cols: u_cols,
            },
        ) = (gate, up)
        && *g_rows == *u_rows
        && *g_cols == h
        && *u_cols == h
        && h >= 256
        && h.is_multiple_of(256)
        && g_qs.len.is_multiple_of(4)
        && u_qs.len.is_multiple_of(4)
        && normed.len.is_multiple_of(4)
    {
        gemv::gemv_q4k_soa_gate_up_swiglu(
            dev, g_qs, g_sm, u_qs, u_sm, normed, out, *g_rows, h, batch,
        );
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn try_fused_qk_proj(
    dev: &UmaDevice,
    q_proj: &WeightMatrix,
    k_proj: &WeightMatrix,
    x: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    batch: usize,
    cols: usize,
) -> bool {
    if batch == 1
        && cols >= 256
        && cols.is_multiple_of(256)
        && x.len.is_multiple_of(4)
        && let (
            WeightMatrix::Q4KSoA {
                qs: q_qs,
                scales_mins: q_sm,
                rows: q_rows,
                cols: q_cols,
            },
            WeightMatrix::Q4KSoA {
                qs: k_qs,
                scales_mins: k_sm,
                rows: k_rows,
                cols: k_cols,
            },
        ) = (q_proj, k_proj)
        && *q_cols == cols
        && *k_cols == cols
        && q_qs.len.is_multiple_of(4)
        && k_qs.len.is_multiple_of(4)
    {
        gemv::gemv_q4k_soa_dual(
            dev, q_qs, q_sm, *q_rows, k_qs, k_sm, *k_rows, x, q_out, k_out, cols, batch,
        );
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn tp_allreduce_residual_and_optional_norm(
    dev: &UmaDevice,
    tp_dist: Option<&DistContext>,
    delta: &GpuBuffer,
    next_norm: Option<&GpuBuffer>,
    scratch: &mut ExecutionScratch,
    batch: usize,
    h: usize,
    eps: f32,
) -> Result<()> {
    let len = batch * h;
    if let Some(d) = tp_dist {
        if let Some(rx_buf) =
            crate::arch::dist_exchange_gpu_bf16_peer(dev, &*d.comm, delta, scratch, len)?
        {
            if let Some(nw) = next_norm {
                norm::fused_add_comm_bf16_rms_norm(
                    dev,
                    &scratch.residual,
                    delta,
                    &rx_buf,
                    nw,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
            } else {
                uma_quant_kernels::add_residual_comm_bf16_u32(
                    dev,
                    &scratch.residual,
                    delta,
                    &rx_buf,
                    len,
                );
            }
            return Ok(());
        }
        crate::arch::dist_tp_allreduce_gpu_inplace(dev, &*d.comm, delta, scratch, len)?;
    }
    if let Some(nw) = next_norm {
        norm::fused_add_rms_norm(
            dev,
            &scratch.residual,
            delta,
            nw,
            &scratch.normed,
            batch,
            h,
            eps,
        );
    } else {
        add_residual(dev, &scratch.residual, delta, len);
    }
    Ok(())
}

#[cube(launch_unchecked)]
fn add_bias_rows_kernel(buf: &mut [f32], bias: &[f32], cols: u32, batch: u32) {
    let idx = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    let total = (batch as usize) * cols_u;
    if idx < total {
        buf[idx] = buf[idx] + bias[idx % cols_u];
    }
}

#[cube(launch_unchecked)]
fn add_residual_kernel(dst: &mut [f32], src: &[f32], len: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (len as usize) {
        dst[idx] = dst[idx] + src[idx];
    }
}

#[cube(launch_unchecked)]
fn slice_last_row_kernel(src: &[f32], dst: &mut [f32], last_row: u32, cols: u32) {
    let idx = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    if idx < cols_u {
        dst[idx] = src[(last_row as usize) * cols_u + idx];
    }
}

#[cube(launch_unchecked)]
fn mean_pool_rows_kernel(src: &[f32], dst: &mut [f32], batch: u32, cols: u32) {
    let col = ABSOLUTE_POS as usize;
    let cols_u = cols as usize;
    let batch_u = batch as usize;
    if col < cols_u {
        let mut sum = 0.0f32;
        for b in 0..batch_u {
            sum += src[b * cols_u + col];
        }
        dst[col] = sum / f32::cast_from(batch);
    }
}

fn add_bias_rows(dev: &UmaDevice, buf: &GpuBuffer, bias: &GpuBuffer, batch: usize, cols: usize) {
    let total = batch * cols;
    let cubes = (total as u32).div_ceil(256);
    unsafe {
        add_bias_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            buf.as_arg(),
            bias.as_arg(),
            cols as u32,
            batch as u32,
        );
    }
    dev.record_launch();
}

fn add_residual(dev: &UmaDevice, dst: &GpuBuffer, src: &GpuBuffer, len: usize) {
    let cubes = (len as u32).div_ceil(256);
    unsafe {
        add_residual_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(256),
            dst.as_arg(),
            src.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
}

/// Complete Transformer model running end-to-end on CubeCL UMA kernels.
pub struct TransformerModel {
    pub dev: UmaDevice,
    pub config: ModelConfig,
    pub weights: TransformerWeights,
    pub dist: Option<DistContext>,
    pub npu: Option<Arc<dubu_npu::NpuSession>>,
    pub original_n_layers: usize,
    pub lora: LoraRegistry,
}

/// Optional `(comm, parallel_mode, layer_split)` configuration for distributed loading.
pub type DistLoadSpec = (Arc<dyn CommBackend>, ParallelMode, Option<Vec<usize>>);

impl TransformerModel {
    pub fn from_gguf(
        dev: UmaDevice,
        gguf: &dubu_gguf::GgufFile,
        opts: &LoadOptions,
    ) -> Result<Self> {
        Self::from_gguf_dist(dev, gguf, opts, None)
    }

    pub fn from_gguf_dist(
        dev: UmaDevice,
        gguf: &dubu_gguf::GgufFile,
        opts: &LoadOptions,
        dist_cfg: Option<DistLoadSpec>,
    ) -> Result<Self> {
        Self::from_gguf_scoped(dev, gguf, opts, dist_cfg, None)
    }

    pub fn from_gguf_scoped(
        dev: UmaDevice,
        gguf: &dubu_gguf::GgufFile,
        opts: &LoadOptions,
        dist_cfg: Option<DistLoadSpec>,
        max_layers: Option<usize>,
    ) -> Result<Self> {
        Self::from_gguf_scoped_with_policy(
            dev,
            gguf,
            opts,
            dist_cfg,
            max_layers,
            dubu_dist::HeteroPolicy::Balanced,
            4096,
        )
    }

    pub fn from_gguf_scoped_with_policy(
        dev: UmaDevice,
        gguf: &dubu_gguf::GgufFile,
        opts: &LoadOptions,
        dist_cfg: Option<DistLoadSpec>,
        max_layers: Option<usize>,
        hetero_policy: dubu_dist::HeteroPolicy,
        kv_context_len: usize,
    ) -> Result<Self> {
        let mut config = ModelConfig::from_gguf(gguf)?;
        let original_n_layers = max_layers.map_or(config.n_layers, |k| config.truncate_layers(k));
        let dist = match dist_cfg {
            Some((comm, mode, split)) if comm.world_size() > 1 && mode != ParallelMode::None => {
                Some(DistContext::new_with_policy(
                    comm,
                    mode,
                    &config,
                    split.as_deref(),
                    hetero_policy,
                    kv_context_len,
                )?)
            }
            _ => None,
        };
        let weights = TransformerWeights::load_dist(&dev, gguf, &config, opts, dist.as_ref())?;
        Ok(Self {
            dev,
            config,
            weights,
            dist,
            npu: None,
            original_n_layers,
            lora: LoraRegistry::new(),
        })
    }

    pub fn from_uma_shard_dist(
        dev: UmaDevice,
        shard: &dubu_core::DubuShardFile,
        opts: &LoadOptions,
        dist_cfg: Option<DistLoadSpec>,
    ) -> Result<Self> {
        Self::from_uma_shard_scoped(dev, shard, opts, dist_cfg, None)
    }

    pub fn from_uma_shard_scoped(
        dev: UmaDevice,
        shard: &dubu_core::DubuShardFile,
        opts: &LoadOptions,
        dist_cfg: Option<DistLoadSpec>,
        max_layers: Option<usize>,
    ) -> Result<Self> {
        Self::from_uma_shard_scoped_with_policy(
            dev,
            shard,
            opts,
            dist_cfg,
            max_layers,
            dubu_dist::HeteroPolicy::Balanced,
            4096,
        )
    }

    pub fn from_uma_shard_scoped_with_policy(
        dev: UmaDevice,
        shard: &dubu_core::DubuShardFile,
        opts: &LoadOptions,
        dist_cfg: Option<DistLoadSpec>,
        max_layers: Option<usize>,
        hetero_policy: dubu_dist::HeteroPolicy,
        kv_context_len: usize,
    ) -> Result<Self> {
        let cfg_val = shard.header.metadata_json.get("config").ok_or_else(|| {
            crate::config::ModelError::Unsupported("dubu file missing metadata config".into())
        })?;
        let mut config: ModelConfig = serde_json::from_value(cfg_val.clone()).map_err(|e| {
            crate::config::ModelError::Unsupported(format!("invalid dubu config json: {e}"))
        })?;
        let original_n_layers = max_layers.map_or(config.n_layers, |k| config.truncate_layers(k));
        let dist = match dist_cfg {
            Some((comm, mode, split)) if comm.world_size() > 1 && mode != ParallelMode::None => {
                Some(DistContext::new_with_policy(
                    comm,
                    mode,
                    &config,
                    split.as_deref(),
                    hetero_policy,
                    kv_context_len,
                )?)
            }
            _ => None,
        };
        let weights =
            TransformerWeights::load_uma_shard_dist(&dev, shard, &config, opts, dist.as_ref())?;
        Ok(Self {
            dev,
            config,
            weights,
            dist,
            npu: None,
            original_n_layers,
            lora: LoraRegistry::new(),
        })
    }

    pub fn set_npu_session(&mut self, npu: Option<Arc<dubu_npu::NpuSession>>) {
        self.npu = npu;
    }

    pub fn supports_batch_verify(&self) -> bool {
        matches!(self.weights.variant, ModelWeightsVariant::Standard) && self.dist.is_none()
    }

    /// Structural & weight-footprint metadata for every loaded layer.
    pub fn layer_specs(&self) -> Vec<LayerSpec> {
        match &self.weights.variant {
            ModelWeightsVariant::Standard => self
                .weights
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let attn_b = l.q_proj.gpu_bytes()
                        + l.k_proj.gpu_bytes()
                        + l.v_proj.gpu_bytes()
                        + l.o_proj.gpu_bytes();
                    let (kind, ffn_w, ffn_a) = match &l.ffn {
                        FfnWeights::Dense { gate, up, down } => {
                            let b = gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes();
                            ("standard-dense".to_owned(), b, b)
                        }
                        FfnWeights::Moe { router, experts } => {
                            let total_exp: u64 = experts
                                .iter()
                                .map(|ex| {
                                    ex.gate.gpu_bytes() + ex.up.gpu_bytes() + ex.down.gpu_bytes()
                                })
                                .sum();
                            let active_exp = experts.first().map_or(0, |ex| {
                                (ex.gate.gpu_bytes() + ex.up.gpu_bytes() + ex.down.gpu_bytes())
                                    * (self.config.n_experts_used as u64)
                            });
                            (
                                "standard-moe".to_owned(),
                                router.gpu_bytes() + total_exp,
                                router.gpu_bytes() + active_exp,
                            )
                        }
                    };
                    LayerSpec {
                        layer_idx: idx,
                        layer_kind: kind,
                        weight_bytes: attn_b + ffn_w,
                        active_decode_bytes: attn_b + ffn_a,
                    }
                })
                .collect(),
            ModelWeightsVariant::MiniMaxM3(w) => w
                .layers
                .iter()
                .map(|l| {
                    let attn_b = l.wq.gpu_bytes()
                        + l.wk.gpu_bytes()
                        + l.wv.gpu_bytes()
                        + l.wo.gpu_bytes()
                        + l.index_q_proj.as_ref().map_or(0, |m| m.gpu_bytes())
                        + l.index_k_proj.as_ref().map_or(0, |m| m.gpu_bytes());
                    let active_b = attn_b + l.ffn.gpu_bytes(self.config.n_experts_used);
                    let kind = match (&l.ffn, l.is_msa) {
                        (crate::arch::minimax_m3::MiniMaxM3FfnWeights::Dense { .. }, _) => {
                            "minimax-dense"
                        }
                        (_, true) => "minimax-moe-msa",
                        (_, false) => "minimax-moe",
                    };
                    LayerSpec {
                        layer_idx: l.global_layer_idx,
                        layer_kind: kind.to_owned(),
                        weight_bytes: active_b,
                        active_decode_bytes: active_b,
                    }
                })
                .collect(),
            ModelWeightsVariant::Hy4Flash(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let b = l.gpu_bytes();
                    let kind = if l.mla.is_swa {
                        "hy4-mla-swa"
                    } else if l.mla.indexer.is_some() {
                        "hy4-mla-kpool"
                    } else {
                        "hy4-mla"
                    };
                    LayerSpec {
                        layer_idx: idx,
                        layer_kind: kind.to_owned(),
                        weight_bytes: b,
                        active_decode_bytes: b,
                    }
                })
                .collect(),
            ModelWeightsVariant::Qwen4(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let is_qsa =
                        matches!(&l.attn, crate::arch::qwen4::Qwen4AttnWeights::Qsa { .. });
                    let b = l.gpu_bytes(self.config.n_experts_used);
                    LayerSpec {
                        layer_idx: idx,
                        layer_kind: if is_qsa {
                            "qwen4-qsa".to_owned()
                        } else {
                            "qwen4-deltanet".to_owned()
                        },
                        weight_bytes: b,
                        active_decode_bytes: b,
                    }
                })
                .collect(),
            ModelWeightsVariant::Gemma4(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let b = crate::arch::gemma4::gemma4_layer_active_bytes(
                        l,
                        self.config.n_experts_used,
                    );
                    let kind = if !l.has_kv_write {
                        "gemma4-shared-kv"
                    } else if l.is_swa {
                        "gemma4-swa"
                    } else {
                        "gemma4-global"
                    };
                    LayerSpec {
                        layer_idx: idx,
                        layer_kind: kind.to_owned(),
                        weight_bytes: b,
                        active_decode_bytes: b,
                    }
                })
                .collect(),
            ModelWeightsVariant::DeepSeekV41(w) => {
                let n = self.config.n_layers.max(1);
                let per = w.gpu_bytes(self.config.n_experts_used) / n as u64;
                (0..self.config.n_layers)
                    .map(|idx| LayerSpec {
                        layer_idx: idx,
                        layer_kind: "deepseek41".to_owned(),
                        weight_bytes: per,
                        active_decode_bytes: per,
                    })
                    .collect()
            }
            ModelWeightsVariant::Inkling2(w) => {
                let n = self.config.n_layers.max(1);
                let ink = &self.config.frontier.inkling2;
                let per = w.gpu_bytes(
                    self.config.n_experts_used,
                    ink.n_passes,
                    ink.core_start,
                    ink.core_end,
                ) / n as u64;
                (0..self.config.n_layers)
                    .map(|idx| LayerSpec {
                        layer_idx: idx,
                        layer_kind: "inkling2".to_owned(),
                        weight_bytes: per,
                        active_decode_bytes: per,
                    })
                    .collect()
            }
            ModelWeightsVariant::Ernie55(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let b = l.gpu_bytes(self.config.n_experts_used);
                    let kind = match &l.attn {
                        crate::arch::ernie55::Ernie55AttnWeights::Hca { .. } => "ernie55-hca",
                        crate::arch::ernie55::Ernie55AttnWeights::Mla { .. } => "ernie55-mla-dsa",
                    };
                    LayerSpec {
                        layer_idx: idx,
                        layer_kind: kind.to_owned(),
                        weight_bytes: b,
                        active_decode_bytes: b,
                    }
                })
                .collect(),
            ModelWeightsVariant::NemoChonk(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let wb = l.gpu_bytes();
                    let ab = l.active_decode_bytes(self.config.n_experts_used);
                    let kind = match &l.attn {
                        crate::arch::nemochonk::NemoChonkAttnWeights::Gdp { .. } => "nemochonk-gdp",
                        crate::arch::nemochonk::NemoChonkAttnWeights::Mqa { .. } => {
                            "nemochonk-mqa-dsa"
                        }
                    };
                    LayerSpec {
                        layer_idx: idx,
                        layer_kind: kind.to_owned(),
                        weight_bytes: wb,
                        active_decode_bytes: ab,
                    }
                })
                .collect(),
            ModelWeightsVariant::MuseGlimmer(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let wb = l.gpu_bytes();
                    LayerSpec {
                        layer_idx: idx,
                        layer_kind: if l.is_swa {
                            "muse-glimmer-swa"
                        } else {
                            "muse-glimmer-global"
                        }
                        .to_owned(),
                        weight_bytes: wb,
                        active_decode_bytes: wb,
                    }
                })
                .collect(),
        }
    }

    /// Seed `scratch.residual` from token embeddings (used before isolated single-layer loops).
    pub fn seed_residual_from_tokens(
        &self,
        tokens: &[u32],
        scratch: &mut ExecutionScratch,
    ) -> Result<()> {
        let batch = tokens.len();
        let h = self.config.hidden_size;
        match &self.weights.variant {
            ModelWeightsVariant::Qwen4(_) => {
                let hc = self.config.frontier.qwen4.hc_mult.max(1);
                self.weights
                    .token_embd
                    .embed_gather_tokens(&self.dev, tokens, &scratch.x);
                dubu_kernels::hyperconn::hc_expand_init(
                    &self.dev,
                    &scratch.x,
                    &scratch.residual,
                    batch,
                    hc,
                    h,
                );
            }
            ModelWeightsVariant::NemoChonk(_) => {
                let hc = self.config.frontier.nemochonk.hc_mult.max(1);
                self.weights
                    .token_embd
                    .embed_gather_tokens(&self.dev, tokens, &scratch.x);
                dubu_kernels::hyperconn::hc_expand_init(
                    &self.dev,
                    &scratch.x,
                    &scratch.residual,
                    batch,
                    hc,
                    h,
                );
            }
            ModelWeightsVariant::Gemma4(_) => {
                self.weights
                    .token_embd
                    .embed_gather_tokens(&self.dev, tokens, &scratch.residual);
                activation::scale_inplace(
                    &self.dev,
                    &scratch.residual,
                    batch * h,
                    self.config.frontier.gemma4.embed_scale,
                );
            }
            ModelWeightsVariant::MuseGlimmer(_) => {
                self.weights
                    .token_embd
                    .embed_gather_tokens(&self.dev, tokens, &scratch.residual);
                norm::rms_norm_no_weight(
                    &self.dev,
                    &scratch.residual,
                    &scratch.residual,
                    batch,
                    h,
                    self.config.rms_norm_eps,
                );
            }
            _ => {
                self.weights
                    .token_embd
                    .embed_gather_tokens(&self.dev, tokens, &scratch.residual);
            }
        }
        self.dev.sync()?;
        Ok(())
    }

    /// Approximate bytes streamed from UMA RAM per generated token (for bandwidth telemetry).
    pub fn bytes_per_decode_token(&self) -> u64 {
        let mut total = match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                let mut t = 0u64;
                for l in &self.weights.layers {
                    t += l.q_proj.gpu_bytes()
                        + l.k_proj.gpu_bytes()
                        + l.v_proj.gpu_bytes()
                        + l.o_proj.gpu_bytes();
                    match &l.ffn {
                        FfnWeights::Dense { gate, up, down } => {
                            t += gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes();
                        }
                        FfnWeights::Moe { router, experts } => {
                            t += router.gpu_bytes();
                            if let Some(ex) = experts.first() {
                                let per_expert =
                                    ex.gate.gpu_bytes() + ex.up.gpu_bytes() + ex.down.gpu_bytes();
                                t += per_expert * (self.config.n_experts_used as u64);
                            }
                        }
                    }
                }
                t
            }
            ModelWeightsVariant::Qwen4(w) => w.gpu_bytes(self.config.n_experts_used),
            ModelWeightsVariant::Gemma4(w) => w.gpu_bytes(self.config.n_experts_used),
            ModelWeightsVariant::DeepSeekV41(w) => w.gpu_bytes(self.config.n_experts_used),
            ModelWeightsVariant::Inkling2(w) => {
                let ink = &self.config.frontier.inkling2;
                w.gpu_bytes(
                    self.config.n_experts_used,
                    ink.n_passes,
                    ink.core_start,
                    ink.core_end,
                )
            }
            ModelWeightsVariant::MiniMaxM3(w) => w.gpu_bytes(self.config.n_experts_used),
            ModelWeightsVariant::Hy4Flash(w) => w.gpu_bytes(),
            ModelWeightsVariant::Ernie55(w) => w.gpu_bytes(self.config.n_experts_used),
            ModelWeightsVariant::NemoChonk(w) => w.active_decode_bytes(self.config.n_experts_used),
            ModelWeightsVariant::MuseGlimmer(w) => w.active_decode_bytes(),
        };
        total += self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd)
            .gpu_bytes();
        total
    }

    /// Approximate total UMA bytes streamed per decode token across the cluster.
    pub fn cluster_bytes_per_decode_token(&self) -> u64 {
        let local_total = self.bytes_per_decode_token();
        let Some(d) = self.dist.as_ref() else {
            return local_total;
        };
        let ws = d.world_size().max(1) as u64;
        let lm_head_b = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd)
            .gpu_bytes();
        let local_layers_b = local_total.saturating_sub(lm_head_b);
        if d.is_tp() {
            local_layers_b * ws
                + if d.vocab_sharded {
                    lm_head_b * ws
                } else {
                    lm_head_b
                }
        } else if d.is_pp() {
            (local_layers_b * self.config.n_layers.max(1) as u64)
                / d.layer_range.len().max(1) as u64
                + lm_head_b
        } else {
            local_total
        }
    }

    fn run_layers(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<()> {
        let batch = tokens.len();
        assert!(batch > 0 && batch <= scratch.max_batch);
        kv.ensure_capacity(&self.dev, seq, start_pos + batch)?;

        self.weights
            .token_embd
            .embed_gather_tokens(&self.dev, tokens, &scratch.residual);

        let h = self.config.hidden_size;
        let eps = self.config.rms_norm_eps;
        let q_dim = self.config.q_dim();
        let kv_dim = self.config.kv_dim();
        let kv_q8 = kv.config.dtype.is_q8();
        let block_size = kv.config.block_size;
        let row_stride_u32 = kv.row_stride_u32;
        let mut attn_norm_ready = false;

        for (local_l_idx, layer) in self.weights.layers.iter().enumerate() {
            let l_idx = self.weights.layer_offset + local_l_idx;
            // 1. Attention RMSNorm (skipped when fused with previous layer's post-FFN residual add)
            if !attn_norm_ready {
                norm::rms_norm(
                    &self.dev,
                    &scratch.residual,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
            }
            attn_norm_ready = false;

            // 2. Q, K, V projections
            let npu_ref = self.npu.as_deref();
            if !try_fused_qk_proj(
                &self.dev,
                &layer.q_proj,
                &layer.k_proj,
                &scratch.normed,
                &scratch.q,
                &scratch.k,
                batch,
                h,
            ) {
                layer.q_proj.linear_maybe_npu(
                    &self.dev,
                    npu_ref,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.partial_scratch,
                    batch,
                );
                layer.k_proj.linear_maybe_npu(
                    &self.dev,
                    npu_ref,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            layer.v_proj.linear_maybe_npu(
                &self.dev,
                npu_ref,
                &scratch.normed,
                &scratch.v,
                &scratch.partial_scratch,
                batch,
            );

            if let Some(qb) = &layer.q_bias {
                add_bias_rows(&self.dev, &scratch.q, qb, batch, q_dim);
            }
            if let Some(kb) = &layer.k_bias {
                add_bias_rows(&self.dev, &scratch.k, kb, batch, kv_dim);
            }
            if let Some(vb) = &layer.v_bias {
                add_bias_rows(&self.dev, &scratch.v, vb, batch, kv_dim);
            }

            // 3. Fused (optional QK-RMSNorm) + RoPE + KV write
            rope::fused_rope_kv_write(
                &self.dev,
                &scratch.q,
                &scratch.k,
                &scratch.v,
                layer.q_norm.as_ref(),
                layer.k_norm.as_ref(),
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                start_pos,
                batch,
                self.config.n_heads,
                self.config.n_kv_heads,
                self.config.head_dim,
                block_size,
                row_stride_u32,
                self.config.rope_theta,
                eps,
                self.config.rope_neox,
                kv_q8,
            );

            // 4. FlashAttention
            attention::flash_attention_with_split(
                &self.dev,
                &scratch.q,
                &seq.gpu_table,
                &kv.k_layers[l_idx],
                &kv.v_layers[l_idx],
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                start_pos,
                batch,
                self.config.n_heads,
                self.config.n_kv_heads,
                self.config.head_dim,
                block_size,
                row_stride_u32,
                kv_q8,
            );

            // 5. O_proj + Fused Residual Add & FFN RMSNorm
            layer.o_proj.linear_maybe_npu(
                &self.dev,
                npu_ref,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                batch,
            );
            norm::fused_add_rms_norm(
                &self.dev,
                &scratch.residual,
                &scratch.x,
                &layer.ffn_norm,
                &scratch.normed,
                batch,
                h,
                eps,
            );

            // 6. FFN (Dense SwiGLU or MoE top-k SwiGLU)
            match &layer.ffn {
                FfnWeights::Dense { gate, up, down } => {
                    if !try_fused_dense_gate_up_swiglu(
                        &self.dev,
                        gate,
                        up,
                        &scratch.normed,
                        &scratch.gate,
                        batch,
                        h,
                    ) {
                        gate.linear_maybe_npu(
                            &self.dev,
                            npu_ref,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            batch,
                        );
                        up.linear_maybe_npu(
                            &self.dev,
                            npu_ref,
                            &scratch.normed,
                            &scratch.up,
                            &scratch.partial_scratch,
                            batch,
                        );
                        activation::fused_swiglu(
                            &self.dev,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.gate,
                            batch * self.config.intermediate_size,
                        );
                    }
                    down.linear_maybe_npu(
                        &self.dev,
                        npu_ref,
                        &scratch.gate,
                        &scratch.ffn_out,
                        &scratch.partial_scratch,
                        batch,
                    );
                    if let Some(next_layer) = self.weights.layers.get(local_l_idx + 1) {
                        norm::fused_add_rms_norm(
                            &self.dev,
                            &scratch.residual,
                            &scratch.ffn_out,
                            &next_layer.attn_norm,
                            &scratch.normed,
                            batch,
                            h,
                            eps,
                        );
                        attn_norm_ready = true;
                    } else {
                        add_residual(&self.dev, &scratch.residual, &scratch.ffn_out, batch * h);
                    }
                }
                FfnWeights::Moe { router, experts } => {
                    // Process MoE token-by-token using top-k routed experts.
                    for t in 0..batch {
                        let tok_norm = if batch == 1 {
                            scratch.normed.clone()
                        } else {
                            let tmp = self.dev.empty_f32(h);
                            unsafe {
                                slice_last_row_kernel::launch_unchecked(
                                    &self.dev.client,
                                    CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                                    CubeDim::new_1d(256),
                                    scratch.normed.as_arg(),
                                    tmp.as_arg(),
                                    t as u32,
                                    h as u32,
                                );
                            }
                            tmp
                        };
                        router.linear(
                            &self.dev,
                            &tok_norm,
                            &scratch.moe_router_logits,
                            &scratch.partial_scratch,
                            1,
                        );
                        activation::softmax_rows(
                            &self.dev,
                            &scratch.moe_router_logits,
                            &scratch.moe_probs,
                            1,
                            experts.len(),
                        );
                        let probs = self.dev.read_f32(&scratch.moe_probs)?;
                        let mut indexed: Vec<(usize, f32)> =
                            probs.into_iter().enumerate().collect();
                        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let k = self.config.n_experts_used.min(experts.len()).max(1);
                        let weight_sum: f32 =
                            indexed[..k].iter().map(|(_, w)| *w).sum::<f32>().max(1e-9);

                        sampling::zero_f32(&self.dev, &scratch.moe_accum, h);
                        for &(ex_id, raw_w) in &indexed[..k] {
                            let w = raw_w / weight_sum;
                            let ex = &experts[ex_id];
                            ex.gate.linear(
                                &self.dev,
                                &tok_norm,
                                &scratch.gate,
                                &scratch.partial_scratch,
                                1,
                            );
                            ex.up.linear(
                                &self.dev,
                                &tok_norm,
                                &scratch.up,
                                &scratch.partial_scratch,
                                1,
                            );
                            activation::fused_swiglu(
                                &self.dev,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.gate,
                                self.config.expert_intermediate_size,
                            );
                            ex.down.linear(
                                &self.dev,
                                &scratch.gate,
                                &scratch.ffn_out,
                                &scratch.partial_scratch,
                                1,
                            );
                            sampling::scale_add_f32(
                                &self.dev,
                                &scratch.moe_accum,
                                &scratch.ffn_out,
                                w,
                                h,
                            );
                        }
                        if batch == 1 {
                            add_residual(&self.dev, &scratch.residual, &scratch.moe_accum, h);
                        } else {
                            // Add into row `t` of residual via host slice update for simplicity.
                            let mut res_host = self.dev.read_f32(&scratch.residual)?;
                            let acc_host = self.dev.read_f32(&scratch.moe_accum)?;
                            for i in 0..h {
                                res_host[t * h + i] += acc_host[i];
                            }
                            scratch.residual = self.dev.create_f32(&res_host);
                        }
                    }
                }
            }
        }

        seq.seq_len = start_pos + batch;
        Ok(())
    }

    /// Run transformer forward pass and compute `logits` on GPU for the last token in `tokens`.
    pub fn forward_logits_gpu(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<()> {
        let lora_ctx = self
            .lora
            .active_default
            .as_deref()
            .and_then(|n| self.lora.get(n))
            .filter(|a| !a.exec_mode.is_merged())
            .map(LoraRuntimeContext::Single);
        self.forward_tokens_gpu_with_lora(tokens, kv, seq, start_pos, scratch, true, lora_ctx)
    }

    pub fn load_lora(
        &mut self,
        path: &std::path::Path,
        name: Option<String>,
        user_scale: f32,
        mode: LoraExecMode,
        dtype: Option<LoraDtype>,
    ) -> Result<String> {
        let adapter = LoraAdapter::load(&self.dev, path, name, user_scale, mode, dtype)?;
        let adapter_name = adapter.name.clone();
        if mode.is_merged()
            && let ModelWeightsVariant::Qwen4(w) = &mut self.weights.variant
        {
            w.merge_lora(&self.dev, &adapter, mode)?;
        }
        self.lora.insert(&self.dev, adapter)?;
        self.lora.active_default = Some(adapter_name.clone());
        Ok(adapter_name)
    }

    pub fn unload_lora(&mut self, name: &str) -> Result<bool> {
        if let ModelWeightsVariant::Qwen4(w) = &mut self.weights.variant
            && w.merged_lora_name.as_deref() == Some(name)
        {
            w.unmerge_lora();
        }
        Ok(self.lora.remove(&self.dev, name)?.is_some())
    }

    pub fn set_active_lora(
        &mut self,
        name: Option<String>,
        mode: Option<LoraExecMode>,
    ) -> Result<()> {
        if let Some(n) = &name {
            let m = mode
                .unwrap_or_else(|| self.lora.get(n).map_or(LoraExecMode::Auto, |a| a.exec_mode));
            if let ModelWeightsVariant::Qwen4(w) = &mut self.weights.variant {
                if m.is_merged() {
                    if let Some(ad) = self.lora.get(n) {
                        w.merge_lora(&self.dev, ad, m)?;
                    }
                } else {
                    w.unmerge_lora();
                }
            }
            if let Some(ad) = self.lora.adapters.get_mut(n) {
                ad.exec_mode = m;
            }
        } else if let ModelWeightsVariant::Qwen4(w) = &mut self.weights.variant {
            w.unmerge_lora();
        }
        self.lora.active_default = name;
        Ok(())
    }

    pub fn forward_tokens_gpu(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        compute_logits: bool,
    ) -> Result<()> {
        let lora_ctx = self
            .lora
            .active_default
            .as_deref()
            .and_then(|n| self.lora.get(n))
            .filter(|a| !a.exec_mode.is_merged())
            .map(LoraRuntimeContext::Single);
        self.forward_tokens_gpu_with_lora(
            tokens,
            kv,
            seq,
            start_pos,
            scratch,
            compute_logits,
            lora_ctx,
        )
    }

    /// Run transformer forward pass with optional explicit [`LoraRuntimeContext`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_gpu_with_lora(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        compute_logits: bool,
        lora: Option<LoraRuntimeContext<'_>>,
    ) -> Result<()> {
        if !compute_logits
            && matches!(
                self.weights.variant,
                ModelWeightsVariant::Standard
                    | ModelWeightsVariant::Qwen4(_)
                    | ModelWeightsVariant::Gemma4(_)
                    | ModelWeightsVariant::Inkling2(_)
                    | ModelWeightsVariant::MiniMaxM3(_)
                    | ModelWeightsVariant::Hy4Flash(_)
                    | ModelWeightsVariant::Ernie55(_)
                    | ModelWeightsVariant::NemoChonk(_)
                    | ModelWeightsVariant::MuseGlimmer(_)
            )
        {
            if let ModelWeightsVariant::Qwen4(w) = &self.weights.variant
                && lora.is_some()
            {
                let lm_head = self
                    .weights
                    .output
                    .as_ref()
                    .unwrap_or(&self.weights.token_embd);
                crate::arch::qwen4::gpu_forward_qwen4_into_scratch_with_lora_dist_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    None,
                    lora,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            let opts = ScopedForwardOptions {
                run_lm_head: false,
                ..ScopedForwardOptions::default()
            };
            let _ = self.forward_scoped(tokens, kv, seq, start_pos, scratch, &opts)?;
            return Ok(());
        }
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);

        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                if self.dist.is_some() {
                    let opts = ScopedForwardOptions::default();
                    let mut ctrl = ScopedRunControl::new(&opts);
                    return self.forward_standard_scoped(
                        tokens, kv, seq, start_pos, scratch, &mut ctrl, false, None,
                    );
                }
            }
            ModelWeightsVariant::Qwen4(w) => {
                crate::arch::qwen4::gpu_forward_qwen4_into_scratch_with_lora_dist_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    None,
                    lora,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::Gemma4(w) => {
                crate::arch::gemma4::gpu_forward_gemma4_into_scratch_dist_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::DeepSeekV41(w) => {
                crate::arch::deepseek41::gpu_forward_deepseek41_into_scratch_dist(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::Inkling2(w) => {
                crate::arch::inkling2::gpu_forward_inkling2_into_scratch_dist_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::MiniMaxM3(w) => {
                crate::arch::minimax_m3::gpu_forward_minimax_m3_into_scratch_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    None,
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::Hy4Flash(w) => {
                crate::arch::hy4_flash::gpu_forward_hy4_flash_into_scratch_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::Ernie55(w) => {
                crate::arch::ernie55::gpu_forward_ernie55_into_scratch_dist_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::NemoChonk(w) => {
                crate::arch::nemochonk::gpu_forward_nemochonk_into_scratch_dist(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                )?;
                return Ok(());
            }
            ModelWeightsVariant::MuseGlimmer(w) => {
                crate::arch::muse_glimmer::gpu_forward_muse_glimmer_into_scratch_dist(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    compute_logits,
                )?;
                return Ok(());
            }
        }

        let batch = tokens.len();
        self.run_layers(tokens, kv, seq, start_pos, scratch)?;

        let h = self.config.hidden_size;
        if batch == 1 {
            norm::rms_norm(
                &self.dev,
                &scratch.residual,
                &self.weights.output_norm,
                &scratch.normed,
                1,
                h,
                self.config.rms_norm_eps,
            );
        } else {
            // Extract last token row from residual into `x[0..h]`, then RMSNorm -> `normed[0..h]`.
            unsafe {
                slice_last_row_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                    CubeDim::new_1d(256),
                    scratch.residual.as_arg(),
                    scratch.x.as_arg(),
                    (batch - 1) as u32,
                    h as u32,
                );
            }
            self.dev.record_launch();
            norm::rms_norm(
                &self.dev,
                &scratch.x,
                &self.weights.output_norm,
                &scratch.normed,
                1,
                h,
                self.config.rms_norm_eps,
            );
        }

        lm_head.linear(
            &self.dev,
            &scratch.normed,
            &scratch.logits,
            &scratch.partial_scratch,
            1,
        );
        Ok(())
    }

    /// Returns whether the loaded model includes an embedded Qwen4 Multi-Token Prediction (MTP) head.
    pub fn has_mtp(&self) -> bool {
        matches!(
            &self.weights.variant,
            ModelWeightsVariant::Qwen4(w) if w.mtp.is_some()
        ) || matches!(
            &self.weights.variant,
            ModelWeightsVariant::Hy4Flash(w) if w.mtp.is_some()
        )
    }

    /// True when the loaded model supports zero-VRAM self-draft forward steps (e.g. `UProg24` hi-plane
    /// / reduced-topK routing on MiniMax M3 or Qwen 4).
    pub fn supports_self_draft(&self) -> bool {
        match &self.weights.variant {
            ModelWeightsVariant::MiniMaxM3(w) => w.supports_self_draft(),
            ModelWeightsVariant::Qwen4(w) => w.supports_self_draft(),
            _ => false,
        }
    }

    /// Draft-mode single-token/batch forward pass: on `MiniMaxM3` / `Qwen4`, reads only `UProg24`
    /// hi-planes and reduced MoE experts for faster speculative drafting with zero extra VRAM;
    /// falls back to normal `forward_logits_gpu` on other architectures.
    pub fn forward_draft_token_gpu(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<()> {
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        match &self.weights.variant {
            ModelWeightsVariant::MiniMaxM3(w) => {
                crate::arch::minimax_m3::gpu_forward_minimax_m3_draft_into_scratch(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                )
            }
            ModelWeightsVariant::Qwen4(w) => {
                crate::arch::qwen4::gpu_forward_qwen4_draft_into_scratch(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                )
            }
            _ => self.forward_logits_gpu(tokens, kv, seq, start_pos, scratch),
        }
    }

    fn resolve_verify_argmax(
        &self,
        logits_buf: &GpuBuffer,
        k: usize,
        scratch: &ExecutionScratch,
    ) -> Result<Vec<u32>> {
        if let Some(d) = &self.dist {
            if d.is_pp() {
                let last_rank = d.world_size() - 1;
                let mut flat = vec![0u32; k];
                if d.rank() == last_rank {
                    sampling::argmax_f32_batch_with_scratch(
                        &self.dev,
                        logits_buf,
                        &scratch.argmax_stage1_vals,
                        &scratch.argmax_stage1_idxs,
                        &scratch.batch_argmax_out,
                        k,
                        self.config.vocab_size,
                    );
                    let ids = self.dev.read_u32(&scratch.batch_argmax_out)?;
                    flat.copy_from_slice(&ids[..k]);
                }
                d.comm
                    .broadcast_bytes(last_rank, bytemuck::cast_slice_mut(&mut flat))
                    .map_err(|e| crate::config::ModelError::Unsupported(e.to_string()))?;
                return Ok(flat);
            }
            if d.vocab_sharded {
                sampling::argmax_f32_batch_val_idx_with_scratch(
                    &self.dev,
                    logits_buf,
                    &scratch.argmax_stage1_vals,
                    &scratch.argmax_stage1_idxs,
                    &scratch.batch_argmax_out,
                    k,
                    d.local_vocab,
                );
                let raw = self.dev.read_u32(&scratch.batch_argmax_out)?;
                let mut vals = Vec::with_capacity(k);
                let mut idxs = Vec::with_capacity(k);
                for i in 0..k {
                    vals.push(f32::from_bits(raw[i * 2]));
                    idxs.push(raw[i * 2 + 1] + d.vocab_offset as u32);
                }
                let mut reduced = vec![(0.0f32, 0u32); k];
                d.comm
                    .all_reduce_argmax_batch(&vals, &idxs, &mut reduced)
                    .map_err(|e| crate::config::ModelError::Unsupported(e.to_string()))?;
                return Ok(reduced.into_iter().map(|(_, idx)| idx).collect());
            }
        }
        sampling::argmax_f32_batch_with_scratch(
            &self.dev,
            logits_buf,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.batch_argmax_out,
            k,
            self.config.vocab_size,
        );
        let ids = self.dev.read_u32(&scratch.batch_argmax_out)?;
        Ok(ids[..k].to_vec())
    }

    /// Forward pass returning greedy argmax token IDs for the last `verify_k` positions
    /// (`1..=MAX_SPEC_VERIFY.min(tokens.len())`) for batched speculative verification.
    pub fn forward_logits_last_k_gpu(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        verify_k: usize,
    ) -> Result<Vec<u32>> {
        let batch = tokens.len();
        let verify_k = verify_k
            .clamp(1, batch)
            .min(crate::scratch::MAX_SPEC_VERIFY);
        if verify_k == 1 || self.dist.is_some() {
            if verify_k == 1 {
                self.forward_logits_gpu(tokens, kv, seq, start_pos, scratch)?;
                return Ok(vec![self.argmax_next_token(scratch)?]);
            }
            return Err(crate::config::ModelError::Unsupported(
                "multi-position speculative verification requires single-rank execution".into(),
            ));
        }

        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let vocab = self.config.vocab_size;

        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                self.run_layers(tokens, kv, seq, start_pos, scratch)?;
                let h = self.config.hidden_size;
                if batch == verify_k {
                    norm::rms_norm(
                        &self.dev,
                        &scratch.residual,
                        &self.weights.output_norm,
                        &scratch.normed,
                        verify_k,
                        h,
                        self.config.rms_norm_eps,
                    );
                } else {
                    crate::arch::copy_slice(
                        &self.dev,
                        &scratch.residual,
                        &scratch.x,
                        (batch - verify_k) * h,
                        0,
                        verify_k * h,
                    );
                    norm::rms_norm(
                        &self.dev,
                        &scratch.x,
                        &self.weights.output_norm,
                        &scratch.normed,
                        verify_k,
                        h,
                        self.config.rms_norm_eps,
                    );
                }
                scratch.ensure_verify_logits(&self.dev, verify_k, vocab);
                lm_head.linear(
                    &self.dev,
                    &scratch.normed,
                    &scratch.verify_logits,
                    &scratch.partial_scratch,
                    verify_k,
                );
            }
            ModelWeightsVariant::Gemma4(w) => {
                crate::arch::gemma4::gpu_forward_gemma4_verify_last_k_into_scratch_dist_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    verify_k,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Qwen4(w) => {
                crate::arch::qwen4::gpu_forward_qwen4_verify_last_k_into_scratch_dist_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    verify_k,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::MiniMaxM3(w) => {
                crate::arch::minimax_m3::gpu_forward_minimax_m3_verify_last_k_into_scratch_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    verify_k,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Hy4Flash(w) => {
                crate::arch::hy4_flash::gpu_forward_hy4_flash_verify_last_k_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    verify_k,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Inkling2(w) => {
                crate::arch::inkling2::gpu_forward_inkling2_verify_last_k_into_scratch_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    verify_k,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::DeepSeekV41(_)
            | ModelWeightsVariant::Ernie55(_)
            | ModelWeightsVariant::NemoChonk(_)
            | ModelWeightsVariant::MuseGlimmer(_) => {
                return Err(crate::config::ModelError::Unsupported(
                    "multi-position speculative verification not implemented for this architecture"
                        .into(),
                ));
            }
        }

        sampling::argmax_f32_batch_with_scratch(
            &self.dev,
            &scratch.verify_logits,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.batch_argmax_out,
            verify_k,
            vocab,
        );
        let ids = self.dev.read_u32(&scratch.batch_argmax_out)?;
        Ok(ids[..verify_k].to_vec())
    }

    /// Execute a scoped forward pass over a single layer, partial layer subset, or full model,
    /// optionally returning operator-level breakdowns and per-layer hidden activations.
    pub fn forward_scoped(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        opts: &ScopedForwardOptions,
    ) -> Result<ScopedForwardOutput> {
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let mut ctrl = ScopedRunControl::new(opts);

        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                self.forward_standard_scoped(
                    tokens, kv, seq, start_pos, scratch, &mut ctrl, false, None,
                )?;
            }
            ModelWeightsVariant::MiniMaxM3(w) => {
                crate::arch::minimax_m3::gpu_forward_minimax_m3_scoped_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    &mut ctrl,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Hy4Flash(w) => {
                crate::arch::hy4_flash::gpu_forward_hy4_flash_scoped_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    &mut ctrl,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Qwen4(w) => {
                crate::arch::qwen4::gpu_forward_qwen4_scoped_dist_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    &mut ctrl,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Gemma4(w) => {
                crate::arch::gemma4::gpu_forward_gemma4_scoped_dist_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    &mut ctrl,
                    self.dist.as_ref(),
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Inkling2(w) => {
                crate::arch::inkling2::gpu_forward_inkling2_scoped_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    &mut ctrl,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::Ernie55(w) => {
                crate::arch::ernie55::gpu_forward_ernie55_scoped_npu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    &mut ctrl,
                    self.npu.as_deref(),
                )?;
            }
            ModelWeightsVariant::NemoChonk(w) => {
                crate::arch::nemochonk::gpu_forward_nemochonk_scoped(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    &mut ctrl,
                )?;
            }
            ModelWeightsVariant::MuseGlimmer(w) => {
                crate::arch::muse_glimmer::gpu_forward_muse_glimmer_scoped(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    &mut ctrl,
                )?;
            }
            ModelWeightsVariant::DeepSeekV41(w) => {
                let is_full_layers = opts.layer_indices.as_ref().is_none_or(|idx| {
                    idx.len() == self.config.n_layers
                        && idx.iter().enumerate().all(|(i, &l)| l == i)
                });
                if !is_full_layers
                    || !opts.run_embed
                    || !opts.run_lm_head
                    || opts.capture_layer_hidden
                {
                    return Err(crate::config::ModelError::Unsupported(format!(
                        "per-layer slicing and hidden capture are not yet supported for {:?}",
                        self.config.arch
                    )));
                }
                crate::arch::deepseek41::gpu_forward_deepseek41_scoped(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    &mut ctrl,
                )?;
                ctrl.profile.active_bytes = self.bytes_per_decode_token();
            }
        }

        Ok(ScopedForwardOutput {
            profile: ctrl.profile,
            layer_hidden: ctrl.layer_hidden,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_standard_scoped(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        ctrl: &mut ScopedRunControl<'_>,
        verify_all_tokens: bool,
        batched_decode: Option<&crate::arch::gemma4::BatchedDecodeInfo<'_>>,
    ) -> Result<()> {
        let batch = tokens.len();
        assert!(batch > 0 && batch <= scratch.max_batch);
        let t_total = Instant::now();
        let launches_start = self.dev.launch_count();
        let sync_prof = ctrl.opts.sync_profile;
        if batched_decode.is_none() {
            kv.ensure_capacity(&self.dev, seq, start_pos + batch)?;
        }

        let pp_dist = self.dist.as_ref().filter(|d| d.is_pp());
        let pp_rank = pp_dist.map_or(0, DistContext::rank);
        let pp_ws = pp_dist.map_or(1, DistContext::world_size);
        let tp_dist = self.dist.as_ref().filter(|d| d.is_tp());
        let tp_ws = tp_dist.map_or(1, DistContext::world_size);
        let h = self.config.hidden_size;
        const PP_TAG_STANDARD: u64 = 0x5354_0001;

        if ctrl.opts.run_embed {
            let t_e = Instant::now();
            if let Some(d) = pp_dist
                && pp_rank > 0
            {
                let res_buf = scratch.residual.clone();
                crate::arch::dist_pp_recv_residual(
                    &self.dev,
                    &*d.comm,
                    pp_rank - 1,
                    PP_TAG_STANDARD,
                    &res_buf,
                    scratch,
                    batch * h,
                )?;
            } else {
                self.weights
                    .token_embd
                    .embed_gather_tokens(&self.dev, tokens, &scratch.residual);
                ctrl.profile.active_bytes += self.weights.token_embd.gpu_bytes();
            }
            if sync_prof {
                self.dev.sync()?;
                ctrl.profile.embed_ms = t_e.elapsed().as_secs_f64() * 1000.0;
            }
        }

        let eps = self.config.rms_norm_eps;
        let local_n_heads = self.config.n_heads / tp_ws;
        let local_n_kv_heads = self.config.n_kv_heads / tp_ws;
        let q_dim = local_n_heads * self.config.head_dim;
        let kv_dim = local_n_kv_heads * self.config.head_dim;
        let kv_q8 = kv.config.dtype.is_q8();
        let block_size = kv.config.block_size;
        let row_stride_u32 = kv.row_stride_u32;
        let mut attn_norm_ready = false;

        for (local_l_idx, layer) in self.weights.layers.iter().enumerate() {
            let l_idx = self.weights.layer_offset + local_l_idx;
            if !ctrl.should_run_layer(l_idx) {
                attn_norm_ready = false;
                continue;
            }
            let layer_t0 = Instant::now();
            let layer_l0 = self.dev.launch_count();

            let t_qkv = Instant::now();
            if !attn_norm_ready {
                norm::rms_norm(
                    &self.dev,
                    &scratch.residual,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
            }
            attn_norm_ready = false;
            if !try_fused_qk_proj(
                &self.dev,
                &layer.q_proj,
                &layer.k_proj,
                &scratch.normed,
                &scratch.q,
                &scratch.k,
                batch,
                h,
            ) {
                layer.q_proj.linear(
                    &self.dev,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.partial_scratch,
                    batch,
                );
                layer.k_proj.linear(
                    &self.dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            layer.v_proj.linear(
                &self.dev,
                &scratch.normed,
                &scratch.v,
                &scratch.partial_scratch,
                batch,
            );
            if let Some(qb) = &layer.q_bias {
                add_bias_rows(&self.dev, &scratch.q, qb, batch, q_dim);
            }
            if let Some(kb) = &layer.k_bias {
                add_bias_rows(&self.dev, &scratch.k, kb, batch, kv_dim);
            }
            if let Some(vb) = &layer.v_bias {
                add_bias_rows(&self.dev, &scratch.v, vb, batch, kv_dim);
            }
            let qkv_ms = if sync_prof {
                self.dev.sync()?;
                t_qkv.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let t_rope = Instant::now();
            if let Some(bd) = batched_decode {
                let rcfg = rope::RopeConfig::standard(
                    self.config.frontier.rope_dim.min(self.config.head_dim),
                    self.config.rope_theta,
                    self.config.rope_neox,
                );
                rope::fused_rope_kv_write_ex_batched(
                    &self.dev,
                    &scratch.q,
                    &scratch.k,
                    &scratch.v,
                    layer.q_norm.as_ref(),
                    layer.k_norm.as_ref(),
                    bd.block_tables,
                    bd.positions,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    batch,
                    bd.max_blocks,
                    local_n_heads,
                    local_n_kv_heads,
                    self.config.head_dim,
                    block_size,
                    row_stride_u32,
                    eps,
                    kv_q8,
                    rcfg,
                );
            } else {
                rope::fused_rope_kv_write(
                    &self.dev,
                    &scratch.q,
                    &scratch.k,
                    &scratch.v,
                    layer.q_norm.as_ref(),
                    layer.k_norm.as_ref(),
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    start_pos,
                    batch,
                    local_n_heads,
                    local_n_kv_heads,
                    self.config.head_dim,
                    block_size,
                    row_stride_u32,
                    self.config.rope_theta,
                    eps,
                    self.config.rope_neox,
                    kv_q8,
                );
            }
            let rope_ms = if sync_prof {
                self.dev.sync()?;
                t_rope.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let t_attn = Instant::now();
            if let Some(bd) = batched_decode {
                let scale = self
                    .config
                    .frontier
                    .attn_scale
                    .unwrap_or(1.0 / (self.config.head_dim as f32).sqrt());
                let acfg = attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                };
                attention::flash_attention_decode_batched(
                    &self.dev,
                    &scratch.q,
                    bd.block_tables,
                    bd.seq_lens,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    batch,
                    bd.max_blocks,
                    local_n_heads,
                    local_n_kv_heads,
                    self.config.head_dim,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                    acfg,
                );
            } else {
                attention::flash_attention_with_split(
                    &self.dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l_idx],
                    &kv.v_layers[l_idx],
                    &scratch.attn_out,
                    Some(&scratch.attn_split_out),
                    start_pos,
                    batch,
                    local_n_heads,
                    local_n_kv_heads,
                    self.config.head_dim,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                );
            }
            let attn_ms = if sync_prof {
                self.dev.sync()?;
                t_attn.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let t_o = Instant::now();
            layer.o_proj.linear(
                &self.dev,
                &scratch.attn_out,
                &scratch.x,
                &scratch.partial_scratch,
                batch,
            );
            let x_buf = scratch.x.clone();
            tp_allreduce_residual_and_optional_norm(
                &self.dev,
                tp_dist,
                &x_buf,
                Some(&layer.ffn_norm),
                scratch,
                batch,
                h,
                eps,
            )?;
            let o_ms = if sync_prof {
                self.dev.sync()?;
                t_o.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let t_ffn = Instant::now();
            let (kind, ffn_active) = match &layer.ffn {
                FfnWeights::Dense { gate, up, down } => {
                    if !try_fused_dense_gate_up_swiglu(
                        &self.dev,
                        gate,
                        up,
                        &scratch.normed,
                        &scratch.gate,
                        batch,
                        h,
                    ) {
                        gate.linear(
                            &self.dev,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            batch,
                        );
                        up.linear(
                            &self.dev,
                            &scratch.normed,
                            &scratch.up,
                            &scratch.partial_scratch,
                            batch,
                        );
                        activation::fused_swiglu(
                            &self.dev,
                            &scratch.gate,
                            &scratch.up,
                            &scratch.gate,
                            batch * gate.rows(),
                        );
                    }
                    down.linear(
                        &self.dev,
                        &scratch.gate,
                        &scratch.ffn_out,
                        &scratch.partial_scratch,
                        batch,
                    );
                    let next_runs = local_l_idx + 1 < self.weights.layers.len()
                        && ctrl.should_run_layer(l_idx + 1);
                    let next_norm = if next_runs && !ctrl.opts.capture_layer_hidden {
                        Some(&self.weights.layers[local_l_idx + 1].attn_norm)
                    } else {
                        None
                    };
                    let ffn_buf = scratch.ffn_out.clone();
                    tp_allreduce_residual_and_optional_norm(
                        &self.dev, tp_dist, &ffn_buf, next_norm, scratch, batch, h, eps,
                    )?;
                    attn_norm_ready = next_norm.is_some();
                    (
                        "standard-dense",
                        gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
                    )
                }
                FfnWeights::Moe { router, experts } => {
                    for t in 0..batch {
                        let tok_norm = if batch == 1 {
                            scratch.normed.clone()
                        } else {
                            let tmp = self.dev.empty_f32(h);
                            unsafe {
                                slice_last_row_kernel::launch_unchecked(
                                    &self.dev.client,
                                    CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                                    CubeDim::new_1d(256),
                                    scratch.normed.as_arg(),
                                    tmp.as_arg(),
                                    t as u32,
                                    h as u32,
                                );
                            }
                            tmp
                        };
                        router.linear(
                            &self.dev,
                            &tok_norm,
                            &scratch.moe_router_logits,
                            &scratch.partial_scratch,
                            1,
                        );
                        activation::softmax_rows(
                            &self.dev,
                            &scratch.moe_router_logits,
                            &scratch.moe_probs,
                            1,
                            experts.len(),
                        );
                        let probs = self.dev.read_f32(&scratch.moe_probs)?;
                        let mut indexed: Vec<(usize, f32)> =
                            probs.into_iter().enumerate().collect();
                        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let k = self.config.n_experts_used.min(experts.len()).max(1);
                        let weight_sum: f32 =
                            indexed[..k].iter().map(|(_, w)| *w).sum::<f32>().max(1e-9);

                        sampling::zero_f32(&self.dev, &scratch.moe_accum, h);
                        for &(ex_id, raw_w) in &indexed[..k] {
                            let w = raw_w / weight_sum;
                            let ex = &experts[ex_id];
                            ex.gate.linear(
                                &self.dev,
                                &tok_norm,
                                &scratch.gate,
                                &scratch.partial_scratch,
                                1,
                            );
                            ex.up.linear(
                                &self.dev,
                                &tok_norm,
                                &scratch.up,
                                &scratch.partial_scratch,
                                1,
                            );
                            activation::fused_swiglu(
                                &self.dev,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.gate,
                                self.config.expert_intermediate_size,
                            );
                            ex.down.linear(
                                &self.dev,
                                &scratch.gate,
                                &scratch.ffn_out,
                                &scratch.partial_scratch,
                                1,
                            );
                            sampling::scale_add_f32(
                                &self.dev,
                                &scratch.moe_accum,
                                &scratch.ffn_out,
                                w,
                                h,
                            );
                        }
                        if batch == 1 {
                            add_residual(&self.dev, &scratch.residual, &scratch.moe_accum, h);
                        } else {
                            let mut res_host = self.dev.read_f32(&scratch.residual)?;
                            let acc_host = self.dev.read_f32(&scratch.moe_accum)?;
                            for i in 0..h {
                                res_host[t * h + i] += acc_host[i];
                            }
                            scratch.residual = self.dev.create_f32(&res_host);
                        }
                    }
                    let exp_b = experts.first().map_or(0, |ex| {
                        (ex.gate.gpu_bytes() + ex.up.gpu_bytes() + ex.down.gpu_bytes())
                            * (self.config.n_experts_used as u64)
                    });
                    ("standard-moe", router.gpu_bytes() + exp_b)
                }
            };
            let ffn_ms = if sync_prof {
                self.dev.sync()?;
                t_ffn.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let layer_active = layer.q_proj.gpu_bytes()
                + layer.k_proj.gpu_bytes()
                + layer.v_proj.gpu_bytes()
                + layer.o_proj.gpu_bytes()
                + ffn_active;
            ctrl.profile.active_bytes += layer_active;
            if sync_prof {
                let layer_total = layer_t0.elapsed().as_secs_f64() * 1000.0;
                ctrl.profile.layers.push(LayerOpBreakdown {
                    layer_idx: l_idx,
                    layer_kind: kind.to_owned(),
                    total_ms: layer_total,
                    attn_norm_qkv_ms: qkv_ms,
                    rope_kv_ms: rope_ms,
                    indexer_ms: 0.0,
                    attn_ms,
                    o_proj_ms: o_ms,
                    ffn_norm_ms: 0.0,
                    ffn_or_moe_ms: ffn_ms,
                    comm_ms: 0.0,
                    other_ms: 0.0,
                    kernel_launches: self.dev.launch_count().saturating_sub(layer_l0),
                    active_bytes: layer_active,
                });
            }
            if ctrl.opts.capture_layer_hidden {
                let full = self.dev.read_f32(&scratch.residual)?;
                let start = (batch - 1) * h;
                ctrl.layer_hidden
                    .push((l_idx, full[start..start + h].to_vec()));
            }
        }

        if batched_decode.is_none() {
            seq.seq_len = start_pos + batch;
        }

        if let Some(d) = pp_dist
            && pp_rank + 1 < pp_ws
        {
            let res_buf = scratch.residual.clone();
            crate::arch::dist_pp_send_residual(
                &self.dev,
                &*d.comm,
                pp_rank + 1,
                PP_TAG_STANDARD,
                &res_buf,
                scratch,
                batch * h,
            )?;
            if sync_prof {
                self.dev.sync()?;
            }
            ctrl.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            ctrl.profile.total_kernel_launches =
                self.dev.launch_count().saturating_sub(launches_start);
            ctrl.profile.active_bytes += (batch * h * 4) as u64;
            return Ok(());
        }

        if ctrl.opts.run_lm_head {
            let t_lm = Instant::now();
            let lm_head = self
                .weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.token_embd);
            let lm_batch = if verify_all_tokens { batch } else { 1 };
            if verify_all_tokens && lm_batch > 1 {
                scratch.ensure_verify_logits(&self.dev, lm_batch, self.config.vocab_size);
            }
            let logits_out = if verify_all_tokens && lm_batch > 1 {
                &scratch.verify_logits
            } else {
                &scratch.logits
            };
            if batch == 1 || verify_all_tokens {
                norm::rms_norm(
                    &self.dev,
                    &scratch.residual,
                    &self.weights.output_norm,
                    &scratch.normed,
                    lm_batch,
                    h,
                    eps,
                );
            } else {
                unsafe {
                    slice_last_row_kernel::launch_unchecked(
                        &self.dev.client,
                        CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                        CubeDim::new_1d(256),
                        scratch.residual.as_arg(),
                        scratch.x.as_arg(),
                        (batch - 1) as u32,
                        h as u32,
                    );
                }
                self.dev.record_launch();
                norm::rms_norm(
                    &self.dev,
                    &scratch.x,
                    &self.weights.output_norm,
                    &scratch.normed,
                    1,
                    h,
                    eps,
                );
            }
            lm_head.linear(
                &self.dev,
                &scratch.normed,
                logits_out,
                &scratch.partial_scratch,
                lm_batch,
            );
            ctrl.profile.active_bytes += lm_head.gpu_bytes();
            if sync_prof {
                self.dev.sync()?;
                ctrl.profile.lm_head_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
            }
        }

        if sync_prof {
            self.dev.sync()?;
        }
        ctrl.profile.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        ctrl.profile.total_kernel_launches = self.dev.launch_count().saturating_sub(launches_start);
        Ok(())
    }

    /// Copy Qwen 4 pre-head HC stream for token `tok_idx` on GPU into `scratch.q4_mtp_prev_hc`.
    pub fn copy_qwen4_hc_stream_to_mtp(&self, scratch: &ExecutionScratch, tok_idx: usize) {
        if matches!(self.weights.variant, ModelWeightsVariant::Qwen4(_)) {
            crate::arch::qwen4::copy_qwen4_hc_stream_to_mtp(
                &self.dev,
                &self.config,
                scratch,
                tok_idx,
            );
        } else if matches!(self.weights.variant, ModelWeightsVariant::Hy4Flash(_)) {
            crate::arch::hy4_flash::copy_hy4_hc_stream_to_mtp(
                &self.dev,
                &self.config,
                scratch,
                tok_idx,
            );
        }
    }

    /// Zero-allocation speculative verification pass over `tokens` (`1..=MAX_SPEC_VERIFY_K`),
    /// returning the greedy argmax token ID predicted at every position in `tokens`.
    pub fn forward_verify_last_k(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Vec<u32>> {
        self.forward_verify_last_k_with_ckpts(tokens, kv, seq, start_pos, scratch, None)
    }

    /// Speculative verification forward pass with optional per-step GPU D2D recurrent state
    /// checkpoints (`verify_ckpts[0..draft_len]`) so partial rejections roll back without re-prefill.
    pub fn forward_verify_last_k_with_ckpts(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
        verify_ckpts: Option<&mut [dubu_kv::RecurrentStateSnapshot]>,
    ) -> Result<Vec<u32>> {
        let k = tokens.len();
        if !(1..=crate::scratch::MAX_SPEC_VERIFY_K).contains(&k) {
            return Err(crate::config::ModelError::Unsupported(format!(
                "forward_verify_last_k batch {k} outside 1..={}",
                crate::scratch::MAX_SPEC_VERIFY_K
            )));
        }
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        match &self.weights.variant {
            ModelWeightsVariant::Qwen4(w) => {
                crate::arch::qwen4::gpu_forward_qwen4_verify_last_k_with_ckpts_dist(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    verify_ckpts,
                    self.dist.as_ref(),
                )
            }
            ModelWeightsVariant::Gemma4(w) => {
                crate::arch::gemma4::gpu_forward_gemma4_verify_last_k_into_scratch_dist(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    k,
                    self.dist.as_ref(),
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
            }
            ModelWeightsVariant::MiniMaxM3(w) => {
                crate::arch::minimax_m3::gpu_forward_minimax_m3_verify_last_k_into_scratch(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    k,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
            }
            ModelWeightsVariant::Hy4Flash(w) => {
                crate::arch::hy4_flash::gpu_forward_hy4_flash_verify_last_k(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    k,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
            }
            ModelWeightsVariant::Inkling2(w) => {
                crate::arch::inkling2::gpu_forward_inkling2_verify_last_k_into_scratch(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seq,
                    start_pos,
                    scratch,
                    self.dist.as_ref(),
                    k,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
            }
            ModelWeightsVariant::Standard => {
                let opts = ScopedForwardOptions::default();
                let mut ctrl = ScopedRunControl::new(&opts);
                self.forward_standard_scoped(
                    tokens, kv, seq, start_pos, scratch, &mut ctrl, true, None,
                )?;
                let logits_buf = if k == 1 {
                    &scratch.logits
                } else {
                    &scratch.verify_logits
                };
                self.resolve_verify_argmax(logits_buf, k, scratch)
            }
            _ => Err(crate::config::ModelError::Unsupported(format!(
                "forward_verify_last_k is not supported for {:?}",
                self.config.arch
            ))),
        }
    }

    /// Zero-allocation GPU-resident MTP draft step on Qwen 4: reads and updates
    /// `scratch.q4_mtp_prev_hc` in place and returns the greedy draft token ID.
    pub fn forward_mtp_token_gpu(
        &self,
        next_token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<u32> {
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        match &self.weights.variant {
            ModelWeightsVariant::Qwen4(w) => crate::arch::qwen4::gpu_forward_qwen4_mtp_token_gpu(
                &self.dev,
                &self.config,
                w,
                &self.weights.token_embd,
                lm_head,
                next_token,
                kv,
                seq,
                pos,
                scratch,
            ),
            ModelWeightsVariant::Hy4Flash(w) => {
                crate::arch::hy4_flash::gpu_forward_hy4_flash_mtp_token_gpu(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    next_token,
                    kv,
                    seq,
                    pos,
                    scratch,
                    self.dist.as_ref(),
                )
            }
            _ => Err(crate::config::ModelError::Unsupported(
                "forward_mtp_token_gpu requires a Qwen4 or Hy4Flash model".into(),
            )),
        }
    }

    /// Whether continuous batched decode (`1..=MAX_SPEC_VERIFY_K`) with logits readout is supported.
    pub fn supports_decode_batch(&self) -> bool {
        self.dist.is_none()
            && matches!(
                self.weights.variant,
                ModelWeightsVariant::Qwen4(_)
                    | ModelWeightsVariant::Gemma4(_)
                    | ModelWeightsVariant::Standard
            )
    }

    /// Multi-slot batched decode logits step (`1..=MAX_SPEC_VERIFY_K` concurrent sequences).
    /// Writes `[batch, vocab_size]` logits into `scratch.logits` (`batch == 1`) or
    /// `scratch.verify_logits` (`batch > 1`) and advances each `seqs[b]`.
    pub fn forward_decode_batch_logits_gpu_with_lora(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seqs: &mut [&mut SequenceKv],
        scratch: &mut ExecutionScratch,
        lora: Option<LoraRuntimeContext<'_>>,
    ) -> Result<()> {
        let batch = tokens.len();
        if batch != seqs.len() || !(1..=crate::scratch::MAX_SPEC_VERIFY_K).contains(&batch) {
            return Err(crate::config::ModelError::Unsupported(format!(
                "forward_decode_batch_logits_gpu_with_lora requires matching batch in 1..={}",
                crate::scratch::MAX_SPEC_VERIFY_K
            )));
        }
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        match &self.weights.variant {
            ModelWeightsVariant::Gemma4(w) => {
                crate::arch::gemma4::gpu_forward_gemma4_decode_batch_logits(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    &self.weights.output_norm,
                    lm_head,
                    tokens,
                    kv,
                    seqs,
                    scratch,
                    self.dist.as_ref(),
                )
            }
            ModelWeightsVariant::Qwen4(w) => {
                crate::arch::qwen4::gpu_forward_qwen4_decode_batch_logits_with_lora_dist(
                    &self.dev,
                    &self.config,
                    w,
                    &self.weights.token_embd,
                    lm_head,
                    tokens,
                    kv,
                    seqs,
                    scratch,
                    lora,
                    self.dist.as_ref(),
                )
            }
            ModelWeightsVariant::Standard => {
                let mut positions = Vec::with_capacity(batch);
                let mut seq_lens = Vec::with_capacity(batch);
                let mut max_blocks = 1usize;
                for s in seqs.iter_mut() {
                    kv.ensure_capacity(&self.dev, s, s.seq_len + 1)?;
                    positions.push(s.seq_len as u32);
                    seq_lens.push((s.seq_len + 1) as u32);
                    max_blocks = max_blocks.max(s.block_table.len());
                }
                let mut flat_tables = vec![0u32; batch * max_blocks];
                for (b, s) in seqs.iter().enumerate() {
                    let len = s.block_table.len();
                    flat_tables[b * max_blocks..b * max_blocks + len]
                        .copy_from_slice(&s.block_table);
                }
                scratch.upload_batch_decode_tables(&self.dev, &flat_tables, &positions, &seq_lens);
                let g_bt = scratch.batch_block_tables.clone();
                let g_pos = scratch.batch_positions.clone();
                let g_lens = scratch.batch_seq_lens.clone();
                let info = crate::arch::gemma4::BatchedDecodeInfo {
                    block_tables: &g_bt,
                    positions: &g_pos,
                    seq_lens: &g_lens,
                    max_blocks,
                };
                let opts = ScopedForwardOptions::default();
                let mut ctrl = ScopedRunControl::new(&opts);
                self.forward_standard_scoped(
                    tokens,
                    kv,
                    seqs[0],
                    0,
                    scratch,
                    &mut ctrl,
                    true,
                    Some(&info),
                )?;
                for (b, s) in seqs.iter_mut().enumerate() {
                    s.seq_len += 1;
                    s.token_history.push(tokens[b]);
                }
                Ok(())
            }
            _ => Err(crate::config::ModelError::Unsupported(format!(
                "forward_decode_batch_logits_gpu_with_lora not yet supported for {:?}",
                self.config.arch
            ))),
        }
    }

    /// Greedy argmax over the batched decode logits buffer (`batch` rows of `vocab_size`).
    pub fn argmax_batch_logits(
        &self,
        scratch: &ExecutionScratch,
        batch: usize,
    ) -> Result<Vec<u32>> {
        let logits_buf = if batch == 1 {
            &scratch.logits
        } else {
            &scratch.verify_logits
        };
        self.resolve_verify_argmax(logits_buf, batch, scratch)
    }

    /// Local GPU argmax over `[batch, vocab_size]` logits without distributed broadcast.
    pub fn argmax_batch_logits_local(
        &self,
        scratch: &ExecutionScratch,
        batch: usize,
    ) -> Result<Vec<u32>> {
        let logits_buf = if batch == 1 {
            &scratch.logits
        } else {
            &scratch.verify_logits
        };
        sampling::argmax_f32_batch_with_scratch(
            &self.dev,
            logits_buf,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.batch_argmax_out,
            batch,
            self.config.vocab_size,
        );
        let ids = self.dev.read_u32(&scratch.batch_argmax_out)?;
        Ok(ids[..batch].to_vec())
    }

    /// Read back `[batch * vocab_size]` logits written by `forward_decode_batch_logits_gpu_with_lora`.
    pub fn read_batch_logits(&self, scratch: &ExecutionScratch, batch: usize) -> Result<Vec<f32>> {
        let logits_buf = if batch == 1 {
            &scratch.logits
        } else {
            &scratch.verify_logits
        };
        if let Some(d) = &self.dist
            && d.vocab_sharded
        {
            let local = self.dev.read_f32(logits_buf)?;
            let lv = d.local_vocab;
            let row_chunk = batch * lv;
            let mut gathered = vec![0.0f32; row_chunk * d.world_size()];
            d.comm
                .all_gather_f32(&local[..row_chunk], &mut gathered)
                .map_err(|e| crate::config::ModelError::Unsupported(e.to_string()))?;
            let vocab = self.config.vocab_size;
            let mut full = vec![0.0f32; batch * vocab];
            for r in 0..d.world_size() {
                let col_start = r * lv;
                if col_start >= vocab {
                    continue;
                }
                let copy_cols = lv.min(vocab - col_start);
                for b in 0..batch {
                    let src = r * row_chunk + b * lv;
                    let dst = b * vocab + col_start;
                    full[dst..dst + copy_cols].copy_from_slice(&gathered[src..src + copy_cols]);
                }
            }
            return Ok(full);
        }
        let v = self.dev.read_f32(logits_buf)?;
        Ok(v[..batch * self.config.vocab_size].to_vec())
    }

    /// Multi-slot batched greedy decode step (`1..=MAX_SPEC_VERIFY_K` concurrent sequences),
    /// returning one greedy next-token ID per sequence slot.
    pub fn forward_decode_batch_gpu(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seqs: &mut [&mut SequenceKv],
        scratch: &mut ExecutionScratch,
    ) -> Result<Vec<u32>> {
        let batch = tokens.len();
        if batch != seqs.len() || !(1..=crate::scratch::MAX_SPEC_VERIFY_K).contains(&batch) {
            return Err(crate::config::ModelError::Unsupported(format!(
                "forward_decode_batch_gpu requires matching batch in 1..={}",
                crate::scratch::MAX_SPEC_VERIFY_K
            )));
        }
        match &self.weights.variant {
            ModelWeightsVariant::Gemma4(_)
            | ModelWeightsVariant::Qwen4(_)
            | ModelWeightsVariant::Standard => {
                let default_lora = self
                    .lora
                    .active_default
                    .as_deref()
                    .and_then(|n| self.lora.get(n))
                    .map(LoraRuntimeContext::Single);
                self.forward_decode_batch_logits_gpu_with_lora(
                    tokens,
                    kv,
                    seqs,
                    scratch,
                    default_lora,
                )?;
                self.argmax_batch_logits(scratch, batch)
            }
            _ => Err(crate::config::ModelError::Unsupported(format!(
                "forward_decode_batch_gpu not yet supported for {:?}",
                self.config.arch
            ))),
        }
    }

    /// Run Qwen 4 forward pass returning `(logits, last_hc_stream_state)` for Multi-Token Prediction.
    pub fn forward_qwen4_with_mtp_state(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let ModelWeightsVariant::Qwen4(w) = &self.weights.variant else {
            return Err(crate::config::ModelError::Unsupported(
                "forward_qwen4_with_mtp_state requires a Qwen4 model".into(),
            ));
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        crate::arch::qwen4::gpu_forward_qwen4(
            &self.dev,
            &self.config,
            w,
            &self.weights.token_embd,
            lm_head,
            tokens,
            kv,
            seq,
            start_pos,
            scratch,
        )
    }

    /// Run Qwen 4's embedded MTP (Multi-Token Prediction) head on `next_token` + `prev_hc_streams`.
    pub fn forward_mtp_logits_gpu(
        &self,
        next_token: u32,
        prev_hc_streams: &[f32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let ModelWeightsVariant::Qwen4(w) = &self.weights.variant else {
            return Err(crate::config::ModelError::Unsupported(
                "MTP head is currently implemented for Qwen4".into(),
            ));
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        crate::arch::qwen4::gpu_forward_qwen4_mtp(
            &self.dev,
            &self.config,
            w,
            &self.weights.token_embd,
            lm_head,
            next_token,
            prev_hc_streams,
            kv,
            seq,
            pos,
            scratch,
        )
    }

    /// Greedy next token ID via GPU argmax (only 4-8 bytes transferred back from UMA!).
    pub fn argmax_next_token(&self, scratch: &ExecutionScratch) -> Result<u32> {
        if let Some(d) = &self.dist {
            if d.is_pp() {
                let last_rank = d.world_size() - 1;
                let mut tok_bytes = if d.rank() == last_rank {
                    sampling::argmax_f32_batch_with_scratch(
                        &self.dev,
                        &scratch.logits,
                        &scratch.argmax_stage1_vals,
                        &scratch.argmax_stage1_idxs,
                        &scratch.argmax_out,
                        1,
                        self.config.vocab_size,
                    );
                    let id = self.dev.read_u32(&scratch.argmax_out)?;
                    id[0].to_le_bytes()
                } else {
                    [0u8; 4]
                };
                d.comm
                    .broadcast_bytes(last_rank, &mut tok_bytes)
                    .map_err(|e| crate::config::ModelError::Unsupported(e.to_string()))?;
                return Ok(u32::from_le_bytes(tok_bytes));
            }
            if d.vocab_sharded {
                sampling::argmax_f32_val_idx(
                    &self.dev,
                    &scratch.logits,
                    &scratch.argmax_out,
                    d.local_vocab,
                    d.vocab_offset,
                );
                let pair = self.dev.read_u32(&scratch.argmax_out)?;
                let local_val = f32::from_bits(pair[0]);
                let local_idx = pair[1];
                let (_best_v, best_idx) = d
                    .comm
                    .all_reduce_argmax(local_val, local_idx)
                    .map_err(|e| crate::config::ModelError::Unsupported(e.to_string()))?;
                return Ok(best_idx);
            }
        }
        sampling::argmax_f32_batch_with_scratch(
            &self.dev,
            &scratch.logits,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.argmax_out,
            1,
            self.config.vocab_size,
        );
        let id = self.dev.read_u32(&scratch.argmax_out)?;
        Ok(id[0])
    }

    /// GPU-side temperature + Gumbel-max sampling when `top_k == 0 && top_p >= 1.0`.
    pub fn sample_gumbel_next_token(
        &self,
        scratch: &ExecutionScratch,
        temperature: f32,
        seed: u32,
    ) -> Result<Option<u32>> {
        if self.dist.is_some() {
            return Ok(None);
        }
        sampling::sample_gumbel_argmax_f32(
            &self.dev,
            &scratch.logits,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.argmax_out,
            self.config.vocab_size,
            temperature,
            seed,
        );
        let id = self.dev.read_u32(&scratch.argmax_out)?;
        Ok(Some(id[0]))
    }

    /// GPU-side candidate pre-filtering (`logits >= max_logit - window`) for fast top-k/top-p sampling.
    pub fn filter_top_candidates(
        &self,
        scratch: &ExecutionScratch,
        window: f32,
    ) -> Result<Option<Vec<(u32, f32)>>> {
        if self.dist.is_some() {
            return Ok(None);
        }
        let Some(count) = sampling::filter_top_candidates_f32(
            &self.dev,
            &scratch.logits,
            &scratch.argmax_stage1_vals,
            &scratch.argmax_stage1_idxs,
            &scratch.argmax_out,
            &scratch.cand_wg_counts,
            &scratch.cand_wg_offsets,
            &scratch.cand_total,
            &scratch.cand_ids,
            &scratch.cand_vals,
            self.config.vocab_size,
            window,
        )?
        else {
            return Ok(None);
        };
        let ids = self.dev.read_u32(&scratch.cand_ids)?;
        let vals = self.dev.read_f32(&scratch.cand_vals)?;
        Ok(Some(
            ids[..count]
                .iter()
                .copied()
                .zip(vals[..count].iter().copied())
                .collect(),
        ))
    }

    pub fn read_logits(&self, scratch: &ExecutionScratch) -> Result<Vec<f32>> {
        if let Some(d) = &self.dist {
            if d.is_pp() {
                let last_rank = d.world_size() - 1;
                let mut buf = if d.rank() == last_rank {
                    let v = self.dev.read_f32(&scratch.logits)?;
                    bytemuck::cast_slice(&v[..self.config.vocab_size]).to_vec()
                } else {
                    vec![0u8; self.config.vocab_size * 4]
                };
                d.comm
                    .broadcast_bytes(last_rank, &mut buf)
                    .map_err(|e| crate::config::ModelError::Unsupported(e.to_string()))?;
                return Ok(bytemuck::cast_slice(&buf).to_vec());
            }
            if d.vocab_sharded {
                let local = self.dev.read_f32(&scratch.logits)?;
                let mut full = vec![0.0f32; d.local_vocab * d.world_size()];
                d.comm
                    .all_gather_f32(&local[..d.local_vocab], &mut full)
                    .map_err(|e| crate::config::ModelError::Unsupported(e.to_string()))?;
                full.truncate(self.config.vocab_size);
                return Ok(full);
            }
        }
        Ok(self.dev.read_f32(&scratch.logits)?)
    }

    /// Synchronized per-operator GPU batch profile for supported frontier architectures (Gemma 4).
    pub fn profile_gemma4_batch(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::arch::gemma4::Gemma4DecodeProfile>> {
        let ModelWeightsVariant::Gemma4(w) = &self.weights.variant else {
            return Ok(None);
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let prof = crate::arch::gemma4::gpu_profile_gemma4_batch_dist(
            &self.dev,
            &self.config,
            w,
            &self.weights.token_embd,
            &self.weights.output_norm,
            lm_head,
            tokens,
            kv,
            seq,
            start_pos,
            scratch,
            self.dist.as_ref(),
        )?;
        Ok(Some(prof))
    }

    /// Synchronized per-operator decode profile for supported frontier architectures (Gemma 4).
    pub fn profile_gemma4_decode(
        &self,
        token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::arch::gemma4::Gemma4DecodeProfile>> {
        self.profile_gemma4_batch(&[token], kv, seq, start_pos, scratch)
    }

    /// Synchronized per-operator GPU batch profile for Qwen 4 (`qwen4exp`).
    pub fn profile_qwen4_batch(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::arch::qwen4::Qwen4DecodeProfile>> {
        let ModelWeightsVariant::Qwen4(w) = &self.weights.variant else {
            return Ok(None);
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let mut prof = crate::arch::qwen4::Qwen4DecodeProfile::default();
        crate::arch::qwen4::gpu_forward_qwen4_into_scratch_dist(
            &self.dev,
            &self.config,
            w,
            &self.weights.token_embd,
            lm_head,
            tokens,
            kv,
            seq,
            start_pos,
            scratch,
            Some(&mut prof),
            self.dist.as_ref(),
        )?;
        Ok(Some(prof))
    }

    /// Synchronized per-operator decode profile for Qwen 4 (`qwen4exp`).
    pub fn profile_qwen4_decode(
        &self,
        token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::arch::qwen4::Qwen4DecodeProfile>> {
        self.profile_qwen4_batch(&[token], kv, seq, start_pos, scratch)
    }

    /// Synchronized per-operator GPU batch profile for MiniMax M3 (`minimax-m3`).
    pub fn profile_minimax_m3_batch(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::arch::minimax_m3::MiniMaxM3DecodeProfile>> {
        let ModelWeightsVariant::MiniMaxM3(w) = &self.weights.variant else {
            return Ok(None);
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let mut prof = crate::arch::minimax_m3::MiniMaxM3DecodeProfile::default();
        crate::arch::minimax_m3::gpu_forward_minimax_m3_into_scratch(
            &self.dev,
            &self.config,
            w,
            &self.weights.token_embd,
            &self.weights.output_norm,
            lm_head,
            tokens,
            kv,
            seq,
            start_pos,
            scratch,
            self.dist.as_ref(),
            Some(&mut prof),
        )?;
        Ok(Some(prof))
    }

    /// Synchronized per-operator decode profile for MiniMax M3 (`minimax-m3`).
    pub fn profile_minimax_m3_decode(
        &self,
        token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::arch::minimax_m3::MiniMaxM3DecodeProfile>> {
        self.profile_minimax_m3_batch(&[token], kv, seq, start_pos, scratch)
    }

    /// Synchronized per-operator GPU batch profile for HY4-Flash (`hy_v4_flash`).
    pub fn profile_hy4_flash_batch(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::arch::hy4_flash::Hy4FlashDecodeProfile>> {
        let ModelWeightsVariant::Hy4Flash(w) = &self.weights.variant else {
            return Ok(None);
        };
        let lm_head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embd);
        let mut prof = crate::arch::hy4_flash::Hy4FlashDecodeProfile::default();
        crate::arch::hy4_flash::gpu_forward_hy4_flash_into_scratch_with_prof(
            &self.dev,
            &self.config,
            w,
            &self.weights.token_embd,
            &self.weights.output_norm,
            lm_head,
            tokens,
            kv,
            seq,
            start_pos,
            scratch,
            Some(&mut prof),
            self.dist.as_ref(),
        )?;
        Ok(Some(prof))
    }

    /// Synchronized per-operator decode profile for HY4-Flash (`hy_v4_flash`).
    pub fn profile_hy4_flash_decode(
        &self,
        token: u32,
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        start_pos: usize,
        scratch: &mut ExecutionScratch,
    ) -> Result<Option<crate::arch::hy4_flash::Hy4FlashDecodeProfile>> {
        self.profile_hy4_flash_batch(&[token], kv, seq, start_pos, scratch)
    }

    /// Compute L2-normalized mean-pooled embedding for `/v1/embeddings`.
    pub fn forward_embeddings(
        &self,
        tokens: &[u32],
        kv: &mut PagedKvCache,
        seq: &mut SequenceKv,
        scratch: &mut ExecutionScratch,
    ) -> Result<Vec<f32>> {
        let batch = tokens.len();
        self.run_layers(tokens, kv, seq, 0, scratch)?;
        let h = self.config.hidden_size;
        norm::rms_norm(
            &self.dev,
            &scratch.residual,
            &self.weights.output_norm,
            &scratch.normed,
            batch,
            h,
            self.config.rms_norm_eps,
        );
        unsafe {
            mean_pool_rows_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static((h as u32).div_ceil(256), 1, 1),
                CubeDim::new_1d(256),
                scratch.normed.as_arg(),
                scratch.x.as_arg(),
                batch as u32,
                h as u32,
            );
        }
        self.dev.record_launch();
        let mut emb = self.dev.read_f32(&scratch.x)?[..h].to_vec();
        let norm_val = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm_val > 0.0 {
            for v in &mut emb {
                *v /= norm_val;
            }
        }
        Ok(emb)
    }
}
