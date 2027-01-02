use super::super::*;

use crate::models::config::{ModelConfig, Result};
use crate::models::dist::DistContext;
use crate::models::lora::LoraRegistry;
use crate::models::scope::LayerSpec;
use crate::models::scratch::ExecutionScratch;
use crate::models::weights::{FfnWeights, LoadOptions, ModelWeightsVariant, TransformerWeights};
use dubu_dist::dist::ParallelMode;
#[cfg_attr(not(feature = "model-qwen4"), allow(unused_imports))]
use dubu_kernels::kernels::{Device, activation, norm};

impl TransformerModel {
    pub fn from_gguf(
        dev: Device,
        gguf: &dubu_core::gguf::GgufFile,
        opts: &LoadOptions,
    ) -> Result<Self> {
        Self::from_gguf_dist(dev, gguf, opts, None)
    }

    pub fn from_gguf_dist(
        dev: Device,
        gguf: &dubu_core::gguf::GgufFile,
        opts: &LoadOptions,
        dist_cfg: Option<DistLoadSpec>,
    ) -> Result<Self> {
        Self::from_gguf_scoped(dev, gguf, opts, dist_cfg, None)
    }

    pub fn from_gguf_scoped(
        dev: Device,
        gguf: &dubu_core::gguf::GgufFile,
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
            dubu_dist::dist::HeteroPolicy::Balanced,
            4096,
        )
    }

    pub fn from_gguf_scoped_with_policy(
        dev: Device,
        gguf: &dubu_core::gguf::GgufFile,
        opts: &LoadOptions,
        dist_cfg: Option<DistLoadSpec>,
        max_layers: Option<usize>,
        hetero_policy: dubu_dist::dist::HeteroPolicy,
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
        let quant_tier =
            dubu_core::core::quant_tier_from_dtype_bytes(gguf.tensors.values().map(|t| {
                (
                    t.ggml_type
                        .to_dtype()
                        .unwrap_or(dubu_core::core::DType::F32),
                    t.byte_len as u64,
                )
            }));
        Ok(Self {
            dev,
            config,
            weights,
            dist,
            npu: None,
            original_n_layers,
            lora: LoraRegistry::new(),
            quant_tier,
        })
    }

    pub fn from_uma_shard_dist(
        dev: Device,
        shard: &dubu_core::core::ShardFile,
        opts: &LoadOptions,
        dist_cfg: Option<DistLoadSpec>,
    ) -> Result<Self> {
        Self::from_uma_shard_scoped(dev, shard, opts, dist_cfg, None)
    }

    pub fn from_uma_shard_scoped(
        dev: Device,
        shard: &dubu_core::core::ShardFile,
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
            dubu_dist::dist::HeteroPolicy::Balanced,
            4096,
        )
    }

    pub fn from_uma_shard_scoped_with_policy(
        dev: Device,
        shard: &dubu_core::core::ShardFile,
        opts: &LoadOptions,
        dist_cfg: Option<DistLoadSpec>,
        max_layers: Option<usize>,
        hetero_policy: dubu_dist::dist::HeteroPolicy,
        kv_context_len: usize,
    ) -> Result<Self> {
        let cfg_val = shard.header.metadata_json.get("config").ok_or_else(|| {
            crate::models::config::ModelError::Unsupported(
                "dubu file missing metadata config".into(),
            )
        })?;
        let mut config: ModelConfig = serde_json::from_value(cfg_val.clone()).map_err(|e| {
            crate::models::config::ModelError::Unsupported(format!("invalid dubu config json: {e}"))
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
            TransformerWeights::load_rq_shard_dist(&dev, shard, &config, opts, dist.as_ref())?;
        let quant_tier = dubu_core::core::quant_tier_from_dtype_bytes(
            shard
                .header
                .tensors
                .iter()
                .map(|t| (t.dtype, t.total_bytes())),
        );
        Ok(Self {
            dev,
            config,
            weights,
            dist,
            npu: None,
            original_n_layers,
            lora: LoraRegistry::new(),
            quant_tier,
        })
    }

    pub fn set_npu_session(&mut self, npu: Option<Arc<dubu_npu::npu::NpuSession>>) {
        self.npu = npu;
    }

    pub fn supports_batch_verify(&self) -> bool {
        match self.weights.variant {
            ModelWeightsVariant::Standard => true,
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(_) => true,
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(_) => true,
            #[cfg(feature = "model-minimax-m3")]
            ModelWeightsVariant::MiniMaxM3(_) => true,
            #[cfg(feature = "model-hy4-flash")]
            ModelWeightsVariant::Hy4Flash(_) => true,
            #[cfg(feature = "model-inkling2")]
            ModelWeightsVariant::Inkling2(_) => true,
            #[cfg(feature = "model-muse-glimmer")]
            ModelWeightsVariant::MuseGlimmer(_) => true,
            #[cfg(feature = "model-nemochonk")]
            ModelWeightsVariant::NemoChonk(_) => true,
            #[cfg(feature = "model-ling3")]
            ModelWeightsVariant::Ling3(_) => true,
            #[cfg(feature = "model-deepseek41")]
            ModelWeightsVariant::DeepSeekV41(_) => true,
            #[cfg(feature = "model-ernie55")]
            ModelWeightsVariant::Ernie55(_) => false,
        }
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
            #[cfg(feature = "model-minimax-m3")]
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
                        (crate::models::arch::minimax_m3::MiniMaxM3FfnWeights::Dense { .. }, _) => {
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
            #[cfg(feature = "model-hy4-flash")]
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
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let is_qsa = matches!(
                        &l.attn,
                        crate::models::arch::qwen4::Qwen4AttnWeights::Qsa { .. }
                    );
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
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let b = crate::models::arch::gemma4::gemma4_layer_active_bytes(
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
            #[cfg(feature = "model-deepseek41")]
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
            #[cfg(feature = "model-inkling2")]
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
            #[cfg(feature = "model-ernie55")]
            ModelWeightsVariant::Ernie55(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let b = l.gpu_bytes(self.config.n_experts_used);
                    let kind = match &l.attn {
                        crate::models::arch::ernie55::Ernie55AttnWeights::Hca { .. } => {
                            "ernie55-hca"
                        }
                        crate::models::arch::ernie55::Ernie55AttnWeights::Mla { .. } => {
                            "ernie55-mla-dsa"
                        }
                    };
                    LayerSpec {
                        layer_idx: idx,
                        layer_kind: kind.to_owned(),
                        weight_bytes: b,
                        active_decode_bytes: b,
                    }
                })
                .collect(),
            #[cfg(feature = "model-nemochonk")]
            ModelWeightsVariant::NemoChonk(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let wb = l.gpu_bytes();
                    let ab = l.active_decode_bytes(self.config.n_experts_used);
                    let kind = match &l.attn {
                        crate::models::arch::nemochonk::NemoChonkAttnWeights::Gdp { .. } => {
                            "nemochonk-gdp"
                        }
                        crate::models::arch::nemochonk::NemoChonkAttnWeights::Mqa { .. } => {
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
            #[cfg(feature = "model-ling3")]
            ModelWeightsVariant::Ling3(w) => w
                .layers
                .iter()
                .enumerate()
                .map(|(idx, l)| {
                    let b = l.gpu_bytes();
                    let kind = match &l.attn {
                        crate::models::arch::ling3::Ling3AttnWeights::Kda(_) => "ling3-kda",
                        crate::models::arch::ling3::Ling3AttnWeights::Csa(_) => "ling3-csa",
                    };
                    LayerSpec {
                        layer_idx: idx,
                        layer_kind: kind.to_owned(),
                        weight_bytes: b,
                        active_decode_bytes: b,
                    }
                })
                .collect(),
            #[cfg(feature = "model-muse-glimmer")]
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
        #[allow(unused_variables)]
        let batch = tokens.len();
        #[allow(unused_variables)]
        let h = self.config.hidden_size;
        match &self.weights.variant {
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(_) => {
                let hc = self.config.frontier.qwen4.hc_mult.max(1);
                self.weights
                    .token_embd
                    .embed_gather_tokens(&self.dev, tokens, &scratch.x);
                dubu_kernels::kernels::hyperconn::hc_expand_init(
                    &self.dev,
                    &scratch.x,
                    &scratch.residual,
                    batch,
                    hc,
                    h,
                );
            }
            #[cfg(feature = "model-nemochonk")]
            ModelWeightsVariant::NemoChonk(_) => {
                let hc = self.config.frontier.nemochonk.hc_mult.max(1);
                self.weights
                    .token_embd
                    .embed_gather_tokens(&self.dev, tokens, &scratch.x);
                dubu_kernels::kernels::hyperconn::hc_expand_init(
                    &self.dev,
                    &scratch.x,
                    &scratch.residual,
                    batch,
                    hc,
                    h,
                );
            }
            #[cfg(feature = "model-gemma4")]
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
            #[cfg(feature = "model-muse-glimmer")]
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
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(w) => w.gpu_bytes(self.config.n_experts_used),
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(w) => w.gpu_bytes(self.config.n_experts_used),
            #[cfg(feature = "model-deepseek41")]
            ModelWeightsVariant::DeepSeekV41(w) => w.gpu_bytes(self.config.n_experts_used),
            #[cfg(feature = "model-inkling2")]
            ModelWeightsVariant::Inkling2(w) => {
                let ink = &self.config.frontier.inkling2;
                w.gpu_bytes(
                    self.config.n_experts_used,
                    ink.n_passes,
                    ink.core_start,
                    ink.core_end,
                )
            }
            #[cfg(feature = "model-minimax-m3")]
            ModelWeightsVariant::MiniMaxM3(w) => w.gpu_bytes(self.config.n_experts_used),
            #[cfg(feature = "model-hy4-flash")]
            ModelWeightsVariant::Hy4Flash(w) => w.active_gpu_bytes(self.config.n_experts_used),
            #[cfg(feature = "model-ernie55")]
            ModelWeightsVariant::Ernie55(w) => w.gpu_bytes(self.config.n_experts_used),
            #[cfg(feature = "model-nemochonk")]
            ModelWeightsVariant::NemoChonk(w) => w.active_decode_bytes(self.config.n_experts_used),
            #[cfg(feature = "model-muse-glimmer")]
            ModelWeightsVariant::MuseGlimmer(w) => w.active_decode_bytes(),
            #[cfg(feature = "model-ling3")]
            ModelWeightsVariant::Ling3(w) => w.gpu_bytes(),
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
}
