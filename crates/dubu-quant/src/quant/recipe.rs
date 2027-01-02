use anyhow::{Result, bail};
use dubu_core::core::{BudgetQuantPlan, DType, classify_tensor_role};
use std::sync::Arc;

use super::calibrate::{Block32HessianArchive, Block32RotatedHessian};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantRecipe {
    M31MaxQual,
    M31_1mHq,
    Qwen4_24Gb,
    Qwen4Dq4,
    Inkling2Small4NodeHq,
    Ernie55Flash2NodeHq,
    DeepSeek41_2NodeHq,
    Budget,
    DynamicHq,
    Ladder,
    MediaSpeed,
    MediaSpeedFp8,
}

/// Explicit per-invocation quantization configuration replacing process-global statics.
#[derive(Clone, Default)]
pub struct QuantContext {
    pub block_ldlq: bool,
    pub e2e_qp: bool,
    pub gsq: bool,
    pub dynamic_hq: bool,
    pub block32_hessians: Option<Arc<Block32HessianArchive>>,
}

impl QuantContext {
    pub fn from_flags(
        block_ldlq: bool,
        e2e_qp: bool,
        gsq: bool,
        dynamic_hq: bool,
        block32_hessians: Option<Arc<Block32HessianArchive>>,
    ) -> Self {
        Self {
            block_ldlq: block_ldlq || dynamic_hq,
            e2e_qp: e2e_qp || block_ldlq || dynamic_hq,
            gsq,
            dynamic_hq,
            block32_hessians,
        }
    }

    pub fn block32_hessian_for(&self, name: &str, cols: usize) -> Option<Block32RotatedHessian> {
        self.block32_hessians
            .as_ref()?
            .get_for_tensor(name, cols)
            .cloned()
    }

    #[inline]
    pub(super) fn use_gsq_for(&self, dtype: DType, cols: usize) -> bool {
        if !cols.is_multiple_of(32) {
            return false;
        }
        if self.dynamic_hq {
            // DynamicHq: use GSQ for sub-4-bit formats (DQ2/DQ2_64/DQ3/DQ3X) where
            // coordinate-descent refinement matters most; use fast vectorized BlockLDLQ/E2E-QP
            // for DQ4/DQ5/DQ6 unless `--gsq` is explicitly requested.
            return matches!(dtype, DType::DQ2 | DType::DQ2_64 | DType::DQ3 | DType::DQ3X)
                || self.gsq;
        }
        self.gsq
    }

    #[inline]
    pub(super) fn use_block_ldlq_or_e2e_qp_for(&self, dtype: DType, cols: usize) -> bool {
        if !cols.is_multiple_of(32) {
            return false;
        }
        if self.dynamic_hq && matches!(dtype, DType::DQ4 | DType::DQ5 | DType::DQ6) {
            return true;
        }
        self.block_ldlq || self.e2e_qp
    }
}

impl QuantRecipe {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "m31-maxqual" => Ok(Self::M31MaxQual),
            "m31-1m-hq" => Ok(Self::M31_1mHq),
            "qwen4-24gb" => Ok(Self::Qwen4_24Gb),
            "qwen4-dq4" => Ok(Self::Qwen4Dq4),
            "inkling2-small-4node-hq" => Ok(Self::Inkling2Small4NodeHq),
            "ernie55-flash-2node-hq" => Ok(Self::Ernie55Flash2NodeHq),
            "deepseek41-2node-hq" => Ok(Self::DeepSeek41_2NodeHq),
            "budget" => Ok(Self::Budget),
            "dynamic-hq" => Ok(Self::DynamicHq),
            "ladder" => Ok(Self::Ladder),
            "media-speed" | "media-speed-int8" | "w8a8-int8-convrot" => Ok(Self::MediaSpeed),
            "media-speed-fp8" | "fp8-e4m3" => Ok(Self::MediaSpeedFp8),
            other => {
                bail!(
                    "unknown recipe '{other}' (expected budget, dynamic-hq, ladder, media-speed, media-speed-fp8, m31-maxqual, m31-1m-hq, qwen4-24gb, qwen4-dq4, inkling2-small-4node-hq, ernie55-flash-2node-hq, deepseek41-2node-hq)"
                )
            }
        }
    }

    pub fn is_media_speed(self) -> bool {
        matches!(self, Self::MediaSpeed | Self::MediaSpeedFp8)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::M31MaxQual => "m31-maxqual",
            Self::M31_1mHq => "m31-1m-hq",
            Self::Qwen4_24Gb => "qwen4-24gb",
            Self::Qwen4Dq4 => "qwen4-dq4",
            Self::Inkling2Small4NodeHq => "inkling2-small-4node-hq",
            Self::Ernie55Flash2NodeHq => "ernie55-flash-2node-hq",
            Self::DeepSeek41_2NodeHq => "deepseek41-2node-hq",
            Self::Budget => "budget",
            Self::DynamicHq => "dynamic-hq",
            Self::Ladder => "ladder",
            Self::MediaSpeed => "media-speed",
            Self::MediaSpeedFp8 => "media-speed-fp8",
        }
    }

    pub(super) fn tensor_dtype(self, name: &str, layer_idx: Option<usize>) -> DType {
        if name.ends_with("_norm.weight")
            || name.ends_with(".bias")
            || name.ends_with("ffn_gate_inp.weight")
            || name.ends_with("ffn_gate_inp_shexp.weight")
            || name.ends_with("norm.weight")
            || name.ends_with("conv1d.weight")
            || name.ends_with("_res_query.weight")
            || name.ends_with(".attn_k_conv.weight")
            || name.ends_with(".attn_v_conv.weight")
            || name.ends_with(".attn_post_conv.weight")
            || name.ends_with(".ffn_post_conv.weight")
            || name.ends_with(".attn_rel_bias.weight")
            || name.ends_with(".attn_q_clip.weight")
            || name.ends_with(".attn_rel_clip.weight")
            || name.ends_with(".loop_msg_query.weight")
            || name.ends_with(".attn_b.weight")
            || name.ends_with(".attn_a_log.weight")
            || name.ends_with(".attn_dt_bias.weight")
            || name.ends_with(".attn_o_norm.weight")
            || name.ends_with(".attn_q_conv1d.weight")
            || name.ends_with(".attn_k_conv1d.weight")
            || name.ends_with(".attn_v_conv1d.weight")
            || name.ends_with(".indexer.attn_k_gate_ape.weight")
            || name.ends_with(".indexer.k_norm.bias")
            || name.ends_with(".ffn_gate_inp.bias")
            || name.ends_with(".ssm_a")
            || name.ends_with(".ssm_a.weight")
            || name.ends_with(".ssm_alpha.weight")
            || name.ends_with(".ssm_beta.weight")
            || name.contains(".hc_")
            || name == "hc_head_read.weight"
            || name == "output_hc_fn.weight"
            || name == "hc_head_fn.weight"
            || name.ends_with(".scale")
            || name.ends_with(".attn_sinks.weight")
            || name.ends_with(".attn_vha.weight")
            || name.ends_with(".attn_compressor_ape.weight")
            || name.ends_with(".indexer_compressor_value.weight")
            || name.ends_with(".indexer_compressor_gate.weight")
            || name.ends_with(".indexer_compressor_ape.weight")
            || name.ends_with(".exp_scale.weight")
            || name.ends_with("_base.weight")
            || name.ends_with("_scale.weight")
            || name.ends_with(".engram_gate.weight")
            || name.ends_with(".engram_kv_b.weight")
            || name.ends_with(".engram_lookup_norm.weight")
            || name.ends_with(".engram_pre_gamma.weight")
            || name.ends_with(".engram_hc_scale.weight")
        {
            return DType::F32;
        }
        if name == "per_layer_token_embd.weight" || name == "per_layer_tok_embd.weight" {
            return DType::Q8_0;
        }
        if name.contains(".indexer.q_proj")
            || name.contains(".indexer.k_proj")
            || name.contains(".attn_indexer_q")
            || name.contains(".attn_indexer_k")
            || name.contains(".index_q_proj")
            || name.contains(".index_k_proj")
            || name.contains(".indexer.attn_k")
            || name.contains(".indexer.attn_q_b")
            || name.contains(".indexer.proj")
            || name.contains(".indexer_attn_k")
            || name.contains(".indexer_attn_q_b")
            || name.contains(".indexer_proj")
            || name.contains(".attn_compressor_kv")
            || name.contains(".attn_compressor_gate")
            || name.contains(".attn_comp_wkv")
            || name.contains(".attn_comp_wgate")
            || name.contains(".engram_kv")
        {
            return DType::Q8_0;
        }
        if name == "token_embd.weight" || name == "output.weight" {
            return DType::Q8_0;
        }
        if name.contains(".ffn_") && name.contains("_exps.weight") {
            return match self {
                Self::M31_1mHq => {
                    if name.contains("ffn_down_exps") {
                        DType::DQ4
                    } else {
                        DType::DQ3
                    }
                }
                Self::M31MaxQual => {
                    if name.contains("ffn_down_exps")
                        || layer_idx.is_some_and(|l| !(16..40).contains(&l))
                    {
                        DType::DQ4
                    } else {
                        DType::DQ3
                    }
                }
                Self::Qwen4_24Gb => {
                    if layer_idx.is_some_and(|l| !(2..38).contains(&l))
                        || (name.contains("ffn_down_exps") && layer_idx.is_some_and(|l| l % 3 == 0))
                    {
                        DType::DQ4
                    } else {
                        DType::DQ3
                    }
                }
                Self::Qwen4Dq4 | Self::Inkling2Small4NodeHq => DType::DQ4,
                Self::Ernie55Flash2NodeHq => {
                    if name.contains("ffn_down_exps")
                        && layer_idx.is_some_and(|l| !(5..38).contains(&l))
                    {
                        DType::Q8_0
                    } else {
                        DType::DQ4
                    }
                }
                Self::DeepSeek41_2NodeHq => {
                    if name.contains("ffn_down_exps") {
                        DType::DQ3
                    } else {
                        DType::DQ2
                    }
                }
                Self::Budget | Self::DynamicHq | Self::Ladder => {
                    if name.contains("ffn_down_exps") {
                        DType::DQ4
                    } else {
                        DType::DQ3
                    }
                }
                Self::MediaSpeed | Self::MediaSpeedFp8 => DType::Q8_0,
            };
        }
        if name.contains(".attn_")
            || name.contains(".ffn_")
            || name.contains(".ssm_")
            || name.contains(".hc_")
            || name.starts_with("output_hc_")
            || name.starts_with("hc_head_")
            || name.contains(".ple_key")
            || name.contains(".ple_value")
            || name.contains(".nextn.eh_proj")
            || name.contains(".engram_kv")
        {
            return match self {
                Self::M31_1mHq | Self::M31MaxQual => {
                    if name.contains(".attn_k.")
                        || name.contains(".attn_v.")
                        || name.contains(".ffn_")
                    {
                        DType::Q8_0
                    } else {
                        DType::DQ4
                    }
                }
                Self::Qwen4_24Gb => {
                    if name.contains(".attn_v.")
                        || name.contains(".attn_output.")
                        || name.contains(".ssm_out.")
                        || name.contains(".ffn_gate_shexp.")
                        || name.contains(".ffn_up_shexp.")
                        || name.contains(".ffn_down_shexp.")
                    {
                        DType::Q8_0
                    } else {
                        DType::DQ4
                    }
                }
                Self::Qwen4Dq4
                | Self::Inkling2Small4NodeHq
                | Self::Ernie55Flash2NodeHq
                | Self::DeepSeek41_2NodeHq
                | Self::MediaSpeed
                | Self::MediaSpeedFp8 => DType::Q8_0,
                Self::Budget | Self::DynamicHq | Self::Ladder => {
                    if name.contains(".attn_v.")
                        || name.contains(".attn_output.")
                        || name.contains(".ssm_out.")
                        || name.contains(".ffn_gate_shexp.")
                        || name.contains(".ffn_up_shexp.")
                        || name.contains(".ffn_down_shexp.")
                    {
                        DType::DQ8
                    } else if name.contains(".attn_q")
                        || name.contains(".attn_k")
                        || name.contains(".ffn_")
                    {
                        DType::DQ5
                    } else {
                        DType::DQ6
                    }
                }
            };
        }
        DType::BF16
    }
}

pub enum ResolvedRecipe {
    Static(QuantRecipe),
    Planned { plan: Box<BudgetQuantPlan> },
}

impl ResolvedRecipe {
    pub fn name(&self) -> &str {
        match self {
            Self::Static(r) => r.name(),
            Self::Planned { plan } => {
                if plan.dynamic_hq {
                    "dynamic-hq"
                } else {
                    "budget"
                }
            }
        }
    }

    pub fn tensor_dtype(
        &self,
        name: &str,
        layer_idx: Option<usize>,
        n_layers: usize,
        n_dense_lead: usize,
    ) -> DType {
        match self {
            Self::Static(r) => r.tensor_dtype(name, layer_idx),
            Self::Planned { plan } => {
                if let Some(&dt) = plan.tensor_dtypes.get(name) {
                    return dt;
                }
                if let Some(stem) = name.strip_suffix(".attn_qkv_gate.weight")
                    && let Some(&dt) = plan.tensor_dtypes.get(&format!("{stem}.attn_qkv.weight"))
                {
                    return dt;
                }
                if let Some((stem, kind)) = name
                    .rsplit_once(".hc_")
                    .and_then(|(s, r)| Some((s, r.strip_suffix(".weight")?)))
                    && matches!(
                        kind,
                        "attn_down" | "attn_inject" | "ffn_down" | "ffn_inject"
                    )
                {
                    let which = if kind.starts_with("attn") {
                        "attn"
                    } else {
                        "ffn"
                    };
                    if let Some(&dt) = plan
                        .tensor_dtypes
                        .get(&format!("{stem}.hc_{which}_down_inject.weight"))
                    {
                        return dt;
                    }
                }
                if let Some(&dt) = name
                    .strip_prefix("hc_head_")
                    .and_then(|s| plan.tensor_dtypes.get(&format!("output_hc_{s}")))
                {
                    return dt;
                }
                match classify_tensor_role(name, layer_idx, n_layers, n_dense_lead) {
                    dubu_core::core::TensorRole::LockedF32 => DType::F32,
                    dubu_core::core::TensorRole::LmHead
                    | dubu_core::core::TensorRole::TokenEmbedding
                    | dubu_core::core::TensorRole::Indexer
                    | dubu_core::core::TensorRole::AttnValueOrOutput
                    | dubu_core::core::TensorRole::SharedExpertOrDenseLead => DType::Q8_0,
                    _ => DType::DQ4,
                }
            }
        }
    }
}
