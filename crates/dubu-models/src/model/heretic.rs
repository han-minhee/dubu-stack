use super::TransformerModel;
use crate::arch::nemochonk::{NemoChonkAttnWeights, NemoChonkFfnWeights};
use crate::arch::qwen4::Qwen4AttnWeights;
use crate::config::{ModelError, Result};
use crate::scratch::WeightMatrix;
use crate::weights::{FfnWeights, ModelWeightsVariant};
use serde::{Deserialize, Serialize};

/// Description of one modifiable linear projection exposed to Heretic (ARA / MPOA).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HereticTargetSpec {
    pub layer_idx: usize,
    pub component: String,
    pub tensor_name: String,
    pub in_dim: usize,
    pub out_dim: usize,
}

fn push_target(
    out: &mut Vec<HereticTargetSpec>,
    layer_idx: usize,
    component: &str,
    tensor_name: String,
    mat: &WeightMatrix,
) {
    out.push(HereticTargetSpec {
        layer_idx,
        component: component.to_owned(),
        tensor_name,
        in_dim: mat.cols(),
        out_dim: mat.rows(),
    });
}

impl TransformerModel {
    /// Enumerate all Heretic-modifiable linear projections (`attn.o_proj`, `mlp.down_proj`).
    pub fn heretic_targets(&self) -> Vec<HereticTargetSpec> {
        let mut out = Vec::new();
        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                for (local_l, layer) in self.weights.layers.iter().enumerate() {
                    let l = self.weights.layer_offset + local_l;
                    push_target(
                        &mut out,
                        l,
                        "attn.o_proj",
                        format!("blk.{l}.attn_output.weight"),
                        &layer.o_proj,
                    );
                    if let FfnWeights::Dense { down, .. } = &layer.ffn {
                        push_target(
                            &mut out,
                            l,
                            "mlp.down_proj",
                            format!("blk.{l}.ffn_down.weight"),
                            down,
                        );
                    }
                }
            }
            ModelWeightsVariant::MuseGlimmer(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    push_target(
                        &mut out,
                        l,
                        "attn.o_proj",
                        format!("blk.{l}.attn_output.weight"),
                        &layer.wo,
                    );
                    push_target(
                        &mut out,
                        l,
                        "mlp.down_proj",
                        format!("blk.{l}.ffn_down.weight"),
                        &layer.ffn_down,
                    );
                }
            }
            ModelWeightsVariant::NemoChonk(w) => {
                for layer in &w.layers {
                    let l = layer.global_layer_idx;
                    let wo = match &layer.attn {
                        NemoChonkAttnWeights::Gdp { wo, .. }
                        | NemoChonkAttnWeights::Mqa { wo, .. } => wo,
                    };
                    push_target(
                        &mut out,
                        l,
                        "attn.o_proj",
                        format!("blk.{l}.attn_output.weight"),
                        wo,
                    );
                    match &layer.ffn {
                        Some(NemoChonkFfnWeights::Dense { down, .. }) => {
                            push_target(
                                &mut out,
                                l,
                                "mlp.down_proj",
                                format!("blk.{l}.ffn_down.weight"),
                                down,
                            );
                        }
                        Some(NemoChonkFfnWeights::LatentMoe {
                            shexp_down,
                            latent_up,
                            ..
                        }) => {
                            push_target(
                                &mut out,
                                l,
                                "mlp.down_proj",
                                format!("blk.{l}.ffn_down_shexp.weight"),
                                shexp_down,
                            );
                            push_target(
                                &mut out,
                                l,
                                "mlp.down_proj",
                                format!("blk.{l}.ffn_latent_up.weight"),
                                latent_up,
                            );
                        }
                        None => {}
                    }
                }
            }
            ModelWeightsVariant::Qwen4(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    match &layer.attn {
                        Qwen4AttnWeights::Linear { ssm_out, .. } => {
                            push_target(
                                &mut out,
                                l,
                                "attn.o_proj",
                                format!("blk.{l}.ssm_out.weight"),
                                ssm_out,
                            );
                        }
                        Qwen4AttnWeights::Qsa { wo, .. } => {
                            push_target(
                                &mut out,
                                l,
                                "attn.o_proj",
                                format!("blk.{l}.attn_output.weight"),
                                wo,
                            );
                        }
                    }
                    if let Some(sh) = &layer.ffn.shared {
                        push_target(
                            &mut out,
                            l,
                            "mlp.down_proj",
                            format!("blk.{l}.ffn_down_shexp.weight"),
                            &sh.down,
                        );
                    }
                }
            }
            _ => {}
        }
        out
    }

    /// Whether `forward_decode_batch_logits_gpu_with_lora` applies runtime LoRA for this arch.
    pub fn supports_decode_batch_lora(&self) -> bool {
        matches!(
            self.weights.variant,
            ModelWeightsVariant::Standard | ModelWeightsVariant::Qwen4(_)
        )
    }

    fn find_heretic_weight(&self, tensor_name: &str) -> Option<&WeightMatrix> {
        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                for (local_l, layer) in self.weights.layers.iter().enumerate() {
                    let l = self.weights.layer_offset + local_l;
                    if tensor_name == format!("blk.{l}.attn_output.weight") {
                        return Some(&layer.o_proj);
                    }
                    if let FfnWeights::Dense { down, .. } = &layer.ffn
                        && tensor_name == format!("blk.{l}.ffn_down.weight")
                    {
                        return Some(down);
                    }
                }
            }
            ModelWeightsVariant::MuseGlimmer(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    if tensor_name == format!("blk.{l}.attn_output.weight") {
                        return Some(&layer.wo);
                    }
                    if tensor_name == format!("blk.{l}.ffn_down.weight") {
                        return Some(&layer.ffn_down);
                    }
                }
            }
            ModelWeightsVariant::NemoChonk(w) => {
                for layer in &w.layers {
                    let l = layer.global_layer_idx;
                    if tensor_name == format!("blk.{l}.attn_output.weight") {
                        return Some(match &layer.attn {
                            NemoChonkAttnWeights::Gdp { wo, .. }
                            | NemoChonkAttnWeights::Mqa { wo, .. } => wo,
                        });
                    }
                    match &layer.ffn {
                        Some(NemoChonkFfnWeights::Dense { down, .. })
                            if tensor_name == format!("blk.{l}.ffn_down.weight") =>
                        {
                            return Some(down);
                        }
                        Some(NemoChonkFfnWeights::LatentMoe {
                            shexp_down,
                            latent_up,
                            ..
                        }) => {
                            if tensor_name == format!("blk.{l}.ffn_down_shexp.weight") {
                                return Some(shexp_down);
                            }
                            if tensor_name == format!("blk.{l}.ffn_latent_up.weight") {
                                return Some(latent_up);
                            }
                        }
                        _ => {}
                    }
                }
            }
            ModelWeightsVariant::Qwen4(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    match &layer.attn {
                        Qwen4AttnWeights::Linear { ssm_out, .. }
                            if tensor_name == format!("blk.{l}.ssm_out.weight") =>
                        {
                            return Some(ssm_out);
                        }
                        Qwen4AttnWeights::Qsa { wo, .. }
                            if tensor_name == format!("blk.{l}.attn_output.weight") =>
                        {
                            return Some(wo);
                        }
                        _ => {}
                    }
                    if let Some(sh) = &layer.ffn.shared
                        && tensor_name == format!("blk.{l}.ffn_down_shexp.weight")
                    {
                        return Some(&sh.down);
                    }
                }
            }
            _ => {}
        }
        None
    }

    /// Dequantize a modifiable target matrix to standard-space row-major `[out_dim, in_dim]` `f32`.
    pub fn dequantize_heretic_target(&self, tensor_name: &str) -> Result<(usize, usize, Vec<f32>)> {
        let mat = self.find_heretic_weight(tensor_name).ok_or_else(|| {
            ModelError::Unsupported(format!("Heretic target weight not found: {tensor_name}"))
        })?;
        let vals = mat.to_host_f32(&self.dev)?;
        Ok((mat.rows(), mat.cols(), vals))
    }
}
