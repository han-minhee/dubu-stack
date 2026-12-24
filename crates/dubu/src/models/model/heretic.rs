use super::TransformerModel;
use crate::models::arch::nemochonk::{NemoChonkAttnWeights, NemoChonkFfnWeights};
use crate::models::arch::qwen4::Qwen4AttnWeights;
use crate::models::config::{ModelError, Result};
use crate::models::lora::HostLoraPair;
use crate::models::scratch::WeightMatrix;
use crate::models::weights::{FfnWeights, ModelWeightsVariant};
use serde::{Deserialize, Serialize};

/// Description of one modifiable linear projection exposed to Heretic (ARA / MPOA).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HereticTargetSpec {
    pub layer_idx: usize,
    pub component: String,
    pub tensor_name: String,
    pub in_dim: usize,
    pub out_dim: usize,
    #[serde(default)]
    pub tp_col_sharded: bool,
}

fn push_target(
    out: &mut Vec<HereticTargetSpec>,
    layer_idx: usize,
    component: &str,
    tensor_name: String,
    mat: &WeightMatrix,
    tp_col_sharded: bool,
) {
    out.push(HereticTargetSpec {
        layer_idx,
        component: component.to_owned(),
        tensor_name,
        in_dim: mat.cols(),
        out_dim: mat.rows(),
        tp_col_sharded,
    });
}

impl TransformerModel {
    /// Whether `tensor_name` is column-sharded (row-parallel) across active TP ranks.
    pub fn is_heretic_target_tp_col_sharded(&self, tensor_name: &str) -> bool {
        let Some(d) = self.dist.as_ref() else {
            return false;
        };
        if !d.is_tp() || d.world_size() <= 1 {
            return false;
        }
        if tensor_name.ends_with(".ffn_latent_up.weight") {
            return false;
        }
        tensor_name.ends_with(".attn_output.weight")
            || tensor_name.ends_with(".ffn_down.weight")
            || tensor_name.ends_with(".ffn_down_shexp.weight")
            || tensor_name.ends_with(".ssm_out.weight")
    }

    /// Slice a full unsharded [`HostLoraPair`] along `in_dim` for this rank when row-parallel under TP.
    pub fn slice_host_lora_pair_for_tp(&self, pair: &HostLoraPair) -> Result<HostLoraPair> {
        if !self.is_heretic_target_tp_col_sharded(&pair.target) {
            return Ok(pair.clone());
        }
        let d = self
            .dist
            .as_ref()
            .expect("checked in is_heretic_target_tp_col_sharded");
        let rank = d.rank();
        let ws = d.world_size();
        if !pair.in_dim.is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "LoRA target {} in_dim={} not divisible by TP world_size={ws}",
                pair.target, pair.in_dim
            )));
        }
        let local_in = pair.in_dim / ws;
        let col0 = rank * local_in;
        let mut a_local = Vec::with_capacity(pair.r * local_in);
        for row in 0..pair.r {
            let start = row * pair.in_dim + col0;
            a_local.extend_from_slice(&pair.a_f32[start..start + local_in]);
        }
        Ok(HostLoraPair {
            target: pair.target.clone(),
            r: pair.r,
            in_dim: local_in,
            out_dim: pair.out_dim,
            alpha: pair.alpha,
            use_rslora: pair.use_rslora,
            a_f32: a_local,
            b_f32: pair.b_f32.clone(),
        })
    }

    /// Enumerate all Heretic-modifiable linear projections (`attn.o_proj`, `mlp.down_proj`).
    pub fn heretic_targets(&self) -> Vec<HereticTargetSpec> {
        let mut out = Vec::new();
        match &self.weights.variant {
            ModelWeightsVariant::Standard => {
                for (local_l, layer) in self.weights.layers.iter().enumerate() {
                    let l = self.weights.layer_offset + local_l;
                    let wo_name = format!("blk.{l}.attn_output.weight");
                    let wo_sharded = self.is_heretic_target_tp_col_sharded(&wo_name);
                    push_target(
                        &mut out,
                        l,
                        "attn.o_proj",
                        wo_name,
                        &layer.o_proj,
                        wo_sharded,
                    );
                    if let FfnWeights::Dense { down, .. } = &layer.ffn {
                        let dn_name = format!("blk.{l}.ffn_down.weight");
                        let dn_sharded = self.is_heretic_target_tp_col_sharded(&dn_name);
                        push_target(&mut out, l, "mlp.down_proj", dn_name, down, dn_sharded);
                    }
                }
            }
            ModelWeightsVariant::MuseGlimmer(w) => {
                for (local_l, layer) in w.layers.iter().enumerate() {
                    let l = w.layer_offset + local_l;
                    let wo_name = format!("blk.{l}.attn_output.weight");
                    let wo_sharded = self.is_heretic_target_tp_col_sharded(&wo_name);
                    push_target(&mut out, l, "attn.o_proj", wo_name, &layer.wo, wo_sharded);
                    let dn_name = format!("blk.{l}.ffn_down.weight");
                    let dn_sharded = self.is_heretic_target_tp_col_sharded(&dn_name);
                    push_target(
                        &mut out,
                        l,
                        "mlp.down_proj",
                        dn_name,
                        &layer.ffn_down,
                        dn_sharded,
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
                    let wo_name = format!("blk.{l}.attn_output.weight");
                    let wo_sharded = self.is_heretic_target_tp_col_sharded(&wo_name);
                    push_target(&mut out, l, "attn.o_proj", wo_name, wo, wo_sharded);
                    match &layer.ffn {
                        Some(NemoChonkFfnWeights::Dense { down, .. }) => {
                            let dn_name = format!("blk.{l}.ffn_down.weight");
                            let dn_sharded = self.is_heretic_target_tp_col_sharded(&dn_name);
                            push_target(&mut out, l, "mlp.down_proj", dn_name, down, dn_sharded);
                        }
                        Some(NemoChonkFfnWeights::LatentMoe {
                            shexp_down,
                            latent_up,
                            ..
                        }) => {
                            let sh_name = format!("blk.{l}.ffn_down_shexp.weight");
                            let sh_sharded = self.is_heretic_target_tp_col_sharded(&sh_name);
                            push_target(
                                &mut out,
                                l,
                                "mlp.down_proj",
                                sh_name,
                                shexp_down,
                                sh_sharded,
                            );
                            let up_name = format!("blk.{l}.ffn_latent_up.weight");
                            let up_sharded = self.is_heretic_target_tp_col_sharded(&up_name);
                            push_target(
                                &mut out,
                                l,
                                "mlp.down_proj",
                                up_name,
                                latent_up,
                                up_sharded,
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
                            let name = format!("blk.{l}.ssm_out.weight");
                            let sharded = self.is_heretic_target_tp_col_sharded(&name);
                            push_target(&mut out, l, "attn.o_proj", name, ssm_out, sharded);
                        }
                        Qwen4AttnWeights::Qsa { wo, .. } => {
                            let name = format!("blk.{l}.attn_output.weight");
                            let sharded = self.is_heretic_target_tp_col_sharded(&name);
                            push_target(&mut out, l, "attn.o_proj", name, wo, sharded);
                        }
                    }
                    if let Some(sh) = &layer.ffn.shared {
                        let name = format!("blk.{l}.ffn_down_shexp.weight");
                        let sharded = self.is_heretic_target_tp_col_sharded(&name);
                        push_target(&mut out, l, "mlp.down_proj", name, &sh.down, sharded);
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
