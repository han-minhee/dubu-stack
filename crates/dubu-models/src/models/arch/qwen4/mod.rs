use crate::models::arch::{HostEmbeddingTable, PackedMoeProj};
use crate::models::config::Result;
use crate::models::lora::{
    LoraAdapter, LoraExecMode, merge_moe_proj_q8_0, merge_weight_matrix_bf16,
    merge_weight_matrix_q8_0,
};
use crate::models::scratch::WeightMatrix;
use dubu_kernels::kernels::{Device, GpuBuffer, sampling};
use std::collections::HashMap;

#[cfg(test)]
mod cpu;
mod ffn;
mod forward;
mod hc;
mod loader;
mod mtp;
mod qsa;

#[cfg(test)]
pub use cpu::CpuQwen4Attn;
#[cfg(test)]
pub use cpu::CpuQwen4HcMix;
#[cfg(test)]
pub use cpu::CpuQwen4Layer;
#[cfg(test)]
pub use cpu::CpuQwen4Model;
#[cfg(test)]
pub use cpu::CpuQwen4Moe;
#[cfg(test)]
pub use cpu::CpuQwen4Mtp;
#[cfg(test)]
pub use cpu::CpuQwen4Ple;
#[cfg(test)]
pub use cpu::CpuQwen4Shared;
pub use forward::gpu_forward_qwen4;
pub use forward::gpu_forward_qwen4_decode_batch_logits_with_lora;
pub use forward::gpu_forward_qwen4_decode_batch_logits_with_lora_dist;
pub use forward::gpu_forward_qwen4_decode_batch_with_lora;
pub use forward::gpu_forward_qwen4_draft_into_scratch;
pub use forward::gpu_forward_qwen4_into_scratch;
pub use forward::gpu_forward_qwen4_into_scratch_dist;
pub use forward::gpu_forward_qwen4_into_scratch_with_lora;
pub use forward::gpu_forward_qwen4_into_scratch_with_lora_dist;
pub use forward::gpu_forward_qwen4_into_scratch_with_lora_dist_npu;
pub use forward::gpu_forward_qwen4_scoped;
pub use forward::gpu_forward_qwen4_scoped_dist;
pub use forward::gpu_forward_qwen4_scoped_dist_lora_npu;
pub use forward::gpu_forward_qwen4_scoped_dist_npu;
pub use forward::gpu_forward_qwen4_verify_last_k;
pub use forward::gpu_forward_qwen4_verify_last_k_into_scratch;
pub use forward::gpu_forward_qwen4_verify_last_k_into_scratch_dist;
pub use forward::gpu_forward_qwen4_verify_last_k_into_scratch_dist_npu;
pub use forward::gpu_forward_qwen4_verify_last_k_with_ckpts;
pub use forward::gpu_forward_qwen4_verify_last_k_with_ckpts_dist;
pub use loader::load_qwen4_weights;
pub use loader::load_qwen4_weights_dist;
pub use loader::load_qwen4_weights_shard;
pub use mtp::copy_qwen4_hc_stream_to_mtp;
pub use mtp::gpu_forward_qwen4_mtp;
pub use mtp::gpu_forward_qwen4_mtp_token_gpu;

pub use ffn::gpu_run_qwen4_ffn_into_scratch;

use ffn::apply_lora_2d;
use ffn::gpu_run_qwen4_ffn_into_scratch_with_scope;
use ffn::has_lora_target;
use hc::can_rq_prefill_hc;
use hc::can_slim_hc_prefill;
use hc::gpu_q4_hc_mix_from_xn;
use hc::gpu_q4_hc_mix_from_xn_inner;
use hc::gpu_q4_hc_mix_into;
use hc::gpu_q4_hc_mix_into_inner;
use hc::want_hc_xn_fwht_q8;
use qsa::BatchedSeqs;
use qsa::gpu_run_qsa_layer_into_scratch;

fn gpu_zero_f32(dev: &Device, len: usize) -> GpuBuffer {
    let buf = dev.empty_f32(len);
    sampling::zero_f32(dev, &buf, len.max(1));
    buf
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4DecodeProfile {
    pub embed_ms: f64,
    pub ple_ms: f64,
    pub hc_ms: f64,
    pub deltanet_ms: f64,
    pub qsa_ms: f64,
    pub moe_router_ms: f64,
    pub moe_experts_ms: f64,
    pub moe_shared_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
    pub kernel_launches: usize,
}

pub struct Qwen4HcMixWeights {
    pub norm: GpuBuffer,
    pub down: Option<WeightMatrix>,
    pub up: WeightMatrix,
    pub inject: Option<WeightMatrix>,
    pub down_inject: Option<WeightMatrix>,
    pub hc_lr: usize,
    pub full_channel_gate: bool,
}

impl Qwen4HcMixWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.norm.byte_len() as u64
            + self.up.gpu_bytes()
            + self.down.as_ref().map_or(0, WeightMatrix::gpu_bytes)
            + self.inject.as_ref().map_or(0, WeightMatrix::gpu_bytes)
            + self.down_inject.as_ref().map_or(0, WeightMatrix::gpu_bytes)
    }
}

#[allow(clippy::large_enum_variant)]
pub enum Qwen4AttnWeights {
    Linear {
        qkv_gate: Option<WeightMatrix>,
        qkv_gate_ba_fused: bool,
        wqkv: Option<WeightMatrix>,
        wqkv_gate: Option<WeightMatrix>,
        beta_alpha: Option<WeightMatrix>,
        ssm_beta: Option<WeightMatrix>,
        ssm_alpha: Option<WeightMatrix>,
        ssm_dt: GpuBuffer,
        ssm_a: GpuBuffer,
        ssm_conv1d: GpuBuffer,
        ssm_norm: GpuBuffer,
        ssm_out: WeightMatrix,
    },
    Qsa {
        wq: WeightMatrix, // interleaved [Q | gate] -> 2 * n_heads * head_dim
        wk: WeightMatrix,
        wv: WeightMatrix,
        wo: WeightMatrix,
        q_norm: GpuBuffer,
        k_norm: GpuBuffer,
        index_q_proj: Option<WeightMatrix>,
        index_k_proj: Option<WeightMatrix>,
        index_q_norm: Option<GpuBuffer>,
        index_k_norm: Option<GpuBuffer>,
    },
}

pub struct Qwen4SharedExpertWeights {
    pub gate: WeightMatrix,
    pub up: WeightMatrix,
    pub down: WeightMatrix,
    pub gate_inp: Option<WeightMatrix>,
}

impl Qwen4SharedExpertWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.gate.gpu_bytes()
            + self.up.gpu_bytes()
            + self.down.gpu_bytes()
            + self.gate_inp.as_ref().map_or(0, WeightMatrix::gpu_bytes)
    }
}

pub struct Qwen4FfnWeights {
    pub router: WeightMatrix,
    pub gate_exps: PackedMoeProj,
    pub up_exps: PackedMoeProj,
    pub down_exps: PackedMoeProj,
    pub shared: Option<Qwen4SharedExpertWeights>,
    pub router_has_shared_gate: bool,
}

impl Qwen4FfnWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let n_exp = self.gate_exps.n_experts().max(1);
        let active_exps = n_experts_used.min(n_exp) as u64;
        let exp_total =
            self.gate_exps.byte_size() + self.up_exps.byte_size() + self.down_exps.byte_size();
        let active_bytes = (exp_total * active_exps) / (n_exp as u64);
        self.router.gpu_bytes()
            + active_bytes
            + self
                .shared
                .as_ref()
                .map_or(0, Qwen4SharedExpertWeights::gpu_bytes)
    }
}

pub struct Qwen4PleLayerWeights {
    pub key: WeightMatrix,
    pub value: WeightMatrix,
    pub norm_key: GpuBuffer,
    pub norm_query: GpuBuffer,
    pub norm_conv: GpuBuffer,
    pub conv1d: GpuBuffer,
}

impl Qwen4PleLayerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.key.gpu_bytes()
            + self.value.gpu_bytes()
            + (self.norm_key.byte_len()
                + self.norm_query.byte_len()
                + self.norm_conv.byte_len()
                + self.conv1d.byte_len()) as u64
    }
}

pub struct Qwen4LayerWeights {
    pub attn_hc: Qwen4HcMixWeights,
    pub attn: Qwen4AttnWeights,
    pub ffn_hc: Qwen4HcMixWeights,
    pub ffn: Qwen4FfnWeights,
    pub ple: Option<Qwen4PleLayerWeights>,
}

impl Qwen4LayerWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total =
            self.attn_hc.gpu_bytes() + self.ffn_hc.gpu_bytes() + self.ffn.gpu_bytes(n_experts_used);
        match &self.attn {
            Qwen4AttnWeights::Linear {
                qkv_gate,
                qkv_gate_ba_fused: _,
                wqkv,
                wqkv_gate,
                beta_alpha,
                ssm_beta,
                ssm_alpha,
                ssm_dt,
                ssm_a,
                ssm_conv1d,
                ssm_norm,
                ssm_out,
            } => {
                total += qkv_gate.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + wqkv.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + wqkv_gate.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + beta_alpha.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + ssm_beta.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + ssm_alpha.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + ssm_out.gpu_bytes()
                    + (ssm_dt.byte_len()
                        + ssm_a.byte_len()
                        + ssm_conv1d.byte_len()
                        + ssm_norm.byte_len()) as u64;
            }
            Qwen4AttnWeights::Qsa {
                wq,
                wk,
                wv,
                wo,
                q_norm,
                k_norm,
                index_q_proj,
                index_k_proj,
                index_q_norm,
                index_k_norm,
            } => {
                total += wq.gpu_bytes()
                    + wk.gpu_bytes()
                    + wv.gpu_bytes()
                    + wo.gpu_bytes()
                    + (q_norm.byte_len() + k_norm.byte_len()) as u64
                    + index_q_proj.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + index_k_proj.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + index_q_norm.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + index_k_norm.as_ref().map_or(0, |b| b.byte_len() as u64);
            }
        }
        if let Some(ple) = &self.ple {
            total += ple.gpu_bytes();
        }
        total
    }
}

pub struct Qwen4MtpWeights {
    pub enorm: GpuBuffer,
    pub hnorm: GpuBuffer,
    pub eh_proj: WeightMatrix,
    pub hc_head_norm: Option<GpuBuffer>,
    pub hc_head_down: Option<WeightMatrix>,
    pub hc_head_up: Option<WeightMatrix>,
    pub attn_hc: Qwen4HcMixWeights,
    pub attn: Qwen4AttnWeights,
    pub ffn_hc: Qwen4HcMixWeights,
    pub ffn: Qwen4FfnWeights,
}

pub struct Qwen4Weights {
    pub layers: Vec<Qwen4LayerWeights>,
    pub layer_offset: usize,
    pub per_layer_tok_embd: Option<HostEmbeddingTable>,
    pub per_layer_tok_embd_scale: f32,
    pub hc_head_norm: GpuBuffer,
    pub hc_head_down: WeightMatrix,
    pub hc_head_up: WeightMatrix,
    pub mtp: Option<Qwen4MtpWeights>,
    pub lora_shadow_2d: HashMap<String, WeightMatrix>,
    pub lora_shadow_moe: HashMap<String, PackedMoeProj>,
    pub merged_lora_name: Option<String>,
}

impl Qwen4Weights {
    pub fn supports_self_draft(&self) -> bool {
        if std::env::var("DUBU_QWEN4_ALLOW_2BIT_SELF_DRAFT")
            .ok()
            .as_deref()
            != Some("1")
        {
            return false;
        }
        self.layers.iter().any(|l| {
            matches!(&l.ffn.gate_exps, PackedMoeProj::UProg24 { .. })
                || match &l.attn {
                    Qwen4AttnWeights::Linear {
                        qkv_gate,
                        wqkv,
                        ssm_out,
                        ..
                    } => {
                        qkv_gate
                            .as_ref()
                            .is_some_and(|m| matches!(m, WeightMatrix::UProg24 { .. }))
                            || wqkv
                                .as_ref()
                                .is_some_and(|m| matches!(m, WeightMatrix::UProg24 { .. }))
                            || matches!(ssm_out, WeightMatrix::UProg24 { .. })
                    }
                    Qwen4AttnWeights::Qsa { wq, wk, wv, wo, .. } => {
                        matches!(wq, WeightMatrix::UProg24 { .. })
                            || matches!(wk, WeightMatrix::UProg24 { .. })
                            || matches!(wv, WeightMatrix::UProg24 { .. })
                            || matches!(wo, WeightMatrix::UProg24 { .. })
                    }
                }
        })
    }

    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = self.hc_head_norm.byte_len() as u64
            + self.hc_head_down.gpu_bytes()
            + self.hc_head_up.gpu_bytes();
        // Exclude host-resident mmap `per_layer_tok_embd`.
        for layer in &self.layers {
            total += layer.gpu_bytes(n_experts_used);
        }
        total
    }

    pub fn unmerge_lora(&mut self) {
        if self.lora_shadow_2d.is_empty() && self.lora_shadow_moe.is_empty() {
            self.merged_lora_name = None;
            return;
        }
        for (l, layer) in self.layers.iter_mut().enumerate() {
            match &mut layer.attn {
                Qwen4AttnWeights::Qsa { wq, wk, wv, wo, .. } => {
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_q.weight"))
                    {
                        *wq = orig;
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_k.weight"))
                    {
                        *wk = orig;
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_v.weight"))
                    {
                        *wv = orig;
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_output.weight"))
                    {
                        *wo = orig;
                    }
                }
                Qwen4AttnWeights::Linear {
                    qkv_gate,
                    wqkv,
                    wqkv_gate,
                    beta_alpha,
                    ssm_out,
                    ..
                } => {
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_qkv_gate.weight"))
                    {
                        *qkv_gate = Some(orig);
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_qkv.weight"))
                    {
                        *wqkv = Some(orig);
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.attn_gate.weight"))
                    {
                        *wqkv_gate = Some(orig);
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.ssm_beta_alpha.weight"))
                    {
                        *beta_alpha = Some(orig);
                    }
                    if let Some(orig) = self
                        .lora_shadow_2d
                        .remove(&format!("blk.{l}.ssm_out.weight"))
                    {
                        *ssm_out = orig;
                    }
                }
            }
            if let Some(sh) = layer.ffn.shared.as_mut() {
                if let Some(orig) = self
                    .lora_shadow_2d
                    .remove(&format!("blk.{l}.ffn_gate_shexp.weight"))
                {
                    sh.gate = orig;
                }
                if let Some(orig) = self
                    .lora_shadow_2d
                    .remove(&format!("blk.{l}.ffn_up_shexp.weight"))
                {
                    sh.up = orig;
                }
                if let Some(orig) = self
                    .lora_shadow_2d
                    .remove(&format!("blk.{l}.ffn_down_shexp.weight"))
                {
                    sh.down = orig;
                }
            }
            if let Some(orig) = self
                .lora_shadow_moe
                .remove(&format!("blk.{l}.ffn_gate_exps.weight"))
            {
                layer.ffn.gate_exps = orig;
            }
            if let Some(orig) = self
                .lora_shadow_moe
                .remove(&format!("blk.{l}.ffn_up_exps.weight"))
            {
                layer.ffn.up_exps = orig;
            }
            if let Some(orig) = self
                .lora_shadow_moe
                .remove(&format!("blk.{l}.ffn_down_exps.weight"))
            {
                layer.ffn.down_exps = orig;
            }
        }
        self.merged_lora_name = None;
    }

    pub fn merge_lora(
        &mut self,
        dev: &Device,
        adapter: &LoraAdapter,
        mode: LoraExecMode,
    ) -> Result<()> {
        self.unmerge_lora();
        let use_bf16 = mode == LoraExecMode::MergedBf16;
        let scale = adapter.user_scale;

        let merge_2d = |target: &str,
                        mat: &mut WeightMatrix,
                        shadows: &mut HashMap<String, WeightMatrix>|
         -> Result<()> {
            let Some(pair) = adapter.pairs.get(target) else {
                return Ok(());
            };
            if pair.n_experts != 1 {
                return Ok(());
            }
            let merged = if use_bf16 {
                merge_weight_matrix_bf16(dev, mat, pair, scale)?
            } else {
                merge_weight_matrix_q8_0(dev, mat, pair, scale)?
            };
            let orig = std::mem::replace(mat, merged);
            shadows.insert(target.to_string(), orig);
            Ok(())
        };

        let merge_3d = |target: &str,
                        proj: &mut PackedMoeProj,
                        shadows: &mut HashMap<String, PackedMoeProj>|
         -> Result<()> {
            let Some(pair) = adapter.pairs.get(target) else {
                return Ok(());
            };
            if pair.n_experts <= 1 {
                return Ok(());
            }
            let merged = merge_moe_proj_q8_0(dev, proj, pair, scale)?;
            let orig = std::mem::replace(proj, merged);
            shadows.insert(target.to_string(), orig);
            Ok(())
        };

        for (l, layer) in self.layers.iter_mut().enumerate() {
            match &mut layer.attn {
                Qwen4AttnWeights::Qsa { wq, wk, wv, wo, .. } => {
                    merge_2d(
                        &format!("blk.{l}.attn_q.weight"),
                        wq,
                        &mut self.lora_shadow_2d,
                    )?;
                    merge_2d(
                        &format!("blk.{l}.attn_k.weight"),
                        wk,
                        &mut self.lora_shadow_2d,
                    )?;
                    merge_2d(
                        &format!("blk.{l}.attn_v.weight"),
                        wv,
                        &mut self.lora_shadow_2d,
                    )?;
                    merge_2d(
                        &format!("blk.{l}.attn_output.weight"),
                        wo,
                        &mut self.lora_shadow_2d,
                    )?;
                }
                Qwen4AttnWeights::Linear {
                    qkv_gate,
                    wqkv,
                    wqkv_gate,
                    beta_alpha,
                    ssm_out,
                    ..
                } => {
                    if let Some(qg) = qkv_gate.as_mut() {
                        merge_2d(
                            &format!("blk.{l}.attn_qkv_gate.weight"),
                            qg,
                            &mut self.lora_shadow_2d,
                        )?;
                    }
                    if let Some(q) = wqkv.as_mut() {
                        merge_2d(
                            &format!("blk.{l}.attn_qkv.weight"),
                            q,
                            &mut self.lora_shadow_2d,
                        )?;
                    }
                    if let Some(g) = wqkv_gate.as_mut() {
                        merge_2d(
                            &format!("blk.{l}.attn_gate.weight"),
                            g,
                            &mut self.lora_shadow_2d,
                        )?;
                    }
                    if let Some(ba) = beta_alpha.as_mut() {
                        merge_2d(
                            &format!("blk.{l}.ssm_beta_alpha.weight"),
                            ba,
                            &mut self.lora_shadow_2d,
                        )?;
                    }
                    merge_2d(
                        &format!("blk.{l}.ssm_out.weight"),
                        ssm_out,
                        &mut self.lora_shadow_2d,
                    )?;
                }
            }
            if let Some(sh) = layer.ffn.shared.as_mut() {
                merge_2d(
                    &format!("blk.{l}.ffn_gate_shexp.weight"),
                    &mut sh.gate,
                    &mut self.lora_shadow_2d,
                )?;
                merge_2d(
                    &format!("blk.{l}.ffn_up_shexp.weight"),
                    &mut sh.up,
                    &mut self.lora_shadow_2d,
                )?;
                merge_2d(
                    &format!("blk.{l}.ffn_down_shexp.weight"),
                    &mut sh.down,
                    &mut self.lora_shadow_2d,
                )?;
            }
            merge_3d(
                &format!("blk.{l}.ffn_gate_exps.weight"),
                &mut layer.ffn.gate_exps,
                &mut self.lora_shadow_moe,
            )?;
            merge_3d(
                &format!("blk.{l}.ffn_up_exps.weight"),
                &mut layer.ffn.up_exps,
                &mut self.lora_shadow_moe,
            )?;
            merge_3d(
                &format!("blk.{l}.ffn_down_exps.weight"),
                &mut layer.ffn.down_exps,
                &mut self.lora_shadow_moe,
            )?;
        }
        self.merged_lora_name = Some(adapter.name.clone());
        Ok(())
    }
}

/// Dispatch `B=1` pre-quantized FWHT-`Q8_1_BlockSum` linear projections in Qwen4 directly
/// to native HIPRTC Wave32 `UProg24` / `UProg45` `sudot4` kernels on Linux HIP (avoiding
/// CubeCL fallback when the recipe policy is `Auto`), falling back cleanly to
/// [`WeightMatrix::linear_prequantized_fwht_q8_1_blocksum`].
#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_linear_prequantized_fwht_q8_1_blocksum(
    mat: &WeightMatrix,
    dev: &Device,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    let hiprtc_gemv_on = {
        static NO_HIPRTC_GEMV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*NO_HIPRTC_GEMV.get_or_init(|| std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMV").is_some())
    };
    #[cfg(all(feature = "hip", target_os = "linux"))]
    let u24_hiprtc_on = {
        static U24_HIPRTC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *U24_HIPRTC
            .get_or_init(|| dubu_kernels::kernels::env::env_bool("DUBU_QWEN4_U24_HIPRTC", false))
    };
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if dev.supports_native_dp4a
        && dev.supports_f16
        && dev.plane_size_min >= 32
        && dev.recipe_hiprtc_gemv_policy() != dubu_core::core::HiprtcGemvPolicy::Off
        && hiprtc_gemv_on
    {
        let cols = mat.cols();
        match mat {
            WeightMatrix::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                rows,
                ..
            } if (*rows <= 512 && cols >= 2048) || u24_hiprtc_on => {
                if dubu_kernels::kernels::hiprtc::try_gemv_uprog24_sdot4(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    0,
                    0,
                ) {
                    return true;
                }
            }
            WeightMatrix::UProg45 {
                plane_b4,
                plane_b1,
                scales,
                rows,
                ..
            } if *rows <= 512 && cols >= 2048 => {
                if dubu_kernels::kernels::hiprtc::try_gemv_uprog45_sdot4(
                    dev,
                    plane_b4,
                    plane_b1,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    false,
                ) {
                    return true;
                }
            }
            _ => {}
        }
    }
    mat.linear_prequantized_fwht_q8_1_blocksum(dev, x_q8_qs, x_q8_scales, x_q8_sums, out)
}

/// Dispatch `B=1` `F32` -> `FWHT-32 + Q8_1_BlockSum` + native HIPRTC `UProg24`/`UProg45` GEMV
/// (used for `lm_head`, output HC head, and PLE projections inside Qwen4 decode), falling back
/// cleanly to [`WeightMatrix::linear_with_q8_1_blocksum`].
#[allow(clippy::too_many_arguments)]
pub(super) fn qwen4_linear_with_q8_1_blocksum_b1(
    mat: &WeightMatrix,
    dev: &Device,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
) {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        let cols = mat.cols();
        if mat.supports_fwht_q8_1_dp4a(dev)
            && matches!(
                mat,
                WeightMatrix::UProg24 { .. } | WeightMatrix::UProg45 { .. }
            )
            && cols.is_multiple_of(32)
            && x_q8_qs.len >= (cols / 4).next_multiple_of(4)
            && x_q8_scales.len >= cols / 32
            && x_q8_sums.len >= cols / 32
            && dubu_kernels::kernels::hiprtc::try_fwht32_q8_1_blocksum_w32(
                dev,
                x,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                cols,
            )
            && qwen4_linear_prequantized_fwht_q8_1_blocksum(
                mat,
                dev,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
            )
        {
            return;
        }
    }
    mat.linear_with_q8_1_blocksum(
        dev,
        x,
        out,
        partial_scratch,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        1,
    );
}
