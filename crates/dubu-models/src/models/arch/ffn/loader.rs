use super::super::*;
use crate::models::config::{FfnActivation, ModelConfig, Result};
use crate::models::scratch::WeightMatrix;
use crate::models::weights::{ExpertWeights, LoadOptions, prepare_raw_slice, upload_matrix};
use dubu_core::core::DType;
use dubu_core::gguf::GgufFile;
use dubu_kernels::kernels::{Device, GpuBuffer};

/// Shared MoE + Dense + Shared Expert FFN block across all frontier architectures.
#[allow(clippy::large_enum_variant)]
pub enum FrontierFfnWeights {
    InklingPacked {
        router: WeightMatrix,
        bias: Option<GpuBuffer>,
        gate_up: GpuBuffer,
        down: GpuBuffer,
        down_type: DType,
    },
    Dense {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
    Moe {
        router: WeightMatrix,
        exp_probs_b: Option<Vec<f32>>,
        experts: Vec<ExpertWeights>,
        shared_gate: Option<WeightMatrix>,
        shared_up: Option<WeightMatrix>,
        shared_down: Option<WeightMatrix>,
        shared_gate_inp: Option<WeightMatrix>,
    },
    PackedMoe {
        router: WeightMatrix,
        exp_probs_b: Option<GpuBuffer>,
        gate: PackedMoeProj,
        up: PackedMoeProj,
        down: PackedMoeProj,
        shared_gate: Option<WeightMatrix>,
        shared_up: Option<WeightMatrix>,
        shared_down: Option<WeightMatrix>,
        shared_gate_inp: Option<WeightMatrix>,
        d_ff_local: usize,
    },
}
impl FrontierFfnWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        match self {
            Self::InklingPacked {
                router,
                bias,
                gate_up,
                down,
                ..
            } => {
                let per_expert = (gate_up.byte_len() + down.byte_len()) / router.rows();
                router.gpu_bytes()
                    + bias.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + (per_expert * n_experts_used.min(router.rows())) as u64
            }
            Self::Dense { gate, up, down } => gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
            Self::Moe {
                router,
                experts,
                shared_gate,
                shared_up,
                shared_down,
                shared_gate_inp,
                ..
            } => {
                let mut total = router.gpu_bytes();
                if let Some(ex) = experts.first() {
                    total += (ex.gate.gpu_bytes() + ex.up.gpu_bytes() + ex.down.gpu_bytes())
                        * (n_experts_used as u64);
                }
                for m in [shared_gate, shared_up, shared_down, shared_gate_inp]
                    .into_iter()
                    .flatten()
                {
                    total += m.gpu_bytes();
                }
                total
            }
            Self::PackedMoe {
                router,
                exp_probs_b,
                gate,
                up,
                down,
                shared_gate,
                shared_up,
                shared_down,
                shared_gate_inp,
                ..
            } => {
                let mut total = router.gpu_bytes()
                    + exp_probs_b.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + gate.active_gpu_bytes(n_experts_used)
                    + up.active_gpu_bytes(n_experts_used)
                    + down.active_gpu_bytes(n_experts_used);
                for m in [shared_gate, shared_up, shared_down, shared_gate_inp]
                    .into_iter()
                    .flatten()
                {
                    total += m.gpu_bytes();
                }
                total
            }
        }
    }
}
pub fn load_frontier_ffn_weights(
    dev: &Device,
    gguf: &GgufFile,
    l: usize,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<FrontierFfnWeights> {
    let is_dense = cfg.n_experts == 0 || l < cfg.frontier.n_layer_dense_lead;
    if is_dense {
        let gate = load_matrix(dev, gguf, &format!("blk.{l}.ffn_gate.weight"), opts, bytes)?;
        let up = load_matrix(dev, gguf, &format!("blk.{l}.ffn_up.weight"), opts, bytes)?;
        let down = load_matrix(dev, gguf, &format!("blk.{l}.ffn_down.weight"), opts, bytes)?;
        return Ok(FrontierFfnWeights::Dense { gate, up, down });
    }

    let router = load_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_inp.weight"),
        opts,
        bytes,
    )?;
    let exp_probs_b = load_opt_host_vec(gguf, &format!("blk.{l}.exp_probs_b.bias"))?
        .or(load_opt_host_vec(
            gguf,
            &format!("blk.{l}.ffn_exp_probs_b"),
        )?)
        .or(load_opt_host_vec(
            gguf,
            &format!("blk.{l}.ffn_exp_probs_b.weight"),
        )?);

    let mut experts = Vec::with_capacity(cfg.n_experts);
    let gate_up_3d = format!("blk.{l}.ffn_gate_up_exps.weight");
    let gate_3d = format!("blk.{l}.ffn_gate_exps.weight");
    let up_3d = format!("blk.{l}.ffn_up_exps.weight");
    let down_3d = format!("blk.{l}.ffn_down_exps.weight");

    if gguf.tensors.contains_key(&gate_up_3d) && gguf.tensors.contains_key(&down_3d) {
        let gu_info = gguf.tensor_info(&gate_up_3d)?;
        let (slices, total_rows, cols) = gu_info.shape_3d()?;
        let half_rows = total_rows / 2;
        let down_info = gguf.tensor_info(&down_3d)?;
        let (down_slices, d_rows, d_cols) = down_info.shape_3d()?;
        // Inkling Mini uses Q5_K gate/up and alternates Q5_1 and Q8_0 down projections.
        // Keep all expert IDs, weights and activations on device across the entire batch.
        let down_type = down_info.ggml_type.to_dtype()?;
        if matches!(cfg.frontier.ffn_activation, FfnActivation::SiTu)
            && cfg.frontier.expert_gating_sigmoid
            && !cfg.frontier.has_shared_expert
            && gu_info.ggml_type.to_dtype()? == DType::Q5_K
            && matches!(down_type, DType::Q5_1 | DType::Q8_0)
            && cfg.n_experts <= 512
            && (1..=32).contains(&cfg.n_experts_used)
            && cfg.n_experts_used <= cfg.n_experts
        {
            if slices != cfg.n_experts
                || down_slices != slices
                || router.rows() != slices
                || router.cols() != cfg.hidden_size
                || cols != cfg.hidden_size
                || d_rows != cols
                || total_rows != 2 * cfg.expert_intermediate_size
                || d_cols != half_rows
                || !cols.is_multiple_of(256)
                || !d_cols.is_multiple_of(32)
                || exp_probs_b.as_ref().is_some_and(|b| b.len() != slices)
            {
                return Err(crate::models::config::ModelError::Unsupported(format!(
                    "invalid Inkling expert layout at layer {l}"
                )));
            }
            let gate_up = dev.create_u32_from_bytes(gguf.tensor_bytes(&gate_up_3d)?);
            let down = dev.create_u32_from_bytes(gguf.tensor_bytes(&down_3d)?);
            let bias = exp_probs_b.as_deref().map(|b| dev.create_f32(b));
            *bytes += (gate_up.byte_len()
                + down.byte_len()
                + bias.as_ref().map_or(0, GpuBuffer::byte_len)) as u64;
            return Ok(FrontierFfnWeights::InklingPacked {
                router,
                bias,
                gate_up,
                down,
                down_type,
            });
        }
        for e in 0..slices.min(cfg.n_experts) {
            let gu_raw = gguf.tensor_3d_slice_bytes(&gate_up_3d, e)?;
            let half_bytes = gu_raw.len() / 2;
            let gp = prepare_raw_slice(
                &format!("blk.{l}.ffn_gate.{e}"),
                gu_info.ggml_type,
                half_rows,
                cols,
                &gu_raw[..half_bytes],
                opts.repack_soa,
            )?;
            let up = prepare_raw_slice(
                &format!("blk.{l}.ffn_up.{e}"),
                gu_info.ggml_type,
                half_rows,
                cols,
                &gu_raw[half_bytes..],
                opts.repack_soa,
            )?;
            let dp_raw = gguf.tensor_3d_slice_bytes(&down_3d, e)?;
            let dp = prepare_raw_slice(
                &format!("blk.{l}.ffn_down.{e}"),
                down_info.ggml_type,
                d_rows,
                d_cols,
                dp_raw,
                opts.repack_soa,
            )?;
            let gate = upload_matrix(dev, gp);
            let up = upload_matrix(dev, up);
            let down = upload_matrix(dev, dp);
            *bytes += gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes();
            experts.push(ExpertWeights { gate, up, down });
        }
    } else if gguf.tensors.contains_key(&gate_3d)
        && gguf.tensors.contains_key(&up_3d)
        && gguf.tensors.contains_key(&down_3d)
    {
        let gates = load_3d_matrix_slices(dev, gguf, &gate_3d, opts, bytes)?;
        let ups = load_3d_matrix_slices(dev, gguf, &up_3d, opts, bytes)?;
        let downs = load_3d_matrix_slices(dev, gguf, &down_3d, opts, bytes)?;
        for ((g, u), d) in gates.into_iter().zip(ups).zip(downs) {
            experts.push(ExpertWeights {
                gate: g,
                up: u,
                down: d,
            });
        }
    } else {
        for e in 0..cfg.n_experts {
            let gate = load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_gate.{e}.weight"),
                opts,
                bytes,
            )?;
            let up = load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_up.{e}.weight"),
                opts,
                bytes,
            )?;
            let down = load_matrix(
                dev,
                gguf,
                &format!("blk.{l}.ffn_down.{e}.weight"),
                opts,
                bytes,
            )?;
            experts.push(ExpertWeights { gate, up, down });
        }
    }

    let shared_gate = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_shexp.weight"),
        opts,
        bytes,
    )?;
    let shared_up = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_up_shexp.weight"),
        opts,
        bytes,
    )?;
    let shared_down = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_down_shexp.weight"),
        opts,
        bytes,
    )?;
    let shared_gate_inp = load_opt_matrix(
        dev,
        gguf,
        &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
        opts,
        bytes,
    )?;

    Ok(FrontierFfnWeights::Moe {
        router,
        exp_probs_b,
        experts,
        shared_gate,
        shared_up,
        shared_down,
        shared_gate_inp,
    })
}
