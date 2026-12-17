use std::time::Instant;

use dubu_core::{DType, DubuShardFile};
use dubu_gguf::GgufFile;
use dubu_kernels::{
    activation, attention,
    attention::AttnConfig,
    backend::{GpuBuffer, UmaDevice},
    gemv, hyperconn, indexer, moe, norm, rope,
    rope::RopeConfig,
    sampling, uma_quant_kernels,
};
use dubu_kv::{KvDType, PagedKvCache, SequenceKv};

use super::minimax_m3::{all_reduce_mm_comm_inplace, load_gguf_matrix_sharded};
use super::offload_table::HostEmbeddingTable;
use super::{
    PackedMoeProj, add_inplace, add_into, copy_slice, cpu_apply_ffn_act, cpu_dequant_slice,
    cpu_load_3d_slices, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm,
    cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid, extract_strided_cols, load_matrix,
    load_matrix_any, load_opt_vec, load_packed_moe_proj, load_vec, load_vec_any,
    scatter_strided_cols,
};
use crate::config::{ModelConfig, ModelError, Result};
use crate::dist::DistContext;
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, prepare_raw_slice, read_f32_vector, upload_matrix,
};

#[derive(Debug, Clone, Default)]
pub struct Hy4FlashDecodeProfile {
    pub engram_ms: f64,
    pub hc_ms: f64,
    pub mla_proj_ms: f64,
    pub rope_kv_ms: f64,
    pub indexer_ms: f64,
    pub attn_ms: f64,
    pub attn_out_ms: f64,
    pub ffn_ms: f64,
    pub moe_router_ms: f64,
    pub moe_latent_ms: f64,
    pub moe_experts_ms: f64,
    pub moe_shared_ms: f64,
    pub comm_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
    pub launches: u64,
}

pub struct Hy4FlashEngramWeights {
    pub kv: WeightMatrix,
    pub kv_b: GpuBuffer,
    pub gate: GpuBuffer,
    pub lookup_norm: GpuBuffer,
    pub pre_gamma: GpuBuffer,
    pub hc_scale: GpuBuffer,
}

impl Hy4FlashEngramWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.kv.gpu_bytes()
            + self.kv_b.byte_len() as u64
            + self.gate.byte_len() as u64
            + self.lookup_norm.byte_len() as u64
            + self.pre_gamma.byte_len() as u64
            + self.hc_scale.byte_len() as u64
    }
}

pub struct Hy4FlashIndexerWeights {
    pub attn_k: WeightMatrix,
    pub k_norm: GpuBuffer,
    pub comp_val: WeightMatrix,
    pub comp_gate: WeightMatrix,
    pub comp_ape: GpuBuffer,
    pub comp_norm: GpuBuffer,
    pub attn_q_b: WeightMatrix,
    pub proj: WeightMatrix,
}

impl Hy4FlashIndexerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.attn_k.gpu_bytes()
            + self.k_norm.byte_len() as u64
            + self.comp_val.gpu_bytes()
            + self.comp_gate.gpu_bytes()
            + self.comp_ape.byte_len() as u64
            + self.comp_norm.byte_len() as u64
            + self.attn_q_b.gpu_bytes()
            + self.proj.gpu_bytes()
    }
}

pub struct Hy4FlashMlaWeights {
    pub attn_norm: GpuBuffer,
    pub attn_sinks: GpuBuffer,
    pub wq_a: WeightMatrix,
    pub q_a_norm: GpuBuffer,
    pub wq_b: WeightMatrix,
    pub wkv_a_mqa: WeightMatrix,
    pub kv_a_norm: GpuBuffer,
    pub wk_b: WeightMatrix,
    pub wv_b: WeightMatrix,
    pub wo: WeightMatrix,
    pub wqkv_gate: WeightMatrix,
    pub post_norm: GpuBuffer,
    pub indexer: Option<Hy4FlashIndexerWeights>,
    pub local_nh: usize,
    pub is_swa: bool,
}

impl Hy4FlashMlaWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.attn_norm.byte_len() as u64
            + self.attn_sinks.byte_len() as u64
            + self.wq_a.gpu_bytes()
            + self.q_a_norm.byte_len() as u64
            + self.wq_b.gpu_bytes()
            + self.wkv_a_mqa.gpu_bytes()
            + self.kv_a_norm.byte_len() as u64
            + self.wk_b.gpu_bytes()
            + self.wv_b.gpu_bytes()
            + self.wo.gpu_bytes()
            + self.wqkv_gate.gpu_bytes()
            + self.post_norm.byte_len() as u64
            + self
                .indexer
                .as_ref()
                .map_or(0, Hy4FlashIndexerWeights::gpu_bytes)
    }
}

#[allow(clippy::large_enum_variant)]
pub enum Hy4FlashFfnWeights {
    Dense {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
    LatentMoe {
        gate_inp: WeightMatrix,
        exp_probs_b: Option<GpuBuffer>,
        routed_down: Option<WeightMatrix>,
        routed_up: Option<WeightMatrix>,
        gate_exps: PackedMoeProj,
        up_exps: PackedMoeProj,
        down_exps: PackedMoeProj,
        shexp_gate: WeightMatrix,
        shexp_up: WeightMatrix,
        shexp_down: WeightMatrix,
    },
}

impl Hy4FlashFfnWeights {
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Dense { gate, up, down } => gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
            Self::LatentMoe {
                gate_inp,
                exp_probs_b,
                routed_down,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
            } => {
                gate_inp.gpu_bytes()
                    + exp_probs_b.as_ref().map_or(0, |b| b.byte_len() as u64)
                    + routed_down.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + routed_up.as_ref().map_or(0, WeightMatrix::gpu_bytes)
                    + gate_exps.byte_size()
                    + up_exps.byte_size()
                    + down_exps.byte_size()
                    + shexp_gate.gpu_bytes()
                    + shexp_up.gpu_bytes()
                    + shexp_down.gpu_bytes()
            }
        }
    }
}

pub struct Hy4FlashLayerWeights {
    pub hc_attn_fn: WeightMatrix,
    pub hc_attn_base: GpuBuffer,
    pub hc_attn_scale: GpuBuffer,
    pub hc_ffn_fn: WeightMatrix,
    pub hc_ffn_base: GpuBuffer,
    pub hc_ffn_scale: GpuBuffer,
    pub engram: Option<Hy4FlashEngramWeights>,
    pub mla: Hy4FlashMlaWeights,
    pub ffn_norm: GpuBuffer,
    pub ffn: Hy4FlashFfnWeights,
    pub ffn_post_norm: GpuBuffer,
    pub swiglu_clamp: f32,
}

impl Hy4FlashLayerWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.hc_attn_fn.gpu_bytes()
            + self.hc_attn_base.byte_len() as u64
            + self.hc_attn_scale.byte_len() as u64
            + self.hc_ffn_fn.gpu_bytes()
            + self.hc_ffn_base.byte_len() as u64
            + self.hc_ffn_scale.byte_len() as u64
            + self
                .engram
                .as_ref()
                .map_or(0, Hy4FlashEngramWeights::gpu_bytes)
            + self.mla.gpu_bytes()
            + self.ffn_norm.byte_len() as u64
            + self.ffn.gpu_bytes()
            + self.ffn_post_norm.byte_len() as u64
    }
}

pub struct Hy4FlashMtpWeights {
    pub enorm: GpuBuffer,
    pub hnorm: GpuBuffer,
    pub eh_proj: WeightMatrix,
    pub shared_head_norm: GpuBuffer,
    pub mla: Hy4FlashMlaWeights,
    pub ffn_norm: GpuBuffer,
    pub ffn: Hy4FlashFfnWeights,
    pub ffn_post_norm: GpuBuffer,
    pub swiglu_clamp: f32,
}

impl Hy4FlashMtpWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.enorm.byte_len() as u64
            + self.hnorm.byte_len() as u64
            + self.eh_proj.gpu_bytes()
            + self.shared_head_norm.byte_len() as u64
            + self.mla.gpu_bytes()
            + self.ffn_norm.byte_len() as u64
            + self.ffn.gpu_bytes()
            + self.ffn_post_norm.byte_len() as u64
    }
}

pub struct Hy4FlashWeights {
    pub per_layer_tok_embd: Option<HostEmbeddingTable>,
    pub hc_head_fn: WeightMatrix,
    pub hc_head_base: GpuBuffer,
    pub hc_head_scale: GpuBuffer,
    pub layers: Vec<Hy4FlashLayerWeights>,
    pub mtp: Option<Hy4FlashMtpWeights>,
}

impl Hy4FlashWeights {
    pub fn gpu_bytes(&self) -> u64 {
        self.hc_head_fn.gpu_bytes()
            + self.hc_head_base.byte_len() as u64
            + self.hc_head_scale.byte_len() as u64
            + self
                .layers
                .iter()
                .map(Hy4FlashLayerWeights::gpu_bytes)
                .sum::<u64>()
            + self.mtp.as_ref().map_or(0, Hy4FlashMtpWeights::gpu_bytes)
    }

    pub fn host_resident_bytes(&self) -> u64 {
        self.per_layer_tok_embd
            .as_ref()
            .map_or(0, HostEmbeddingTable::resident_ram_bytes)
    }

    pub fn ssd_offload_bytes(&self) -> u64 {
        self.per_layer_tok_embd
            .as_ref()
            .map_or(0, HostEmbeddingTable::ssd_offload_bytes)
    }
}

fn load_vec_f32_flat(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    load_vec(dev, gguf, name, bytes)
}

fn load_hy4_3d_head_matrix(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    let info = gguf.tensor_info(name)?;
    let (total_heads, rows_per_head, cols_per_head) = info.shape_3d()?;
    if !total_heads.is_multiple_of(ws) {
        return Err(ModelError::Unsupported(format!(
            "{name} n_heads={total_heads} not divisible by TP={ws}"
        )));
    }
    let local_nh = total_heads / ws;
    let h_start = rank * local_nh;
    let total_rows = local_nh * rows_per_head;
    let dt = info.ggml_type.to_dtype()?;

    if ws <= 1 {
        let raw = gguf.tensor_bytes(name)?;
        let prep = prepare_raw_slice(
            name,
            info.ggml_type,
            total_rows,
            cols_per_head,
            raw,
            opts.repack_soa,
        )?;
        let wm = upload_matrix(dev, prep);
        *bytes += wm.gpu_bytes();
        return Ok(wm);
    }

    let slice_bytes = rows_per_head * dt.row_bytes(cols_per_head)?;
    let mut sharded = Vec::with_capacity(local_nh * slice_bytes);
    for h in h_start..h_start + local_nh {
        let s = gguf.tensor_3d_slice_bytes(name, h)?;
        sharded.extend_from_slice(&s[..slice_bytes]);
    }
    let prep = prepare_raw_slice(
        &format!("{name}.tp{rank}"),
        info.ggml_type,
        total_rows,
        cols_per_head,
        &sharded,
        opts.repack_soa,
    )?;
    let wm = upload_matrix(dev, prep);
    *bytes += wm.gpu_bytes();
    Ok(wm)
}

fn load_hy4_3d_moe_exps(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    n_experts: usize,
    shard_axis: Option<u8>,
    rank: usize,
    ws: usize,
    bytes: &mut u64,
) -> Result<PackedMoeProj> {
    if ws <= 1 || shard_axis.is_none() {
        return load_packed_moe_proj(dev, gguf, name, "", n_experts, bytes);
    }
    let info = gguf.tensor_info(name)?;
    let dt = info.ggml_type.to_dtype()?;
    let dims = &info.dims;
    if dims.len() != 3 {
        return Err(ModelError::Unsupported(format!(
            "{name} expected 3D tensor for TP sharding, got dims {dims:?}"
        )));
    }
    let cols = dims[0] as usize;
    let rows_per_exp = dims[1] as usize;
    let actual_exp = dims[2] as usize;
    if actual_exp != n_experts {
        return Err(ModelError::Unsupported(format!(
            "{name} expert count {actual_exp} != {n_experts}"
        )));
    }
    let row_bytes = dt.row_bytes(cols)?;
    let exp_bytes = rows_per_exp * row_bytes;
    let raw = gguf.tensor_bytes(name)?;

    let (local_rows, local_cols, sharded) = match shard_axis.unwrap() {
        0 => {
            if !rows_per_exp.is_multiple_of(ws) {
                return Err(ModelError::Unsupported(format!(
                    "{name} rows={rows_per_exp} not divisible by TP={ws}"
                )));
            }
            let lr = rows_per_exp / ws;
            let chunk_bytes = lr * row_bytes;
            let start = rank * chunk_bytes;
            let mut buf = Vec::with_capacity(n_experts * chunk_bytes);
            for e in 0..n_experts {
                let base = e * exp_bytes + start;
                buf.extend_from_slice(&raw[base..base + chunk_bytes]);
            }
            (lr, cols, buf)
        }
        1 => {
            if !cols.is_multiple_of(ws) {
                return Err(ModelError::Unsupported(format!(
                    "{name} cols={cols} not divisible by TP={ws}"
                )));
            }
            let lc = cols / ws;
            if !lc.is_multiple_of(dt.block_size()) {
                return Err(ModelError::Unsupported(format!(
                    "{name} local cols {lc} not aligned to {:?} block_size {}",
                    dt,
                    dt.block_size()
                )));
            }
            let shard_rb = dt.row_bytes(lc)?;
            let col_byte_off = rank * shard_rb;
            let mut buf = Vec::with_capacity(n_experts * rows_per_exp * shard_rb);
            for e in 0..n_experts {
                let e_base = e * exp_bytes;
                for r in 0..rows_per_exp {
                    let r_base = e_base + r * row_bytes + col_byte_off;
                    buf.extend_from_slice(&raw[r_base..r_base + shard_rb]);
                }
            }
            (rows_per_exp, lc, buf)
        }
        other => {
            return Err(ModelError::Unsupported(format!(
                "invalid shard axis {other} for {name}"
            )));
        }
    };

    if matches!(dt, DType::Q4_K | DType::Q5_K | DType::Q6_K | DType::Q5_0) {
        return Ok(super::make_moe_proj_budgeted(
            dev,
            super::HostMoeLayout::GgmlRaw { dtype: dt },
            n_experts,
            local_rows,
            local_cols,
            local_rows,
            vec![std::borrow::Cow::Owned(sharded)],
            bytes,
        ));
    }

    if dt == DType::Q8_0 {
        let ggml_t = dubu_gguf::GgmlType::from_dtype(dt)
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        let prep = prepare_raw_slice(
            &format!("{name}.tp{rank}"),
            ggml_t,
            n_experts * local_rows,
            local_cols,
            &sharded,
            true,
        )?;
        match upload_matrix(dev, prep) {
            WeightMatrix::Q8_0SoA {
                qs,
                scales,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } => {
                *bytes += (qs.byte_len() + scales.byte_len()) as u64;
                return Ok(PackedMoeProj::Q8_0SoA {
                    qs,
                    scales,
                    n_experts,
                    rows_per_expert: local_rows,
                    cols: local_cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                });
            }
            WeightMatrix::HostSpilled(h) => {
                return Ok(PackedMoeProj::HostSpilled(Box::new(
                    super::HostSpilledMoeProj {
                        layout: match h.layout {
                            crate::scratch::HostMatrixLayout::Q8_0SoA {
                                qs_row_stride_u32,
                                scales_per_row_u32,
                            } => super::HostMoeLayout::Q8_0SoA {
                                qs_row_stride_u32,
                                scales_per_row_u32,
                            },
                            other => {
                                return Err(ModelError::Unsupported(format!(
                                    "unexpected spilled layout for Q8_0 MoE exps {name}: {other:?}"
                                )));
                            }
                        },
                        n_experts,
                        rows_per_expert: local_rows,
                        cols: local_cols,
                        padded_rows: local_rows,
                        planes: h.planes,
                    },
                )));
            }
            other => {
                return Err(ModelError::Unsupported(format!(
                    "unexpected upload variant for Q8_0 MoE exps {name}: {}",
                    other.rows()
                )));
            }
        }
    }

    let mut f32_all = Vec::with_capacity(n_experts * local_rows * local_cols);
    let one_exp = local_rows * dt.row_bytes(local_cols)?;
    for e in 0..n_experts {
        let dec = cpu_dequant_slice(
            dt,
            &sharded[e * one_exp..(e + 1) * one_exp],
            local_rows,
            local_cols,
        )?;
        f32_all.extend_from_slice(&dec);
    }
    Ok(super::make_moe_proj_budgeted(
        dev,
        super::HostMoeLayout::F32,
        n_experts,
        local_rows,
        local_cols,
        local_rows,
        vec![std::borrow::Cow::Owned(
            bytemuck::cast_slice(&f32_all).to_vec(),
        )],
        bytes,
    ))
}

#[allow(clippy::too_many_arguments)]
fn load_hy4_mla_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    _cfg: &ModelConfig,
    l: usize,
    total_nh: usize,
    is_swa: bool,
    has_indexer: bool,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Hy4FlashMlaWeights> {
    let local_nh = total_nh / ws;
    let pfx = format!("blk.{l}");

    let attn_norm = load_vec(dev, gguf, &format!("{pfx}.attn_norm.weight"), bytes)?;
    let sinks_full = read_f32_vector(gguf, &format!("{pfx}.attn_sinks.weight"))?;
    let sink_start = rank * local_nh;
    let sinks_slice = &sinks_full[sink_start..sink_start + local_nh];
    *bytes += (sinks_slice.len() * 4) as u64;
    let attn_sinks = dev.create_f32(sinks_slice);

    let wq_a = load_matrix(dev, gguf, &format!("{pfx}.attn_q_a.weight"), opts, bytes)?;
    let q_a_norm = load_vec(dev, gguf, &format!("{pfx}.attn_q_a_norm.weight"), bytes)?;
    let wq_b = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.attn_q_b.weight"),
        Some(0),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let wkv_a_mqa = load_matrix(
        dev,
        gguf,
        &format!("{pfx}.attn_kv_a_mqa.weight"),
        opts,
        bytes,
    )?;
    let kv_a_norm = load_vec(dev, gguf, &format!("{pfx}.attn_kv_a_norm.weight"), bytes)?;
    let wk_b = load_hy4_3d_head_matrix(
        dev,
        gguf,
        &format!("{pfx}.attn_k_b.weight"),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let wv_b = load_hy4_3d_head_matrix(
        dev,
        gguf,
        &format!("{pfx}.attn_v_b.weight"),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let wo = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.attn_output.weight"),
        Some(1),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let wqkv_gate = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.attn_gate.weight"),
        Some(0),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let post_norm = load_vec(
        dev,
        gguf,
        &format!("{pfx}.post_attention_norm.weight"),
        bytes,
    )?;

    let indexer = if has_indexer {
        let ape_vals = read_f32_vector(gguf, &format!("{pfx}.indexer_compressor_ape.weight"))?;
        *bytes += (ape_vals.len() * 4) as u64;
        Some(Hy4FlashIndexerWeights {
            attn_k: load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.attn_k.weight"),
                opts,
                bytes,
            )?,
            k_norm: load_vec(dev, gguf, &format!("{pfx}.indexer.k_norm.weight"), bytes)?,
            comp_val: load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer_compressor_value.weight"),
                opts,
                bytes,
            )?,
            comp_gate: load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer_compressor_gate.weight"),
                opts,
                bytes,
            )?,
            comp_ape: dev.create_f32(&ape_vals),
            comp_norm: load_vec(
                dev,
                gguf,
                &format!("{pfx}.indexer_compressor_norm.weight"),
                bytes,
            )?,
            attn_q_b: load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.attn_q_b.weight"),
                opts,
                bytes,
            )?,
            proj: load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.proj.weight"),
                opts,
                bytes,
            )?,
        })
    } else {
        None
    };

    Ok(Hy4FlashMlaWeights {
        attn_norm,
        attn_sinks,
        wq_a,
        q_a_norm,
        wq_b,
        wkv_a_mqa,
        kv_a_norm,
        wk_b,
        wv_b,
        wo,
        wqkv_gate,
        post_norm,
        indexer,
        local_nh,
        is_swa,
    })
}

fn load_hy4_ffn_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    l: usize,
    is_dense: bool,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Hy4FlashFfnWeights> {
    let pfx = format!("blk.{l}");
    if is_dense {
        let gate = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("{pfx}.ffn_gate.weight"),
            Some(0),
            rank,
            ws,
            opts,
            bytes,
        )?;
        let up = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("{pfx}.ffn_up.weight"),
            Some(0),
            rank,
            ws,
            opts,
            bytes,
        )?;
        let down = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("{pfx}.ffn_down.weight"),
            Some(1),
            rank,
            ws,
            opts,
            bytes,
        )?;
        return Ok(Hy4FlashFfnWeights::Dense { gate, up, down });
    }

    let gate_inp = load_matrix(
        dev,
        gguf,
        &format!("{pfx}.ffn_gate_inp.weight"),
        opts,
        bytes,
    )?;
    let exp_probs_b = load_opt_vec(dev, gguf, &format!("{pfx}.exp_probs_b.bias"), bytes)?;
    let routed_down = if gguf
        .tensors
        .contains_key(&format!("{pfx}.ffn_routed_down.weight"))
    {
        Some(load_matrix(
            dev,
            gguf,
            &format!("{pfx}.ffn_routed_down.weight"),
            opts,
            bytes,
        )?)
    } else {
        None
    };
    let routed_up = if gguf
        .tensors
        .contains_key(&format!("{pfx}.ffn_routed_up.weight"))
    {
        Some(load_matrix(
            dev,
            gguf,
            &format!("{pfx}.ffn_routed_up.weight"),
            opts,
            bytes,
        )?)
    } else {
        None
    };

    let n_exp = cfg.n_experts;
    let gate_exps = load_hy4_3d_moe_exps(
        dev,
        gguf,
        &format!("{pfx}.ffn_gate_exps.weight"),
        n_exp,
        Some(0),
        rank,
        ws,
        bytes,
    )?;
    let up_exps = load_hy4_3d_moe_exps(
        dev,
        gguf,
        &format!("{pfx}.ffn_up_exps.weight"),
        n_exp,
        Some(0),
        rank,
        ws,
        bytes,
    )?;
    let down_exps = load_hy4_3d_moe_exps(
        dev,
        gguf,
        &format!("{pfx}.ffn_down_exps.weight"),
        n_exp,
        Some(1),
        rank,
        ws,
        bytes,
    )?;

    let shexp_gate = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.ffn_gate_shexp.weight"),
        Some(0),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let shexp_up = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.ffn_up_shexp.weight"),
        Some(0),
        rank,
        ws,
        opts,
        bytes,
    )?;
    let shexp_down = load_gguf_matrix_sharded(
        dev,
        gguf,
        &format!("{pfx}.ffn_down_shexp.weight"),
        Some(1),
        rank,
        ws,
        opts,
        bytes,
    )?;

    Ok(Hy4FlashFfnWeights::LatentMoe {
        gate_inp,
        exp_probs_b,
        routed_down,
        routed_up,
        gate_exps,
        up_exps,
        down_exps,
        shexp_gate,
        shexp_up,
        shexp_down,
    })
}

pub fn load_hy4_flash_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Hy4FlashWeights> {
    load_hy4_flash_weights_with_dist(dev, gguf, cfg, opts, bytes, None)
}

pub fn load_hy4_flash_weights_with_dist(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    bytes: &mut u64,
    dist: Option<&DistContext>,
) -> Result<Hy4FlashWeights> {
    let tp_dist = dist.filter(|d| d.is_tp());
    let rank = tp_dist.map_or(0, DistContext::rank);
    let ws = tp_dist.map_or(1, DistContext::world_size);
    let hy = &cfg.frontier.hy4;

    let hc_head_fn = load_matrix_any(
        dev,
        gguf,
        &["output_hc_fn.weight", "hc_head_fn.weight"],
        opts,
        bytes,
    )?;
    let hc_head_base = load_vec_any(
        dev,
        gguf,
        &["output_hc_base.weight", "hc_head_base.weight"],
        bytes,
    )?;
    let hc_head_scale = load_vec_any(
        dev,
        gguf,
        &["output_hc_scale.weight", "hc_head_scale.weight"],
        bytes,
    )?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let total_nh = hy.head_counts.get(l).copied().unwrap_or(cfg.n_heads);
        let is_swa = cfg
            .frontier
            .sliding_window_pattern
            .get(l)
            .copied()
            .unwrap_or(false);
        let has_idx = hy.indexer_types.get(l).copied().unwrap_or(false);
        let has_engram = hy.engram_layers.contains(&l)
            && gguf
                .tensors
                .contains_key(&format!("{pfx}.engram_kv.weight"));

        let hc_attn_fn = load_matrix(dev, gguf, &format!("{pfx}.hc_attn_fn.weight"), opts, bytes)?;
        let hc_attn_base = load_vec(dev, gguf, &format!("{pfx}.hc_attn_base.weight"), bytes)?;
        let hc_attn_scale = load_vec(dev, gguf, &format!("{pfx}.hc_attn_scale.weight"), bytes)?;
        let hc_ffn_fn = load_matrix(dev, gguf, &format!("{pfx}.hc_ffn_fn.weight"), opts, bytes)?;
        let hc_ffn_base = load_vec(dev, gguf, &format!("{pfx}.hc_ffn_base.weight"), bytes)?;
        let hc_ffn_scale = load_vec(dev, gguf, &format!("{pfx}.hc_ffn_scale.weight"), bytes)?;

        let engram = if has_engram {
            Some(Hy4FlashEngramWeights {
                kv: load_matrix(dev, gguf, &format!("{pfx}.engram_kv.weight"), opts, bytes)?,
                kv_b: load_vec_f32_flat(dev, gguf, &format!("{pfx}.engram_kv_b.weight"), bytes)?,
                gate: load_vec_f32_flat(dev, gguf, &format!("{pfx}.engram_gate.weight"), bytes)?,
                lookup_norm: load_vec_f32_flat(
                    dev,
                    gguf,
                    &format!("{pfx}.engram_lookup_norm.weight"),
                    bytes,
                )?,
                pre_gamma: load_vec(dev, gguf, &format!("{pfx}.engram_pre_gamma.weight"), bytes)?,
                hc_scale: load_vec_f32_flat(
                    dev,
                    gguf,
                    &format!("{pfx}.engram_hc_scale.weight"),
                    bytes,
                )?,
            })
        } else {
            None
        };

        let mla = load_hy4_mla_weights(
            dev, gguf, cfg, l, total_nh, is_swa, has_idx, rank, ws, opts, bytes,
        )?;
        let ffn_norm = load_vec(dev, gguf, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let is_dense = l < cfg.frontier.n_layer_dense_lead;
        let ffn = load_hy4_ffn_weights(dev, gguf, cfg, l, is_dense, rank, ws, opts, bytes)?;
        let ffn_post_norm = load_vec(dev, gguf, &format!("{pfx}.post_ffw_norm.weight"), bytes)?;
        let swiglu_clamp = hy.swiglu_clamp_exp.get(l).copied().unwrap_or(10.0);

        layers.push(Hy4FlashLayerWeights {
            hc_attn_fn,
            hc_attn_base,
            hc_attn_scale,
            hc_ffn_fn,
            hc_ffn_base,
            hc_ffn_scale,
            engram,
            mla,
            ffn_norm,
            ffn,
            ffn_post_norm,
            swiglu_clamp,
        });
    }

    let mtp = if hy.has_mtp {
        let ml = cfg.n_layers;
        let pfx = format!("blk.{ml}");
        let mtp_nh = if hy.nextn_head_count > 0 {
            hy.nextn_head_count
        } else {
            cfg.n_heads
        };
        let enorm = load_vec(dev, gguf, &format!("{pfx}.nextn.enorm.weight"), bytes)?;
        let hnorm = load_vec(dev, gguf, &format!("{pfx}.nextn.hnorm.weight"), bytes)?;
        let eh_proj = load_matrix(
            dev,
            gguf,
            &format!("{pfx}.nextn.eh_proj.weight"),
            opts,
            bytes,
        )?;
        let shared_head_norm = load_vec(
            dev,
            gguf,
            &format!("{pfx}.nextn.shared_head_norm.weight"),
            bytes,
        )?;
        let mla = load_hy4_mla_weights(
            dev,
            gguf,
            cfg,
            ml,
            mtp_nh,
            hy.nextn_is_swa,
            !hy.nextn_is_swa,
            rank,
            ws,
            opts,
            bytes,
        )?;
        let ffn_norm = load_vec(dev, gguf, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let ffn = load_hy4_ffn_weights(dev, gguf, cfg, ml, false, rank, ws, opts, bytes)?;
        let ffn_post_norm = load_vec(dev, gguf, &format!("{pfx}.post_ffw_norm.weight"), bytes)?;
        let swiglu_clamp = hy.swiglu_clamp_exp.get(ml).copied().unwrap_or(10.0);
        Some(Hy4FlashMtpWeights {
            enorm,
            hnorm,
            eh_proj,
            shared_head_norm,
            mla,
            ffn_norm,
            ffn,
            ffn_post_norm,
            swiglu_clamp,
        })
    } else {
        None
    };

    let uma_budget = dubu_core::UmaMemoryBudget::for_system_uma(
        dubu_core::UmaMemoryBudget::detect_system_ram().max(8 << 30),
    );
    let per_layer_tok_embd = HostEmbeddingTable::load_opt_any_with_budget(
        gguf,
        &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        &opts.ssd_offload,
        *bytes,
        uma_budget.allocatable_bytes(),
    )?;

    Ok(Hy4FlashWeights {
        per_layer_tok_embd,
        hc_head_fn,
        hc_head_base,
        hc_head_scale,
        layers,
        mtp,
    })
}

fn load_hy4_shard_matrix_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    for &name in names {
        if shard.has_tensor(name) {
            return load_shard_matrix(dev, shard, name, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing required hy4-flash shard matrix: {}",
        names.join(" | ")
    )))
}

fn load_hy4_shard_vec_any(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    names: &[&str],
    bytes: &mut u64,
) -> Result<GpuBuffer> {
    for &name in names {
        if shard.has_tensor(name) {
            return load_shard_vec(dev, shard, name, bytes);
        }
    }
    Err(ModelError::Unsupported(format!(
        "missing required hy4-flash shard vector: {}",
        names.join(" | ")
    )))
}

#[allow(clippy::too_many_arguments)]
fn load_hy4_mla_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    l: usize,
    total_nh: usize,
    is_swa: bool,
    has_indexer: bool,
    ws: usize,
    bytes: &mut u64,
) -> Result<Hy4FlashMlaWeights> {
    let local_nh = total_nh / ws;
    let pfx = format!("blk.{l}");

    let attn_norm = load_shard_vec(dev, shard, &format!("{pfx}.attn_norm.weight"), bytes)?;
    let attn_sinks = load_shard_vec(dev, shard, &format!("{pfx}.attn_sinks.weight"), bytes)?;
    let wq_a = load_shard_matrix(dev, shard, &format!("{pfx}.attn_q_a.weight"), bytes)?;
    let q_a_norm = load_shard_vec(dev, shard, &format!("{pfx}.attn_q_a_norm.weight"), bytes)?;
    let wq_b = load_shard_matrix(dev, shard, &format!("{pfx}.attn_q_b.weight"), bytes)?;
    let wkv_a_mqa = load_shard_matrix(dev, shard, &format!("{pfx}.attn_kv_a_mqa.weight"), bytes)?;
    let kv_a_norm = load_shard_vec(dev, shard, &format!("{pfx}.attn_kv_a_norm.weight"), bytes)?;
    let wk_b = load_shard_matrix(dev, shard, &format!("{pfx}.attn_k_b.weight"), bytes)?;
    let wv_b = load_shard_matrix(dev, shard, &format!("{pfx}.attn_v_b.weight"), bytes)?;
    let wo = load_shard_matrix(dev, shard, &format!("{pfx}.attn_output.weight"), bytes)?;
    let wqkv_gate = load_shard_matrix(dev, shard, &format!("{pfx}.attn_gate.weight"), bytes)?;
    let post_norm = load_shard_vec(
        dev,
        shard,
        &format!("{pfx}.post_attention_norm.weight"),
        bytes,
    )?;

    let indexer = if has_indexer {
        Some(Hy4FlashIndexerWeights {
            attn_k: load_shard_matrix(dev, shard, &format!("{pfx}.indexer.attn_k.weight"), bytes)?,
            k_norm: load_shard_vec(dev, shard, &format!("{pfx}.indexer.k_norm.weight"), bytes)?,
            comp_val: load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.indexer_compressor_value.weight"),
                bytes,
            )?,
            comp_gate: load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.indexer_compressor_gate.weight"),
                bytes,
            )?,
            comp_ape: load_shard_vec(
                dev,
                shard,
                &format!("{pfx}.indexer_compressor_ape.weight"),
                bytes,
            )?,
            comp_norm: load_shard_vec(
                dev,
                shard,
                &format!("{pfx}.indexer_compressor_norm.weight"),
                bytes,
            )?,
            attn_q_b: load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.indexer.attn_q_b.weight"),
                bytes,
            )?,
            proj: load_shard_matrix(dev, shard, &format!("{pfx}.indexer.proj.weight"), bytes)?,
        })
    } else {
        None
    };

    Ok(Hy4FlashMlaWeights {
        attn_norm,
        attn_sinks,
        wq_a,
        q_a_norm,
        wq_b,
        wkv_a_mqa,
        kv_a_norm,
        wk_b,
        wv_b,
        wo,
        wqkv_gate,
        post_norm,
        indexer,
        local_nh,
        is_swa,
    })
}

fn load_hy4_ffn_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    l: usize,
    is_dense: bool,
    bytes: &mut u64,
) -> Result<Hy4FlashFfnWeights> {
    let pfx = format!("blk.{l}");
    if is_dense {
        let gate = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_gate.weight"), bytes)?;
        let up = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_up.weight"), bytes)?;
        let down = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_down.weight"), bytes)?;
        return Ok(Hy4FlashFfnWeights::Dense { gate, up, down });
    }

    let gate_inp = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_gate_inp.weight"), bytes)?;
    let exp_probs_b = load_shard_opt_vec(dev, shard, &format!("{pfx}.exp_probs_b.bias"), bytes)?;
    let routed_down =
        load_shard_opt_matrix(dev, shard, &format!("{pfx}.ffn_routed_down.weight"), bytes)?;
    let routed_up =
        load_shard_opt_matrix(dev, shard, &format!("{pfx}.ffn_routed_up.weight"), bytes)?;
    let gate_exps =
        load_shard_packed_moe(dev, shard, &format!("{pfx}.ffn_gate_exps.weight"), bytes)?;
    let up_exps = load_shard_packed_moe(dev, shard, &format!("{pfx}.ffn_up_exps.weight"), bytes)?;
    let down_exps =
        load_shard_packed_moe(dev, shard, &format!("{pfx}.ffn_down_exps.weight"), bytes)?;
    let shexp_gate = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_gate_shexp.weight"), bytes)?;
    let shexp_up = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_up_shexp.weight"), bytes)?;
    let shexp_down = load_shard_matrix(dev, shard, &format!("{pfx}.ffn_down_shexp.weight"), bytes)?;

    Ok(Hy4FlashFfnWeights::LatentMoe {
        gate_inp,
        exp_probs_b,
        routed_down,
        routed_up,
        gate_exps,
        up_exps,
        down_exps,
        shexp_gate,
        shexp_up,
        shexp_down,
    })
}

pub fn load_hy4_flash_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Hy4FlashWeights> {
    let tp_dist = dist.filter(|d| d.is_tp());
    let ws = tp_dist.map_or(1, DistContext::world_size);
    let hy = &cfg.frontier.hy4;

    let hc_head_fn = load_hy4_shard_matrix_any(
        dev,
        shard,
        &["output_hc_fn.weight", "hc_head_fn.weight"],
        bytes,
    )?;
    let hc_head_base = load_hy4_shard_vec_any(
        dev,
        shard,
        &["output_hc_base.weight", "hc_head_base.weight"],
        bytes,
    )?;
    let hc_head_scale = load_hy4_shard_vec_any(
        dev,
        shard,
        &["output_hc_scale.weight", "hc_head_scale.weight"],
        bytes,
    )?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let total_nh = hy.head_counts.get(l).copied().unwrap_or(cfg.n_heads);
        let is_swa = cfg
            .frontier
            .sliding_window_pattern
            .get(l)
            .copied()
            .unwrap_or(false);
        let has_idx = hy.indexer_types.get(l).copied().unwrap_or(false);
        let has_engram =
            hy.engram_layers.contains(&l) && shard.has_tensor(&format!("{pfx}.engram_kv.weight"));

        let hc_attn_fn = load_shard_matrix(dev, shard, &format!("{pfx}.hc_attn_fn.weight"), bytes)?;
        let hc_attn_base =
            load_shard_vec(dev, shard, &format!("{pfx}.hc_attn_base.weight"), bytes)?;
        let hc_attn_scale =
            load_shard_vec(dev, shard, &format!("{pfx}.hc_attn_scale.weight"), bytes)?;
        let hc_ffn_fn = load_shard_matrix(dev, shard, &format!("{pfx}.hc_ffn_fn.weight"), bytes)?;
        let hc_ffn_base = load_shard_vec(dev, shard, &format!("{pfx}.hc_ffn_base.weight"), bytes)?;
        let hc_ffn_scale =
            load_shard_vec(dev, shard, &format!("{pfx}.hc_ffn_scale.weight"), bytes)?;

        let engram = if has_engram {
            Some(Hy4FlashEngramWeights {
                kv: load_shard_matrix(dev, shard, &format!("{pfx}.engram_kv.weight"), bytes)?,
                kv_b: load_shard_vec(dev, shard, &format!("{pfx}.engram_kv_b.weight"), bytes)?,
                gate: load_shard_vec(dev, shard, &format!("{pfx}.engram_gate.weight"), bytes)?,
                lookup_norm: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.engram_lookup_norm.weight"),
                    bytes,
                )?,
                pre_gamma: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.engram_pre_gamma.weight"),
                    bytes,
                )?,
                hc_scale: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.engram_hc_scale.weight"),
                    bytes,
                )?,
            })
        } else {
            None
        };

        let mla = load_hy4_mla_weights_shard(dev, shard, l, total_nh, is_swa, has_idx, ws, bytes)?;
        let ffn_norm = load_shard_vec(dev, shard, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let is_dense = l < cfg.frontier.n_layer_dense_lead;
        let ffn = load_hy4_ffn_weights_shard(dev, shard, l, is_dense, bytes)?;
        let ffn_post_norm =
            load_shard_vec(dev, shard, &format!("{pfx}.post_ffw_norm.weight"), bytes)?;
        let swiglu_clamp = hy.swiglu_clamp_exp.get(l).copied().unwrap_or(10.0);

        layers.push(Hy4FlashLayerWeights {
            hc_attn_fn,
            hc_attn_base,
            hc_attn_scale,
            hc_ffn_fn,
            hc_ffn_base,
            hc_ffn_scale,
            engram,
            mla,
            ffn_norm,
            ffn,
            ffn_post_norm,
            swiglu_clamp,
        });
    }

    let ml = cfg.n_layers;
    let mtp = if hy.has_mtp && shard.has_tensor(&format!("blk.{ml}.nextn.eh_proj.weight")) {
        let pfx = format!("blk.{ml}");
        let mtp_nh = if hy.nextn_head_count > 0 {
            hy.nextn_head_count
        } else {
            cfg.n_heads
        };
        let enorm = load_shard_vec(dev, shard, &format!("{pfx}.nextn.enorm.weight"), bytes)?;
        let hnorm = load_shard_vec(dev, shard, &format!("{pfx}.nextn.hnorm.weight"), bytes)?;
        let eh_proj = load_shard_matrix(dev, shard, &format!("{pfx}.nextn.eh_proj.weight"), bytes)?;
        let shared_head_norm = load_shard_vec(
            dev,
            shard,
            &format!("{pfx}.nextn.shared_head_norm.weight"),
            bytes,
        )?;
        let mla = load_hy4_mla_weights_shard(
            dev,
            shard,
            ml,
            mtp_nh,
            hy.nextn_is_swa,
            !hy.nextn_is_swa,
            ws,
            bytes,
        )?;
        let ffn_norm = load_shard_vec(dev, shard, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let ffn = load_hy4_ffn_weights_shard(dev, shard, ml, false, bytes)?;
        let ffn_post_norm =
            load_shard_vec(dev, shard, &format!("{pfx}.post_ffw_norm.weight"), bytes)?;
        let swiglu_clamp = hy.swiglu_clamp_exp.get(ml).copied().unwrap_or(10.0);
        Some(Hy4FlashMtpWeights {
            enorm,
            hnorm,
            eh_proj,
            shared_head_norm,
            mla,
            ffn_norm,
            ffn,
            ffn_post_norm,
            swiglu_clamp,
        })
    } else {
        None
    };

    let topo = dubu_core::MemoryTopology::detect();
    let uma_budget = dubu_core::UmaMemoryBudget::for_topology(&topo);
    let per_layer_tok_embd = HostEmbeddingTable::load_shard_opt_any_with_topology(
        shard,
        &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        &opts.ssd_offload,
        *bytes,
        uma_budget.allocatable_bytes(),
        Some(&topo),
    )?;

    Ok(Hy4FlashWeights {
        per_layer_tok_embd,
        hc_head_fn,
        hc_head_base,
        hc_head_scale,
        layers,
        mtp,
    })
}

pub fn hy4_engram_hash(
    cfg: &ModelConfig,
    engram_idx: usize,
    prev_history: &[u32],
    batch_tokens: &[u32],
    pos_start: usize,
) -> (Vec<u32>, Vec<f32>) {
    let hy = &cfg.frontier.hy4;
    let n_gram = hy.engram_ngram_size.max(2);
    let n_head = hy.engram_heads_per_ngram.max(1);
    let n_cols = (n_gram - 1) * n_head;

    let mult = &hy.engram_multipliers[engram_idx * n_gram..(engram_idx + 1) * n_gram];
    let primes = &hy.engram_vocab_sizes[engram_idx * n_cols..(engram_idx + 1) * n_cols];
    let offs = &hy.engram_offsets[engram_idx * n_cols..(engram_idx + 1) * n_cols];
    let tmap = &hy.engram_token_map;

    let cid = |t: u32| -> i64 {
        tmap.get(t as usize)
            .map(|&v| i64::from(v))
            .filter(|&v| v >= 0)
            .unwrap_or(-1)
    };
    let pad_raw = cid(hy.engram_pad_token);
    let pad = if pad_raw >= 0 { pad_raw as u64 } else { 0 };

    let mut ids = Vec::with_capacity(batch_tokens.len() * n_cols);
    let mut valid = Vec::with_capacity(batch_tokens.len() * n_cols);
    let mut toks = vec![0u64; n_gram];

    for (i, &tok) in batch_tokens.iter().enumerate() {
        let abs_pos = pos_start + i;
        let c0 = cid(tok);
        let dead = c0 < 0;
        toks[0] = if dead { pad } else { c0 as u64 };
        for (s, item) in toks.iter_mut().enumerate().skip(1) {
            let cp = if abs_pos < s {
                -1
            } else {
                let target_pos = abs_pos - s;
                let prev_tok = if target_pos < pos_start {
                    prev_history.get(target_pos).copied()
                } else {
                    batch_tokens.get(target_pos - pos_start).copied()
                };
                prev_tok.map(&cid).unwrap_or(-1)
            };
            *item = if cp < 0 { pad } else { cp as u64 };
        }
        let mut rolling = toks[0].wrapping_mul(mult[0]);
        for o in 1..n_gram {
            rolling ^= toks[o].wrapping_mul(mult[o]);
            for h_idx in 0..n_head {
                let col = (o - 1) * n_head + h_idx;
                let row_id = (rolling % primes[col]) + offs[col];
                ids.push(row_id as u32);
                valid.push(if dead { 0.0 } else { 1.0 });
            }
        }
    }
    (ids, valid)
}

fn hy4_exchange_block_out_peer_bf16(
    dev: &UmaDevice,
    comm: &dyn dubu_dist::CommBackend,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<bool> {
    if len > 0
        && comm.wire_dtype() == dubu_dist::WireDType::Bf16
        && comm.world_size() >= 2
        && len.is_multiple_of(2)
    {
        scratch.ensure_mm_comm_buf(dev, len);
        uma_quant_kernels::pack_f32_to_bf16_u32(
            dev,
            &scratch.hy4_block_out,
            &scratch.mm_comm_bf16_tx,
            len,
        );
        let n_bytes = len * 2;
        dev.read_bytes_into(
            &scratch.mm_comm_bf16_tx,
            n_bytes,
            &mut scratch.mm_comm_bf16_tx_host,
        )?;
        let mut received = false;
        match comm.exchange_all_peers_bf16_sum_in_place(
            &scratch.mm_comm_bf16_tx_host[..n_bytes],
            &mut |rmr| {
                dev.write_bytes(&scratch.mm_comm_bf16_rx, rmr);
                received = true;
            },
        ) {
            Ok(()) => return Ok(received),
            Err(dubu_dist::DistError::Unsupported(_)) => {}
            Err(e) => return Err(ModelError::Unsupported(e.to_string())),
        }
    }
    Ok(false)
}

fn hy4_all_reduce_block_out_and_rms_norm(
    dev: &UmaDevice,
    tp_dist: Option<&DistContext>,
    scratch: &mut ExecutionScratch,
    post_norm: &GpuBuffer,
    batch: usize,
    h: usize,
    eps: f32,
    mut prof: Option<&mut Hy4FlashDecodeProfile>,
) -> Result<()> {
    let len = batch * h;
    if let Some(d) = tp_dist
        && len > 0
    {
        let t_c = Instant::now();
        if hy4_exchange_block_out_peer_bf16(dev, d.comm.as_ref(), scratch, len)? {
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.comm_ms += t_c.elapsed().as_secs_f64() * 1e3;
            }
            norm::fused_add_comm_bf16_rms_norm_inplace(
                dev,
                &scratch.hy4_block_out,
                &scratch.mm_comm_bf16_rx,
                post_norm,
                batch,
                h,
                eps,
            );
            return Ok(());
        }
        hy4_all_reduce_block_out(dev, Some(d), scratch, len)?;
        if let Some(p) = prof {
            let _ = dev.sync();
            p.comm_ms += t_c.elapsed().as_secs_f64() * 1e3;
        }
    }
    norm::rms_norm(
        dev,
        &scratch.hy4_block_out,
        post_norm,
        &scratch.hy4_block_out,
        batch,
        h,
        eps,
    );
    Ok(())
}

fn hy4_all_reduce_block_out(
    dev: &UmaDevice,
    tp_dist: Option<&DistContext>,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    let Some(d) = tp_dist else {
        return Ok(());
    };
    if len == 0 {
        return Ok(());
    }
    scratch.ensure_mm_comm_buf(dev, len);
    if hy4_exchange_block_out_peer_bf16(dev, d.comm.as_ref(), scratch, len)? {
        uma_quant_kernels::add_f32_with_bf16_u32(
            dev,
            &scratch.hy4_block_out,
            &scratch.mm_comm_bf16_rx,
            &scratch.hy4_block_out,
            len,
        );
        return Ok(());
    }
    copy_slice(dev, &scratch.hy4_block_out, &scratch.mm_comm_buf, 0, 0, len);
    if let Some(reduced_host) = all_reduce_mm_comm_inplace(dev, d.comm.as_ref(), scratch, len)? {
        copy_slice(dev, &reduced_host, &scratch.hy4_block_out, 0, 0, len);
    } else {
        copy_slice(dev, &scratch.mm_comm_buf, &scratch.hy4_block_out, 0, 0, len);
    }
    Ok(())
}

fn hy4_embed_tokens_into_cur(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    token_embd: &WeightMatrix,
    tokens: &[u32],
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
) -> Result<()> {
    let batch = tokens.len();
    let h = cfg.hidden_size;
    if let Some(d) = tp_dist.filter(|d| d.vocab_sharded) {
        let tok_buf = scratch.upload_tokens(dev, tokens);
        scratch.ensure_mm_comm_buf(dev, batch * h);
        token_embd.embed_gather_sharded(
            dev,
            &tok_buf,
            &scratch.mm_comm_buf,
            batch,
            d.vocab_offset,
            d.local_vocab,
        );
        if let Some(reduced_host) =
            all_reduce_mm_comm_inplace(dev, d.comm.as_ref(), scratch, batch * h)?
        {
            copy_slice(dev, &reduced_host, &scratch.hy4_cur, 0, 0, batch * h);
        } else {
            copy_slice(dev, &scratch.mm_comm_buf, &scratch.hy4_cur, 0, 0, batch * h);
        }
    } else {
        token_embd.embed_gather_tokens(dev, tokens, &scratch.hy4_cur);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn hy4_batched_head_proj(
    dev: &UmaDevice,
    w: &WeightMatrix,
    x: &GpuBuffer,
    scratch: &ExecutionScratch,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    rows_per_head: usize,
    cols_per_head: usize,
    out_head_stride: usize,
) -> Result<()> {
    match w {
        WeightMatrix::Q8_0SoA {
            qs,
            scales,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            gemv::batched_head_gemv_q8_0(
                dev,
                qs,
                scales,
                x,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                out,
                batch,
                n_heads,
                rows_per_head,
                cols_per_head,
                out_head_stride,
                *qs_row_stride_u32,
                *scales_per_row_u32,
            );
            Ok(())
        }
        WeightMatrix::F32 { buf, .. } => {
            gemv::batched_head_gemv_f32(
                dev,
                buf,
                x,
                out,
                batch,
                n_heads,
                rows_per_head,
                cols_per_head,
                out_head_stride,
            );
            Ok(())
        }
        _ => Err(ModelError::Unsupported(
            "HY4 batched_head_proj requires Q8_0SoA or F32 weight matrix".into(),
        )),
    }
}

fn ensure_hy4_idx_kv_buffers(
    dev: &UmaDevice,
    seq: &mut SequenceKv,
    kv_layer: usize,
    needed_tokens: usize,
    idx_dim: usize,
    kpool: usize,
) {
    let raw_needed = (needed_tokens * 2 * idx_dim).max(1);
    let grow_raw = seq
        .indexer_k_raw
        .get(&kv_layer)
        .is_none_or(|b| b.len < raw_needed);
    if grow_raw {
        let chunk = (4096 * 2 * idx_dim).max(1);
        let cap = raw_needed.div_ceil(chunk) * chunk;
        let new_buf = dev.empty_f32(cap);
        if let Some(old) = seq.indexer_k_raw.get(&kv_layer) {
            let copy_len = old.len.min(cap);
            copy_slice(dev, old, &new_buf, 0, 0, copy_len);
        }
        seq.indexer_k_raw.insert(kv_layer, new_buf);
    }

    let n_pools = needed_tokens / kpool;
    let pool_needed = (n_pools * idx_dim).max(idx_dim);
    let grow_pool = seq
        .indexer_k_pool
        .get(&kv_layer)
        .is_none_or(|b| b.len < pool_needed);
    if grow_pool {
        let chunk = (1024 * idx_dim).max(1);
        let cap = pool_needed.div_ceil(chunk) * chunk;
        let new_buf = dev.empty_f32(cap);
        if let Some(old) = seq.indexer_k_pool.get(&kv_layer) {
            let copy_len = old.len.min(cap);
            copy_slice(dev, old, &new_buf, 0, 0, copy_len);
        }
        seq.indexer_k_pool.insert(kv_layer, new_buf);
    }
}

fn linear_can_q8_1(m: &WeightMatrix) -> bool {
    matches!(
        m,
        WeightMatrix::Q8_0SoA { rows, cols, .. } if *rows >= 64 && cols.is_multiple_of(32)
    )
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_hy4_mla(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    mla: &Hy4FlashMlaWeights,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    kv_layer: usize,
    pos_start: usize,
    batch: usize,
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
    mut prof: Option<&mut Hy4FlashDecodeProfile>,
) -> Result<()> {
    let hy = &cfg.frontier.hy4;
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let local_nh = mla.local_nh;
    let kv_lora = hy.kv_lora_rank;
    let rope_dim = cfg.frontier.rope_dim;
    let key_mla = hy.key_length_mla;
    let qk_nope = key_mla - rope_dim;
    let v_mla = hy.value_length_mla;
    let kq_scale = 1.0 / (key_mla as f32).sqrt();
    let theta_l = if mla.is_swa {
        hy.rope_freq_base_swa
    } else {
        cfg.rope_theta
    };
    let abs_dim = kv_lora + rope_dim; // 576
    let block_size = kv.config.block_size;
    let row_stride_u32 = kv.layer_row_strides[kv_layer];
    let kv_q8 = kv.config.dtype == KvDType::Q8_0;

    let t0 = Instant::now();
    // Quantize normalized input once and reuse across wq_a, wkv_a_mqa, wqkv_gate (and idx_k).
    let mla_q8_ready = linear_can_q8_1(&mla.wq_a);
    if mla_q8_ready || (batch == 1 && mla.wq_a.supports_fwht_q8_1_dp4a(dev)) {
        mla.wq_a.linear_with_q8_1_blocksum(
            dev,
            &scratch.normed,
            &scratch.hy4_q_a,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            &scratch.x_q8_sums_alt,
            batch,
        );
    } else {
        mla.wq_a.linear(
            dev,
            &scratch.normed,
            &scratch.hy4_q_a,
            &scratch.partial_scratch,
            batch,
        );
    }
    norm::rms_norm(
        dev,
        &scratch.hy4_q_a,
        &mla.q_a_norm,
        &scratch.hy4_q_a,
        batch,
        hy.q_lora_rank,
        eps,
    );
    mla.wq_b.linear(
        dev,
        &scratch.hy4_q_a,
        &scratch.q,
        &scratch.partial_scratch,
        batch,
    );
    if mla_q8_ready {
        mla.wkv_a_mqa.linear_with_q8_1_reuse_x(
            dev,
            &scratch.normed,
            &scratch.k,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            batch,
        );
    } else {
        mla.wkv_a_mqa.linear(
            dev,
            &scratch.normed,
            &scratch.k,
            &scratch.partial_scratch,
            batch,
        );
    }
    if let Some(p) = prof.as_deref_mut() {
        let _ = dev.sync();
        p.mla_proj_ms += t0.elapsed().as_secs_f64() * 1e3;
    }

    let t_rk = Instant::now();
    // Split q [batch, local_nh * key_mla] into q_nope [batch * local_nh, qk_nope] and q_pe [batch * local_nh, rope_dim].
    extract_strided_cols(
        dev,
        &scratch.q,
        &scratch.hy4_q_nope,
        batch * local_nh,
        key_mla,
        0,
        qk_nope,
    );
    extract_strided_cols(
        dev,
        &scratch.q,
        &scratch.hy4_q_pe,
        batch * local_nh,
        key_mla,
        qk_nope,
        rope_dim,
    );
    rope::rope_apply_inplace(
        dev,
        &scratch.hy4_q_pe,
        pos_start,
        batch,
        local_nh,
        rope_dim,
        RopeConfig::standard(rope_dim, theta_l, false),
    );
    hy4_batched_head_proj(
        dev,
        &mla.wk_b,
        &scratch.hy4_q_nope,
        scratch,
        &scratch.hy4_q_abs,
        batch,
        local_nh,
        kv_lora,
        qk_nope,
        abs_dim,
    )?;
    scatter_strided_cols(
        dev,
        &scratch.hy4_q_pe,
        &scratch.hy4_q_abs,
        batch * local_nh,
        abs_dim,
        kv_lora,
        rope_dim,
    );

    // K/V latent: k_norm = rms_norm(k[..kv_lora]), k_pe = rope(k[kv_lora..abs_dim]) -> write tied K==V cache.
    extract_strided_cols(dev, &scratch.k, &scratch.v, batch, abs_dim, 0, kv_lora);
    norm::rms_norm(
        dev,
        &scratch.v,
        &mla.kv_a_norm,
        &scratch.v,
        batch,
        kv_lora,
        eps,
    );
    scatter_strided_cols(dev, &scratch.v, &scratch.k, batch, abs_dim, 0, kv_lora);
    rope::rope_apply_inplace(
        dev,
        &scratch.k,
        pos_start,
        batch,
        1,
        abs_dim,
        RopeConfig {
            rope_offset: kv_lora,
            ..RopeConfig::standard(rope_dim, theta_l, false)
        },
    );
    rope::kv_write_tied_only(
        dev,
        &scratch.k,
        &seq.gpu_table,
        &kv.k_layers[kv_layer],
        pos_start,
        batch,
        1,
        abs_dim,
        block_size,
        row_stride_u32,
        kv_q8,
    );
    if let Some(p) = prof.as_deref_mut() {
        let _ = dev.sync();
        p.rope_kv_ms += t_rk.elapsed().as_secs_f64() * 1e3;
    }

    if let Some(idx_w) = &mla.indexer {
        let t_idx = Instant::now();
        let idx_dim = hy.indexer_dim;
        let idx_nh = hy.indexer_heads;
        let kpool = hy.indexer_kpool.max(1);
        let needed_tokens = pos_start + batch;

        // Indexer Q from q_a_normed + trailing RoPE.
        idx_w.attn_q_b.linear(
            dev,
            &scratch.hy4_q_a,
            &scratch.hy4_idx_q,
            &scratch.partial_scratch,
            batch,
        );
        rope::rope_apply_inplace(
            dev,
            &scratch.hy4_idx_q,
            pos_start,
            batch,
            idx_nh,
            idx_dim,
            RopeConfig {
                rope_offset: idx_dim - rope_dim,
                ..RopeConfig::standard(rope_dim, theta_l, false)
            },
        );

        // Indexer K -> compressor (value + gate) -> append into seq.indexer_k_raw[kv_layer].
        if mla_q8_ready {
            idx_w.attn_k.linear_with_q8_1_reuse_x(
                dev,
                &scratch.normed,
                &scratch.hy4_idx_k,
                &scratch.partial_scratch,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                batch,
            );
        } else {
            idx_w.attn_k.linear(
                dev,
                &scratch.normed,
                &scratch.hy4_idx_k,
                &scratch.partial_scratch,
                batch,
            );
        }
        norm::rms_norm(
            dev,
            &scratch.hy4_idx_k,
            &idx_w.k_norm,
            &scratch.hy4_idx_k,
            batch,
            idx_dim,
            eps,
        );
        idx_w.comp_val.linear(
            dev,
            &scratch.hy4_idx_k,
            &scratch.hy4_idx_iv,
            &scratch.partial_scratch,
            batch,
        );
        idx_w.comp_gate.linear(
            dev,
            &scratch.hy4_idx_k,
            &scratch.hy4_idx_ig,
            &scratch.partial_scratch,
            batch,
        );

        ensure_hy4_idx_kv_buffers(dev, seq, kv_layer, needed_tokens, idx_dim, kpool);
        {
            let ik_raw = seq.indexer_k_raw.get(&kv_layer).unwrap();
            for t in 0..batch {
                let dst_off = (pos_start + t) * 2 * idx_dim;
                copy_slice(
                    dev,
                    &scratch.hy4_idx_iv,
                    ik_raw,
                    t * idx_dim,
                    dst_off,
                    idx_dim,
                );
                copy_slice(
                    dev,
                    &scratch.hy4_idx_ig,
                    ik_raw,
                    t * idx_dim,
                    dst_off + idx_dim,
                    idx_dim,
                );
            }
        }
        let n_complete_pools = needed_tokens / kpool;
        let prev_done =
            (*seq.indexer_k_pooled_blocks.get(&kv_layer).unwrap_or(&0)).min(pos_start / kpool);
        if n_complete_pools > prev_done {
            let ik_raw = seq.indexer_k_raw.get(&kv_layer).unwrap();
            let ik_pool = seq.indexer_k_pool.get(&kv_layer).unwrap();
            indexer::hy4_kpool_finalize(
                dev,
                ik_raw,
                &idx_w.comp_ape,
                &idx_w.comp_norm,
                ik_pool,
                prev_done,
                n_complete_pools - prev_done,
                kpool,
                idx_dim,
                rope_dim,
                idx_dim - rope_dim,
                theta_l,
                eps,
                false,
            );
            seq.indexer_k_pooled_blocks
                .insert(kv_layer, n_complete_pools);
        }

        // Sparse attention when sequence exceeds top_k, otherwise dense full MLA.
        let use_sparse = needed_tokens > hy.indexer_top_k && n_complete_pools > 0;
        let mut sparse_max_sel = 0usize;
        if use_sparse {
            idx_w.proj.linear(
                dev,
                &scratch.normed,
                &scratch.hy4_idx_w,
                &scratch.partial_scratch,
                batch,
            );
            let w_scale = 1.0 / ((idx_dim * idx_nh) as f32).sqrt();
            activation::scale_inplace(dev, &scratch.hy4_idx_w, batch * idx_nh, w_scale);
            let n_avail_pools = (needed_tokens - 1) / kpool + 1;
            let n_top_pools = (hy.indexer_top_k / kpool)
                .saturating_sub(usize::from(hy.indexer_kpool_select_tail));
            let max_sel = (n_top_pools + usize::from(hy.indexer_kpool_select_tail)) * kpool;
            scratch.ensure_hy4_idx(dev, batch, n_avail_pools, max_sel);
            if n_complete_pools > 0 {
                let ik_pool = seq.indexer_k_pool.get(&kv_layer).unwrap();
                indexer::hy4_lightning_score_pools(
                    dev,
                    &scratch.hy4_idx_q,
                    ik_pool,
                    &scratch.hy4_idx_w,
                    &scratch.hy4_idx_scores,
                    batch,
                    pos_start,
                    idx_nh,
                    idx_dim,
                    n_complete_pools,
                    kpool,
                );
            }
            indexer::hy4_select_topk_blocks(
                dev,
                &scratch.hy4_idx_scores,
                &scratch.hy4_idx_sel_pos,
                &scratch.hy4_idx_sel_cnt,
                batch,
                pos_start,
                n_complete_pools,
                n_top_pools,
                kpool,
                max_sel,
            );
            sparse_max_sel = max_sel;
        }
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.indexer_ms += t_idx.elapsed().as_secs_f64() * 1e3;
        }

        let t_attn = Instant::now();
        if use_sparse {
            attention::sparse_flash_attention_mla_absorbed(
                dev,
                &scratch.hy4_q_abs,
                &seq.gpu_table,
                &kv.k_layers[kv_layer],
                &scratch.hy4_idx_sel_pos,
                &scratch.hy4_idx_sel_cnt,
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                batch,
                local_nh,
                abs_dim,
                kv_lora,
                block_size,
                row_stride_u32,
                sparse_max_sel,
                kv_q8,
                AttnConfig {
                    scale: kq_scale,
                    window_size: 0,
                    sinks: Some(&mla.attn_sinks),
                },
            );
        } else {
            attention::flash_attention_mla_absorbed(
                dev,
                &scratch.hy4_q_abs,
                &seq.gpu_table,
                &kv.k_layers[kv_layer],
                &scratch.attn_out,
                Some(&scratch.attn_split_out),
                pos_start,
                batch,
                local_nh,
                abs_dim,
                kv_lora,
                block_size,
                row_stride_u32,
                kv_q8,
                AttnConfig {
                    scale: kq_scale,
                    window_size: 0,
                    sinks: Some(&mla.attn_sinks),
                },
            );
        }
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.attn_ms += t_attn.elapsed().as_secs_f64() * 1e3;
        }
    } else {
        let t_attn = Instant::now();
        let win = if mla.is_swa {
            cfg.frontier.sliding_window
        } else {
            0
        };
        attention::flash_attention_mla_absorbed(
            dev,
            &scratch.hy4_q_abs,
            &seq.gpu_table,
            &kv.k_layers[kv_layer],
            &scratch.attn_out,
            Some(&scratch.attn_split_out),
            pos_start,
            batch,
            local_nh,
            abs_dim,
            kv_lora,
            block_size,
            row_stride_u32,
            kv_q8,
            AttnConfig {
                scale: kq_scale,
                window_size: win,
                sinks: Some(&mla.attn_sinks),
            },
        );
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.attn_ms += t_attn.elapsed().as_secs_f64() * 1e3;
        }
    }

    let t_out = Instant::now();
    // V expansion [batch, local_nh, kv_lora=512] -> [batch, local_nh, v_mla=256], sigmoid gate, wo, AllReduce, post_norm.
    hy4_batched_head_proj(
        dev,
        &mla.wv_b,
        &scratch.attn_out,
        scratch,
        &scratch.q,
        batch,
        local_nh,
        v_mla,
        kv_lora,
        v_mla,
    )?;
    if mla_q8_ready {
        mla.wqkv_gate.linear_with_q8_1_reuse_x(
            dev,
            &scratch.normed,
            &scratch.hy4_q_gate,
            &scratch.partial_scratch,
            &scratch.x_q8_qs_alt,
            &scratch.x_q8_scales_alt,
            batch,
        );
    } else {
        mla.wqkv_gate.linear(
            dev,
            &scratch.normed,
            &scratch.hy4_q_gate,
            &scratch.partial_scratch,
            batch,
        );
    }
    activation::sigmoid_mul(
        dev,
        &scratch.q,
        &scratch.hy4_q_gate,
        &scratch.attn_out,
        batch * local_nh * v_mla,
    );
    mla.wo.linear(
        dev,
        &scratch.attn_out,
        &scratch.hy4_block_out,
        &scratch.partial_scratch,
        batch,
    );
    if let Some(p) = prof.as_deref_mut() {
        let _ = dev.sync();
        p.attn_out_ms += t_out.elapsed().as_secs_f64() * 1e3;
    }

    hy4_all_reduce_block_out_and_rms_norm(
        dev,
        tp_dist,
        scratch,
        &mla.post_norm,
        batch,
        h,
        eps,
        prof,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_hy4_ffn(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    ffn: &Hy4FlashFfnWeights,
    clamp_limit: f32,
    post_norm: &GpuBuffer,
    batch: usize,
    scratch: &mut ExecutionScratch,
    tp_dist: Option<&DistContext>,
    mut prof: Option<&mut Hy4FlashDecodeProfile>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let t_ffn_start = Instant::now();
    let npu_prefill = npu.filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch());

    match ffn {
        Hy4FlashFfnWeights::Dense { gate, up, down } => {
            let inter = gate.rows();
            if npu_prefill.is_some_and(|n| {
                n.should_parallel_split_gemm(dubu_core::DType::F16, batch, gate.rows(), gate.cols())
                    || n.should_offload_prefill_gemm(
                        dubu_core::DType::F16,
                        batch,
                        gate.rows(),
                        gate.cols(),
                    )
            }) {
                crate::npu_bridge::linear_pair_gpu_npu(
                    dev,
                    npu_prefill,
                    gate,
                    up,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.partial_scratch,
                    batch,
                    false,
                );
            } else {
                let dense_q8_ready = linear_can_q8_1(gate);
                if dense_q8_ready
                    || (batch == 1
                        && gate.supports_fwht_q8_1_dp4a(dev)
                        && up.supports_fwht_q8_1_dp4a(dev))
                {
                    gate.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                    up.linear_with_q8_1_reuse_x_blocksum(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                } else {
                    gate.linear(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        batch,
                    );
                    up.linear(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
            }
            activation::fused_swiglu(
                dev,
                &scratch.gate,
                &scratch.up,
                &scratch.gate,
                batch * inter,
            );
            down.linear_maybe_npu(
                dev,
                npu_prefill,
                &scratch.gate,
                &scratch.hy4_block_out,
                &scratch.partial_scratch,
                batch,
            );
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.ffn_ms += t_ffn_start.elapsed().as_secs_f64() * 1e3;
            }
        }
        Hy4FlashFfnWeights::LatentMoe {
            gate_inp,
            exp_probs_b,
            routed_down,
            routed_up,
            gate_exps,
            up_exps,
            down_exps,
            shexp_gate,
            shexp_up,
            shexp_down,
        } => {
            let k_used = cfg.n_experts_used.min(cfg.n_experts).max(1);
            let hy = &cfg.frontier.hy4;
            let lat_dim = if routed_down.is_some() {
                hy.expert_latent_length
            } else {
                h
            };

            let t_r = Instant::now();
            if batch == 1
                && cfg.n_experts <= 512
                && cfg.n_experts * h <= 524_288
                && let WeightMatrix::F32 { buf: rw_buf, .. } = gate_inp
            {
                moe::moe_router_gemv_topk_sigmoid_bias_b1(
                    dev,
                    rw_buf,
                    &scratch.normed,
                    exp_probs_b.as_ref(),
                    &scratch.hy4_moe_top_idx,
                    &scratch.hy4_moe_top_w,
                    cfg.n_experts,
                    h,
                    k_used,
                    cfg.frontier.expert_weights_norm,
                    cfg.frontier.expert_weights_scale,
                );
            } else {
                gate_inp.linear(
                    dev,
                    &scratch.normed,
                    &scratch.moe_router_logits,
                    &scratch.partial_scratch,
                    batch,
                );
                moe::moe_topk_sigmoid_bias(
                    dev,
                    &scratch.moe_router_logits,
                    exp_probs_b.as_ref(),
                    &scratch.hy4_moe_top_idx,
                    &scratch.hy4_moe_top_w,
                    batch,
                    cfg.n_experts,
                    k_used,
                    cfg.frontier.expert_weights_norm,
                    cfg.frontier.expert_weights_scale,
                );
            }
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.moe_router_ms += t_r.elapsed().as_secs_f64() * 1e3;
            }

            let t_ld = Instant::now();
            let use_latent_in = routed_down.is_some();
            let mut ffn_q8_ready = false;
            if let Some(rd) = routed_down {
                if linear_can_q8_1(rd) {
                    rd.linear_with_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.hy4_latent_in,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        batch,
                    );
                    ffn_q8_ready = true;
                } else {
                    rd.linear(
                        dev,
                        &scratch.normed,
                        &scratch.hy4_latent_in,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
            }
            let d_ff_local = gate_exps.rows_per_expert();
            let d_rows = down_exps.rows_per_expert();
            let act_len = batch * k_used * d_ff_local;
            let gate_needs_fwht = gate_exps.expects_fwht_input();
            let down_needs_fwht = down_exps.expects_fwht_input();
            if scratch.hy4_moe_act.len < act_len {
                scratch.hy4_moe_act = dev.empty_f32(act_len.next_power_of_two().max(act_len));
            }
            if down_needs_fwht && scratch.q4_moe_act_rot.len < act_len {
                scratch.q4_moe_act_rot = dev.empty_f32(act_len.next_power_of_two().max(act_len));
            }
            let top_idx_gpu = scratch.hy4_moe_top_idx.clone();
            let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
                crate::arch::materialize_active_moe_trio(
                    dev,
                    gate_exps,
                    up_exps,
                    down_exps,
                    &top_idx_gpu,
                    batch * k_used,
                )?;
            let gate_exps = &*gate_staged;
            let up_exps = &*up_staged;
            let down_exps = &*down_staged;
            let s1_top_idx = &*s1_top_idx;
            let s2_top_idx = &*s2_top_idx;
            let eff_n_exp = gate_exps.n_experts();
            if same_idx && matches!(gate_exps, PackedMoeProj::GgmlRaw { .. }) && batch >= 8 {
                scratch.ensure_hy4_moe_grouped(dev, batch, eff_n_exp, k_used, d_ff_local, d_rows);
            } else if batch >= 2 {
                scratch.ensure_mm_moe_slot_out(dev, batch * k_used * d_rows);
            }
            let expert_inp = if use_latent_in {
                &scratch.hy4_latent_in
            } else {
                &scratch.normed
            };
            let expert_out = if routed_up.is_some() {
                &scratch.hy4_latent_out
            } else {
                &scratch.hy4_block_out
            };
            let mut handled_v3_b1 = false;
            if batch == 1
                && same_idx
                && super::packed_moe_supports_b1_blocksum(dev, gate_exps, up_exps, down_exps)
                && lat_dim.is_multiple_of(32)
                && d_ff_local.is_multiple_of(32)
                && expert_inp.len.is_multiple_of(4)
                && scratch.x_q8_qs.len >= (lat_dim / 4).next_multiple_of(4)
                && scratch.x_q8_scales.len >= lat_dim / 32
                && scratch.x_q8_sums.len >= lat_dim / 32
            {
                uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                    dev,
                    expert_inp,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    lat_dim,
                );
                handled_v3_b1 = super::try_moe_forward_v3_b1_blocksum(
                    dev,
                    gate_exps,
                    up_exps,
                    down_exps,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    s1_top_idx,
                    &scratch.hy4_moe_top_w,
                    None,
                    None,
                    expert_out,
                    scratch,
                    lat_dim,
                    d_ff_local,
                    k_used,
                    0.0,
                    clamp_limit,
                    3,
                );
            }
            if !handled_v3_b1 && gate_needs_fwht {
                if scratch.mm_normed_fwht.len < batch * lat_dim {
                    scratch.mm_normed_fwht = dev.empty_f32((batch * lat_dim).next_power_of_two());
                }
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    expert_inp,
                    &scratch.mm_normed_fwht,
                    batch * lat_dim,
                );
            }
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.moe_latent_ms += t_ld.elapsed().as_secs_f64() * 1e3;
            }

            let t_e = Instant::now();
            if handled_v3_b1 {
                if let Some(p) = prof.as_deref_mut() {
                    let _ = dev.sync();
                    p.moe_experts_ms += t_e.elapsed().as_secs_f64() * 1e3;
                }
                let t_lu = Instant::now();
                if let Some(ru) = routed_up {
                    ru.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.hy4_latent_out,
                        &scratch.hy4_block_out,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        batch,
                    );
                }
                if let Some(p) = prof.as_deref_mut() {
                    let _ = dev.sync();
                    p.moe_latent_ms += t_lu.elapsed().as_secs_f64() * 1e3;
                }
            } else {
                let n_slots = batch * k_used;
                let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
                let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
                    Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
                } else {
                    None
                };
                let mut stage1_built_tiles = false;
                let slot_opt = if batch >= 2 {
                    Some(&scratch.mm_moe_slot_out)
                } else {
                    None
                };

                match (gate_exps, up_exps) {
                    (
                        PackedMoeProj::GgmlRaw {
                            raw_u32: g_raw,
                            dtype: g_dt,
                            cols: g_cols,
                            ..
                        },
                        PackedMoeProj::GgmlRaw {
                            raw_u32: u_raw,
                            dtype: u_dt,
                            ..
                        },
                    ) => {
                        if let PackedMoeProj::GgmlRaw {
                            raw_u32: d_raw,
                            dtype: d_dt,
                            rows_per_expert: d_rows_raw,
                            cols: d_cols_raw,
                            ..
                        } = down_exps
                        {
                            if same_idx && batch >= 8 {
                                moe::moe_forward_ggml_raw_grouped_clamped(
                                    dev,
                                    g_raw,
                                    *g_dt,
                                    u_raw,
                                    *u_dt,
                                    d_raw,
                                    *d_dt,
                                    expert_inp,
                                    s1_top_idx,
                                    &scratch.hy4_moe_top_w,
                                    &scratch.q4_moe_expert_offsets,
                                    &scratch.q4_moe_sorted_tok,
                                    &scratch.q4_moe_sorted_w,
                                    &scratch.q4_moe_slot_to_sorted,
                                    &scratch.hy4_moe_act,
                                    &scratch.q4_moe_grouped_out,
                                    expert_out,
                                    batch,
                                    eff_n_exp,
                                    *g_cols,
                                    d_ff_local,
                                    k_used,
                                    clamp_limit,
                                );
                                if let Some(p) = prof.as_deref_mut() {
                                    let _ = dev.sync();
                                    p.moe_experts_ms += t_e.elapsed().as_secs_f64() * 1e3;
                                }
                                if let Some(ru) = routed_up {
                                    ru.linear(
                                        dev,
                                        &scratch.hy4_latent_out,
                                        &scratch.hy4_block_out,
                                        &scratch.partial_scratch,
                                        batch,
                                    );
                                }
                                let _ = d_rows_raw;
                                let _ = d_cols_raw;
                                // Continue to shared expert below
                            } else {
                                moe::moe_stage1_ggml_raw_clamped(
                                    dev,
                                    g_raw,
                                    *g_dt,
                                    u_raw,
                                    *u_dt,
                                    expert_inp,
                                    s1_top_idx,
                                    &scratch.hy4_moe_act,
                                    batch,
                                    *g_cols,
                                    d_ff_local,
                                    k_used,
                                    clamp_limit,
                                );
                                moe::moe_stage2_ggml_raw_with_scratch(
                                    dev,
                                    d_raw,
                                    *d_dt,
                                    &scratch.hy4_moe_act,
                                    s2_top_idx,
                                    &scratch.hy4_moe_top_w,
                                    expert_out,
                                    Some(&scratch.mm_moe_slot_out),
                                    batch,
                                    *d_rows_raw,
                                    *d_cols_raw,
                                    k_used,
                                );
                            }
                        } else {
                            moe::moe_stage1_ggml_raw_clamped(
                                dev,
                                g_raw,
                                *g_dt,
                                u_raw,
                                *u_dt,
                                expert_inp,
                                s1_top_idx,
                                &scratch.hy4_moe_act,
                                batch,
                                *g_cols,
                                d_ff_local,
                                k_used,
                                clamp_limit,
                            );
                            if down_needs_fwht {
                                uma_quant_kernels::fwht_rows_block32(
                                    dev,
                                    &scratch.hy4_moe_act,
                                    &scratch.q4_moe_act_rot,
                                    act_len,
                                );
                            }
                        }
                    }
                    (
                        PackedMoeProj::Q8_0SoA {
                            qs: g_qs,
                            scales: g_sc,
                            cols: g_cols,
                            qs_row_stride_u32: g_qs_stride,
                            scales_per_row_u32: g_sc_stride,
                            ..
                        },
                        PackedMoeProj::Q8_0SoA {
                            qs: u_qs,
                            scales: u_sc,
                            ..
                        },
                    ) => {
                        moe::moe_stage1_q8_0_soa_f32_clamped(
                            dev,
                            g_qs,
                            g_sc,
                            u_qs,
                            u_sc,
                            expert_inp,
                            s1_top_idx,
                            &scratch.hy4_moe_act,
                            batch,
                            *g_cols,
                            d_ff_local,
                            k_used,
                            *g_qs_stride,
                            *g_sc_stride,
                            clamp_limit,
                        );
                        if down_needs_fwht {
                            uma_quant_kernels::fwht_rows_block32(
                                dev,
                                &scratch.hy4_moe_act,
                                &scratch.q4_moe_act_rot,
                                act_len,
                            );
                        }
                    }
                    (
                        PackedMoeProj::UProg24 {
                            plane_hi: g_hi,
                            plane_lo: g_lo,
                            scales: g_sc,
                            cols: g_cols,
                            ..
                        },
                        PackedMoeProj::UProg24 {
                            plane_hi: u_hi,
                            plane_lo: u_lo,
                            scales: u_sc,
                            ..
                        },
                    ) => {
                        moe::moe_stage1_uprog24_act(
                            dev,
                            g_hi,
                            g_lo,
                            g_sc,
                            u_hi,
                            u_lo,
                            u_sc,
                            &scratch.mm_normed_fwht,
                            s1_top_idx,
                            tiles_opt,
                            &scratch.hy4_moe_act,
                            if down_needs_fwht {
                                Some(&scratch.q4_moe_act_rot)
                            } else {
                                None
                            },
                            batch,
                            *g_cols,
                            d_ff_local,
                            k_used,
                            0.0,
                            clamp_limit,
                            3,
                            false,
                        );
                        stage1_built_tiles = tiles_opt.is_some();
                    }
                    (
                        PackedMoeProj::U3Sliced {
                            plane_b2: g_b2,
                            plane_b1: g_b1,
                            scales: g_sc,
                            cols: g_cols,
                            ..
                        },
                        PackedMoeProj::U3Sliced {
                            plane_b2: u_b2,
                            plane_b1: u_b1,
                            scales: u_sc,
                            ..
                        },
                    ) => {
                        moe::moe_stage1_u3_sliced(
                            dev,
                            g_b2,
                            g_b1,
                            g_sc,
                            u_b2,
                            u_b1,
                            u_sc,
                            &scratch.mm_normed_fwht,
                            s1_top_idx,
                            &scratch.hy4_moe_act,
                            batch,
                            *g_cols,
                            d_ff_local,
                            k_used,
                            0.0,
                            clamp_limit,
                            3,
                        );
                        if down_needs_fwht {
                            uma_quant_kernels::fwht_rows_block32(
                                dev,
                                &scratch.hy4_moe_act,
                                &scratch.q4_moe_act_rot,
                                act_len,
                            );
                        }
                    }
                    (
                        PackedMoeProj::U2I8 {
                            plane_b2: g_b2,
                            scales: g_sc,
                            cols: g_cols,
                            ..
                        },
                        PackedMoeProj::U2I8 {
                            plane_b2: u_b2,
                            scales: u_sc,
                            ..
                        },
                    ) => {
                        moe::moe_stage1_u2_i8(
                            dev,
                            g_b2,
                            g_sc,
                            u_b2,
                            u_sc,
                            &scratch.mm_normed_fwht,
                            s1_top_idx,
                            &scratch.hy4_moe_act,
                            batch,
                            *g_cols,
                            d_ff_local,
                            k_used,
                            0.0,
                            clamp_limit,
                            3,
                        );
                        if down_needs_fwht {
                            uma_quant_kernels::fwht_rows_block32(
                                dev,
                                &scratch.hy4_moe_act,
                                &scratch.q4_moe_act_rot,
                                act_len,
                            );
                        }
                    }
                    (
                        PackedMoeProj::U3Tmac64 {
                            bitplanes: g_bp,
                            scales: g_sc,
                            cols: g_cols,
                            ..
                        },
                        PackedMoeProj::U3Tmac64 {
                            bitplanes: u_bp,
                            scales: u_sc,
                            ..
                        },
                    ) => {
                        moe::moe_stage1_u3_tmac_64_act(
                            dev,
                            g_bp,
                            g_sc,
                            u_bp,
                            u_sc,
                            &scratch.mm_normed_fwht,
                            s1_top_idx,
                            tiles_opt,
                            &scratch.hy4_moe_act,
                            if down_needs_fwht {
                                Some(&scratch.q4_moe_act_rot)
                            } else {
                                None
                            },
                            batch,
                            *g_cols,
                            d_ff_local,
                            k_used,
                            0.0,
                            clamp_limit,
                            3,
                        );
                        stage1_built_tiles = tiles_opt.is_some();
                    }
                    _ => {
                        return Err(ModelError::Unsupported(
                        "HY4-Flash requires matching gate/up MoE weights (GgmlRaw, Q8_0SoA, UProg24, U3Sliced, U2I8, or U3Tmac64)".into(),
                    ));
                    }
                }

                // Stage-2 for all cases not already fused in GgmlRaw Stage-1+2 above.
                let handled_grouped_ggml = same_idx
                    && matches!(
                        (gate_exps, up_exps, down_exps),
                        (
                            PackedMoeProj::GgmlRaw { .. },
                            PackedMoeProj::GgmlRaw { .. },
                            PackedMoeProj::GgmlRaw { .. },
                        )
                    );
                if !handled_grouped_ggml {
                    let s2_act = if down_needs_fwht {
                        &scratch.q4_moe_act_rot
                    } else {
                        &scratch.hy4_moe_act
                    };
                    match down_exps {
                        PackedMoeProj::UProg24 {
                            plane_hi: d_hi,
                            plane_lo: d_lo,
                            scales: d_sc,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            ..
                        } => {
                            moe::moe_stage2_uprog24_ex(
                                dev,
                                d_hi,
                                d_lo,
                                d_sc,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                None,
                                slot_opt,
                                tiles_opt,
                                expert_out,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                                false,
                            );
                        }
                        PackedMoeProj::U3Sliced {
                            plane_b2: d_b2,
                            plane_b1: d_b1,
                            scales: d_sc,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            ..
                        } => {
                            moe::moe_stage2_u3_sliced(
                                dev,
                                d_b2,
                                d_b1,
                                d_sc,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                None,
                                expert_out,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                            );
                        }
                        PackedMoeProj::U2I8 {
                            plane_b2: d_b2,
                            scales: d_sc,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            ..
                        } => {
                            moe::moe_stage2_u2_i8(
                                dev,
                                d_b2,
                                d_sc,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                None,
                                expert_out,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                            );
                        }
                        PackedMoeProj::U3Tmac64 {
                            bitplanes: d_bp,
                            scales: d_sc,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            ..
                        } => {
                            moe::moe_stage2_u3_tmac_64_ex(
                                dev,
                                d_bp,
                                d_sc,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                None,
                                slot_opt,
                                tiles_opt,
                                stage1_built_tiles,
                                expert_out,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                            );
                        }
                        PackedMoeProj::Q8_0SoA {
                            qs: d_qs,
                            scales: d_sc,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            qs_row_stride_u32: d_qs_stride,
                            scales_per_row_u32: d_sc_stride,
                            ..
                        } => {
                            moe::moe_stage2_q8_0_soa_f32(
                                dev,
                                d_qs,
                                d_sc,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                expert_out,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                                *d_qs_stride,
                                *d_sc_stride,
                            );
                        }
                        PackedMoeProj::GgmlRaw {
                            raw_u32: d_raw,
                            dtype: d_dt,
                            rows_per_expert: d_rows,
                            cols: d_cols,
                            ..
                        } => {
                            moe::moe_stage2_ggml_raw_with_scratch(
                                dev,
                                d_raw,
                                *d_dt,
                                s2_act,
                                s2_top_idx,
                                &scratch.hy4_moe_top_w,
                                expert_out,
                                slot_opt,
                                batch,
                                *d_rows,
                                *d_cols,
                                k_used,
                            );
                        }
                        _ => {
                            return Err(ModelError::Unsupported(
                                "unsupported HY4-Flash MoE down projection dtype".into(),
                            ));
                        }
                    }
                }
                if !handled_grouped_ggml || batch < 8 {
                    if let Some(p) = prof.as_deref_mut() {
                        let _ = dev.sync();
                        p.moe_experts_ms += t_e.elapsed().as_secs_f64() * 1e3;
                    }

                    let t_lu = Instant::now();
                    if let Some(ru) = routed_up {
                        // Linear routed_up maps partial [batch, lat_dim] -> partial [batch, h] BEFORE single AllReduce.
                        ru.linear(
                            dev,
                            &scratch.hy4_latent_out,
                            &scratch.hy4_block_out,
                            &scratch.partial_scratch,
                            batch,
                        );
                    } else {
                        let _ = lat_dim;
                    }
                    if let Some(p) = prof.as_deref_mut() {
                        let _ = dev.sync();
                        p.moe_latent_ms += t_lu.elapsed().as_secs_f64() * 1e3;
                    }
                } else if let Some(p) = prof.as_deref_mut() {
                    let _ = dev.sync();
                    p.moe_latent_ms += Instant::now().elapsed().as_secs_f64() * 1e3;
                }
            }

            let t_sh = Instant::now();
            let sh_inter = shexp_gate.rows();
            if npu_prefill.is_some_and(|n| {
                n.should_parallel_split_gemm(
                    dubu_core::DType::F16,
                    batch,
                    shexp_gate.rows(),
                    shexp_gate.cols(),
                ) || n.should_offload_prefill_gemm(
                    dubu_core::DType::F16,
                    batch,
                    shexp_gate.rows(),
                    shexp_gate.cols(),
                )
            }) {
                if let Some(n) = npu_prefill {
                    n.record_shared_expert_op();
                }
                crate::npu_bridge::linear_pair_gpu_npu(
                    dev,
                    npu_prefill,
                    shexp_gate,
                    shexp_up,
                    &scratch.normed,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.partial_scratch,
                    batch,
                    false,
                );
                activation::fused_swiglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * sh_inter,
                );
                shexp_down.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &scratch.gate,
                    &scratch.hy4_shexp_out,
                    &scratch.partial_scratch,
                    batch,
                );
            } else {
                if ffn_q8_ready {
                    shexp_gate.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        batch,
                    );
                } else if linear_can_q8_1(shexp_gate) {
                    shexp_gate.linear_with_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        batch,
                    );
                    ffn_q8_ready = true;
                } else {
                    shexp_gate.linear(
                        dev,
                        &scratch.normed,
                        &scratch.gate,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                if ffn_q8_ready {
                    shexp_up.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        batch,
                    );
                } else {
                    shexp_up.linear(
                        dev,
                        &scratch.normed,
                        &scratch.up,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                activation::fused_swiglu(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * sh_inter,
                );
                shexp_down.linear(
                    dev,
                    &scratch.gate,
                    &scratch.hy4_shexp_out,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            add_inplace(
                dev,
                &scratch.hy4_block_out,
                &scratch.hy4_shexp_out,
                batch * h,
            );
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.moe_shared_ms += t_sh.elapsed().as_secs_f64() * 1e3;
                p.ffn_ms += t_ffn_start.elapsed().as_secs_f64() * 1e3;
            }
        }
    }

    hy4_all_reduce_block_out_and_rms_norm(dev, tp_dist, scratch, post_norm, batch, h, eps, prof)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gpu_hy4_hc_pre(
    dev: &UmaDevice,
    streams: &GpuBuffer,
    hc_fn: &WeightMatrix,
    hc_scale: &GpuBuffer,
    hc_base: &GpuBuffer,
    batch: usize,
    hc: usize,
    h: usize,
    rms_eps: f32,
    hc_eps: f32,
    hc_magnitude: f32,
    scratch: &ExecutionScratch,
) {
    norm::rms_norm_no_weight(dev, streams, &scratch.normed, batch, hc * h, rms_eps);
    hc_fn.linear(
        dev,
        &scratch.normed,
        &scratch.hy4_hc_mixes,
        &scratch.partial_scratch,
        batch,
    );
    hyperconn::hy4_hc_mix_params(
        dev,
        &scratch.hy4_hc_mixes,
        hc_scale,
        hc_base,
        &scratch.hy4_hc_pre,
        Some(&scratch.hy4_hc_post),
        batch,
        hc,
        hc_eps,
        hc_magnitude,
    );
    hyperconn::dsv41_mhc_pre(
        dev,
        streams,
        &scratch.hy4_hc_pre,
        &scratch.hy4_cur,
        batch,
        hc,
        h,
    );
}

pub fn copy_hy4_hc_stream_to_mtp(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    scratch: &ExecutionScratch,
    tok_idx: usize,
) {
    let h = cfg.hidden_size;
    if tok_idx > 0 && (tok_idx + 1) * h <= scratch.hy4_mtp_h.len {
        copy_slice(
            dev,
            &scratch.hy4_mtp_h,
            &scratch.hy4_mtp_h,
            tok_idx * h,
            0,
            h,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_hy4_flash_into_scratch_npu(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_into_scratch_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_hy4_flash_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        None,
        None,
        None,
        dist,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_into_scratch_with_prof(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    profile: Option<&mut Hy4FlashDecodeProfile>,
    dist: Option<&DistContext>,
) -> Result<()> {
    gpu_forward_hy4_flash_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        None,
        None,
        profile,
        dist,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_verify_last_k(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    verify_k: usize,
) -> Result<()> {
    gpu_forward_hy4_flash_verify_last_k_npu(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        verify_k,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_verify_last_k_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    verify_k: usize,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_hy4_flash_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        Some(verify_k),
        None,
        None,
        dist,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_scoped(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl<'_>,
) -> Result<()> {
    gpu_forward_hy4_flash_scoped_npu(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        dist,
        scoped,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_scoped_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    scoped: &mut ScopedRunControl<'_>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_hy4_flash_core(
        dev,
        cfg,
        weights,
        token_embd,
        output_norm,
        output_head,
        tokens,
        kv,
        seq,
        start_pos,
        scratch,
        None,
        Some(scoped),
        None,
        dist,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_hy4_flash_core(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    verify_k: Option<usize>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
    mut prof: Option<&mut Hy4FlashDecodeProfile>,
    dist: Option<&DistContext>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    let tp_dist = dist.filter(|d| d.is_tp());
    let local_vocab = tp_dist
        .filter(|d| d.vocab_sharded)
        .map_or(cfg.vocab_size, |d| d.local_vocab);
    let batch = tokens.len();
    let h = cfg.hidden_size;
    let hy = &cfg.frontier.hy4;
    let hc = hy.hc_mult.max(1);
    let eps = cfg.rms_norm_eps;
    let launches_start = dev.launch_count();
    let t_total = Instant::now();
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let sync_prof = scoped.as_ref().is_some_and(|s| s.opts.sync_profile);
    let layer_filter = scoped
        .as_ref()
        .and_then(|s| s.opts.layer_indices.as_ref())
        .cloned();
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);

    // Pre-hash all Engram modules and enqueue a single batched SSD prefetch ahead of layer 0.
    let mut engram_plan: Vec<(
        Vec<u32>,
        Vec<f32>,
        Option<super::offload_table::RowPrefetchHandle>,
    )> = Vec::new();
    let mut engram_layer_map: Vec<Option<usize>> = vec![None; weights.layers.len()];
    if run_embed && weights.per_layer_tok_embd.is_some() {
        let mut e_idx = 0usize;
        for (l, lw) in weights.layers.iter().enumerate() {
            if lw.engram.is_some() {
                let (ids, valid) =
                    hy4_engram_hash(cfg, e_idx, &seq.token_history, tokens, start_pos);
                engram_plan.push((ids, valid, None));
                engram_layer_map[l] = Some(e_idx);
                e_idx += 1;
            }
        }
        if let Some(tbl) = &weights.per_layer_tok_embd {
            for item in &mut engram_plan {
                item.2 = Some(tbl.prefetch_rows_async(item.0.clone(), 1.0));
            }
        }
    }

    if run_embed {
        let t_e = Instant::now();
        hy4_embed_tokens_into_cur(dev, cfg, token_embd, tokens, scratch, tp_dist)?;
        for s in 0..hc {
            for t in 0..batch {
                copy_slice(
                    dev,
                    &scratch.hy4_cur,
                    &scratch.x,
                    t * h,
                    (t * hc + s) * h,
                    h,
                );
            }
        }
        if sync_prof && let Some(sc) = scoped.as_deref_mut() {
            let _ = dev.sync();
            sc.profile.embed_ms = t_e.elapsed().as_secs_f64() * 1e3;
        }
    }

    let n_eng_cols =
        (hy.engram_ngram_size.saturating_sub(1).max(1) * hy.engram_heads_per_ngram.max(1)).max(1);
    let ple_dim = hy.engram_ple_dim.max(1);

    for (l, lw) in weights.layers.iter().enumerate() {
        if let Some(filter) = &layer_filter
            && !filter.contains(&l)
        {
            continue;
        }
        let l_start = dev.launch_count();
        let l_t0 = Instant::now();

        if let Some(e_idx) = engram_layer_map[l]
            && let Some(eng) = &lw.engram
        {
            let t_eng = Instant::now();
            let (ref ids, ref valid, ref mut handle_opt) = engram_plan[e_idx];
            let rows_f32 = if let Some(hnd) = handle_opt.take() {
                hnd.wait()?
            } else if let Some(tbl) = &weights.per_layer_tok_embd {
                tbl.lookup_rows(ids)?
            } else {
                vec![0.0; batch * n_eng_cols * ple_dim]
            };
            let rows_gpu = dev.create_f32(&rows_f32);
            let valid_gpu = dev.create_f32(valid);
            hyperconn::hy4_engram_norm_rows(
                dev,
                &rows_gpu,
                &eng.lookup_norm,
                &valid_gpu,
                &scratch.hy4_engram_normed,
                batch,
                n_eng_cols,
                ple_dim,
            );
            eng.kv.linear(
                dev,
                &scratch.hy4_engram_normed,
                &scratch.hy4_engram_kv,
                &scratch.partial_scratch,
                batch,
            );
            hyperconn::hy4_engram_gate_delta_add(
                dev,
                &mut scratch.x,
                &scratch.hy4_engram_kv,
                &eng.kv_b,
                &eng.gate,
                &eng.pre_gamma,
                &eng.hc_scale,
                &valid_gpu,
                batch,
                hc,
                h,
                n_eng_cols,
            );
            if let Some(p) = prof.as_deref_mut() {
                let _ = dev.sync();
                p.engram_ms += t_eng.elapsed().as_secs_f64() * 1e3;
            }
        }

        // Attention subblock with Identity-Comb HC.
        let t_hc1 = Instant::now();
        gpu_hy4_hc_pre(
            dev,
            &scratch.x,
            &lw.hc_attn_fn,
            &lw.hc_attn_scale,
            &lw.hc_attn_base,
            batch,
            hc,
            h,
            eps,
            hy.hc_eps,
            hy.hc_magnitude,
            scratch,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            &lw.mla.attn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.hc_ms += t_hc1.elapsed().as_secs_f64() * 1e3;
        }

        gpu_forward_hy4_mla(
            dev,
            cfg,
            &lw.mla,
            kv,
            seq,
            l,
            start_pos,
            batch,
            scratch,
            tp_dist,
            prof.as_deref_mut(),
        )?;

        let t_hc2 = Instant::now();
        hyperconn::hy4_hc_post_add(
            dev,
            &scratch.hy4_block_out,
            &scratch.hy4_hc_post,
            &mut scratch.x,
            batch,
            hc,
            h,
        );
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.hc_ms += t_hc2.elapsed().as_secs_f64() * 1e3;
        }

        // FFN / Latent MoE subblock with Identity-Comb HC.
        let t_hc3 = Instant::now();
        gpu_hy4_hc_pre(
            dev,
            &scratch.x,
            &lw.hc_ffn_fn,
            &lw.hc_ffn_scale,
            &lw.hc_ffn_base,
            batch,
            hc,
            h,
            eps,
            hy.hc_eps,
            hy.hc_magnitude,
            scratch,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            &lw.ffn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.hc_ms += t_hc3.elapsed().as_secs_f64() * 1e3;
        }

        gpu_forward_hy4_ffn(
            dev,
            cfg,
            &lw.ffn,
            lw.swiglu_clamp,
            &lw.ffn_post_norm,
            batch,
            scratch,
            tp_dist,
            prof.as_deref_mut(),
            npu,
        )?;

        let t_hc4 = Instant::now();
        hyperconn::hy4_hc_post_add(
            dev,
            &scratch.hy4_block_out,
            &scratch.hy4_hc_post,
            &mut scratch.x,
            batch,
            hc,
            h,
        );
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.hc_ms += t_hc4.elapsed().as_secs_f64() * 1e3;
        }

        if let Some(sc) = scoped.as_deref_mut() {
            if sync_prof {
                let _ = dev.sync();
                sc.profile.layers.push(LayerOpBreakdown {
                    layer_idx: l,
                    layer_kind: if lw.mla.is_swa {
                        "hy4-mla-swa".into()
                    } else if lw.mla.indexer.is_some() {
                        "hy4-mla-kpool".into()
                    } else {
                        "hy4-mla".into()
                    },
                    total_ms: l_t0.elapsed().as_secs_f64() * 1e3,
                    kernel_launches: dev.launch_count().saturating_sub(l_start),
                    active_bytes: lw.gpu_bytes(),
                    ..Default::default()
                });
            }
            if capture_hidden {
                let host = dev.read_f32(&scratch.x)?;
                let last_off = (batch - 1) * hc * h;
                sc.layer_hidden
                    .push((l, host[last_off..last_off + h].to_vec()));
            }
        }
    }

    if run_lm_head {
        let t_head = Instant::now();
        norm::rms_norm_no_weight(dev, &scratch.x, &scratch.normed, batch, hc * h, eps);
        weights.hc_head_fn.linear(
            dev,
            &scratch.normed,
            &scratch.hy4_hc_mixes,
            &scratch.partial_scratch,
            batch,
        );
        hyperconn::hy4_hc_mix_params(
            dev,
            &scratch.hy4_hc_mixes,
            &weights.hc_head_scale,
            &weights.hc_head_base,
            &scratch.hy4_hc_pre,
            None,
            batch,
            hc,
            hy.hc_eps,
            hy.hc_magnitude,
        );
        hyperconn::dsv41_mhc_pre(
            dev,
            &scratch.x,
            &scratch.hy4_hc_pre,
            &scratch.hy4_cur,
            batch,
            hc,
            h,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            output_norm,
            &scratch.hy4_mtp_h,
            batch,
            h,
            eps,
        );

        let vk = verify_k.unwrap_or(1).min(batch).max(1);
        if verify_k.is_some() && vk > 1 {
            scratch.ensure_verify_logits(dev, vk, local_vocab);
            let tail_off = (batch - vk) * h;
            if tail_off > 0 {
                copy_slice(
                    dev,
                    &scratch.hy4_mtp_h,
                    &scratch.hy4_mtp_h,
                    tail_off,
                    0,
                    vk * h,
                );
            }
            output_head.linear(
                dev,
                &scratch.hy4_mtp_h,
                &scratch.verify_logits,
                &scratch.partial_scratch,
                vk,
            );
        } else {
            let last_src_off = (batch - 1) * h;
            copy_slice(
                dev,
                &scratch.hy4_mtp_h,
                &scratch.hy4_cur,
                last_src_off,
                0,
                h,
            );
            if last_src_off > 0 {
                copy_slice(dev, &scratch.hy4_cur, &scratch.hy4_mtp_h, 0, 0, h);
            }
            output_head.linear(
                dev,
                &scratch.hy4_cur,
                &scratch.logits,
                &scratch.partial_scratch,
                1,
            );
        }
        if let Some(p) = prof.as_deref_mut() {
            let _ = dev.sync();
            p.lm_head_ms += t_head.elapsed().as_secs_f64() * 1e3;
        }
    }

    if start_pos < seq.token_history.len() {
        seq.token_history.truncate(start_pos);
    }
    seq.token_history.extend_from_slice(tokens);
    seq.seq_len = start_pos + batch;

    if let Some(p) = prof {
        let _ = dev.sync();
        p.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        p.launches = dev.launch_count().saturating_sub(launches_start);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_hy4_flash_mtp_token_gpu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Hy4FlashWeights,
    token_embd: &WeightMatrix,
    output_head: &WeightMatrix,
    next_token: u32,
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
) -> Result<u32> {
    let mtp = weights.mtp.as_ref().ok_or_else(|| {
        ModelError::Unsupported("HY4-Flash model lacks blk.N NextN weights".into())
    })?;
    let tp_dist = dist.filter(|d| d.is_tp());
    let local_vocab = tp_dist
        .filter(|d| d.vocab_sharded)
        .map_or(cfg.vocab_size, |d| d.local_vocab);
    let h = cfg.hidden_size;
    let eps = cfg.rms_norm_eps;
    let kv_layer = cfg.n_layers;
    kv.ensure_capacity(dev, seq, pos + 1)?;

    hy4_embed_tokens_into_cur(dev, cfg, token_embd, &[next_token], scratch, tp_dist)?;
    norm::rms_norm(dev, &scratch.hy4_cur, &mtp.enorm, &scratch.q, 1, h, eps);
    norm::rms_norm(dev, &scratch.hy4_mtp_h, &mtp.hnorm, &scratch.k, 1, h, eps);
    copy_slice(dev, &scratch.q, &scratch.normed, 0, 0, h);
    copy_slice(dev, &scratch.k, &scratch.normed, 0, h, h);
    mtp.eh_proj.linear(
        dev,
        &scratch.normed,
        &scratch.hy4_cur,
        &scratch.partial_scratch,
        1,
    );

    copy_slice(dev, &scratch.hy4_cur, &scratch.residual, 0, 0, h);
    norm::rms_norm(
        dev,
        &scratch.hy4_cur,
        &mtp.mla.attn_norm,
        &scratch.normed,
        1,
        h,
        eps,
    );
    gpu_forward_hy4_mla(
        dev, cfg, &mtp.mla, kv, seq, kv_layer, pos, 1, scratch, tp_dist, None,
    )?;
    add_into(
        dev,
        &scratch.residual,
        &scratch.hy4_block_out,
        &scratch.hy4_cur,
        h,
    );

    copy_slice(dev, &scratch.hy4_cur, &scratch.residual, 0, 0, h);
    norm::rms_norm(
        dev,
        &scratch.hy4_cur,
        &mtp.ffn_norm,
        &scratch.normed,
        1,
        h,
        eps,
    );
    gpu_forward_hy4_ffn(
        dev,
        cfg,
        &mtp.ffn,
        mtp.swiglu_clamp,
        &mtp.ffn_post_norm,
        1,
        scratch,
        tp_dist,
        None,
        None,
    )?;
    add_into(
        dev,
        &scratch.residual,
        &scratch.hy4_block_out,
        &scratch.hy4_cur,
        h,
    );

    norm::rms_norm(
        dev,
        &scratch.hy4_cur,
        &mtp.shared_head_norm,
        &scratch.hy4_mtp_h,
        1,
        h,
        eps,
    );
    output_head.linear(
        dev,
        &scratch.hy4_mtp_h,
        &scratch.logits,
        &scratch.partial_scratch,
        1,
    );

    if let Some(d) = tp_dist.filter(|d| d.vocab_sharded) {
        sampling::argmax_f32_val_idx(
            dev,
            &scratch.logits,
            &scratch.argmax_out,
            local_vocab,
            d.vocab_offset,
        );
        let pair = dev.read_u32(&scratch.argmax_out)?;
        let (_best_v, best_idx) = d
            .comm
            .all_reduce_argmax(f32::from_bits(pair[0]), pair[1])
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        Ok(best_idx)
    } else {
        sampling::argmax_f32(dev, &scratch.logits, &scratch.argmax_out, cfg.vocab_size);
        let tok = dev.read_u32(&scratch.argmax_out)?[0];
        Ok(tok)
    }
}

// ---------- Exact CPU Reference Model for Parity Tests ----------

pub struct CpuHy4Engram {
    pub kv: Vec<f32>,
    pub kv_rows: usize,
    pub kv_b: Vec<f32>,
    pub gate: Vec<f32>,
    pub lookup_norm: Vec<f32>,
    pub pre_gamma: Vec<f32>,
    pub hc_scale: Vec<f32>,
}

pub struct CpuHy4Indexer {
    pub attn_k: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub comp_val: Vec<f32>,
    pub comp_gate: Vec<f32>,
    pub comp_ape: Vec<f32>,
    pub comp_norm: Vec<f32>,
    pub attn_q_b: Vec<f32>,
    pub proj: Vec<f32>,
}

pub struct CpuHy4Mla {
    pub attn_norm: Vec<f32>,
    pub attn_sinks: Vec<f32>,
    pub wq_a: Vec<f32>,
    pub q_a_norm: Vec<f32>,
    pub wq_b: Vec<f32>,
    pub wkv_a_mqa: Vec<f32>,
    pub kv_a_norm: Vec<f32>,
    pub wk_b: Vec<Vec<f32>>,
    pub wv_b: Vec<Vec<f32>>,
    pub wo: Vec<f32>,
    pub wqkv_gate: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub indexer: Option<CpuHy4Indexer>,
    pub n_heads: usize,
    pub is_swa: bool,
}

#[allow(clippy::large_enum_variant)]
pub enum CpuHy4Ffn {
    Dense {
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
        inter: usize,
    },
    LatentMoe {
        gate_inp: Vec<f32>,
        exp_probs_b: Option<Vec<f32>>,
        routed_down: Option<Vec<f32>>,
        routed_up: Option<Vec<f32>>,
        gate_exps: Vec<Vec<f32>>,
        up_exps: Vec<Vec<f32>>,
        down_exps: Vec<Vec<f32>>,
        d_ff_exp: usize,
        shexp_gate: Vec<f32>,
        shexp_up: Vec<f32>,
        shexp_down: Vec<f32>,
        shexp_inter: usize,
    },
}

pub struct CpuHy4Layer {
    pub hc_attn_fn: Vec<f32>,
    pub hc_attn_base: Vec<f32>,
    pub hc_attn_scale: Vec<f32>,
    pub hc_ffn_fn: Vec<f32>,
    pub hc_ffn_base: Vec<f32>,
    pub hc_ffn_scale: Vec<f32>,
    pub engram: Option<CpuHy4Engram>,
    pub mla: CpuHy4Mla,
    pub ffn_norm: Vec<f32>,
    pub ffn: CpuHy4Ffn,
    pub ffn_post_norm: Vec<f32>,
    pub swiglu_clamp: f32,
}

pub struct CpuHy4Mtp {
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: Vec<f32>,
    pub shared_head_norm: Vec<f32>,
    pub mla: CpuHy4Mla,
    pub ffn_norm: Vec<f32>,
    pub ffn: CpuHy4Ffn,
    pub ffn_post_norm: Vec<f32>,
    pub swiglu_clamp: f32,
}

/// Output tuple from [`CpuHy4FlashModel::forward_sequence_traced`]: `(logits, last_hidden, per_layer_hidden)`.
pub type Hy4TracedForward = (Vec<f32>, Vec<f32>, Vec<(usize, Vec<f32>)>);

pub struct CpuHy4FlashModel {
    pub cfg: ModelConfig,
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub per_layer_tok_embd: Option<HostEmbeddingTable>,
    pub hc_head_fn: Vec<f32>,
    pub hc_head_base: Vec<f32>,
    pub hc_head_scale: Vec<f32>,
    pub layers: Vec<CpuHy4Layer>,
    pub mtp: Option<CpuHy4Mtp>,
}

fn cpu_load_hy4_mla(
    gguf: &GgufFile,
    _cfg: &ModelConfig,
    l: usize,
    nh: usize,
    is_swa: bool,
    has_idx: bool,
) -> Result<CpuHy4Mla> {
    let pfx = format!("blk.{l}");
    let indexer = if has_idx {
        Some(CpuHy4Indexer {
            attn_k: cpu_load_matrix(gguf, &format!("{pfx}.indexer.attn_k.weight"))?,
            k_norm: read_f32_vector(gguf, &format!("{pfx}.indexer.k_norm.weight"))?,
            comp_val: cpu_load_matrix(gguf, &format!("{pfx}.indexer_compressor_value.weight"))?,
            comp_gate: cpu_load_matrix(gguf, &format!("{pfx}.indexer_compressor_gate.weight"))?,
            comp_ape: read_f32_vector(gguf, &format!("{pfx}.indexer_compressor_ape.weight"))?,
            comp_norm: read_f32_vector(gguf, &format!("{pfx}.indexer_compressor_norm.weight"))?,
            attn_q_b: cpu_load_matrix(gguf, &format!("{pfx}.indexer.attn_q_b.weight"))?,
            proj: cpu_load_matrix(gguf, &format!("{pfx}.indexer.proj.weight"))?,
        })
    } else {
        None
    };
    Ok(CpuHy4Mla {
        attn_norm: read_f32_vector(gguf, &format!("{pfx}.attn_norm.weight"))?,
        attn_sinks: read_f32_vector(gguf, &format!("{pfx}.attn_sinks.weight"))?,
        wq_a: cpu_load_matrix(gguf, &format!("{pfx}.attn_q_a.weight"))?,
        q_a_norm: read_f32_vector(gguf, &format!("{pfx}.attn_q_a_norm.weight"))?,
        wq_b: cpu_load_matrix(gguf, &format!("{pfx}.attn_q_b.weight"))?,
        wkv_a_mqa: cpu_load_matrix(gguf, &format!("{pfx}.attn_kv_a_mqa.weight"))?,
        kv_a_norm: read_f32_vector(gguf, &format!("{pfx}.attn_kv_a_norm.weight"))?,
        wk_b: cpu_load_3d_slices(gguf, &format!("{pfx}.attn_k_b.weight"))?,
        wv_b: cpu_load_3d_slices(gguf, &format!("{pfx}.attn_v_b.weight"))?,
        wo: cpu_load_matrix(gguf, &format!("{pfx}.attn_output.weight"))?,
        wqkv_gate: cpu_load_matrix(gguf, &format!("{pfx}.attn_gate.weight"))?,
        post_norm: read_f32_vector(gguf, &format!("{pfx}.post_attention_norm.weight"))?,
        indexer,
        n_heads: nh,
        is_swa,
    })
}

fn cpu_load_hy4_ffn(
    gguf: &GgufFile,
    _cfg: &ModelConfig,
    l: usize,
    is_dense: bool,
) -> Result<CpuHy4Ffn> {
    let pfx = format!("blk.{l}");
    if is_dense {
        let g_info = gguf.tensor_info(&format!("{pfx}.ffn_gate.weight"))?;
        let (inter, _) = g_info.matrix_shape()?;
        return Ok(CpuHy4Ffn::Dense {
            gate: cpu_load_matrix(gguf, &format!("{pfx}.ffn_gate.weight"))?,
            up: cpu_load_matrix(gguf, &format!("{pfx}.ffn_up.weight"))?,
            down: cpu_load_matrix(gguf, &format!("{pfx}.ffn_down.weight"))?,
            inter,
        });
    }
    let g_info = gguf.tensor_info(&format!("{pfx}.ffn_gate_exps.weight"))?;
    let (_, d_ff_exp, _) = g_info.shape_3d()?;
    let sh_info = gguf.tensor_info(&format!("{pfx}.ffn_gate_shexp.weight"))?;
    let (shexp_inter, _) = sh_info.matrix_shape()?;
    Ok(CpuHy4Ffn::LatentMoe {
        gate_inp: cpu_load_matrix(gguf, &format!("{pfx}.ffn_gate_inp.weight"))?,
        exp_probs_b: gguf
            .tensors
            .contains_key(&format!("{pfx}.exp_probs_b.bias"))
            .then(|| read_f32_vector(gguf, &format!("{pfx}.exp_probs_b.bias")))
            .transpose()?,
        routed_down: cpu_load_opt_matrix(gguf, &format!("{pfx}.ffn_routed_down.weight"))?,
        routed_up: cpu_load_opt_matrix(gguf, &format!("{pfx}.ffn_routed_up.weight"))?,
        gate_exps: cpu_load_3d_slices(gguf, &format!("{pfx}.ffn_gate_exps.weight"))?,
        up_exps: cpu_load_3d_slices(gguf, &format!("{pfx}.ffn_up_exps.weight"))?,
        down_exps: cpu_load_3d_slices(gguf, &format!("{pfx}.ffn_down_exps.weight"))?,
        d_ff_exp,
        shexp_gate: cpu_load_matrix(gguf, &format!("{pfx}.ffn_gate_shexp.weight"))?,
        shexp_up: cpu_load_matrix(gguf, &format!("{pfx}.ffn_up_shexp.weight"))?,
        shexp_down: cpu_load_matrix(gguf, &format!("{pfx}.ffn_down_shexp.weight"))?,
        shexp_inter,
    })
}

impl CpuHy4FlashModel {
    pub fn from_gguf(gguf: &GgufFile, cfg: ModelConfig) -> Result<Self> {
        let hy = &cfg.frontier.hy4;
        let token_embd = cpu_load_matrix(gguf, "token_embd.weight")?;
        let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
        let output =
            cpu_load_opt_matrix(gguf, "output.weight")?.unwrap_or_else(|| token_embd.clone());
        let per_layer_tok_embd = HostEmbeddingTable::load_opt_any(
            gguf,
            &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        )?;
        let hc_head_fn = cpu_load_opt_matrix(gguf, "output_hc_fn.weight")?
            .or(cpu_load_opt_matrix(gguf, "hc_head_fn.weight")?)
            .ok_or_else(|| ModelError::Unsupported("missing output_hc_fn.weight".into()))?;
        let hc_head_base = read_f32_vector(gguf, "output_hc_base.weight")?;
        let hc_head_scale = read_f32_vector(gguf, "output_hc_scale.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let pfx = format!("blk.{l}");
            let nh = hy.head_counts.get(l).copied().unwrap_or(cfg.n_heads);
            let is_swa = cfg
                .frontier
                .sliding_window_pattern
                .get(l)
                .copied()
                .unwrap_or(false);
            let has_idx = hy.indexer_types.get(l).copied().unwrap_or(false);
            let engram = if hy.engram_layers.contains(&l)
                && gguf
                    .tensors
                    .contains_key(&format!("{pfx}.engram_kv.weight"))
            {
                let kv_info = gguf.tensor_info(&format!("{pfx}.engram_kv.weight"))?;
                let (kv_rows, _) = kv_info.matrix_shape()?;
                Some(CpuHy4Engram {
                    kv: cpu_load_matrix(gguf, &format!("{pfx}.engram_kv.weight"))?,
                    kv_rows,
                    kv_b: read_f32_vector(gguf, &format!("{pfx}.engram_kv_b.weight"))?,
                    gate: cpu_load_matrix(gguf, &format!("{pfx}.engram_gate.weight"))?,
                    lookup_norm: read_f32_vector(
                        gguf,
                        &format!("{pfx}.engram_lookup_norm.weight"),
                    )?,
                    pre_gamma: read_f32_vector(gguf, &format!("{pfx}.engram_pre_gamma.weight"))?,
                    hc_scale: cpu_load_matrix(gguf, &format!("{pfx}.engram_hc_scale.weight"))?,
                })
            } else {
                None
            };
            layers.push(CpuHy4Layer {
                hc_attn_fn: cpu_load_matrix(gguf, &format!("{pfx}.hc_attn_fn.weight"))?,
                hc_attn_base: read_f32_vector(gguf, &format!("{pfx}.hc_attn_base.weight"))?,
                hc_attn_scale: read_f32_vector(gguf, &format!("{pfx}.hc_attn_scale.weight"))?,
                hc_ffn_fn: cpu_load_matrix(gguf, &format!("{pfx}.hc_ffn_fn.weight"))?,
                hc_ffn_base: read_f32_vector(gguf, &format!("{pfx}.hc_ffn_base.weight"))?,
                hc_ffn_scale: read_f32_vector(gguf, &format!("{pfx}.hc_ffn_scale.weight"))?,
                engram,
                mla: cpu_load_hy4_mla(gguf, &cfg, l, nh, is_swa, has_idx)?,
                ffn_norm: read_f32_vector(gguf, &format!("{pfx}.ffn_norm.weight"))?,
                ffn: cpu_load_hy4_ffn(gguf, &cfg, l, l < cfg.frontier.n_layer_dense_lead)?,
                ffn_post_norm: read_f32_vector(gguf, &format!("{pfx}.post_ffw_norm.weight"))?,
                swiglu_clamp: hy.swiglu_clamp_exp.get(l).copied().unwrap_or(10.0),
            });
        }

        let mtp = if hy.has_mtp {
            let ml = cfg.n_layers;
            let pfx = format!("blk.{ml}");
            let mtp_nh = if hy.nextn_head_count > 0 {
                hy.nextn_head_count
            } else {
                cfg.n_heads
            };
            Some(CpuHy4Mtp {
                enorm: read_f32_vector(gguf, &format!("{pfx}.nextn.enorm.weight"))?,
                hnorm: read_f32_vector(gguf, &format!("{pfx}.nextn.hnorm.weight"))?,
                eh_proj: cpu_load_matrix(gguf, &format!("{pfx}.nextn.eh_proj.weight"))?,
                shared_head_norm: read_f32_vector(
                    gguf,
                    &format!("{pfx}.nextn.shared_head_norm.weight"),
                )?,
                mla: cpu_load_hy4_mla(gguf, &cfg, ml, mtp_nh, hy.nextn_is_swa, !hy.nextn_is_swa)?,
                ffn_norm: read_f32_vector(gguf, &format!("{pfx}.ffn_norm.weight"))?,
                ffn: cpu_load_hy4_ffn(gguf, &cfg, ml, false)?,
                ffn_post_norm: read_f32_vector(gguf, &format!("{pfx}.post_ffw_norm.weight"))?,
                swiglu_clamp: hy.swiglu_clamp_exp.get(ml).copied().unwrap_or(10.0),
            })
        } else {
            None
        };

        Ok(Self {
            cfg,
            token_embd,
            output_norm,
            output,
            per_layer_tok_embd,
            hc_head_fn,
            hc_head_base,
            hc_head_scale,
            layers,
            mtp,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_mla_step(
        &self,
        mla: &CpuHy4Mla,
        cur: &[f32],
        pos: usize,
        kv_hist: &mut Vec<Vec<f32>>,
        idx_raw_hist: &mut Vec<(Vec<f32>, Vec<f32>)>,
    ) -> Vec<f32> {
        let hy = &self.cfg.frontier.hy4;
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let nh = mla.n_heads;
        let q_lora = hy.q_lora_rank;
        let kv_lora = hy.kv_lora_rank;
        let key_mla = hy.key_length_mla;
        let rdim = self.cfg.frontier.rope_dim;
        let qk_nope = key_mla - rdim;
        let v_mla = hy.value_length_mla;
        let abs_dim = kv_lora + rdim;
        let theta_l = if mla.is_swa {
            hy.rope_freq_base_swa
        } else {
            self.cfg.rope_theta
        };
        let scale = 1.0 / (key_mla as f32).sqrt();

        let qr_raw = cpu_matmul(cur, &mla.wq_a, 1, q_lora, h);
        let qr = cpu_rms_norm(&qr_raw, &mla.q_a_norm, eps);
        let q_all = cpu_matmul(&qr, &mla.wq_b, 1, nh * key_mla, q_lora);

        let mut q_abs = Vec::with_capacity(nh * abs_dim);
        for head in 0..nh {
            let qh = &q_all[head * key_mla..(head + 1) * key_mla];
            let qn = &qh[..qk_nope];
            let mut qp = qh[qk_nope..key_mla].to_vec();
            cpu_rope_ex(&mut qp, pos, rdim, 0, theta_l, false, false, None);
            let qn_abs = cpu_matmul(qn, &mla.wk_b[head], 1, kv_lora, qk_nope);
            q_abs.extend_from_slice(&qn_abs);
            q_abs.extend_from_slice(&qp);
        }

        let kv_a = cpu_matmul(cur, &mla.wkv_a_mqa, 1, abs_dim, h);
        let k_cmpr = cpu_rms_norm(&kv_a[..kv_lora], &mla.kv_a_norm, eps);
        let mut k_pe = kv_a[kv_lora..abs_dim].to_vec();
        cpu_rope_ex(&mut k_pe, pos, rdim, 0, theta_l, false, false, None);
        let mut k_full = Vec::with_capacity(abs_dim);
        k_full.extend_from_slice(&k_cmpr);
        k_full.extend_from_slice(&k_pe);
        kv_hist.push(k_full);

        // Selected positions for attention.
        let win = if mla.is_swa {
            self.cfg.frontier.sliding_window
        } else {
            0
        };
        let positions: Vec<usize> = if let Some(idx_w) = &mla.indexer {
            let idim = hy.indexer_dim;
            let inh = hy.indexer_heads;
            let kpool = hy.indexer_kpool.max(1);
            let mut iq = cpu_matmul(&qr, &idx_w.attn_q_b, 1, inh * idim, q_lora);
            for ih in 0..inh {
                cpu_rope_ex(
                    &mut iq[ih * idim..(ih + 1) * idim],
                    pos,
                    rdim,
                    idim - rdim,
                    theta_l,
                    false,
                    false,
                    None,
                );
            }
            let ik = cpu_rms_norm(
                &cpu_matmul(cur, &idx_w.attn_k, 1, idim, h),
                &idx_w.k_norm,
                eps,
            );
            let iv = cpu_matmul(&ik, &idx_w.comp_val, 1, idim, idim);
            let ig = cpu_matmul(&ik, &idx_w.comp_gate, 1, idim, idim);
            idx_raw_hist.push((iv, ig));

            let n_tok = pos + 1;
            let my_pool = pos / kpool;
            if n_tok <= hy.indexer_top_k || my_pool == 0 {
                (0..=pos).collect()
            } else {
                let mut w_raw = cpu_matmul(cur, &idx_w.proj, 1, inh, h);
                let w_s = 1.0 / ((idim * inh) as f32).sqrt();
                for v in &mut w_raw {
                    *v *= w_s;
                }
                let mut pool_scores = Vec::with_capacity(my_pool);
                for p_idx in 0..my_pool {
                    let mut pooled = vec![0.0f32; idim];
                    for d in 0..idim {
                        let mut mx = f32::NEG_INFINITY;
                        for m in 0..kpool {
                            let lg =
                                idx_raw_hist[p_idx * kpool + m].1[d] + idx_w.comp_ape[m * idim + d];
                            mx = mx.max(lg);
                        }
                        let mut es = 0.0f32;
                        let mut ws = 0.0f32;
                        for m in 0..kpool {
                            let lg =
                                idx_raw_hist[p_idx * kpool + m].1[d] + idx_w.comp_ape[m * idim + d];
                            let ex = (lg - mx).exp();
                            es += ex;
                            ws += ex * idx_raw_hist[p_idx * kpool + m].0[d];
                        }
                        pooled[d] = ws / es;
                    }
                    let mut pn = cpu_rms_norm(&pooled, &idx_w.comp_norm, eps);
                    cpu_rope_ex(
                        &mut pn,
                        p_idx * kpool,
                        rdim,
                        idim - rdim,
                        theta_l,
                        false,
                        false,
                        None,
                    );
                    let mut s_sum = 0.0f32;
                    for ih in 0..inh {
                        let qh = &iq[ih * idim..(ih + 1) * idim];
                        let dot: f32 = qh.iter().zip(pn.iter()).map(|(a, b)| a * b).sum();
                        s_sum += w_raw[ih] * dot.max(0.0);
                    }
                    pool_scores.push((s_sum, p_idx));
                }
                pool_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
                let n_top = (hy.indexer_top_k / kpool)
                    .saturating_sub(usize::from(hy.indexer_kpool_select_tail));
                let mut sel = Vec::new();
                for &(_, p_idx) in pool_scores.iter().take(n_top.min(pool_scores.len())) {
                    for m in 0..kpool {
                        sel.push(p_idx * kpool + m);
                    }
                }
                if hy.indexer_kpool_select_tail {
                    for p in (my_pool * kpool)..=pos {
                        sel.push(p);
                    }
                }
                sel
            }
        } else if win > 0 {
            let start = (pos + 1).saturating_sub(win);
            (start..=pos).collect()
        } else {
            (0..=pos).collect()
        };

        let mut attn_latent = vec![0.0f32; nh * kv_lora];
        for head in 0..nh {
            let qh = &q_abs[head * abs_dim..(head + 1) * abs_dim];
            let mut mx = mla.attn_sinks[head];
            let mut logits = Vec::with_capacity(positions.len());
            for &p in &positions {
                let kh = &kv_hist[p];
                let dot: f32 = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                mx = mx.max(dot);
                logits.push(dot);
            }
            let mut denom = (mla.attn_sinks[head] - mx).exp();
            let mut probs = Vec::with_capacity(positions.len());
            for lg in logits {
                let ex = (lg - mx).exp();
                denom += ex;
                probs.push(ex);
            }
            for (idx_p, &p) in positions.iter().enumerate() {
                let w = probs[idx_p] / denom;
                let vh = &kv_hist[p][..kv_lora];
                for d in 0..kv_lora {
                    attn_latent[head * kv_lora + d] += w * vh[d];
                }
            }
        }

        let mut attn_v = Vec::with_capacity(nh * v_mla);
        for head in 0..nh {
            let vh = cpu_matmul(
                &attn_latent[head * kv_lora..(head + 1) * kv_lora],
                &mla.wv_b[head],
                1,
                v_mla,
                kv_lora,
            );
            attn_v.extend_from_slice(&vh);
        }
        let gate = cpu_matmul(cur, &mla.wqkv_gate, 1, nh * v_mla, h);
        for (a, &g) in attn_v.iter_mut().zip(gate.iter()) {
            *a *= cpu_sigmoid(g);
        }
        let out = cpu_matmul(&attn_v, &mla.wo, 1, h, nh * v_mla);
        cpu_rms_norm(&out, &mla.post_norm, eps)
    }

    fn cpu_ffn_step(
        &self,
        ffn: &CpuHy4Ffn,
        clamp_limit: f32,
        cur: &[f32],
        post_norm: &[f32],
    ) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let raw = match ffn {
            CpuHy4Ffn::Dense {
                gate,
                up,
                down,
                inter,
            } => {
                let g = cpu_matmul(cur, gate, 1, *inter, h);
                let u = cpu_matmul(cur, up, 1, *inter, h);
                let act = cpu_apply_ffn_act(&self.cfg, &g, &u);
                cpu_matmul(&act, down, 1, h, *inter)
            }
            CpuHy4Ffn::LatentMoe {
                gate_inp,
                exp_probs_b,
                routed_down,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                d_ff_exp,
                shexp_gate,
                shexp_up,
                shexp_down,
                shexp_inter,
            } => {
                let n_exp = self.cfg.n_experts;
                let k_used = self.cfg.n_experts_used.min(n_exp).max(1);
                let logits = cpu_matmul(cur, gate_inp, 1, n_exp, h);
                let mut scores: Vec<(usize, f32, f32)> = logits
                    .iter()
                    .enumerate()
                    .map(|(i, &z)| {
                        let s = cpu_sigmoid(z);
                        let b = exp_probs_b.as_ref().map_or(0.0, |v| v[i]);
                        (i, s + b, s)
                    })
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut top_w: Vec<f32> = scores.iter().take(k_used).map(|x| x.2).collect();
                if self.cfg.frontier.expert_weights_norm {
                    let sum: f32 = top_w.iter().sum();
                    if sum > 0.0 {
                        for w in &mut top_w {
                            *w /= sum;
                        }
                    }
                }
                for w in &mut top_w {
                    *w *= self.cfg.frontier.expert_weights_scale;
                }
                let lat_dim = if routed_down.is_some() {
                    self.cfg.frontier.hy4.expert_latent_length
                } else {
                    h
                };
                let exp_in = if let Some(rd) = routed_down {
                    cpu_matmul(cur, rd, 1, lat_dim, h)
                } else {
                    cur.to_vec()
                };
                let mut lat_out = vec![0.0f32; lat_dim];
                for (ki, &(ei, _, _)) in scores.iter().take(k_used).enumerate() {
                    let g = cpu_matmul(&exp_in, &gate_exps[ei], 1, *d_ff_exp, lat_dim);
                    let u = cpu_matmul(&exp_in, &up_exps[ei], 1, *d_ff_exp, lat_dim);
                    let mut act = Vec::with_capacity(*d_ff_exp);
                    for (&gv, &uv) in g.iter().zip(u.iter()) {
                        let gc = gv.min(clamp_limit);
                        let uc = uv.clamp(-clamp_limit, clamp_limit);
                        let silu = gc / (1.0 + (-gc).exp());
                        act.push(silu * uc);
                    }
                    let d_out = cpu_matmul(&act, &down_exps[ei], 1, lat_dim, *d_ff_exp);
                    for (acc, &dv) in lat_out.iter_mut().zip(d_out.iter()) {
                        *acc += top_w[ki] * dv;
                    }
                }
                let mut routed_full = if let Some(ru) = routed_up {
                    cpu_matmul(&lat_out, ru, 1, h, lat_dim)
                } else {
                    lat_out
                };
                let sg = cpu_matmul(cur, shexp_gate, 1, *shexp_inter, h);
                let su = cpu_matmul(cur, shexp_up, 1, *shexp_inter, h);
                let sact = cpu_apply_ffn_act(&self.cfg, &sg, &su);
                let sd = cpu_matmul(&sact, shexp_down, 1, h, *shexp_inter);
                for (r, &sv) in routed_full.iter_mut().zip(sd.iter()) {
                    *r += sv;
                }
                routed_full
            }
        };
        cpu_rms_norm(&raw, post_norm, eps)
    }

    pub fn forward_sequence(&self, tokens: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let (logits, h, _) = self.forward_sequence_traced(tokens);
        (logits, h)
    }

    pub fn forward_sequence_traced(&self, tokens: &[u32]) -> Hy4TracedForward {
        let h = self.cfg.hidden_size;
        let hy = &self.cfg.frontier.hy4;
        let hc = hy.hc_mult.max(1);
        let eps = self.cfg.rms_norm_eps;
        let mut kv_hists = vec![Vec::new(); self.layers.len()];
        let mut idx_hists = vec![Vec::new(); self.layers.len()];
        let mut last_h_nextn = vec![0.0f32; h];
        let mut last_logits = Vec::new();
        let mut layer_traces = Vec::new();

        for (pos, &tok) in tokens.iter().enumerate() {
            let emb = &self.token_embd[tok as usize * h..(tok as usize + 1) * h];
            let mut streams = vec![0.0f32; hc * h];
            for s in 0..hc {
                streams[s * h..(s + 1) * h].copy_from_slice(emb);
            }
            let mut e_idx = 0usize;
            for (l, lw) in self.layers.iter().enumerate() {
                if let Some(eng) = &lw.engram {
                    if let Some(ple_tbl) = &self.per_layer_tok_embd {
                        let (ids, valid) =
                            hy4_engram_hash(&self.cfg, e_idx, &tokens[..pos], &[tok], pos);
                        let n_cols = ids.len();
                        let pdim = hy.engram_ple_dim;
                        let ple_rows = ple_tbl.lookup_rows(&ids).unwrap();
                        let mut normed_rows = vec![0.0f32; n_cols * pdim];
                        for c in 0..n_cols {
                            let r = &ple_rows[c * pdim..(c + 1) * pdim];
                            let nrm = cpu_rms_norm(
                                r,
                                &eng.lookup_norm[c * pdim..(c + 1) * pdim],
                                1.1920929e-7,
                            );
                            for d in 0..pdim {
                                normed_rows[c * pdim + d] = nrm[d] * valid[c];
                            }
                        }
                        if valid.iter().any(|&v| v > 0.0) {
                            let kv_proj =
                                cpu_matmul(&normed_rows, &eng.kv, 1, eng.kv_rows, n_cols * pdim);
                            let val_raw: Vec<f32> = kv_proj[hc * h..(hc + 1) * h]
                                .iter()
                                .zip(eng.kv_b[hc * h..(hc + 1) * h].iter())
                                .map(|(a, b)| a + b)
                                .collect();
                            let val = cpu_rms_norm(&val_raw, &eng.pre_gamma, 1.1920929e-7);
                            let inv_sqrt_h = 1.0 / (h as f32).sqrt();
                            for s in 0..hc {
                                let xs = &mut streams[s * h..(s + 1) * h];
                                let ks: Vec<f32> = kv_proj[s * h..(s + 1) * h]
                                    .iter()
                                    .zip(eng.kv_b[s * h..(s + 1) * h].iter())
                                    .map(|(a, b)| a + b)
                                    .collect();
                                let xn = cpu_rms_norm_no_weight(xs, 1.1920929e-7);
                                let kn = cpu_rms_norm_no_weight(&ks, 1.1920929e-7);
                                let eg = &eng.gate[s * h..(s + 1) * h];
                                let dot: f32 = xn
                                    .iter()
                                    .zip(kn.iter())
                                    .zip(eg.iter())
                                    .map(|((a, b), c)| a * b * c)
                                    .sum::<f32>()
                                    * inv_sqrt_h;
                                let g = cpu_sigmoid(dot.abs().max(1e-6).sqrt() * dot.signum());
                                let hcs = &eng.hc_scale[s * h..(s + 1) * h];
                                for d in 0..h {
                                    xs[d] += val[d] * (g + hcs[d]);
                                }
                            }
                        }
                    }
                    e_idx += 1;
                }

                // Attn HC + MLA
                let flat_n = cpu_rms_norm_no_weight(&streams, eps);
                let mix_a = cpu_matmul(&flat_n, &lw.hc_attn_fn, 1, 2 * hc, hc * h);
                let mut cur_a = vec![0.0f32; h];
                let mut post_a = vec![0.0f32; hc];
                for s in 0..hc {
                    let pre = cpu_sigmoid(mix_a[s] * lw.hc_attn_scale[0] + lw.hc_attn_base[s])
                        + hy.hc_eps;
                    post_a[s] =
                        cpu_sigmoid(mix_a[hc + s] * lw.hc_attn_scale[1] + lw.hc_attn_base[hc + s])
                            * hy.hc_magnitude
                            + hy.hc_eps;
                    for d in 0..h {
                        cur_a[d] += pre * streams[s * h + d];
                    }
                }
                let anorm = cpu_rms_norm(&cur_a, &lw.mla.attn_norm, eps);
                let aout =
                    self.cpu_mla_step(&lw.mla, &anorm, pos, &mut kv_hists[l], &mut idx_hists[l]);
                for s in 0..hc {
                    for d in 0..h {
                        streams[s * h + d] += post_a[s] * aout[d];
                    }
                }

                // FFN HC + FFN
                let flat_f = cpu_rms_norm_no_weight(&streams, eps);
                let mix_f = cpu_matmul(&flat_f, &lw.hc_ffn_fn, 1, 2 * hc, hc * h);
                let mut cur_f = vec![0.0f32; h];
                let mut post_f = vec![0.0f32; hc];
                for s in 0..hc {
                    let pre =
                        cpu_sigmoid(mix_f[s] * lw.hc_ffn_scale[0] + lw.hc_ffn_base[s]) + hy.hc_eps;
                    post_f[s] =
                        cpu_sigmoid(mix_f[hc + s] * lw.hc_ffn_scale[1] + lw.hc_ffn_base[hc + s])
                            * hy.hc_magnitude
                            + hy.hc_eps;
                    for d in 0..h {
                        cur_f[d] += pre * streams[s * h + d];
                    }
                }
                let fnorm = cpu_rms_norm(&cur_f, &lw.ffn_norm, eps);
                let fout = self.cpu_ffn_step(&lw.ffn, lw.swiglu_clamp, &fnorm, &lw.ffn_post_norm);
                for s in 0..hc {
                    for d in 0..h {
                        streams[s * h + d] += post_f[s] * fout[d];
                    }
                }
                if pos + 1 == tokens.len() {
                    layer_traces.push((l, streams[..h].to_vec()));
                }
            }

            let flat_h = cpu_rms_norm_no_weight(&streams, eps);
            let mix_h = cpu_matmul(&flat_h, &self.hc_head_fn, 1, hc, hc * h);
            let mut cur_h = vec![0.0f32; h];
            for s in 0..hc {
                let pre = cpu_sigmoid(mix_h[s] * self.hc_head_scale[0] + self.hc_head_base[s])
                    + hy.hc_eps;
                for d in 0..h {
                    cur_h[d] += pre * streams[s * h + d];
                }
            }
            last_h_nextn = cpu_rms_norm(&cur_h, &self.output_norm, eps);
            if pos + 1 == tokens.len() {
                last_logits = cpu_matmul(&last_h_nextn, &self.output, 1, self.cfg.vocab_size, h);
            }
        }
        (last_logits, last_h_nextn, layer_traces)
    }

    pub fn mtp_step(
        &self,
        next_tok: u32,
        prev_h: &[f32],
        pos: usize,
        kv_hist: &mut Vec<Vec<f32>>,
        idx_hist: &mut Vec<(Vec<f32>, Vec<f32>)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mtp = self
            .mtp
            .as_ref()
            .ok_or_else(|| ModelError::Unsupported("missing mtp".into()))?;
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let emb = &self.token_embd[next_tok as usize * h..(next_tok as usize + 1) * h];
        let mut eh = cpu_rms_norm(emb, &mtp.enorm, eps);
        eh.extend_from_slice(&cpu_rms_norm(prev_h, &mtp.hnorm, eps));
        let mut cur = cpu_matmul(&eh, &mtp.eh_proj, 1, h, 2 * h);
        let an = cpu_rms_norm(&cur, &mtp.mla.attn_norm, eps);
        let ao = self.cpu_mla_step(&mtp.mla, &an, pos, kv_hist, idx_hist);
        for (c, &a) in cur.iter_mut().zip(ao.iter()) {
            *c += a;
        }
        let fnm = cpu_rms_norm(&cur, &mtp.ffn_norm, eps);
        let fo = self.cpu_ffn_step(&mtp.ffn, mtp.swiglu_clamp, &fnm, &mtp.ffn_post_norm);
        for (c, &f) in cur.iter_mut().zip(fo.iter()) {
            *c += f;
        }
        let next_h = cpu_rms_norm(&cur, &mtp.shared_head_norm, eps);
        let logits = cpu_matmul(&next_h, &self.output, 1, self.cfg.vocab_size, h);
        Ok((logits, next_h))
    }
}
