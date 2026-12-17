use std::collections::HashMap;
use std::f32::consts::PI;
use std::time::Instant;

use cubecl::prelude::*;
use dubu_core::{DType, DubuShardFile};
use dubu_gguf::GgufFile;
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, hyperconn, indexer, moe, norm, rope,
    uma_quant_kernels,
};
use dubu_kv::{PagedKvCache, SequenceKv};

use super::{
    PackedMoeProj, add_inplace, copy_slice, cpu_dequant_slice, cpu_load_3d_slices, cpu_load_matrix,
    cpu_matmul, cpu_rms_norm, cpu_rms_norm_no_weight, cpu_rope_ex, cpu_sigmoid,
    extract_strided_cols, load_3d_matrix_slices, load_matrix, load_packed_moe_proj, load_vec,
    scatter_strided_cols, upload_q8_0_soa_moe,
};
use crate::config::{ModelConfig, ModelError, Result};
use crate::dist::DistContext;
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_packed_moe, load_shard_vec, prepare_raw_slice,
    read_f32_vector, upload_matrix,
};

const MAX_ERNIE_EXPERTS: usize = 1024;
const MAX_ERNIE_TOP_K: usize = 32;

pub struct Ernie55MhcWeights {
    pub fn_w: WeightMatrix, // [(2 + hc) * hc, hc * H] (F32/Q8_0, replicated)
    pub base: GpuBuffer,    // [(2 + hc) * hc]
    pub scale: GpuBuffer,   // [3]
}

#[allow(clippy::large_enum_variant)]
pub enum Ernie55AttnWeights {
    Hca {
        wkv: WeightMatrix,        // [hca_head_dim, H] (replicated)
        attn_kv_norm: GpuBuffer,  // [hca_head_dim]
        wo_a: Vec<WeightMatrix>,  // local_o_groups * [o_lora_rank, heads_per_group * hca_head_dim]
        wo_b: WeightMatrix,       // [H, local_o_groups * o_lora_rank] (row-parallel)
        comp_wkv: WeightMatrix,   // [hca_head_dim, H] (replicated)
        comp_wgate: WeightMatrix, // [hca_head_dim, H] (replicated)
        comp_ape: GpuBuffer,      // [ratio * hca_head_dim]
        comp_norm: GpuBuffer,     // [hca_head_dim]
        ratio: usize,
    },
    Mla {
        wkv_a_mqa: WeightMatrix,        // [kv_lora_rank + rot_dim, H] (replicated)
        attn_kv_a_norm: GpuBuffer,      // [kv_lora_rank]
        wk_b: Vec<WeightMatrix>,        // local_heads * [kv_lora_rank, qk_nope]
        wv_b: Vec<WeightMatrix>,        // local_heads * [v_mla, kv_lora_rank]
        wo: WeightMatrix,               // [H, local_heads * v_mla] (row-parallel)
        indexer_attn_k: WeightMatrix,   // [idx_dim, H] (replicated)
        indexer_k_norm: GpuBuffer,      // [idx_dim]
        indexer_k_norm_b: GpuBuffer,    // [idx_dim]
        indexer_attn_q_b: WeightMatrix, // [idx_n_heads * idx_dim, q_lora_rank] (replicated)
        indexer_proj: WeightMatrix,     // [idx_n_heads, H] (replicated)
    },
}

#[allow(clippy::large_enum_variant)]
pub enum Ernie55FfnWeights {
    Dense {
        gate: WeightMatrix, // [local_inter, H] (col-parallel)
        up: WeightMatrix,   // [local_inter, H] (col-parallel)
        down: WeightMatrix, // [H, local_inter] (row-parallel)
    },
    LatentMoe {
        gate_inp: WeightMatrix,    // [2 * n_experts, H] (replicated)
        exp_probs_b: GpuBuffer,    // [n_experts] (F32)
        exp_scale: GpuBuffer,      // [n_experts] (F32)
        routed_down: WeightMatrix, // [latent_size, H] (replicated)
        routed_norm: GpuBuffer,    // [latent_size]
        routed_up: WeightMatrix,   // [H, latent_size] (replicated)
        gate_exps: PackedMoeProj,  // [n_experts, local_moe_inter, latent_size]
        up_exps: PackedMoeProj,    // [n_experts, local_moe_inter, latent_size]
        down_exps: PackedMoeProj,  // [n_experts, latent_size, local_moe_inter]
        shexp_gate: WeightMatrix,  // [sh_inter, H] (replicated)
        shexp_up: WeightMatrix,    // [sh_inter, H] (replicated)
        shexp_down: WeightMatrix,  // [H, sh_inter] (replicated)
    },
}

pub struct Ernie55LayerWeights {
    pub global_layer_idx: usize,
    pub attn_norm: GpuBuffer,
    pub attn_sinks: GpuBuffer,    // [local_heads]
    pub attn_vha: GpuBuffer,      // [n_heads, local_heads] (F32 column slice)
    pub wq_a: WeightMatrix,       // [q_lora_rank, H] (replicated)
    pub attn_q_a_norm: GpuBuffer, // [q_lora_rank]
    pub wq_b: WeightMatrix,       // [local_heads * qk_head, q_lora_rank] (col-parallel)
    pub wqkv_gate: WeightMatrix,  // [local_gate_rows, q_lora_rank] (col-parallel)
    pub attn: Ernie55AttnWeights,
    pub attn_mhc: Ernie55MhcWeights,
    pub ffn_norm: GpuBuffer,
    pub ffn_mhc: Ernie55MhcWeights,
    pub ffn: Ernie55FfnWeights,
}

pub struct Ernie55Weights {
    pub hc_head_fn: WeightMatrix, // [hc, hc * H]
    pub hc_head_base: GpuBuffer,  // [hc]
    pub hc_head_scale: GpuBuffer, // [1]
    pub yarn_freqs: Option<GpuBuffer>,
    pub layers: Vec<Ernie55LayerWeights>,
}

impl Ernie55LayerWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = self.wq_a.gpu_bytes()
            + self.wq_b.gpu_bytes()
            + self.wqkv_gate.gpu_bytes()
            + self.attn_mhc.fn_w.gpu_bytes()
            + self.ffn_mhc.fn_w.gpu_bytes()
            + self.attn_vha.byte_len() as u64;
        match &self.attn {
            Ernie55AttnWeights::Hca {
                wkv,
                wo_a,
                wo_b,
                comp_wkv,
                comp_wgate,
                ..
            } => {
                total += wkv.gpu_bytes()
                    + wo_b.gpu_bytes()
                    + comp_wkv.gpu_bytes()
                    + comp_wgate.gpu_bytes()
                    + wo_a.iter().map(WeightMatrix::gpu_bytes).sum::<u64>();
            }
            Ernie55AttnWeights::Mla {
                wkv_a_mqa,
                wk_b,
                wv_b,
                wo,
                indexer_attn_k,
                indexer_attn_q_b,
                indexer_proj,
                ..
            } => {
                total += wkv_a_mqa.gpu_bytes()
                    + wo.gpu_bytes()
                    + indexer_attn_k.gpu_bytes()
                    + indexer_attn_q_b.gpu_bytes()
                    + indexer_proj.gpu_bytes()
                    + wk_b.iter().map(WeightMatrix::gpu_bytes).sum::<u64>()
                    + wv_b.iter().map(WeightMatrix::gpu_bytes).sum::<u64>();
            }
        }
        match &self.ffn {
            Ernie55FfnWeights::Dense { gate, up, down } => {
                total += gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes();
            }
            Ernie55FfnWeights::LatentMoe {
                gate_inp,
                routed_down,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
                ..
            } => {
                total += gate_inp.gpu_bytes()
                    + routed_down.gpu_bytes()
                    + routed_up.gpu_bytes()
                    + shexp_gate.gpu_bytes()
                    + shexp_up.gpu_bytes()
                    + shexp_down.gpu_bytes()
                    + packed_moe_active_bytes(gate_exps, n_experts_used)
                    + packed_moe_active_bytes(up_exps, n_experts_used)
                    + packed_moe_active_bytes(down_exps, n_experts_used);
            }
        }
        total
    }
}

impl Ernie55Weights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        self.hc_head_fn.gpu_bytes()
            + self
                .layers
                .iter()
                .map(|l| l.gpu_bytes(n_experts_used))
                .sum::<u64>()
    }
}

fn packed_moe_active_bytes(p: &PackedMoeProj, n_experts_used: usize) -> u64 {
    let n_exp = p.n_experts().max(1);
    (p.byte_size() / n_exp as u64) * n_experts_used.min(n_exp) as u64
}

/// Build YaRN `custom_freqs` matching `ggml_rope_ext` with `dsv4_rope_attn_factor` (`mscale == 1.0`).
/// Returns `None` when `factor <= 1.0` (standard geometric RoPE).
pub fn ernie55_yarn_freqs(
    rot_dim: usize,
    theta: f32,
    factor: f32,
    orig_ctx: usize,
    beta_fast: f32,
    beta_slow: f32,
) -> Option<Vec<f32>> {
    if factor <= 1.0 || rot_dim < 2 || orig_ctx == 0 {
        return None;
    }
    let half = rot_dim / 2;
    let freq_scale = 1.0f32 / factor;
    let ln_theta = theta.ln();
    let corr_dim = |beta: f32| -> f32 {
        (rot_dim as f32) * ((orig_ctx as f32) / (beta * 2.0 * PI)).ln() / (2.0 * ln_theta)
    };
    let low = corr_dim(beta_fast).floor().max(0.0);
    let high = corr_dim(beta_slow).ceil().min((half as f32) - 1.0);
    let span = (high - low).max(0.001);
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        let ramp = (((i as f32) - low) / span).clamp(0.0, 1.0);
        let eff_scale = freq_scale * ramp + (1.0 - ramp);
        freqs.push(1.0 / eff_scale);
    }
    Some(freqs)
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn ernie55_dual_router_topk_kernel(
    raw_logits: &[f32],
    exp_probs_b: &[f32],
    exp_scale: &[f32],
    top_idx_out: &mut [u32],
    top_w_out: &mut [f32],
    n_experts: u32,
    k_used: u32,
) {
    let t = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let ne = n_experts as usize;
    let k = k_used as usize;
    let row_base = t * 2usize * ne;

    let mut sh_probs = Shared::<[f32]>::new_slice(MAX_ERNIE_EXPERTS);
    let mut e = tid;
    while e < ne {
        let r0 = raw_logits[row_base + e];
        let r1 = raw_logits[row_base + ne + e];
        let p0 = 1.0f32 / (1.0f32 + f32::exp(-r0));
        let p1 = 1.0f32 / (1.0f32 + f32::exp(-r1));
        sh_probs[e] = p0 + p1;
        e += cdim;
    }
    sync_cube();

    if tid == 0usize {
        let mut sel_idx = Array::<u32>::new(MAX_ERNIE_TOP_K);
        let mut sel_p = Array::<f32>::new(MAX_ERNIE_TOP_K);
        let mut w_sum = 0.0f32;
        for s in 0..k {
            let mut best_e = 0usize;
            let mut best_score = f32::new(-1.0e30_f32);
            for cand in 0..ne {
                let mut used = false;
                for prev in 0..s {
                    if (sel_idx[prev] as usize) == cand {
                        used = true;
                    }
                }
                if !used {
                    let score = sh_probs[cand] + exp_probs_b[cand];
                    if score > best_score {
                        best_score = score;
                        best_e = cand;
                    }
                }
            }
            let p = sh_probs[best_e];
            sel_idx[s] = best_e as u32;
            sel_p[s] = p;
            w_sum += p;
        }
        let denom = f32::max(w_sum, 1.0e-20_f32);
        let out_base = t * k;
        for s in 0..k {
            let idx_u = sel_idx[s];
            top_idx_out[out_base + s] = idx_u;
            top_w_out[out_base + s] = (sel_p[s] / denom) * exp_scale[idx_u as usize];
        }
    }
}

fn ernie55_dual_router_topk(
    dev: &UmaDevice,
    raw_logits: &GpuBuffer,
    exp_probs_b: &GpuBuffer,
    exp_scale: &GpuBuffer,
    top_idx_out: &GpuBuffer,
    top_w_out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    k_used: usize,
) {
    assert!(
        n_experts <= MAX_ERNIE_EXPERTS && k_used <= MAX_ERNIE_TOP_K,
        "ernie55_dual_router_topk limit exceeded (E={n_experts}, k={k_used})"
    );
    let cube_dim = (n_experts as u32).min(256).max(dev.profile.plane_dim);
    unsafe {
        ernie55_dual_router_topk_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            raw_logits.as_arg(),
            exp_probs_b.as_arg(),
            exp_scale.as_arg(),
            top_idx_out.as_arg(),
            top_w_out.as_arg(),
            n_experts as u32,
            k_used as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn ernie55_hc_head_collapse_kernel(
    streams: &[f32],
    raw_mix: &[f32],
    hc_scale: &[f32],
    hc_base: &[f32],
    out: &mut [f32],
    hc: u32,
    hidden: u32,
    eps: f32,
) {
    let b = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let h = hidden as usize;
    let hc_u = hc as usize;

    let mut sh_w = Shared::<[f32]>::new_slice(16usize);
    if tid < hc_u {
        let z = raw_mix[b * hc_u + tid] * hc_scale[0] + hc_base[tid];
        sh_w[tid] = 1.0f32 / (1.0f32 + f32::exp(-z)) + eps;
    }
    sync_cube();

    let mut d = tid;
    while d < h {
        let mut acc = 0.0f32;
        for s in 0..hc_u {
            acc += sh_w[s] * streams[(b * hc_u + s) * h + d];
        }
        out[b * h + d] = acc;
        d += cdim;
    }
}

fn ernie55_hc_head_collapse(
    dev: &UmaDevice,
    streams: &GpuBuffer,
    raw_mix: &GpuBuffer,
    hc_scale: &GpuBuffer,
    hc_base: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
    eps: f32,
) {
    assert!(hc <= 16);
    let cube_dim = 256u32.max(dev.profile.plane_dim);
    unsafe {
        ernie55_hc_head_collapse_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            streams.as_arg(),
            raw_mix.as_arg(),
            hc_scale.as_arg(),
            hc_base.as_arg(),
            out.as_arg(),
            hc as u32,
            hidden as u32,
            eps,
        );
    }
    dev.record_launch();
}

fn load_gguf_matrix_sharded(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    axis: Option<u8>,
    rank: usize,
    ws: usize,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<WeightMatrix> {
    if ws <= 1 || axis.is_none() {
        return load_matrix(dev, gguf, name, opts, bytes);
    }
    let ax = axis.unwrap();
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let dt = info.ggml_type.to_dtype()?;
    let raw = gguf.tensor_bytes(name)?;
    let rb = dt.row_bytes(cols)?;
    let mut f32_all = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dubu_core::dequantize_row(
            dt,
            &raw[r * rb..(r + 1) * rb],
            &mut f32_all[r * cols..(r + 1) * cols],
        )?;
    }
    let (sr, sc, sub) = match ax {
        0 => {
            if !rows.is_multiple_of(ws) {
                return Err(ModelError::Unsupported(format!(
                    "{name} rows={rows} not divisible by ws={ws}"
                )));
            }
            let sr = rows / ws;
            let r0 = rank * sr;
            (sr, cols, f32_all[r0 * cols..(r0 + sr) * cols].to_vec())
        }
        1 => {
            if !cols.is_multiple_of(ws) {
                return Err(ModelError::Unsupported(format!(
                    "{name} cols={cols} not divisible by ws={ws}"
                )));
            }
            let sc = cols / ws;
            let c0 = rank * sc;
            let mut sub = Vec::with_capacity(rows * sc);
            for r in 0..rows {
                sub.extend_from_slice(&f32_all[r * cols + c0..r * cols + c0 + sc]);
            }
            (rows, sc, sub)
        }
        _ => unreachable!(),
    };
    let raw_bytes: Vec<u8> = sub.iter().flat_map(|v| v.to_le_bytes()).collect();
    let prep = prepare_raw_slice(
        &format!("{name}.tp{rank}"),
        dubu_gguf::GgmlType::F32,
        sr,
        sc,
        &raw_bytes,
        false,
    )?;
    let wm = upload_matrix(dev, prep);
    *bytes += wm.gpu_bytes();
    Ok(wm)
}

fn load_gguf_sharded_moe(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    shard_axis: u8,
    n_experts: usize,
    rank: usize,
    ws: usize,
    bytes: &mut u64,
) -> Result<PackedMoeProj> {
    if ws <= 1 {
        return load_packed_moe_proj(dev, gguf, name, "", n_experts, bytes);
    }
    let info = gguf.tensor_info(name)?;
    let (slices, rows, cols) = info.shape_3d()?;
    let dt = info.ggml_type.to_dtype()?;
    let rb = dt.row_bytes(cols)?;
    let raw = gguf.tensor_bytes(name)?;
    let exp_bytes = rows * rb;

    let (sr, sc) = if shard_axis == 0 {
        if !rows.is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "{name} expert rows={rows} not divisible by ws={ws}"
            )));
        }
        (rows / ws, cols)
    } else {
        if !cols.is_multiple_of(ws) {
            return Err(ModelError::Unsupported(format!(
                "{name} expert cols={cols} not divisible by ws={ws}"
            )));
        }
        (rows, cols / ws)
    };

    if dt == DType::Q8_0 && sc.is_multiple_of(32) {
        let sub_rb = dt.row_bytes(sc)?;
        let mut cat = Vec::with_capacity(slices * sr * sub_rb);
        for e in 0..slices {
            let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
            if shard_axis == 0 {
                let r0 = rank * sr;
                cat.extend_from_slice(&eraw[r0 * rb..(r0 + sr) * rb]);
            } else {
                let c0_blk = (rank * sc) / 32;
                let sub_blks = sc / 32;
                let blk_b = 34usize;
                for r in 0..rows {
                    let row_raw = &eraw[r * rb..(r + 1) * rb];
                    cat.extend_from_slice(&row_raw[c0_blk * blk_b..(c0_blk + sub_blks) * blk_b]);
                }
            }
        }
        return upload_q8_0_soa_moe(dev, &[(&cat, slices * sr)], slices, sr, sc, bytes);
    }

    let mut f32_sub = Vec::with_capacity(slices * sr * sc);
    let mut row_tmp = vec![0.0f32; cols];
    for e in 0..slices {
        let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
        if shard_axis == 0 {
            let r0 = rank * sr;
            for r in r0..r0 + sr {
                dubu_core::dequantize_row(dt, &eraw[r * rb..(r + 1) * rb], &mut row_tmp)?;
                f32_sub.extend_from_slice(&row_tmp);
            }
        } else {
            let c0 = rank * sc;
            for r in 0..rows {
                dubu_core::dequantize_row(dt, &eraw[r * rb..(r + 1) * rb], &mut row_tmp)?;
                f32_sub.extend_from_slice(&row_tmp[c0..c0 + sc]);
            }
        }
    }
    Ok(super::make_moe_proj_budgeted(
        dev,
        super::HostMoeLayout::F32,
        slices,
        sr,
        sc,
        sr,
        vec![std::borrow::Cow::Owned(
            bytemuck::cast_slice(&f32_sub).to_vec(),
        )],
        bytes,
    ))
}

fn load_ernie55_mhc(
    dev: &UmaDevice,
    gguf: &GgufFile,
    prefix: &str,
    opts: &LoadOptions,
    bytes: &mut u64,
) -> Result<Ernie55MhcWeights> {
    Ok(Ernie55MhcWeights {
        fn_w: load_matrix(dev, gguf, &format!("{prefix}_fn.weight"), opts, bytes)?,
        base: load_vec(dev, gguf, &format!("{prefix}_base.weight"), bytes)?,
        scale: load_vec(dev, gguf, &format!("{prefix}_scale.weight"), bytes)?,
    })
}

fn load_ernie55_mhc_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    prefix: &str,
    bytes: &mut u64,
) -> Result<Ernie55MhcWeights> {
    Ok(Ernie55MhcWeights {
        fn_w: load_shard_matrix(dev, shard, &format!("{prefix}_fn.weight"), bytes)?,
        base: load_shard_vec(dev, shard, &format!("{prefix}_base.weight"), bytes)?,
        scale: load_shard_vec(dev, shard, &format!("{prefix}_scale.weight"), bytes)?,
    })
}

pub fn load_ernie55_weights_dist(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Ernie55Weights> {
    let e55 = &cfg.frontier.ernie55;
    let is_tp = dist.is_some_and(DistContext::is_tp);
    let rank = if is_tp {
        dist.map_or(0, DistContext::rank)
    } else {
        0
    };
    let ws = if is_tp {
        dist.map_or(1, DistContext::world_size)
    } else {
        1
    };
    let is_pp = dist.is_some_and(DistContext::is_pp);
    let layer_range = if is_pp {
        dist.map_or(0..cfg.n_layers, |d| d.layer_range.clone())
    } else {
        0..cfg.n_layers
    };

    let hc_head_fn = load_matrix(dev, gguf, "output_hc_fn.weight", opts, bytes)?;
    let hc_head_base = load_vec(dev, gguf, "output_hc_base.weight", bytes)?;
    let hc_head_scale = load_vec(dev, gguf, "output_hc_scale.weight", bytes)?;

    let yarn_freqs = ernie55_yarn_freqs(
        cfg.frontier.rope_dim,
        e55.compress_rope_theta,
        e55.yarn_factor,
        e55.yarn_orig_ctx,
        e55.yarn_beta_fast,
        e55.yarn_beta_slow,
    )
    .map(|f| {
        let b = dev.create_f32(&f);
        *bytes += b.byte_len() as u64;
        b
    });

    let local_heads = cfg.n_heads / ws;
    let head_off = rank * local_heads;
    let local_o_groups = e55.o_groups / ws;
    let group_off = rank * local_o_groups;

    let mut layers = Vec::with_capacity(layer_range.len());
    for l in layer_range {
        let pfx = format!("blk.{l}");
        let attn_norm = load_vec(dev, gguf, &format!("{pfx}.attn_norm.weight"), bytes)?;
        let sinks_all = read_f32_vector(gguf, &format!("{pfx}.attn_sinks.weight"))?;
        let sinks_buf = dev.create_f32(&sinks_all[head_off..head_off + local_heads]);
        *bytes += sinks_buf.byte_len() as u64;

        let vha_info = gguf.tensor_info(&format!("{pfx}.attn_vha.weight"))?;
        let (vha_rows, vha_cols) = vha_info.matrix_shape()?;
        assert_eq!(vha_rows, cfg.n_heads);
        assert_eq!(vha_cols, cfg.n_heads);
        let vha_all = read_f32_vector(gguf, &format!("{pfx}.attn_vha.weight"))?;
        let vha_sub = if ws > 1 {
            let mut sub = Vec::with_capacity(vha_rows * local_heads);
            for r in 0..vha_rows {
                sub.extend_from_slice(
                    &vha_all[r * vha_cols + head_off..r * vha_cols + head_off + local_heads],
                );
            }
            sub
        } else {
            vha_all
        };
        let attn_vha = dev.create_f32(&vha_sub);
        *bytes += attn_vha.byte_len() as u64;

        let wq_a = load_matrix(dev, gguf, &format!("{pfx}.attn_q_a.weight"), opts, bytes)?;
        let attn_q_a_norm = load_vec(dev, gguf, &format!("{pfx}.attn_q_a_norm.weight"), bytes)?;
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

        let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
        let attn = if ratio != 0 {
            let wkv = load_matrix(dev, gguf, &format!("{pfx}.attn_kv.weight"), opts, bytes)?;
            let kv_norm_name = if gguf
                .tensors
                .contains_key(&format!("{pfx}.attn_kv_a_norm.weight"))
            {
                format!("{pfx}.attn_kv_a_norm.weight")
            } else {
                format!("{pfx}.attn_kv_norm.weight")
            };
            let attn_kv_norm = load_vec(dev, gguf, &kv_norm_name, bytes)?;
            let mut wo_a = load_3d_matrix_slices(
                dev,
                gguf,
                &format!("{pfx}.attn_output_a.weight"),
                opts,
                bytes,
            )?;
            if ws > 1 {
                wo_a = wo_a
                    .into_iter()
                    .skip(group_off)
                    .take(local_o_groups)
                    .collect();
            }
            let wo_b = load_gguf_matrix_sharded(
                dev,
                gguf,
                &format!("{pfx}.attn_output_b.weight"),
                Some(1),
                rank,
                ws,
                opts,
                bytes,
            )?;
            let comp_wkv = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.attn_compressor_kv.weight"),
                opts,
                bytes,
            )?;
            let comp_wgate = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.attn_compressor_gate.weight"),
                opts,
                bytes,
            )?;
            let comp_ape = load_vec(
                dev,
                gguf,
                &format!("{pfx}.attn_compressor_ape.weight"),
                bytes,
            )?;
            let comp_norm = load_vec(
                dev,
                gguf,
                &format!("{pfx}.attn_compressor_norm.weight"),
                bytes,
            )?;
            Ernie55AttnWeights::Hca {
                wkv,
                attn_kv_norm,
                wo_a,
                wo_b,
                comp_wkv,
                comp_wgate,
                comp_ape,
                comp_norm,
                ratio,
            }
        } else {
            let wkv_a_mqa = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.attn_kv_a_mqa.weight"),
                opts,
                bytes,
            )?;
            let attn_kv_a_norm =
                load_vec(dev, gguf, &format!("{pfx}.attn_kv_a_norm.weight"), bytes)?;
            let mut wk_b =
                load_3d_matrix_slices(dev, gguf, &format!("{pfx}.attn_k_b.weight"), opts, bytes)?;
            let mut wv_b =
                load_3d_matrix_slices(dev, gguf, &format!("{pfx}.attn_v_b.weight"), opts, bytes)?;
            if ws > 1 {
                wk_b = wk_b.into_iter().skip(head_off).take(local_heads).collect();
                wv_b = wv_b.into_iter().skip(head_off).take(local_heads).collect();
            }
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
            let indexer_attn_k = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.attn_k.weight"),
                opts,
                bytes,
            )?;
            let indexer_k_norm =
                load_vec(dev, gguf, &format!("{pfx}.indexer.k_norm.weight"), bytes)?;
            let indexer_k_norm_b =
                load_vec(dev, gguf, &format!("{pfx}.indexer.k_norm.bias"), bytes)?;
            let indexer_attn_q_b = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.attn_q_b.weight"),
                opts,
                bytes,
            )?;
            let indexer_proj = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.indexer.proj.weight"),
                opts,
                bytes,
            )?;
            Ernie55AttnWeights::Mla {
                wkv_a_mqa,
                attn_kv_a_norm,
                wk_b,
                wv_b,
                wo,
                indexer_attn_k,
                indexer_k_norm,
                indexer_k_norm_b,
                indexer_attn_q_b,
                indexer_proj,
            }
        };

        let attn_mhc = load_ernie55_mhc(dev, gguf, &format!("{pfx}.hc_attn"), opts, bytes)?;
        let ffn_norm = load_vec(dev, gguf, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let ffn_mhc = load_ernie55_mhc(dev, gguf, &format!("{pfx}.hc_ffn"), opts, bytes)?;

        let ffn = if l < cfg.frontier.n_layer_dense_lead || cfg.n_experts == 0 {
            Ernie55FfnWeights::Dense {
                gate: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_gate.weight"),
                    Some(0),
                    rank,
                    ws,
                    opts,
                    bytes,
                )?,
                up: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_up.weight"),
                    Some(0),
                    rank,
                    ws,
                    opts,
                    bytes,
                )?,
                down: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("{pfx}.ffn_down.weight"),
                    Some(1),
                    rank,
                    ws,
                    opts,
                    bytes,
                )?,
            }
        } else {
            let gate_inp = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_gate_inp.weight"),
                opts,
                bytes,
            )?;
            let exp_probs_b = load_vec(dev, gguf, &format!("{pfx}.exp_probs_b.bias"), bytes)?;
            let exp_scale = load_vec(dev, gguf, &format!("{pfx}.exp_scale.weight"), bytes)?;
            let routed_down = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_routed_down.weight"),
                opts,
                bytes,
            )?;
            let routed_norm = load_vec(dev, gguf, &format!("{pfx}.ffn_routed_norm.weight"), bytes)?;
            let routed_up = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_routed_up.weight"),
                opts,
                bytes,
            )?;
            let gate_exps = load_gguf_sharded_moe(
                dev,
                gguf,
                &format!("{pfx}.ffn_gate_exps.weight"),
                0,
                cfg.n_experts,
                rank,
                ws,
                bytes,
            )?;
            let up_exps = load_gguf_sharded_moe(
                dev,
                gguf,
                &format!("{pfx}.ffn_up_exps.weight"),
                0,
                cfg.n_experts,
                rank,
                ws,
                bytes,
            )?;
            let down_exps = load_gguf_sharded_moe(
                dev,
                gguf,
                &format!("{pfx}.ffn_down_exps.weight"),
                1,
                cfg.n_experts,
                rank,
                ws,
                bytes,
            )?;
            let shexp_gate = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_gate_shexp.weight"),
                opts,
                bytes,
            )?;
            let shexp_up = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_up_shexp.weight"),
                opts,
                bytes,
            )?;
            let shexp_down = load_matrix(
                dev,
                gguf,
                &format!("{pfx}.ffn_down_shexp.weight"),
                opts,
                bytes,
            )?;
            Ernie55FfnWeights::LatentMoe {
                gate_inp,
                exp_probs_b,
                exp_scale,
                routed_down,
                routed_norm,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
            }
        };

        layers.push(Ernie55LayerWeights {
            global_layer_idx: l,
            attn_norm,
            attn_sinks: sinks_buf,
            attn_vha,
            wq_a,
            attn_q_a_norm,
            wq_b,
            wqkv_gate,
            attn,
            attn_mhc,
            ffn_norm,
            ffn_mhc,
            ffn,
        });
    }

    Ok(Ernie55Weights {
        hc_head_fn,
        hc_head_base,
        hc_head_scale,
        yarn_freqs,
        layers,
    })
}

pub fn load_ernie55_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    cfg: &ModelConfig,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Ernie55Weights> {
    let e55 = &cfg.frontier.ernie55;
    let is_tp = dist.is_some_and(DistContext::is_tp);
    let ws = if is_tp {
        dist.map_or(1, DistContext::world_size)
    } else {
        1
    };
    let local_heads = cfg.n_heads / ws;
    let local_o_groups = e55.o_groups / ws;

    let hc_head_fn = load_shard_matrix(dev, shard, "output_hc_fn.weight", bytes)?;
    let hc_head_base = load_shard_vec(dev, shard, "output_hc_base.weight", bytes)?;
    let hc_head_scale = load_shard_vec(dev, shard, "output_hc_scale.weight", bytes)?;

    let yarn_freqs = ernie55_yarn_freqs(
        cfg.frontier.rope_dim,
        e55.compress_rope_theta,
        e55.yarn_factor,
        e55.yarn_orig_ctx,
        e55.yarn_beta_fast,
        e55.yarn_beta_slow,
    )
    .map(|f| {
        let b = dev.create_f32(&f);
        *bytes += b.byte_len() as u64;
        b
    });

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let attn_norm = load_shard_vec(dev, shard, &format!("{pfx}.attn_norm.weight"), bytes)?;
        let attn_sinks = load_shard_vec(dev, shard, &format!("{pfx}.attn_sinks.weight"), bytes)?;
        let attn_vha = load_shard_vec(dev, shard, &format!("{pfx}.attn_vha.weight"), bytes)?;
        let wq_a = load_shard_matrix(dev, shard, &format!("{pfx}.attn_q_a.weight"), bytes)?;
        let attn_q_a_norm =
            load_shard_vec(dev, shard, &format!("{pfx}.attn_q_a_norm.weight"), bytes)?;
        let wq_b = load_shard_matrix(dev, shard, &format!("{pfx}.attn_q_b.weight"), bytes)?;
        let wqkv_gate = load_shard_matrix(dev, shard, &format!("{pfx}.attn_gate.weight"), bytes)?;

        let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
        let attn = if ratio != 0 {
            let wkv = load_shard_matrix(dev, shard, &format!("{pfx}.attn_kv.weight"), bytes)?;
            let kv_norm_name = if shard.has_tensor(&format!("{pfx}.attn_kv_a_norm.weight")) {
                format!("{pfx}.attn_kv_a_norm.weight")
            } else {
                format!("{pfx}.attn_kv_norm.weight")
            };
            let attn_kv_norm = load_shard_vec(dev, shard, &kv_norm_name, bytes)?;
            let mut wo_a = Vec::with_capacity(local_o_groups);
            for g in 0..local_o_groups {
                wo_a.push(load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.attn_output_a.{g}.weight"),
                    bytes,
                )?);
            }
            let wo_b =
                load_shard_matrix(dev, shard, &format!("{pfx}.attn_output_b.weight"), bytes)?;
            let comp_wkv = load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.attn_compressor_kv.weight"),
                bytes,
            )?;
            let comp_wgate = load_shard_matrix(
                dev,
                shard,
                &format!("{pfx}.attn_compressor_gate.weight"),
                bytes,
            )?;
            let comp_ape = load_shard_vec(
                dev,
                shard,
                &format!("{pfx}.attn_compressor_ape.weight"),
                bytes,
            )?;
            let comp_norm = load_shard_vec(
                dev,
                shard,
                &format!("{pfx}.attn_compressor_norm.weight"),
                bytes,
            )?;
            Ernie55AttnWeights::Hca {
                wkv,
                attn_kv_norm,
                wo_a,
                wo_b,
                comp_wkv,
                comp_wgate,
                comp_ape,
                comp_norm,
                ratio,
            }
        } else {
            let wkv_a_mqa =
                load_shard_matrix(dev, shard, &format!("{pfx}.attn_kv_a_mqa.weight"), bytes)?;
            let attn_kv_a_norm =
                load_shard_vec(dev, shard, &format!("{pfx}.attn_kv_a_norm.weight"), bytes)?;
            let mut wk_b = Vec::with_capacity(local_heads);
            let mut wv_b = Vec::with_capacity(local_heads);
            for h_idx in 0..local_heads {
                wk_b.push(load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.attn_k_b.{h_idx}.weight"),
                    bytes,
                )?);
                wv_b.push(load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.attn_v_b.{h_idx}.weight"),
                    bytes,
                )?);
            }
            let wo = load_shard_matrix(dev, shard, &format!("{pfx}.attn_output.weight"), bytes)?;
            let indexer_attn_k =
                load_shard_matrix(dev, shard, &format!("{pfx}.indexer.attn_k.weight"), bytes)?;
            let indexer_k_norm =
                load_shard_vec(dev, shard, &format!("{pfx}.indexer.k_norm.weight"), bytes)?;
            let indexer_k_norm_b =
                load_shard_vec(dev, shard, &format!("{pfx}.indexer.k_norm.bias"), bytes)?;
            let indexer_attn_q_b =
                load_shard_matrix(dev, shard, &format!("{pfx}.indexer.attn_q_b.weight"), bytes)?;
            let indexer_proj =
                load_shard_matrix(dev, shard, &format!("{pfx}.indexer.proj.weight"), bytes)?;
            Ernie55AttnWeights::Mla {
                wkv_a_mqa,
                attn_kv_a_norm,
                wk_b,
                wv_b,
                wo,
                indexer_attn_k,
                indexer_k_norm,
                indexer_k_norm_b,
                indexer_attn_q_b,
                indexer_proj,
            }
        };

        let attn_mhc = load_ernie55_mhc_shard(dev, shard, &format!("{pfx}.hc_attn"), bytes)?;
        let ffn_norm = load_shard_vec(dev, shard, &format!("{pfx}.ffn_norm.weight"), bytes)?;
        let ffn_mhc = load_ernie55_mhc_shard(dev, shard, &format!("{pfx}.hc_ffn"), bytes)?;

        let ffn = if l < cfg.frontier.n_layer_dense_lead || cfg.n_experts == 0 {
            Ernie55FfnWeights::Dense {
                gate: load_shard_matrix(dev, shard, &format!("{pfx}.ffn_gate.weight"), bytes)?,
                up: load_shard_matrix(dev, shard, &format!("{pfx}.ffn_up.weight"), bytes)?,
                down: load_shard_matrix(dev, shard, &format!("{pfx}.ffn_down.weight"), bytes)?,
            }
        } else {
            Ernie55FfnWeights::LatentMoe {
                gate_inp: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_gate_inp.weight"),
                    bytes,
                )?,
                exp_probs_b: load_shard_vec(dev, shard, &format!("{pfx}.exp_probs_b.bias"), bytes)?,
                exp_scale: load_shard_vec(dev, shard, &format!("{pfx}.exp_scale.weight"), bytes)?,
                routed_down: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_routed_down.weight"),
                    bytes,
                )?,
                routed_norm: load_shard_vec(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_routed_norm.weight"),
                    bytes,
                )?,
                routed_up: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_routed_up.weight"),
                    bytes,
                )?,
                gate_exps: load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_gate_exps.weight"),
                    bytes,
                )?,
                up_exps: load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_up_exps.weight"),
                    bytes,
                )?,
                down_exps: load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_down_exps.weight"),
                    bytes,
                )?,
                shexp_gate: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_gate_shexp.weight"),
                    bytes,
                )?,
                shexp_up: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_up_shexp.weight"),
                    bytes,
                )?,
                shexp_down: load_shard_matrix(
                    dev,
                    shard,
                    &format!("{pfx}.ffn_down_shexp.weight"),
                    bytes,
                )?,
            }
        };

        layers.push(Ernie55LayerWeights {
            global_layer_idx: l,
            attn_norm,
            attn_sinks,
            attn_vha,
            wq_a,
            attn_q_a_norm,
            wq_b,
            wqkv_gate,
            attn,
            attn_mhc,
            ffn_norm,
            ffn_mhc,
            ffn,
        });
    }

    Ok(Ernie55Weights {
        hc_head_fn,
        hc_head_base,
        hc_head_scale,
        yarn_freqs,
        layers,
    })
}

fn ernie55_allreduce_f32_inplace(
    dev: &UmaDevice,
    tp_dist: Option<&DistContext>,
    buf: &GpuBuffer,
    tx_buf: &mut GpuBuffer,
    rx_buf: &mut GpuBuffer,
    tx_host: &mut Vec<u8>,
    len: usize,
) -> Result<()> {
    let Some(d) = tp_dist else {
        return Ok(());
    };
    if len == 0 {
        return Ok(());
    }
    if d.world_size() >= 2
        && d.comm.wire_dtype() == dubu_dist::WireDType::Bf16
        && len.is_multiple_of(2)
    {
        let needed_u32 = len.div_ceil(2);
        if tx_buf.len < needed_u32 {
            *tx_buf = dev.empty_u32(needed_u32.next_power_of_two());
            *rx_buf = dev.empty_u32(needed_u32.next_power_of_two());
        }
        uma_quant_kernels::pack_f32_to_bf16_u32(dev, buf, tx_buf, len);
        let n_bytes = len * 2;
        dev.read_bytes_into(tx_buf, n_bytes, tx_host)?;
        let mut received = false;
        match d
            .comm
            .exchange_all_peers_bf16_sum_in_place(&tx_host[..n_bytes], &mut |rmr| {
                dev.write_bytes(rx_buf, rmr);
                received = true;
            }) {
            Ok(()) if received => {
                uma_quant_kernels::add_f32_with_bf16_u32(dev, buf, rx_buf, buf, len);
                return Ok(());
            }
            Ok(()) => {}
            Err(dubu_dist::DistError::Unsupported(_)) => {}
            Err(e) => return Err(ModelError::Unsupported(e.to_string())),
        }
    }
    let mut host = dev.read_f32(buf)?;
    d.comm
        .all_reduce_sum_f32(&mut host[..len])
        .map_err(|e| ModelError::Unsupported(e.to_string()))?;
    dev.write_bytes(buf, f32_as_bytes(&host[..len]));
    Ok(())
}

fn f32_as_bytes(xs: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(xs.as_ptr().cast::<u8>(), std::mem::size_of_val(xs)) }
}

fn ernie55_apply_vha_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    x_local: &GpuBuffer,
    attn_vha_col_slice: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    out_local: &GpuBuffer,
    batch: usize,
    local_heads: usize,
    head_dim: usize,
    tp_dist: Option<&DistContext>,
) -> Result<()> {
    let nh = cfg.n_heads;
    if let Some(d) = tp_dist {
        let full_needed = batch * nh * head_dim;
        let full_fallback;
        let full_buf = if scratch.q.len >= full_needed {
            &scratch.q
        } else {
            full_fallback = dev.empty_f32(full_needed);
            &full_fallback
        };
        attention::vha_head_mix(
            dev,
            x_local,
            attn_vha_col_slice,
            full_buf,
            batch,
            nh,
            local_heads,
            head_dim,
        );
        ernie55_allreduce_f32_inplace(
            dev,
            Some(d),
            full_buf,
            &mut scratch.mm_comm_bf16_tx,
            &mut scratch.mm_comm_bf16_rx,
            &mut scratch.mm_comm_bf16_tx_host,
            full_needed,
        )?;
        let h_off = d.rank() * local_heads;
        extract_strided_cols(
            dev,
            full_buf,
            out_local,
            batch,
            nh * head_dim,
            h_off * head_dim,
            local_heads * head_dim,
        );
    } else {
        attention::vha_head_mix(
            dev,
            x_local,
            attn_vha_col_slice,
            out_local,
            batch,
            nh,
            local_heads,
            head_dim,
        );
    }
    Ok(())
}

fn ernie55_packed_moe_situ(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    gate: &PackedMoeProj,
    up: &PackedMoeProj,
    down: &PackedMoeProj,
    batch: usize,
    in_dim: usize,
    d_ff_local: usize,
    scratch: &mut ExecutionScratch,
) -> Result<()> {
    let e55 = &cfg.frontier.ernie55;
    let k = cfg.n_experts_used;
    if batch >= 2 {
        scratch.ensure_mm_moe_slot_out(dev, batch * k * in_dim);
    }
    if scratch.mm_normed_fwht.len < batch * in_dim {
        scratch.mm_normed_fwht = dev.empty_f32((batch * in_dim).next_power_of_two());
    }
    let ffn_in = &scratch.hy4_latent_in;
    let out_buf = &scratch.hy4_latent_out;
    let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
        crate::arch::materialize_active_moe_trio(
            dev,
            gate,
            up,
            down,
            &scratch.q4_moe_top_idx,
            batch * k,
        )?;
    let gate = &*gate_staged;
    let up = &*up_staged;
    let down = &*down_staged;
    let s1_top_idx = &*s1_top_idx;
    let s2_top_idx = &*s2_top_idx;
    if same_idx
        && let (
            PackedMoeProj::F32 { buf: g_f32, .. },
            PackedMoeProj::F32 { buf: u_f32, .. },
            PackedMoeProj::F32 { buf: d_f32, .. },
        ) = (gate, up, down)
    {
        moe::moe_forward_f32_packed_act(
            dev,
            g_f32,
            u_f32,
            d_f32,
            ffn_in,
            s1_top_idx,
            &scratch.q4_moe_top_w,
            &scratch.q4_moe_act,
            None,
            out_buf,
            batch,
            in_dim,
            d_ff_local,
            k,
            e55.situ_beta,
            e55.situ_linear_beta,
            2,
        );
        return Ok(());
    }
    if batch == 1
        && super::packed_moe_supports_b1_blocksum(dev, gate, up, down)
        && in_dim.is_multiple_of(32)
        && d_ff_local.is_multiple_of(32)
        && ffn_in.len.is_multiple_of(4)
        && scratch.x_q8_qs.len >= (in_dim / 4).next_multiple_of(4)
        && scratch.x_q8_scales.len >= in_dim / 32
        && scratch.x_q8_sums.len >= in_dim / 32
    {
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            ffn_in,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            in_dim,
        );
        if super::try_moe_forward_v3_b1_blocksum(
            dev,
            gate,
            up,
            down,
            &scratch.x_q8_qs,
            &scratch.x_q8_scales,
            &scratch.x_q8_sums,
            &scratch.q4_moe_top_idx,
            &scratch.q4_moe_top_w,
            None,
            None,
            out_buf,
            scratch,
            in_dim,
            d_ff_local,
            k,
            e55.situ_beta,
            e55.situ_linear_beta,
            2,
        ) {
            return Ok(());
        }
    }

    let stage1_needs_fwht = gate.expects_fwht_input() || up.expects_fwht_input();
    if stage1_needs_fwht {
        uma_quant_kernels::fwht_rows_block32(dev, ffn_in, &scratch.mm_normed_fwht, batch * in_dim);
    }
    let down_needs_fwht = down.expects_fwht_input();
    let n_slots = batch * k;
    let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
    let tiles_opt = if scratch.mm_moe_tile_meta.len >= max_tiles * 34 {
        Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count))
    } else {
        None
    };
    let mut stage1_built_tiles = false;

    match (gate, up) {
        (
            PackedMoeProj::UProg24 {
                plane_hi: g_hi,
                plane_lo: g_lo,
                scales: g_sc,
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
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                in_dim,
                d_ff_local,
                k,
                e55.situ_beta,
                e55.situ_linear_beta,
                2,
                false,
            );
            stage1_built_tiles = tiles_opt.is_some();
        }
        (
            PackedMoeProj::U3Tmac64 {
                bitplanes: g_bp,
                scales: g_sc,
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
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                in_dim,
                d_ff_local,
                k,
                e55.situ_beta,
                e55.situ_linear_beta,
                2,
            );
            stage1_built_tiles = tiles_opt.is_some();
        }
        (
            PackedMoeProj::U2Tmac {
                bitplanes: g_bp,
                scales: g_sc,
                ..
            },
            PackedMoeProj::U2Tmac {
                bitplanes: u_bp,
                scales: u_sc,
                ..
            },
        ) => {
            moe::moe_stage1_u2_tmac_act_ex(
                dev,
                g_bp,
                g_sc,
                u_bp,
                u_sc,
                &scratch.mm_normed_fwht,
                s1_top_idx,
                tiles_opt,
                &scratch.q4_moe_act,
                if down_needs_fwht {
                    Some(&scratch.q4_moe_act_rot)
                } else {
                    None
                },
                batch,
                in_dim,
                d_ff_local,
                k,
                e55.situ_beta,
                e55.situ_linear_beta,
                2,
            );
            stage1_built_tiles = tiles_opt.is_some()
                && moe::moe_wmma_tile16_eligible(
                    dev,
                    batch,
                    in_dim,
                    d_ff_local,
                    k,
                    scratch.mm_normed_fwht.len,
                );
        }
        (
            PackedMoeProj::Q8_0SoA {
                qs: g_qs,
                scales: g_sc,
                qs_row_stride_u32: g_qrs,
                scales_per_row_u32: g_spr,
                ..
            },
            PackedMoeProj::Q8_0SoA {
                qs: u_qs,
                scales: u_sc,
                ..
            },
        ) => {
            moe::moe_stage1_q8_0_soa_f32_situ(
                dev,
                g_qs,
                g_sc,
                u_qs,
                u_sc,
                ffn_in,
                s1_top_idx,
                &scratch.q4_moe_act,
                batch,
                in_dim,
                d_ff_local,
                k,
                *g_qrs,
                *g_spr,
                e55.situ_beta,
                e55.situ_linear_beta,
            );
            if down_needs_fwht {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
                );
            }
        }
        (
            PackedMoeProj::U3Sliced {
                plane_b2: g_b2,
                plane_b1: g_b1,
                scales: g_sc,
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
                &scratch.q4_moe_act,
                batch,
                in_dim,
                d_ff_local,
                k,
                e55.situ_beta,
                e55.situ_linear_beta,
                2,
            );
            if down_needs_fwht {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
                );
            }
        }
        (
            PackedMoeProj::U2I8 {
                plane_b2: g_b2,
                scales: g_sc,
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
                &scratch.q4_moe_act,
                batch,
                in_dim,
                d_ff_local,
                k,
                e55.situ_beta,
                e55.situ_linear_beta,
                2,
            );
            if down_needs_fwht {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.q4_moe_act,
                    &scratch.q4_moe_act_rot,
                    batch * k * d_ff_local,
                );
            }
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported Ernie55 PackedMoeProj gate/up combination".to_owned(),
            ));
        }
    }

    let slot_opt = if batch >= 2 {
        Some(&scratch.mm_moe_slot_out)
    } else {
        None
    };
    let s2_act = if down_needs_fwht {
        &scratch.q4_moe_act_rot
    } else {
        &scratch.q4_moe_act
    };
    match down {
        PackedMoeProj::UProg24 {
            plane_hi: d_hi,
            plane_lo: d_lo,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_uprog24_ex(
                dev,
                d_hi,
                d_lo,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                slot_opt,
                tiles_opt,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                false,
            );
        }
        PackedMoeProj::U3Tmac64 {
            bitplanes: d_bp,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u3_tmac_64_ex(
                dev,
                d_bp,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                slot_opt,
                tiles_opt,
                stage1_built_tiles,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
            );
        }
        PackedMoeProj::U2Tmac {
            bitplanes: d_bp,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u2_tmac_ex(
                dev,
                d_bp,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                slot_opt,
                tiles_opt,
                stage1_built_tiles,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
            );
        }
        PackedMoeProj::Q8_0SoA {
            qs: d_qs,
            scales: d_sc,
            qs_row_stride_u32: d_qrs,
            scales_per_row_u32: d_spr,
            ..
        } => {
            moe::moe_stage2_q8_0_soa_f32(
                dev,
                d_qs,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
                *d_qrs,
                *d_spr,
            );
        }
        PackedMoeProj::U3Sliced {
            plane_b2: d_b2,
            plane_b1: d_b1,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u3_sliced(
                dev,
                d_b2,
                d_b1,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
            );
        }
        PackedMoeProj::U2I8 {
            plane_b2: d_b2,
            scales: d_sc,
            ..
        } => {
            moe::moe_stage2_u2_i8(
                dev,
                d_b2,
                d_sc,
                s2_act,
                s2_top_idx,
                &scratch.q4_moe_top_w,
                None,
                out_buf,
                batch,
                in_dim,
                d_ff_local,
                k,
            );
        }
        _ => {
            return Err(ModelError::Unsupported(
                "unsupported Ernie55 PackedMoeProj down projection".to_owned(),
            ));
        }
    }
    Ok(())
}

pub fn gpu_forward_ernie55(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Ernie55Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    gpu_forward_ernie55_into_scratch_dist(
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
    )?;
    Ok(dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_ernie55_into_scratch_dist(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Ernie55Weights,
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
    gpu_forward_ernie55_into_scratch_dist_npu(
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
pub(crate) fn gpu_forward_ernie55_into_scratch_dist_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Ernie55Weights,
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
    gpu_forward_ernie55_core(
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
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_forward_ernie55_scoped_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Ernie55Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    ctrl: &mut ScopedRunControl,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_ernie55_core(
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
        Some(ctrl),
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_ernie55_core(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &Ernie55Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    mut scoped: Option<&mut ScopedRunControl>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    let batch = tokens.len();
    assert!(batch > 0 && batch <= scratch.max_batch);
    let npu_prefill = npu.filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch());
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let e55 = &cfg.frontier.ernie55;
    let h = cfg.hidden_size;
    let hc = e55.hc_mult.max(1);
    let hc_dim = hc * h;
    let eps = cfg.rms_norm_eps;
    let rot_dim = cfg.frontier.rope_dim;
    let tp_dist = dist.filter(|d| d.is_tp());
    let ws = tp_dist.map_or(1, DistContext::world_size);
    let local_heads = cfg.n_heads / ws;
    let local_o_groups = e55.o_groups / ws;
    let block_size = kv.config.block_size;
    let kv_q8 = kv.config.effective_layer_kv_dtype(0) == dubu_kv::KvDType::Q8_0;
    let row_stride_u32 = kv.config.row_stride_u32();
    let max_len = (kv.config.block_size * kv.config.max_blocks).max(start_pos + batch + 1);
    let launches_start = dev.launch_count();
    let t_total = Instant::now();

    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    if run_embed {
        let t0 = Instant::now();
        if let Some(d) = tp_dist.filter(|d| d.vocab_sharded) {
            let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
            token_embd.embed_gather_sharded(
                dev,
                &tok_buf,
                &scratch.hy4_cur,
                batch,
                d.vocab_offset,
                d.local_vocab,
            );
            ernie55_allreduce_f32_inplace(
                dev,
                Some(d),
                &scratch.hy4_cur,
                &mut scratch.mm_comm_bf16_tx,
                &mut scratch.mm_comm_bf16_rx,
                &mut scratch.mm_comm_bf16_tx_host,
                batch * h,
            )?;
        } else {
            token_embd.embed_gather_tokens(dev, tokens, &scratch.hy4_cur);
        }
        hyperconn::hc_expand_init(dev, &scratch.hy4_cur, &scratch.residual, batch, hc, h);
        if let Some(sc) = scoped.as_mut() {
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.embed_ms = t0.elapsed().as_secs_f64() * 1e3;
            }
            sc.profile.active_bytes += token_embd.gpu_bytes();
        }
    }

    let hc_comb_attn = dev.empty_f32(batch * hc * hc);
    let hc_comb_ffn = dev.empty_f32(batch * hc * hc);
    let qr_norm = dev.empty_f32(batch * e55.q_lora_rank);
    let mla_kv_c_raw = dev.empty_f32(batch * e55.kv_lora_rank.max(1));
    let mla_kv_c_norm = dev.empty_f32(batch * e55.kv_lora_rank.max(1));
    let mla_k_pe = dev.empty_f32(batch * rot_dim.max(1));
    let h_nope_in = dev.empty_f32(batch * e55.mla_qk_head_dim.saturating_sub(rot_dim).max(1));
    let h_abs_out = dev.empty_f32(batch * e55.kv_lora_rank.max(1));
    let q_pe_single = dev.empty_f32(batch * rot_dim.max(1));
    let h_lat_in = dev.empty_f32(batch * e55.kv_lora_rank.max(1));
    let h_v_out = dev.empty_f32(batch * e55.mla_v_head_dim.max(1));

    for layer in &weights.layers {
        let l = layer.global_layer_idx;
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(l)
        {
            continue;
        }
        let layer_t0 = Instant::now();
        let l0 = dev.launch_count();

        // 1. Attention mHC Pre (additive-eps weightless RMSNorm!)
        norm::rms_norm_no_weight_additive_eps(
            dev,
            &scratch.residual,
            &scratch.normed,
            batch,
            hc_dim,
            eps,
        );
        layer.attn_mhc.fn_w.linear(
            dev,
            &scratch.normed,
            &scratch.hy4_hc_mixes,
            &scratch.partial_scratch,
            batch,
        );
        hyperconn::dsv41_mhc_split_sinkhorn(
            dev,
            &scratch.hy4_hc_mixes,
            &layer.attn_mhc.scale,
            &layer.attn_mhc.base,
            &scratch.hy4_hc_pre,
            &scratch.hy4_hc_post,
            &hc_comb_attn,
            batch,
            hc,
            e55.hc_eps,
            e55.hc_sinkhorn_iters,
        );
        hyperconn::dsv41_mhc_pre(
            dev,
            &scratch.residual,
            &scratch.hy4_hc_pre,
            &scratch.hy4_cur,
            batch,
            hc,
            h,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            &layer.attn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );

        // 2. Shared Q-LoRA
        layer.wq_a.linear(
            dev,
            &scratch.normed,
            &scratch.hy4_q_a,
            &scratch.partial_scratch,
            batch,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_q_a,
            &layer.attn_q_a_norm,
            &qr_norm,
            batch,
            e55.q_lora_rank,
            eps,
        );

        match &layer.attn {
            Ernie55AttnWeights::Hca {
                wkv,
                attn_kv_norm,
                wo_a,
                wo_b,
                comp_wkv,
                comp_wgate,
                comp_ape,
                comp_norm,
                ratio,
            } => {
                let hd = e55.hca_head_dim;
                let rope_off = hd - rot_dim;
                let hca_rcfg = rope::RopeConfig {
                    rot_dim,
                    rope_offset: rope_off,
                    theta: e55.compress_rope_theta,
                    neox: false,
                    inverse: false,
                    custom_freqs: weights.yarn_freqs.as_ref(),
                    v_rms_norm: false,
                    tie_k_v: true,
                    write_kv: true,
                };
                // Q: wq_b @ qr -> per-head weightless RMSNorm -> offset YaRN RoPE
                layer.wq_b.linear(
                    dev,
                    &qr_norm,
                    &scratch.attn_out,
                    &scratch.partial_scratch,
                    batch,
                );
                norm::rms_norm_no_weight(
                    dev,
                    &scratch.attn_out,
                    &scratch.q,
                    batch * local_heads,
                    hd,
                    eps,
                );
                rope::rope_apply_inplace(
                    dev,
                    &scratch.q,
                    start_pos,
                    batch,
                    local_heads,
                    hd,
                    hca_rcfg,
                );

                // K/V tied: rms_norm(wkv @ normed, attn_kv_norm) -> offset YaRN RoPE -> paged K cache
                wkv.linear(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    batch,
                );
                norm::rms_norm(dev, &scratch.v, attn_kv_norm, &scratch.k, batch, hd, eps);
                rope::rope_apply_inplace(dev, &scratch.k, start_pos, batch, 1, hd, hca_rcfg);
                rope::kv_write_tied_only(
                    dev,
                    &scratch.k,
                    &seq.gpu_table,
                    &kv.k_layers[l],
                    start_pos,
                    batch,
                    1,
                    hd,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                );

                // HCA compression staging + completed blocks
                let st_kv = seq
                    .comp_staging_kv
                    .entry(l)
                    .or_insert_with(|| dev.zeros_f32(max_len * hd))
                    .clone();
                let st_gates = seq
                    .comp_staging_gates
                    .entry(l)
                    .or_insert_with(|| dev.zeros_f32(max_len * hd))
                    .clone();
                let comp_kv_cache = seq
                    .comp_kv_cache
                    .entry(l)
                    .or_insert_with(|| dev.zeros_f32(max_len.div_ceil(*ratio).max(1) * hd))
                    .clone();
                comp_wkv.linear(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    batch,
                );
                comp_wgate.linear(
                    dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    batch,
                );
                indexer::hca_add_ape_rows(dev, &scratch.k, comp_ape, start_pos, batch, *ratio, hd);
                copy_slice(dev, &scratch.v, &st_kv, 0, start_pos * hd, batch * hd);
                copy_slice(dev, &scratch.k, &st_gates, 0, start_pos * hd, batch * hd);

                let total_len = start_pos + batch;
                let n_comp = total_len / *ratio;
                let done = *seq.comp_blocks_done.get(&l).unwrap_or(&0);
                if n_comp > done {
                    let new_cnt = n_comp - done;
                    let max_comp = max_len.div_ceil(*ratio).max(1);
                    let raw_comp_buf = dev.empty_f32(max_comp * hd);
                    indexer::hca_compress_blocks_elemwise(
                        dev,
                        &st_kv,
                        &st_gates,
                        &raw_comp_buf,
                        done,
                        new_cnt,
                        *ratio,
                        hd,
                    );
                    let new_slice = dev.empty_f32(new_cnt * hd);
                    copy_slice(dev, &raw_comp_buf, &new_slice, done * hd, 0, new_cnt * hd);
                    let new_norm = dev.empty_f32(new_cnt * hd);
                    norm::rms_norm(dev, &new_slice, comp_norm, &new_norm, new_cnt, hd, eps);
                    rope::rope_apply_inplace_strided(
                        dev,
                        &new_norm,
                        done * *ratio,
                        *ratio,
                        new_cnt,
                        1,
                        hd,
                        hca_rcfg,
                    );
                    copy_slice(dev, &new_norm, &comp_kv_cache, 0, done * hd, new_cnt * hd);
                    seq.comp_blocks_done.insert(l, n_comp);
                }

                // Visible compressed blocks per query token: n_vis = (pos_q + 1) / ratio
                let max_sel_comp = n_comp.max(1);
                let mut sel_ids = vec![0u32; batch * max_sel_comp];
                let mut sel_cnts = vec![0u32; batch];
                for t in 0..batch {
                    let vis = (start_pos + t + 1) / *ratio;
                    sel_cnts[t] = vis as u32;
                    for c in 0..vis {
                        sel_ids[t * max_sel_comp + c] = c as u32;
                    }
                }
                let g_sel_ids = dev.create_u32(&sel_ids);
                let g_sel_cnts = dev.create_u32(&sel_cnts);

                // HCA attention (raw SWA window + visible compressed KV)
                attention::csa2_flash_attention(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[l],
                    &comp_kv_cache,
                    &g_sel_ids,
                    &g_sel_cnts,
                    &scratch.attn_out,
                    start_pos,
                    batch,
                    local_heads,
                    hd,
                    block_size,
                    row_stride_u32,
                    max_sel_comp,
                    kv_q8,
                    attention::AttnConfig {
                        scale: 1.0 / (hd as f32).sqrt(),
                        window_size: cfg.frontier.sliding_window,
                        sinks: Some(&layer.attn_sinks),
                    },
                );

                // Inverse offset YaRN RoPE (derope)
                let derope_cfg = rope::RopeConfig {
                    inverse: true,
                    ..hca_rcfg
                };
                rope::rope_apply_inplace(
                    dev,
                    &scratch.attn_out,
                    start_pos,
                    batch,
                    local_heads,
                    hd,
                    derope_cfg,
                );

                // VHA head mix across all heads (scratch.q is free after flash_attention)
                let vha_in = scratch.attn_out.clone();
                let vha_out = scratch.hy4_q_abs.clone();
                ernie55_apply_vha_dist(
                    dev,
                    cfg,
                    &vha_in,
                    &layer.attn_vha,
                    scratch,
                    &vha_out,
                    batch,
                    local_heads,
                    hd,
                    tp_dist,
                )?;

                // Grouped wo_a projections
                let heads_per_group = cfg.n_heads / e55.o_groups;
                let group_in = heads_per_group * hd;
                let group_out = e55.o_lora_rank;
                let total_oa = local_o_groups * group_out;
                let g_in_buf = dev.empty_f32(batch * group_in);
                let g_out_buf = dev.empty_f32(batch * group_out);
                for (g, wo_a_g) in wo_a.iter().enumerate().take(local_o_groups) {
                    extract_strided_cols(
                        dev,
                        &scratch.hy4_q_abs,
                        &g_in_buf,
                        batch,
                        local_heads * hd,
                        g * group_in,
                        group_in,
                    );
                    wo_a_g.linear(dev, &g_in_buf, &g_out_buf, &scratch.partial_scratch, batch);
                    scatter_strided_cols(
                        dev,
                        &g_out_buf,
                        &scratch.gate,
                        batch,
                        total_oa,
                        g * group_out,
                        group_out,
                    );
                }

                // Output gate + wo_b + AllReduce
                layer.wqkv_gate.linear(
                    dev,
                    &qr_norm,
                    &scratch.hy4_q_gate,
                    &scratch.partial_scratch,
                    batch,
                );
                activation::sigmoid_mul(
                    dev,
                    &scratch.gate,
                    &scratch.hy4_q_gate,
                    &scratch.up,
                    batch * total_oa,
                );
                wo_b.linear(
                    dev,
                    &scratch.up,
                    &scratch.hy4_block_out,
                    &scratch.partial_scratch,
                    batch,
                );
                ernie55_allreduce_f32_inplace(
                    dev,
                    tp_dist,
                    &scratch.hy4_block_out,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    batch * h,
                )?;
            }
            Ernie55AttnWeights::Mla {
                wkv_a_mqa,
                attn_kv_a_norm,
                wk_b,
                wv_b,
                wo,
                indexer_attn_k,
                indexer_k_norm,
                indexer_k_norm_b,
                indexer_attn_q_b,
                indexer_proj,
            } => {
                let kv_lora = e55.kv_lora_rank;
                let qk_nope = e55.mla_qk_head_dim - rot_dim;
                let qk_head = e55.mla_qk_head_dim;
                let v_mla = e55.mla_v_head_dim;
                let abs_dim = kv_lora + rot_dim;

                let mla_rcfg = rope::RopeConfig {
                    rot_dim,
                    rope_offset: 0,
                    theta: cfg.rope_theta,
                    neox: false,
                    inverse: false,
                    custom_freqs: None,
                    v_rms_norm: false,
                    tie_k_v: true,
                    write_kv: true,
                };
                let idx_rcfg = rope::RopeConfig {
                    rot_dim,
                    rope_offset: 0,
                    theta: cfg.rope_theta,
                    neox: true,
                    inverse: false,
                    custom_freqs: None,
                    v_rms_norm: false,
                    tie_k_v: true,
                    write_kv: false,
                };

                // Q: split [qk_nope | q_pe]
                layer
                    .wq_b
                    .linear(dev, &qr_norm, &scratch.q, &scratch.partial_scratch, batch);
                for (h_i, wk_b_h) in wk_b.iter().enumerate().take(local_heads) {
                    extract_strided_cols(
                        dev,
                        &scratch.q,
                        &h_nope_in,
                        batch,
                        local_heads * qk_head,
                        h_i * qk_head,
                        qk_nope,
                    );
                    wk_b_h.linear(dev, &h_nope_in, &h_abs_out, &scratch.partial_scratch, batch);
                    scatter_strided_cols(
                        dev,
                        &h_abs_out,
                        &scratch.hy4_q_abs,
                        batch,
                        local_heads * abs_dim,
                        h_i * abs_dim,
                        kv_lora,
                    );
                    extract_strided_cols(
                        dev,
                        &scratch.q,
                        &q_pe_single,
                        batch,
                        local_heads * qk_head,
                        h_i * qk_head + qk_nope,
                        rot_dim,
                    );
                    scatter_strided_cols(
                        dev,
                        &q_pe_single,
                        &scratch.hy4_q_pe,
                        batch,
                        local_heads * rot_dim,
                        h_i * rot_dim,
                        rot_dim,
                    );
                }
                rope::rope_apply_inplace(
                    dev,
                    &scratch.hy4_q_pe,
                    start_pos,
                    batch,
                    local_heads,
                    rot_dim,
                    mla_rcfg,
                );
                for h_i in 0..local_heads {
                    extract_strided_cols(
                        dev,
                        &scratch.hy4_q_pe,
                        &q_pe_single,
                        batch,
                        local_heads * rot_dim,
                        h_i * rot_dim,
                        rot_dim,
                    );
                    scatter_strided_cols(
                        dev,
                        &q_pe_single,
                        &scratch.hy4_q_abs,
                        batch,
                        local_heads * abs_dim,
                        h_i * abs_dim + kv_lora,
                        rot_dim,
                    );
                }

                // KV: [kv_lora | k_pe]
                wkv_a_mqa.linear(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    batch,
                );
                extract_strided_cols(dev, &scratch.v, &mla_kv_c_raw, batch, abs_dim, 0, kv_lora);
                norm::rms_norm(
                    dev,
                    &mla_kv_c_raw,
                    attn_kv_a_norm,
                    &mla_kv_c_norm,
                    batch,
                    kv_lora,
                    eps,
                );
                extract_strided_cols(dev, &scratch.v, &mla_k_pe, batch, abs_dim, kv_lora, rot_dim);
                rope::rope_apply_inplace(dev, &mla_k_pe, start_pos, batch, 1, rot_dim, mla_rcfg);
                scatter_strided_cols(dev, &mla_kv_c_norm, &scratch.k, batch, abs_dim, 0, kv_lora);
                scatter_strided_cols(dev, &mla_k_pe, &scratch.k, batch, abs_dim, kv_lora, rot_dim);
                rope::kv_write_tied_only(
                    dev,
                    &scratch.k,
                    &seq.gpu_table,
                    &kv.k_layers[l],
                    start_pos,
                    batch,
                    1,
                    abs_dim,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                );

                // Indexer K: LayerNorm(weight, bias) + NEOX RoPE, append into seq.indexer_k_raw[l]
                let idx_dim = e55.indexer_head_dim;
                let idx_nh = e55.indexer_n_heads;
                indexer_attn_k.linear(
                    dev,
                    &scratch.normed,
                    &scratch.hy4_idx_iv,
                    &scratch.partial_scratch,
                    batch,
                );
                norm::layer_norm(
                    dev,
                    &scratch.hy4_idx_iv,
                    indexer_k_norm,
                    Some(indexer_k_norm_b),
                    &scratch.hy4_idx_k,
                    batch,
                    idx_dim,
                    e55.indexer_k_norm_eps,
                );
                rope::rope_apply_inplace(
                    dev,
                    &scratch.hy4_idx_k,
                    start_pos,
                    batch,
                    1,
                    idx_dim,
                    idx_rcfg,
                );
                let ik_cache = seq
                    .indexer_k_raw
                    .entry(l)
                    .or_insert_with(|| dev.zeros_f32(max_len * idx_dim))
                    .clone();
                copy_slice(
                    dev,
                    &scratch.hy4_idx_k,
                    &ik_cache,
                    0,
                    start_pos * idx_dim,
                    batch * idx_dim,
                );

                // Dense FlashMLA up to topk + swa; sparse DSA top-k beyond
                let total_kv = start_pos + batch;
                let kq_scale = 1.0 / (qk_head as f32).sqrt();
                let topk_thresh = e55.indexer_top_k + cfg.frontier.sliding_window;
                if total_kv <= topk_thresh {
                    attention::flash_attention_mla_absorbed(
                        dev,
                        &scratch.hy4_q_abs,
                        &seq.gpu_table,
                        &kv.k_layers[l],
                        &scratch.attn_out,
                        Some(&scratch.attn_split_out),
                        start_pos,
                        batch,
                        local_heads,
                        abs_dim,
                        kv_lora,
                        block_size,
                        row_stride_u32,
                        kv_q8,
                        attention::AttnConfig {
                            scale: kq_scale,
                            window_size: 0,
                            sinks: Some(&layer.attn_sinks),
                        },
                    );
                } else {
                    indexer_attn_q_b.linear(
                        dev,
                        &qr_norm,
                        &scratch.hy4_idx_q,
                        &scratch.partial_scratch,
                        batch,
                    );
                    rope::rope_apply_inplace(
                        dev,
                        &scratch.hy4_idx_q,
                        start_pos,
                        batch,
                        idx_nh,
                        idx_dim,
                        idx_rcfg,
                    );

                    indexer_proj.linear(
                        dev,
                        &scratch.normed,
                        &scratch.hy4_idx_w,
                        &scratch.partial_scratch,
                        batch,
                    );
                    activation::scale_inplace(
                        dev,
                        &scratch.hy4_idx_w,
                        batch * idx_nh,
                        1.0 / ((idx_nh * idx_dim) as f32).sqrt(),
                    );

                    if scratch.hy4_idx_scores.len < batch * total_kv {
                        scratch.hy4_idx_scores =
                            dev.empty_f32((batch * total_kv).next_power_of_two());
                    }
                    indexer::ernie_dsa_lightning_score(
                        dev,
                        &scratch.hy4_idx_q,
                        &ik_cache,
                        &scratch.hy4_idx_w,
                        &scratch.hy4_idx_scores,
                        batch,
                        start_pos,
                        idx_nh,
                        idx_dim,
                        total_kv,
                        cfg.frontier.sliding_window,
                    );
                    let k_sel = topk_thresh.min(total_kv);
                    if scratch.hy4_idx_sel_pos.len < batch * k_sel {
                        scratch.hy4_idx_sel_pos =
                            dev.empty_u32((batch * k_sel).next_power_of_two());
                    }
                    if scratch.hy4_idx_sel_cnt.len < batch {
                        scratch.hy4_idx_sel_cnt = dev.empty_u32(batch.next_power_of_two());
                    }
                    indexer::msa_topk_blocks_gpu_ex(
                        dev,
                        &scratch.hy4_idx_scores,
                        &scratch.hy4_idx_sel_pos,
                        None,
                        batch,
                        1,
                        total_kv,
                        k_sel,
                    );
                    let cnts: Vec<u32> = (0..batch)
                        .map(|t| ((start_pos + t + 1).min(k_sel)) as u32)
                        .collect();
                    dev.write_u32(&scratch.hy4_idx_sel_cnt, &cnts);
                    attention::sparse_flash_attention_mla_absorbed(
                        dev,
                        &scratch.hy4_q_abs,
                        &seq.gpu_table,
                        &kv.k_layers[l],
                        &scratch.hy4_idx_sel_pos,
                        &scratch.hy4_idx_sel_cnt,
                        &scratch.attn_out,
                        Some(&scratch.attn_split_out),
                        batch,
                        local_heads,
                        abs_dim,
                        kv_lora,
                        block_size,
                        row_stride_u32,
                        k_sel,
                        kv_q8,
                        attention::AttnConfig {
                            scale: kq_scale,
                            window_size: 0,
                            sinks: Some(&layer.attn_sinks),
                        },
                    );
                }

                // Expand wv_b: [batch, local_heads, kv_lora] -> [batch, local_heads, v_mla]
                for (h_i, wv_b_h) in wv_b.iter().enumerate().take(local_heads) {
                    extract_strided_cols(
                        dev,
                        &scratch.attn_out,
                        &h_lat_in,
                        batch,
                        local_heads * kv_lora,
                        h_i * kv_lora,
                        kv_lora,
                    );
                    wv_b_h.linear(dev, &h_lat_in, &h_v_out, &scratch.partial_scratch, batch);
                    scatter_strided_cols(
                        dev,
                        &h_v_out,
                        &scratch.hy4_q_abs,
                        batch,
                        local_heads * v_mla,
                        h_i * v_mla,
                        v_mla,
                    );
                }

                // VHA head mix (scratch.q is free now; reuse scratch.attn_out for output)
                let vha_in = scratch.hy4_q_abs.clone();
                let vha_out = scratch.attn_out.clone();
                ernie55_apply_vha_dist(
                    dev,
                    cfg,
                    &vha_in,
                    &layer.attn_vha,
                    scratch,
                    &vha_out,
                    batch,
                    local_heads,
                    v_mla,
                    tp_dist,
                )?;

                // Sigmoid gate + wo + AllReduce
                let gate_rows = local_heads * v_mla;
                layer.wqkv_gate.linear(
                    dev,
                    &qr_norm,
                    &scratch.hy4_q_gate,
                    &scratch.partial_scratch,
                    batch,
                );
                activation::sigmoid_mul(
                    dev,
                    &scratch.attn_out,
                    &scratch.hy4_q_gate,
                    &scratch.gate,
                    batch * gate_rows,
                );
                wo.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &scratch.gate,
                    &scratch.hy4_block_out,
                    &scratch.partial_scratch,
                    batch,
                );
                ernie55_allreduce_f32_inplace(
                    dev,
                    tp_dist,
                    &scratch.hy4_block_out,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    batch * h,
                )?;
            }
        }

        // 3. Attention mHC Post
        hyperconn::dsv41_mhc_post(
            dev,
            &scratch.hy4_block_out,
            &scratch.residual,
            &scratch.hy4_hc_post,
            &hc_comb_attn,
            &scratch.x,
            batch,
            hc,
            h,
        );
        copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, batch * hc_dim);

        // 4. FFN mHC Pre (additive-eps weightless RMSNorm)
        norm::rms_norm_no_weight_additive_eps(
            dev,
            &scratch.residual,
            &scratch.normed,
            batch,
            hc_dim,
            eps,
        );
        layer.ffn_mhc.fn_w.linear(
            dev,
            &scratch.normed,
            &scratch.hy4_hc_mixes,
            &scratch.partial_scratch,
            batch,
        );
        hyperconn::dsv41_mhc_split_sinkhorn(
            dev,
            &scratch.hy4_hc_mixes,
            &layer.ffn_mhc.scale,
            &layer.ffn_mhc.base,
            &scratch.hy4_hc_pre,
            &scratch.hy4_hc_post,
            &hc_comb_ffn,
            batch,
            hc,
            e55.hc_eps,
            e55.hc_sinkhorn_iters,
        );
        hyperconn::dsv41_mhc_pre(
            dev,
            &scratch.residual,
            &scratch.hy4_hc_pre,
            &scratch.hy4_cur,
            batch,
            hc,
            h,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            &layer.ffn_norm,
            &scratch.normed,
            batch,
            h,
            eps,
        );

        // 5. Dense SiTU (L0) or Latent SiTU MoE (L1..)
        match &layer.ffn {
            Ernie55FfnWeights::Dense { gate, up, down } => {
                let local_inter = gate.rows();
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
                activation::fused_situ(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * local_inter,
                    e55.situ_beta,
                    e55.situ_linear_beta,
                );
                down.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &scratch.gate,
                    &scratch.hy4_block_out,
                    &scratch.partial_scratch,
                    batch,
                );
                ernie55_allreduce_f32_inplace(
                    dev,
                    tp_dist,
                    &scratch.hy4_block_out,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    batch * h,
                )?;
            }
            Ernie55FfnWeights::LatentMoe {
                gate_inp,
                exp_probs_b,
                exp_scale,
                routed_down,
                routed_norm,
                routed_up,
                gate_exps,
                up_exps,
                down_exps,
                shexp_gate,
                shexp_up,
                shexp_down,
            } => {
                let router_needed = batch * 2 * cfg.n_experts;
                if scratch.moe_router_logits.len < router_needed {
                    scratch.moe_router_logits = dev.empty_f32(router_needed.next_power_of_two());
                }
                gate_inp.linear(
                    dev,
                    &scratch.normed,
                    &scratch.moe_router_logits,
                    &scratch.partial_scratch,
                    batch,
                );
                ernie55_dual_router_topk(
                    dev,
                    &scratch.moe_router_logits,
                    exp_probs_b,
                    exp_scale,
                    &scratch.q4_moe_top_idx,
                    &scratch.q4_moe_top_w,
                    batch,
                    cfg.n_experts,
                    cfg.n_experts_used,
                );

                let lat_dim = e55.expert_latent_size;
                let d_ff_local = gate_exps.rows_per_expert();
                let act_needed = batch * cfg.n_experts_used * d_ff_local;
                if scratch.q4_moe_act.len < act_needed {
                    scratch.q4_moe_act = dev.empty_f32(act_needed.next_power_of_two());
                    scratch.q4_moe_act_rot = dev.empty_f32(act_needed.next_power_of_two());
                }
                routed_down.linear(
                    dev,
                    &scratch.normed,
                    &scratch.hy4_latent_in,
                    &scratch.partial_scratch,
                    batch,
                );
                ernie55_packed_moe_situ(
                    dev, cfg, gate_exps, up_exps, down_exps, batch, lat_dim, d_ff_local, scratch,
                )?;
                ernie55_allreduce_f32_inplace(
                    dev,
                    tp_dist,
                    &scratch.hy4_latent_out,
                    &mut scratch.mm_comm_bf16_tx,
                    &mut scratch.mm_comm_bf16_rx,
                    &mut scratch.mm_comm_bf16_tx_host,
                    batch * lat_dim,
                )?;
                norm::rms_norm(
                    dev,
                    &scratch.hy4_latent_out,
                    routed_norm,
                    &scratch.hy4_latent_in,
                    batch,
                    lat_dim,
                    eps,
                );
                routed_up.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &scratch.hy4_latent_in,
                    &scratch.hy4_block_out,
                    &scratch.partial_scratch,
                    batch,
                );

                // Replicated shared expert SiTU
                let sh_inter = shexp_gate.rows();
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
                activation::fused_situ(
                    dev,
                    &scratch.gate,
                    &scratch.up,
                    &scratch.gate,
                    batch * sh_inter,
                    e55.situ_beta,
                    e55.situ_linear_beta,
                );
                shexp_down.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &scratch.gate,
                    &scratch.hy4_shexp_out,
                    &scratch.partial_scratch,
                    batch,
                );
                add_inplace(
                    dev,
                    &scratch.hy4_block_out,
                    &scratch.hy4_shexp_out,
                    batch * h,
                );
            }
        }

        // 6. FFN mHC Post
        hyperconn::dsv41_mhc_post(
            dev,
            &scratch.hy4_block_out,
            &scratch.residual,
            &scratch.hy4_hc_post,
            &hc_comb_ffn,
            &scratch.x,
            batch,
            hc,
            h,
        );
        copy_slice(dev, &scratch.x, &scratch.residual, 0, 0, batch * hc_dim);

        if batch > 1 && l % 4 == 3 {
            let _ = dev.sync();
        }

        if let Some(sc) = scoped.as_mut() {
            let ab = layer.gpu_bytes(cfg.n_experts_used);
            sc.profile.active_bytes += ab;
            if sc.opts.sync_profile {
                let _ = dev.sync();
                sc.profile.layers.push(LayerOpBreakdown {
                    layer_idx: l,
                    layer_kind: match &layer.attn {
                        Ernie55AttnWeights::Hca { .. } => "ernie55-hca".to_owned(),
                        Ernie55AttnWeights::Mla { .. } => "ernie55-mla-dsa".to_owned(),
                    },
                    total_ms: layer_t0.elapsed().as_secs_f64() * 1e3,
                    active_bytes: ab,
                    kernel_launches: dev.launch_count().saturating_sub(l0),
                    ..Default::default()
                });
            }
        }
    }

    seq.seq_len = start_pos + batch;

    // 7. Final mHC Head + Output Norm + LM Head + MultiMax
    let run_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    if run_head {
        let last_off = (batch - 1) * hc_dim;
        let last_streams = dev.empty_f32(hc_dim);
        copy_slice(dev, &scratch.residual, &last_streams, last_off, 0, hc_dim);
        // Standard weightless RMSNorm for final hc_head (`deepseek4.cpp:493`, NOT additive eps!)
        let flat_norm = dev.empty_f32(hc_dim);
        norm::rms_norm_no_weight(dev, &last_streams, &flat_norm, 1, hc_dim, eps);
        let head_mix = dev.empty_f32(hc);
        weights
            .hc_head_fn
            .linear(dev, &flat_norm, &head_mix, &scratch.partial_scratch, 1);
        ernie55_hc_head_collapse(
            dev,
            &last_streams,
            &head_mix,
            &weights.hc_head_scale,
            &weights.hc_head_base,
            &scratch.hy4_cur,
            1,
            hc,
            h,
            e55.hc_eps,
        );
        norm::rms_norm(
            dev,
            &scratch.hy4_cur,
            output_norm,
            &scratch.normed,
            1,
            h,
            eps,
        );
        let out_rows = output_head.rows();
        output_head.linear(
            dev,
            &scratch.normed,
            &scratch.logits,
            &scratch.partial_scratch,
            1,
        );
        let ranges = [
            e55.multimax[0],
            e55.multimax[1],
            e55.multimax[2],
            e55.multimax[3],
        ];
        let ts = [
            e55.multimax[4],
            e55.multimax[5],
            e55.multimax[6],
            e55.multimax[7],
        ];
        activation::logit_multimax_inplace(dev, &scratch.logits, 1, out_rows, out_rows, ranges, ts);
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += output_head.gpu_bytes();
        }
    }

    if let Some(sc) = scoped {
        if sc.opts.sync_profile {
            let _ = dev.sync();
        }
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launches_start);
    }
    Ok(())
}

// ============================================================================
// CPU Reference Implementation (for strict parity tests)
// ============================================================================

pub struct Ernie55CpuMhc {
    pub fn_w: (usize, usize, Vec<f32>),
    pub base: Vec<f32>,
    pub scale: Vec<f32>,
}

pub enum Ernie55CpuAttn {
    Hca {
        wkv: (usize, usize, Vec<f32>),
        attn_kv_norm: Vec<f32>,
        wo_a: Vec<(usize, usize, Vec<f32>)>,
        wo_b: (usize, usize, Vec<f32>),
        comp_wkv: (usize, usize, Vec<f32>),
        comp_wgate: (usize, usize, Vec<f32>),
        comp_ape: Vec<f32>,
        comp_norm: Vec<f32>,
        ratio: usize,
    },
    Mla {
        wkv_a_mqa: (usize, usize, Vec<f32>),
        attn_kv_a_norm: Vec<f32>,
        wk_b: Vec<(usize, usize, Vec<f32>)>,
        wv_b: Vec<(usize, usize, Vec<f32>)>,
        wo: (usize, usize, Vec<f32>),
        indexer_attn_k: (usize, usize, Vec<f32>),
        indexer_k_norm: Vec<f32>,
        indexer_k_norm_b: Vec<f32>,
        indexer_attn_q_b: (usize, usize, Vec<f32>),
        indexer_proj: (usize, usize, Vec<f32>),
    },
}

#[allow(clippy::large_enum_variant)]
pub enum Ernie55CpuFfn {
    Dense {
        gate: (usize, usize, Vec<f32>),
        up: (usize, usize, Vec<f32>),
        down: (usize, usize, Vec<f32>),
    },
    LatentMoe {
        gate_inp: (usize, usize, Vec<f32>),
        exp_probs_b: Vec<f32>,
        exp_scale: Vec<f32>,
        routed_down: (usize, usize, Vec<f32>),
        routed_norm: Vec<f32>,
        routed_up: (usize, usize, Vec<f32>),
        gate_exps: Vec<(usize, usize, Vec<f32>)>,
        up_exps: Vec<(usize, usize, Vec<f32>)>,
        down_exps: Vec<(usize, usize, Vec<f32>)>,
        shexp_gate: (usize, usize, Vec<f32>),
        shexp_up: (usize, usize, Vec<f32>),
        shexp_down: (usize, usize, Vec<f32>),
    },
}

pub struct Ernie55CpuLayer {
    pub attn_norm: Vec<f32>,
    pub attn_sinks: Vec<f32>,
    pub attn_vha: Vec<f32>,
    pub wq_a: (usize, usize, Vec<f32>),
    pub attn_q_a_norm: Vec<f32>,
    pub wq_b: (usize, usize, Vec<f32>),
    pub wqkv_gate: (usize, usize, Vec<f32>),
    pub attn: Ernie55CpuAttn,
    pub attn_mhc: Ernie55CpuMhc,
    pub ffn_norm: Vec<f32>,
    pub ffn_mhc: Ernie55CpuMhc,
    pub ffn: Ernie55CpuFfn,
}

pub struct Ernie55CpuWeights {
    pub token_embd: (usize, usize, Vec<f32>),
    pub output_norm: Vec<f32>,
    pub output: (usize, usize, Vec<f32>),
    pub hc_head_fn: (usize, usize, Vec<f32>),
    pub hc_head_base: Vec<f32>,
    pub hc_head_scale: Vec<f32>,
    pub layers: Vec<Ernie55CpuLayer>,
}

fn cpu_load_mat_shape(gguf: &GgufFile, name: &str) -> Result<(usize, usize, Vec<f32>)> {
    let (rows, cols) = gguf.tensor_info(name)?.matrix_shape()?;
    let data = cpu_load_matrix(gguf, name)?;
    Ok((rows, cols, data))
}

fn cpu_load_3d_shape(gguf: &GgufFile, name: &str) -> Result<Vec<(usize, usize, Vec<f32>)>> {
    let (_, rows, cols) = gguf.tensor_info(name)?.shape_3d()?;
    let slices = cpu_load_3d_slices(gguf, name)?;
    Ok(slices.into_iter().map(|s| (rows, cols, s)).collect())
}

fn cpu_mm(w: &(usize, usize, Vec<f32>), inp: &[f32]) -> Vec<f32> {
    cpu_matmul(inp, &w.2, 1, w.0, w.1)
}

fn cpu_situ_act(gate: &[f32], up: &[f32], beta: f32, lin_beta: f32) -> Vec<f32> {
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| {
            let act = beta * (g / beta).tanh() * cpu_sigmoid(g);
            let uu = if lin_beta > 0.0 {
                lin_beta * (u / lin_beta).tanh()
            } else {
                u
            };
            act * uu
        })
        .collect()
}

fn cpu_load_3d_exps(gguf: &GgufFile, name: &str) -> Result<Vec<(usize, usize, Vec<f32>)>> {
    let info = gguf.tensor_info(name)?;
    let (slices, rows, cols) = info.shape_3d()?;
    let dt = info.ggml_type.to_dtype()?;
    let mut out = Vec::with_capacity(slices);
    for s in 0..slices {
        let raw = gguf.tensor_3d_slice_bytes(name, s)?;
        out.push((rows, cols, cpu_dequant_slice(dt, raw, rows, cols)?));
    }
    Ok(out)
}

pub fn cpu_load_ernie55_weights(gguf: &GgufFile, cfg: &ModelConfig) -> Result<Ernie55CpuWeights> {
    let e55 = &cfg.frontier.ernie55;
    let token_embd = cpu_load_mat_shape(gguf, "token_embd.weight")?;
    let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
    let output = cpu_load_mat_shape(gguf, "output.weight")?;
    let hc_head_fn = cpu_load_mat_shape(gguf, "output_hc_fn.weight")?;
    let hc_head_base = read_f32_vector(gguf, "output_hc_base.weight")?;
    let hc_head_scale = read_f32_vector(gguf, "output_hc_scale.weight")?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for l in 0..cfg.n_layers {
        let pfx = format!("blk.{l}");
        let attn_mhc = Ernie55CpuMhc {
            fn_w: cpu_load_mat_shape(gguf, &format!("{pfx}.hc_attn_fn.weight"))?,
            base: read_f32_vector(gguf, &format!("{pfx}.hc_attn_base.weight"))?,
            scale: read_f32_vector(gguf, &format!("{pfx}.hc_attn_scale.weight"))?,
        };
        let ffn_mhc = Ernie55CpuMhc {
            fn_w: cpu_load_mat_shape(gguf, &format!("{pfx}.hc_ffn_fn.weight"))?,
            base: read_f32_vector(gguf, &format!("{pfx}.hc_ffn_base.weight"))?,
            scale: read_f32_vector(gguf, &format!("{pfx}.hc_ffn_scale.weight"))?,
        };
        let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
        let attn = if ratio != 0 {
            let kv_norm_name = if gguf
                .tensors
                .contains_key(&format!("{pfx}.attn_kv_a_norm.weight"))
            {
                format!("{pfx}.attn_kv_a_norm.weight")
            } else {
                format!("{pfx}.attn_kv_norm.weight")
            };
            Ernie55CpuAttn::Hca {
                wkv: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_kv.weight"))?,
                attn_kv_norm: read_f32_vector(gguf, &kv_norm_name)?,
                wo_a: cpu_load_3d_shape(gguf, &format!("{pfx}.attn_output_a.weight"))?,
                wo_b: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_output_b.weight"))?,
                comp_wkv: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_compressor_kv.weight"))?,
                comp_wgate: cpu_load_mat_shape(
                    gguf,
                    &format!("{pfx}.attn_compressor_gate.weight"),
                )?,
                comp_ape: read_f32_vector(gguf, &format!("{pfx}.attn_compressor_ape.weight"))?,
                comp_norm: read_f32_vector(gguf, &format!("{pfx}.attn_compressor_norm.weight"))?,
                ratio,
            }
        } else {
            Ernie55CpuAttn::Mla {
                wkv_a_mqa: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_kv_a_mqa.weight"))?,
                attn_kv_a_norm: read_f32_vector(gguf, &format!("{pfx}.attn_kv_a_norm.weight"))?,
                wk_b: cpu_load_3d_shape(gguf, &format!("{pfx}.attn_k_b.weight"))?,
                wv_b: cpu_load_3d_shape(gguf, &format!("{pfx}.attn_v_b.weight"))?,
                wo: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_output.weight"))?,
                indexer_attn_k: cpu_load_mat_shape(gguf, &format!("{pfx}.indexer.attn_k.weight"))?,
                indexer_k_norm: read_f32_vector(gguf, &format!("{pfx}.indexer.k_norm.weight"))?,
                indexer_k_norm_b: read_f32_vector(gguf, &format!("{pfx}.indexer.k_norm.bias"))?,
                indexer_attn_q_b: cpu_load_mat_shape(
                    gguf,
                    &format!("{pfx}.indexer.attn_q_b.weight"),
                )?,
                indexer_proj: cpu_load_mat_shape(gguf, &format!("{pfx}.indexer.proj.weight"))?,
            }
        };
        let ffn = if l < cfg.frontier.n_layer_dense_lead || cfg.n_experts == 0 {
            Ernie55CpuFfn::Dense {
                gate: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_gate.weight"))?,
                up: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_up.weight"))?,
                down: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_down.weight"))?,
            }
        } else {
            Ernie55CpuFfn::LatentMoe {
                gate_inp: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_gate_inp.weight"))?,
                exp_probs_b: read_f32_vector(gguf, &format!("{pfx}.exp_probs_b.bias"))?,
                exp_scale: read_f32_vector(gguf, &format!("{pfx}.exp_scale.weight"))?,
                routed_down: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_routed_down.weight"))?,
                routed_norm: read_f32_vector(gguf, &format!("{pfx}.ffn_routed_norm.weight"))?,
                routed_up: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_routed_up.weight"))?,
                gate_exps: cpu_load_3d_exps(gguf, &format!("{pfx}.ffn_gate_exps.weight"))?,
                up_exps: cpu_load_3d_exps(gguf, &format!("{pfx}.ffn_up_exps.weight"))?,
                down_exps: cpu_load_3d_exps(gguf, &format!("{pfx}.ffn_down_exps.weight"))?,
                shexp_gate: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_gate_shexp.weight"))?,
                shexp_up: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_up_shexp.weight"))?,
                shexp_down: cpu_load_mat_shape(gguf, &format!("{pfx}.ffn_down_shexp.weight"))?,
            }
        };
        layers.push(Ernie55CpuLayer {
            attn_norm: read_f32_vector(gguf, &format!("{pfx}.attn_norm.weight"))?,
            attn_sinks: read_f32_vector(gguf, &format!("{pfx}.attn_sinks.weight"))?,
            attn_vha: read_f32_vector(gguf, &format!("{pfx}.attn_vha.weight"))?,
            wq_a: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_q_a.weight"))?,
            attn_q_a_norm: read_f32_vector(gguf, &format!("{pfx}.attn_q_a_norm.weight"))?,
            wq_b: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_q_b.weight"))?,
            wqkv_gate: cpu_load_mat_shape(gguf, &format!("{pfx}.attn_gate.weight"))?,
            attn,
            attn_mhc,
            ffn_norm: read_f32_vector(gguf, &format!("{pfx}.ffn_norm.weight"))?,
            ffn_mhc,
            ffn,
        });
    }
    Ok(Ernie55CpuWeights {
        token_embd,
        output_norm,
        output,
        hc_head_fn,
        hc_head_base,
        hc_head_scale,
        layers,
    })
}

fn cpu_rms_norm_no_weight_add_eps(x: &[f32], eps: f32) -> Vec<f32> {
    let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let denom = ms.sqrt() + eps;
    x.iter().map(|v| v / denom).collect()
}

fn cpu_layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (var + eps).sqrt();
    (0..x.len())
        .map(|i| (x[i] - mean) * inv_std * w[i] + b[i])
        .collect()
}

fn cpu_mhc_split_ernie(
    mhc: &Ernie55CpuMhc,
    streams: &[f32],
    hc: usize,
    hc_eps: f32,
    sinkhorn_iters: usize,
    rms_eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let norm = cpu_rms_norm_no_weight_add_eps(streams, rms_eps);
    let raw = cpu_mm(&mhc.fn_w, &norm);
    let mut pre = vec![0.0f32; hc];
    let mut post = vec![0.0f32; hc];
    let mut comb = vec![0.0f32; hc * hc];
    for s in 0..hc {
        pre[s] = cpu_sigmoid(raw[s] * mhc.scale[0] + mhc.base[s]) + hc_eps;
        post[s] = 2.0 * cpu_sigmoid(raw[hc + s] * mhc.scale[1] + mhc.base[hc + s]);
    }
    for i in 0..hc * hc {
        let mut mx = f32::NEG_INFINITY;
        let _ = &mut mx;
        comb[i] = (raw[2 * hc + i] * mhc.scale[2] + mhc.base[2 * hc + i])
            .min(88.0)
            .exp();
    }
    for it in 0..sinkhorn_iters {
        if it > 0 {
            for r in 0..hc {
                let s: f32 = (0..hc).map(|c| comb[r * hc + c]).sum::<f32>() + hc_eps;
                for c in 0..hc {
                    comb[r * hc + c] /= s;
                }
            }
        }
        for c in 0..hc {
            let s: f32 = (0..hc).map(|r| comb[r * hc + c]).sum::<f32>() + hc_eps;
            for r in 0..hc {
                comb[r * hc + c] /= s;
            }
        }
    }
    (pre, post, comb)
}

pub type HcaRawCache = HashMap<usize, Vec<(Vec<f32>, Vec<f32>)>>;

#[derive(Default)]
pub struct Ernie55CpuKvCache {
    pub raw_k: HashMap<usize, Vec<Vec<f32>>>,
    pub hca_raw: HcaRawCache,
    pub hca_comp: HashMap<usize, Vec<Vec<f32>>>,
    pub mla_ik: HashMap<usize, Vec<Vec<f32>>>,
}

pub fn cpu_forward_ernie55(
    cfg: &ModelConfig,
    weights: &Ernie55CpuWeights,
    tokens: &[u32],
    cache: &mut Ernie55CpuKvCache,
) -> Vec<f32> {
    let e55 = &cfg.frontier.ernie55;
    let h = cfg.hidden_size;
    let hc = e55.hc_mult;
    let eps = cfg.rms_norm_eps;
    let rot_dim = cfg.frontier.rope_dim;
    let yarn_freqs = ernie55_yarn_freqs(
        rot_dim,
        e55.compress_rope_theta,
        e55.yarn_factor,
        e55.yarn_orig_ctx,
        e55.yarn_beta_fast,
        e55.yarn_beta_slow,
    );

    let mut last_logits = Vec::new();
    for &tok in tokens {
        let tid = tok as usize;
        let emb = &weights.token_embd.2[tid * h..(tid + 1) * h];
        let mut streams = Vec::with_capacity(hc * h);
        for _ in 0..hc {
            streams.extend_from_slice(emb);
        }

        for (l, layer) in weights.layers.iter().enumerate() {
            let (pre, post, comb) = cpu_mhc_split_ernie(
                &layer.attn_mhc,
                &streams,
                hc,
                e55.hc_eps,
                e55.hc_sinkhorn_iters,
                eps,
            );
            let mut cur = vec![0.0f32; h];
            for s in 0..hc {
                for d in 0..h {
                    cur[d] += pre[s] * streams[s * h + d];
                }
            }
            let normed = cpu_rms_norm(&cur, &layer.attn_norm, eps);
            let qr = cpu_rms_norm(&cpu_mm(&layer.wq_a, &normed), &layer.attn_q_a_norm, eps);

            let pos = cache.raw_k.entry(l).or_default().len();
            let attn_out = match &layer.attn {
                Ernie55CpuAttn::Hca {
                    wkv,
                    attn_kv_norm,
                    wo_a,
                    wo_b,
                    comp_wkv,
                    comp_wgate,
                    comp_ape,
                    comp_norm,
                    ratio,
                } => {
                    let hd = e55.hca_head_dim;
                    let rope_off = hd - rot_dim;
                    let q_raw = cpu_mm(&layer.wq_b, &qr);
                    let mut q = vec![0.0f32; cfg.n_heads * hd];
                    for hi in 0..cfg.n_heads {
                        let qn = cpu_rms_norm_no_weight(&q_raw[hi * hd..(hi + 1) * hd], eps);
                        q[hi * hd..(hi + 1) * hd].copy_from_slice(&qn);
                        cpu_rope_ex(
                            &mut q[hi * hd..(hi + 1) * hd],
                            pos,
                            rot_dim,
                            rope_off,
                            e55.compress_rope_theta,
                            false,
                            false,
                            yarn_freqs.as_deref(),
                        );
                    }
                    let mut k_vec = cpu_rms_norm(&cpu_mm(wkv, &normed), attn_kv_norm, eps);
                    cpu_rope_ex(
                        &mut k_vec,
                        pos,
                        rot_dim,
                        rope_off,
                        e55.compress_rope_theta,
                        false,
                        false,
                        yarn_freqs.as_deref(),
                    );
                    cache.raw_k.get_mut(&l).unwrap().push(k_vec);

                    let c_kv = cpu_mm(comp_wkv, &normed);
                    let mut c_g = cpu_mm(comp_wgate, &normed);
                    let r_off = pos % *ratio;
                    for d in 0..hd {
                        c_g[d] += comp_ape[r_off * hd + d];
                    }
                    let raw_list = cache.hca_raw.entry(l).or_default();
                    raw_list.push((c_kv, c_g));
                    let n_comp = raw_list.len() / *ratio;
                    let comp_list = cache.hca_comp.entry(l).or_default();
                    while comp_list.len() < n_comp {
                        let blk = comp_list.len();
                        let mut c_out = vec![0.0f32; hd];
                        for d in 0..hd {
                            let mut mx = f32::NEG_INFINITY;
                            for r in 0..*ratio {
                                mx = mx.max(raw_list[blk * *ratio + r].1[d]);
                            }
                            let mut ws = 0.0f32;
                            let mut acc = 0.0f32;
                            for r in 0..*ratio {
                                let w = (raw_list[blk * *ratio + r].1[d] - mx).exp();
                                ws += w;
                                acc += w * raw_list[blk * *ratio + r].0[d];
                            }
                            c_out[d] = acc / ws;
                        }
                        let mut c_norm = cpu_rms_norm(&c_out, comp_norm, eps);
                        cpu_rope_ex(
                            &mut c_norm,
                            blk * *ratio,
                            rot_dim,
                            rope_off,
                            e55.compress_rope_theta,
                            false,
                            false,
                            yarn_freqs.as_deref(),
                        );
                        comp_list.push(c_norm);
                    }

                    let raw_kv = cache.raw_k.get(&l).unwrap();
                    let kv_len = raw_kv.len();
                    let t_start = kv_len.saturating_sub(cfg.frontier.sliding_window);
                    let scale = 1.0 / (hd as f32).sqrt();
                    let mut out_heads = vec![0.0f32; cfg.n_heads * hd];
                    for hi in 0..cfg.n_heads {
                        let q_h = &q[hi * hd..(hi + 1) * hd];
                        let mut logits = Vec::with_capacity(1 + (kv_len - t_start) + n_comp);
                        let mut vals: Vec<&[f32]> = Vec::new();
                        for k_v in raw_kv.iter().take(kv_len).skip(t_start) {
                            let dot: f32 = q_h.iter().zip(k_v).map(|(a, b)| a * b).sum();
                            logits.push(dot * scale);
                            vals.push(k_v);
                        }
                        for comp_v in &comp_list[..n_comp] {
                            let dot: f32 = q_h.iter().zip(comp_v).map(|(a, b)| a * b).sum();
                            logits.push(dot * scale);
                            vals.push(comp_v);
                        }
                        let mut mx = layer.attn_sinks[hi];
                        for &lg in &logits {
                            mx = mx.max(lg);
                        }
                        let mut wsum = (layer.attn_sinks[hi] - mx).exp();
                        for (idx, &lg) in logits.iter().enumerate() {
                            let w = (lg - mx).exp();
                            wsum += w;
                            for d in 0..hd {
                                out_heads[hi * hd + d] += w * vals[idx][d];
                            }
                        }
                        for d in 0..hd {
                            out_heads[hi * hd + d] /= wsum;
                        }
                        cpu_rope_ex(
                            &mut out_heads[hi * hd..(hi + 1) * hd],
                            pos,
                            rot_dim,
                            rope_off,
                            e55.compress_rope_theta,
                            false,
                            true,
                            yarn_freqs.as_deref(),
                        );
                    }

                    let mut vha_out = vec![0.0f32; cfg.n_heads * hd];
                    for ho in 0..cfg.n_heads {
                        for d in 0..hd {
                            let mut acc = 0.0f32;
                            for gi in 0..cfg.n_heads {
                                acc +=
                                    layer.attn_vha[ho * cfg.n_heads + gi] * out_heads[gi * hd + d];
                            }
                            vha_out[ho * hd + d] = acc;
                        }
                    }

                    let hpg = cfg.n_heads / e55.o_groups;
                    let mut oa = Vec::with_capacity(e55.o_groups * e55.o_lora_rank);
                    for g in 0..e55.o_groups {
                        let sl = &vha_out[g * hpg * hd..(g + 1) * hpg * hd];
                        oa.extend_from_slice(&cpu_mm(&wo_a[g], sl));
                    }
                    let gate = cpu_mm(&layer.wqkv_gate, &qr);
                    for i in 0..oa.len() {
                        oa[i] *= cpu_sigmoid(gate[i]);
                    }
                    cpu_mm(wo_b, &oa)
                }
                Ernie55CpuAttn::Mla {
                    wkv_a_mqa,
                    attn_kv_a_norm,
                    wk_b,
                    wv_b,
                    wo,
                    indexer_attn_k,
                    indexer_k_norm,
                    indexer_k_norm_b,
                    indexer_attn_q_b,
                    indexer_proj,
                } => {
                    let kv_lora = e55.kv_lora_rank;
                    let qk_nope = e55.mla_qk_head_dim - rot_dim;
                    let qk_head = e55.mla_qk_head_dim;
                    let v_mla = e55.mla_v_head_dim;
                    let abs_dim = kv_lora + rot_dim;

                    let q_raw = cpu_mm(&layer.wq_b, &qr);
                    let mut q_abs = Vec::with_capacity(cfg.n_heads * abs_dim);
                    for hi in 0..cfg.n_heads {
                        let q_n = &q_raw[hi * qk_head..hi * qk_head + qk_nope];
                        let mut q_p = q_raw[hi * qk_head + qk_nope..(hi + 1) * qk_head].to_vec();
                        cpu_rope_ex(
                            &mut q_p,
                            pos,
                            rot_dim,
                            0,
                            cfg.rope_theta,
                            false,
                            false,
                            None,
                        );
                        q_abs.extend_from_slice(&cpu_mm(&wk_b[hi], q_n));
                        q_abs.extend_from_slice(&q_p);
                    }
                    let kv_pe = cpu_mm(wkv_a_mqa, &normed);
                    let kv_c = cpu_rms_norm(&kv_pe[..kv_lora], attn_kv_a_norm, eps);
                    let mut k_pe = kv_pe[kv_lora..abs_dim].to_vec();
                    cpu_rope_ex(
                        &mut k_pe,
                        pos,
                        rot_dim,
                        0,
                        cfg.rope_theta,
                        false,
                        false,
                        None,
                    );
                    let mut kv_entry = Vec::with_capacity(abs_dim);
                    kv_entry.extend_from_slice(&kv_c);
                    kv_entry.extend_from_slice(&k_pe);
                    cache.raw_k.get_mut(&l).unwrap().push(kv_entry);

                    let mut ik = cpu_layer_norm(
                        &cpu_mm(indexer_attn_k, &normed),
                        indexer_k_norm,
                        indexer_k_norm_b,
                        e55.indexer_k_norm_eps,
                    );
                    cpu_rope_ex(&mut ik, pos, rot_dim, 0, cfg.rope_theta, true, false, None);
                    cache.mla_ik.entry(l).or_default().push(ik);

                    let raw_kv = cache.raw_k.get(&l).unwrap();
                    let kv_len = raw_kv.len();
                    let topk_thresh = e55.indexer_top_k + cfg.frontier.sliding_window;
                    let selected_pos: Vec<usize> = if kv_len <= topk_thresh {
                        (0..kv_len).collect()
                    } else {
                        let idx_nh = e55.indexer_n_heads;
                        let idx_d = e55.indexer_head_dim;
                        let mut iq = cpu_mm(indexer_attn_q_b, &qr);
                        for hi in 0..idx_nh {
                            cpu_rope_ex(
                                &mut iq[hi * idx_d..(hi + 1) * idx_d],
                                pos,
                                rot_dim,
                                0,
                                cfg.rope_theta,
                                true,
                                false,
                                None,
                            );
                        }
                        let mut iw = cpu_mm(indexer_proj, &normed);
                        let sc_w = 1.0 / ((idx_nh * idx_d) as f32).sqrt();
                        for w in &mut iw {
                            *w *= sc_w;
                        }
                        let ik_all = cache.mla_ik.get(&l).unwrap();
                        let mut scored: Vec<(usize, f32)> = (0..kv_len)
                            .map(|kp| {
                                if kp + cfg.frontier.sliding_window > pos {
                                    (kp, f32::INFINITY)
                                } else {
                                    let mut sum = 0.0f32;
                                    for hi in 0..idx_nh {
                                        let dot: f32 = iq[hi * idx_d..(hi + 1) * idx_d]
                                            .iter()
                                            .zip(&ik_all[kp])
                                            .map(|(a, b)| a * b)
                                            .sum();
                                        sum += iw[hi] * dot.max(0.0);
                                    }
                                    (kp, sum)
                                }
                            })
                            .collect();
                        scored.sort_by(|a, b| {
                            b.1.partial_cmp(&a.1)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| a.0.cmp(&b.0))
                        });
                        scored.into_iter().take(topk_thresh).map(|x| x.0).collect()
                    };

                    let kq_scale = 1.0 / (qk_head as f32).sqrt();
                    let mut v_expanded = Vec::with_capacity(cfg.n_heads * v_mla);
                    for hi in 0..cfg.n_heads {
                        let q_h = &q_abs[hi * abs_dim..(hi + 1) * abs_dim];
                        let logits: Vec<f32> = selected_pos
                            .iter()
                            .map(|&kp| {
                                q_h.iter().zip(&raw_kv[kp]).map(|(a, b)| a * b).sum::<f32>()
                                    * kq_scale
                            })
                            .collect();
                        let mut mx = layer.attn_sinks[hi];
                        for &lg in &logits {
                            mx = mx.max(lg);
                        }
                        let mut wsum = (layer.attn_sinks[hi] - mx).exp();
                        let mut lat_out = vec![0.0f32; kv_lora];
                        for (&kp, &lg) in selected_pos.iter().zip(&logits) {
                            let w = (lg - mx).exp();
                            wsum += w;
                            for d in 0..kv_lora {
                                lat_out[d] += w * raw_kv[kp][d];
                            }
                        }
                        for v in &mut lat_out {
                            *v /= wsum;
                        }
                        v_expanded.extend_from_slice(&cpu_mm(&wv_b[hi], &lat_out));
                    }

                    let mut vha_out = vec![0.0f32; cfg.n_heads * v_mla];
                    for ho in 0..cfg.n_heads {
                        for d in 0..v_mla {
                            let mut acc = 0.0f32;
                            for gi in 0..cfg.n_heads {
                                acc += layer.attn_vha[ho * cfg.n_heads + gi]
                                    * v_expanded[gi * v_mla + d];
                            }
                            vha_out[ho * v_mla + d] = acc;
                        }
                    }
                    let gate = cpu_mm(&layer.wqkv_gate, &qr);
                    for i in 0..vha_out.len() {
                        vha_out[i] *= cpu_sigmoid(gate[i]);
                    }
                    cpu_mm(wo, &vha_out)
                }
            };

            let mut next_streams = vec![0.0f32; hc * h];
            for dst in 0..hc {
                for d in 0..h {
                    let mut acc = post[dst] * attn_out[d];
                    for src in 0..hc {
                        acc += comb[dst * hc + src] * streams[src * h + d];
                    }
                    next_streams[dst * h + d] = acc;
                }
            }
            streams = next_streams;

            let (f_pre, f_post, f_comb) = cpu_mhc_split_ernie(
                &layer.ffn_mhc,
                &streams,
                hc,
                e55.hc_eps,
                e55.hc_sinkhorn_iters,
                eps,
            );
            let mut ffn_in = vec![0.0f32; h];
            for s in 0..hc {
                for d in 0..h {
                    ffn_in[d] += f_pre[s] * streams[s * h + d];
                }
            }
            let f_normed = cpu_rms_norm(&ffn_in, &layer.ffn_norm, eps);
            let ffn_out = match &layer.ffn {
                Ernie55CpuFfn::Dense { gate, up, down } => {
                    let g = cpu_mm(gate, &f_normed);
                    let u = cpu_mm(up, &f_normed);
                    let act = cpu_situ_act(&g, &u, e55.situ_beta, e55.situ_linear_beta);
                    cpu_mm(down, &act)
                }
                Ernie55CpuFfn::LatentMoe {
                    gate_inp,
                    exp_probs_b,
                    exp_scale,
                    routed_down,
                    routed_norm,
                    routed_up,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                } => {
                    let raw_r = cpu_mm(gate_inp, &f_normed);
                    let ne = cfg.n_experts;
                    let probs: Vec<f32> = (0..ne)
                        .map(|e| cpu_sigmoid(raw_r[e]) + cpu_sigmoid(raw_r[ne + e]))
                        .collect();
                    let mut scored: Vec<(usize, f32)> =
                        (0..ne).map(|e| (e, probs[e] + exp_probs_b[e])).collect();
                    scored.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    let top: Vec<usize> = scored
                        .into_iter()
                        .take(cfg.n_experts_used)
                        .map(|x| x.0)
                        .collect();
                    let w_sum = top.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
                    let routed_in = cpu_mm(routed_down, &f_normed);
                    let mut moe_lat = vec![0.0f32; e55.expert_latent_size];
                    for &e in &top {
                        let w = (probs[e] / w_sum) * exp_scale[e];
                        let g = cpu_mm(&gate_exps[e], &routed_in);
                        let u = cpu_mm(&up_exps[e], &routed_in);
                        let act = cpu_situ_act(&g, &u, e55.situ_beta, e55.situ_linear_beta);
                        let d_out = cpu_mm(&down_exps[e], &act);
                        for i in 0..moe_lat.len() {
                            moe_lat[i] += w * d_out[i];
                        }
                    }
                    let lat_n = cpu_rms_norm(&moe_lat, routed_norm, eps);
                    let mut out = cpu_mm(routed_up, &lat_n);
                    let sg = cpu_mm(shexp_gate, &f_normed);
                    let su = cpu_mm(shexp_up, &f_normed);
                    let s_act = cpu_situ_act(&sg, &su, e55.situ_beta, e55.situ_linear_beta);
                    let s_out = cpu_mm(shexp_down, &s_act);
                    for i in 0..h {
                        out[i] += s_out[i];
                    }
                    out
                }
            };

            let mut next_streams = vec![0.0f32; hc * h];
            for dst in 0..hc {
                for d in 0..h {
                    let mut acc = f_post[dst] * ffn_out[d];
                    for src in 0..hc {
                        acc += f_comb[dst * hc + src] * streams[src * h + d];
                    }
                    next_streams[dst * h + d] = acc;
                }
            }
            streams = next_streams;
        }

        let flat_norm = cpu_rms_norm_no_weight(&streams, eps);
        let head_mix = cpu_mm(&weights.hc_head_fn, &flat_norm);
        let mut head_vec = vec![0.0f32; h];
        for s in 0..hc {
            let w = cpu_sigmoid(head_mix[s] * weights.hc_head_scale[0] + weights.hc_head_base[s])
                + e55.hc_eps;
            for d in 0..h {
                head_vec[d] += w * streams[s * h + d];
            }
        }
        let out_normed = cpu_rms_norm(&head_vec, &weights.output_norm, eps);
        let mut logits = cpu_mm(&weights.output, &out_normed);
        let mm = &e55.multimax;
        for l in &mut logits {
            let v = *l;
            *l = v
                + mm[4] * (mm[0] - v).max(0.0)
                + mm[5] * (v - mm[1]).max(0.0)
                + mm[6] * (mm[2] - v).max(0.0).powi(2)
                + mm[7] * (v - mm[3]).max(0.0).powi(2);
        }
        last_logits = logits;
    }

    last_logits
}
