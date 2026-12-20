#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::arch::PackedMoeProj;
#[allow(unused_imports)]
use crate::config::{ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::scratch::WeightMatrix;
#[allow(unused_imports)]
use dubu_core::{
    DType, dequantize_row, quantize_q8_0_row, repack_q8_0_bytes, repack_q8_0_multi_bytes,
};
#[allow(unused_imports)]
use dubu_gguf::{GgmlType, GgufFile, GgufWriter};
#[allow(unused_imports)]
use dubu_kernels::lora::{
    LoraGpuDtype, lora_bgmv_batch_y_strided, lora_expand_add_strided, lora_fused_apply_y_strided,
    lora_moe_topk_fused, lora_packed_expand_2, lora_packed_expand_3, lora_shrink,
};
#[allow(unused_imports)]
use dubu_kernels::{GpuBuffer, UmaDevice};
#[allow(unused_imports)]
use half::{bf16, f16};
#[allow(unused_imports)]
use rayon::prelude::*;
#[allow(unused_imports)]
use serde::{Deserialize, Serialize};
#[allow(unused_imports)]
use serde_json::Value;
#[allow(unused_imports)]
use std::collections::{BTreeMap, HashMap};
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::str::FromStr;

/// Shadow-merge a 2D `WeightMatrix` into `WeightMatrix::Q8_0SoA` (`>= Q8_0`).
pub fn merge_weight_matrix_q8_0(
    dev: &UmaDevice,
    base: &WeightMatrix,
    pair: &LoraPair,
    user_scale: f32,
) -> Result<WeightMatrix> {
    let WeightMatrix::Q8_0SoA {
        qs,
        scales,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    } = base
    else {
        return Err(ModelError::Unsupported(format!(
            "merge_weight_matrix_q8_0 requires Q8_0SoA base matrix for {}",
            pair.target
        )));
    };
    if *rows < pair.out_dim || *cols != pair.in_dim {
        return Err(ModelError::Unsupported(format!(
            "merge_weight_matrix_q8_0 shape mismatch on {}: base=({rows},{cols}), lora=({},{})",
            pair.target, pair.out_dim, pair.in_dim
        )));
    }
    let pad_pow2 = *qs_row_stride_u32 != (*cols / 32) * 8;
    let qs_host = dev.read_u32(qs)?;
    let sc_host = dev.read_u32(scales)?;
    let (a_f32, b_f32) = pair.unpack_to_f32(dev)?;
    let scale = pair.base_scale * user_scale;
    let r = pair.r;
    let c = *cols;
    let q_row_stride = *qs_row_stride_u32;
    let s_row_stride = *scales_per_row_u32;

    let merged_rows: Vec<Vec<u8>> = (0..*rows)
        .into_par_iter()
        .map(|row| {
            let mut row_f = vec![0.0f32; c];
            let qs_off = row * q_row_stride;
            let sc_off = row * s_row_stride;
            let blocks = c / 32;
            for blk in 0..blocks {
                let sc_word = sc_host[sc_off + blk / 2];
                let d_bits = if (blk & 1) == 0 {
                    (sc_word & 0xFFFF) as u16
                } else {
                    (sc_word >> 16) as u16
                };
                let d = f16::from_bits(d_bits).to_f32();
                for wi in 0..8 {
                    let qword = qs_host[qs_off + blk * 8 + wi];
                    for b in 0..4 {
                        let iv = ((qword >> (b * 8)) & 0xFF) as i8 as f32;
                        row_f[blk * 32 + wi * 4 + b] = iv * d;
                    }
                }
            }
            if row < pair.out_dim {
                for rk in 0..r {
                    let b_w = b_f32[row * r + rk] * scale;
                    let a_slice = &a_f32[rk * c..(rk + 1) * c];
                    for col in 0..c {
                        row_f[col] += b_w * a_slice[col];
                    }
                }
            }
            quantize_q8_0_row(&row_f).unwrap()
        })
        .collect();

    let mut raw_q8 = Vec::with_capacity((*rows) * (c / 32) * 34);
    for rb in merged_rows {
        raw_q8.extend_from_slice(&rb);
    }
    let rep = repack_q8_0_bytes(&raw_q8, *rows, c, pad_pow2)?;
    Ok(WeightMatrix::Q8_0SoA {
        qs: dev.create_u32_from_vec_u8(rep.qs),
        scales: dev.create_u32_from_vec_u8(rep.scales),
        rows: *rows,
        cols: c,
        qs_row_stride_u32: rep.qs_row_stride_u32,
        scales_per_row_u32: rep.scales_per_row_u32,
    })
}

/// Shadow-merge a 2D `WeightMatrix` (`Q8_0SoA`/`Bf16Packed`/`F16Packed`/`F32`) into `WeightMatrix::Bf16Packed`.
pub fn merge_weight_matrix_bf16(
    dev: &UmaDevice,
    base: &WeightMatrix,
    pair: &LoraPair,
    user_scale: f32,
) -> Result<WeightMatrix> {
    let rows = base.rows();
    let cols = base.cols();
    if rows < pair.out_dim || cols != pair.in_dim || !cols.is_multiple_of(2) {
        return Err(ModelError::Unsupported(format!(
            "BF16 merge unsupported shape on {}: ({rows},{cols}) vs lora ({},{})",
            pair.target, pair.out_dim, pair.in_dim
        )));
    }
    let (a_f32, b_f32) = pair.unpack_to_f32(dev)?;
    let scale = pair.base_scale * user_scale;
    let r = pair.r;

    let base_f32: Vec<f32> = match base {
        WeightMatrix::Q8_0SoA {
            qs,
            scales,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..
        } => {
            let qs_host = dev.read_u32(qs)?;
            let sc_host = dev.read_u32(scales)?;
            let blocks = cols / 32;
            (0..rows)
                .into_par_iter()
                .flat_map_iter(|row| {
                    let mut out = vec![0.0f32; cols];
                    let qs_off = row * qs_row_stride_u32;
                    let sc_off = row * scales_per_row_u32;
                    for blk in 0..blocks {
                        let sc_w = sc_host[sc_off + blk / 2];
                        let d_bits = if (blk & 1) == 0 {
                            (sc_w & 0xFFFF) as u16
                        } else {
                            (sc_w >> 16) as u16
                        };
                        let d = f16::from_bits(d_bits).to_f32();
                        for wi in 0..8 {
                            let qw = qs_host[qs_off + blk * 8 + wi];
                            for b in 0..4 {
                                out[blk * 32 + wi * 4 + b] =
                                    ((qw >> (b * 8)) & 0xFF) as i8 as f32 * d;
                            }
                        }
                    }
                    out
                })
                .collect()
        }
        WeightMatrix::Bf16Packed { buf, .. } => {
            let ws = dev.read_u32(buf)?;
            decode_words_to_f32(&ws, rows * cols, LoraDtype::Bf16)
        }
        WeightMatrix::F16Packed { buf, .. } => {
            let ws = dev.read_u32(buf)?;
            decode_words_to_f32(&ws, rows * cols, LoraDtype::F16)
        }
        WeightMatrix::F32 { buf, .. } => dev.read_f32(buf)?,
        _ => {
            return Err(ModelError::Unsupported(format!(
                "BF16 merge unsupported base matrix format for {}",
                pair.target
            )));
        }
    };

    let packed_words: Vec<u32> = (0..rows)
        .into_par_iter()
        .flat_map_iter(|row| {
            let mut row_f = base_f32[row * cols..(row + 1) * cols].to_vec();
            if row < pair.out_dim {
                for rk in 0..r {
                    let bw = b_f32[row * r + rk] * scale;
                    let a_row = &a_f32[rk * cols..(rk + 1) * cols];
                    for c in 0..cols {
                        row_f[c] += bw * a_row[c];
                    }
                }
            }
            (0..cols / 2).map(move |p| {
                let lo = bf16::from_f32(row_f[2 * p]).to_bits() as u32;
                let hi = bf16::from_f32(row_f[2 * p + 1]).to_bits() as u32;
                lo | (hi << 16)
            })
        })
        .collect();

    Ok(WeightMatrix::Bf16Packed {
        buf: dev.create_u32(&packed_words),
        rows,
        cols,
    })
}

/// Shadow-merge a 3D `PackedMoeProj::Q8_0SoA` with a 3D MoE LoRA pair (`[E, r, in_dim]`, `[E, out_dim, r]`).
pub fn merge_moe_proj_q8_0(
    dev: &UmaDevice,
    base: &PackedMoeProj,
    pair: &LoraPair,
    user_scale: f32,
) -> Result<PackedMoeProj> {
    let PackedMoeProj::Q8_0SoA {
        qs,
        scales,
        n_experts,
        rows_per_expert,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    } = base
    else {
        return Err(ModelError::Unsupported(format!(
            "merge_moe_proj_q8_0 requires Q8_0SoA base experts for {}",
            pair.target
        )));
    };
    if *n_experts != pair.n_experts || *rows_per_expert != pair.out_dim || *cols != pair.in_dim {
        return Err(ModelError::Unsupported(format!(
            "3D MoE LoRA merge shape mismatch on {}: base=({n_experts},{rows_per_expert},{cols}) vs ({},{},{})",
            pair.target, pair.n_experts, pair.out_dim, pair.in_dim
        )));
    }
    let pad_pow2 = *qs_row_stride_u32 != (*cols / 32) * 8;
    let qs_host = dev.read_u32(qs)?;
    let sc_host = dev.read_u32(scales)?;
    let (a_f32, b_f32) = pair.unpack_to_f32(dev)?;
    let scale = pair.base_scale * user_scale;
    let r = pair.r;
    let c = *cols;
    let rows_exp = *rows_per_expert;
    let q_row_stride = *qs_row_stride_u32;
    let s_row_stride = *scales_per_row_u32;
    let total_rows = (*n_experts) * rows_exp;

    let merged_rows: Vec<Vec<u8>> = (0..total_rows)
        .into_par_iter()
        .map(|g_row| {
            let ex = g_row / rows_exp;
            let row = g_row % rows_exp;
            let mut row_f = vec![0.0f32; c];
            let qs_off = g_row * q_row_stride;
            let sc_off = g_row * s_row_stride;
            let blocks = c / 32;
            for blk in 0..blocks {
                let sc_w = sc_host[sc_off + blk / 2];
                let d_bits = if (blk & 1) == 0 {
                    (sc_w & 0xFFFF) as u16
                } else {
                    (sc_w >> 16) as u16
                };
                let d = f16::from_bits(d_bits).to_f32();
                for wi in 0..8 {
                    let qw = qs_host[qs_off + blk * 8 + wi];
                    for b in 0..4 {
                        row_f[blk * 32 + wi * 4 + b] = ((qw >> (b * 8)) & 0xFF) as i8 as f32 * d;
                    }
                }
            }
            for rk in 0..r {
                let b_w = b_f32[(ex * rows_exp + row) * r + rk] * scale;
                let a_off = (ex * r + rk) * c;
                let a_slice = &a_f32[a_off..a_off + c];
                for col in 0..c {
                    row_f[col] += b_w * a_slice[col];
                }
            }
            quantize_q8_0_row(&row_f).unwrap()
        })
        .collect();

    let exp_bytes = rows_exp * (c / 32) * 34;
    let mut raw_q8 = Vec::with_capacity((*n_experts) * exp_bytes);
    for rb in merged_rows {
        raw_q8.extend_from_slice(&rb);
    }
    let slices: Vec<(&[u8], usize)> = (0..*n_experts)
        .map(|e| (&raw_q8[e * exp_bytes..(e + 1) * exp_bytes], rows_exp))
        .collect();
    let rep = repack_q8_0_multi_bytes(&slices, c, pad_pow2)?;
    Ok(PackedMoeProj::Q8_0SoA {
        qs: dev.create_u32_from_vec_u8(rep.qs),
        scales: dev.create_u32_from_vec_u8(rep.scales),
        n_experts: *n_experts,
        rows_per_expert: rows_exp,
        cols: c,
        qs_row_stride_u32: rep.qs_row_stride_u32,
        scales_per_row_u32: rep.scales_per_row_u32,
    })
}

/// Packed Multi-LoRA BGMV target pool across all adapters loaded in a [`LoraRegistry`].
#[derive(Clone, Debug)]
pub struct LoraBgmvTargetPool {
    pub dtype: LoraDtype,
    pub in_dim: usize,
    pub out_dim: usize,
    pub pool_a_words: GpuBuffer,
    pub pool_b_words: GpuBuffer,
    /// Map `adapter_name -> (a_elem_off, b_elem_off, rank, base_scale)`
    pub entries: HashMap<String, (usize, usize, usize, f32)>,
}

/// Registry holding loaded LoRA adapters plus optional packed BGMV pools for continuous batching.
#[derive(Clone, Debug, Default)]
pub struct LoraRegistry {
    pub adapters: HashMap<String, LoraAdapter>,
    pub bgmv_pools: HashMap<String, LoraBgmvTargetPool>,
    pub active_default: Option<String>,
}

impl LoraRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, dev: &UmaDevice, adapter: LoraAdapter) -> Result<()> {
        let name = adapter.name.clone();
        if self.active_default.is_none() {
            self.active_default = Some(name.clone());
        }
        self.adapters.insert(name, adapter);
        self.rebuild_bgmv_pools(dev)
    }

    pub fn remove(&mut self, dev: &UmaDevice, name: &str) -> Result<Option<LoraAdapter>> {
        let removed = self.adapters.remove(name);
        if self.active_default.as_deref() == Some(name) {
            self.active_default = self.adapters.keys().next().cloned();
        }
        self.rebuild_bgmv_pools(dev)?;
        Ok(removed)
    }

    pub fn get(&self, name: &str) -> Option<&LoraAdapter> {
        self.adapters.get(name)
    }

    pub fn rebuild_bgmv_pools(&mut self, dev: &UmaDevice) -> Result<()> {
        self.bgmv_pools.clear();
        let mut by_target: BTreeMap<String, Vec<(&str, &LoraPair)>> = BTreeMap::new();
        for (aname, adapter) in &self.adapters {
            for (tname, pair) in &adapter.pairs {
                if pair.n_experts == 1 && pair.r <= 64 {
                    by_target
                        .entry(tname.clone())
                        .or_default()
                        .push((aname.as_str(), pair));
                }
            }
        }
        for (target, items) in by_target {
            if items.is_empty() {
                continue;
            }
            let first = items[0].1;
            let dtype = first.dtype;
            let in_dim = first.in_dim;
            let out_dim = first.out_dim;
            if items
                .iter()
                .any(|(_, p)| p.dtype != dtype || p.in_dim != in_dim || p.out_dim != out_dim)
            {
                continue;
            }
            let mut pool_a = Vec::new();
            let mut pool_b = Vec::new();
            let mut entries = HashMap::new();
            for (aname, p) in items {
                let (mut af, mut bf) = p.unpack_to_f32(dev)?;
                let a_off = pool_a.len();
                let b_off = pool_b.len();
                pool_a.append(&mut af);
                pool_b.append(&mut bf);
                entries.insert(aname.to_string(), (a_off, b_off, p.r, p.base_scale));
            }
            let pool_a_words = dev.create_u32(&encode_f32_to_words(&pool_a, dtype));
            let pool_b_words = dev.create_u32(&encode_f32_to_words(&pool_b, dtype));
            self.bgmv_pools.insert(
                target,
                LoraBgmvTargetPool {
                    dtype,
                    in_dim,
                    out_dim,
                    pool_a_words,
                    pool_b_words,
                    entries,
                },
            );
        }
        Ok(())
    }

    /// Apply per-slot heterogeneous LoRA for one 2D projection (`MultiLoraBgmv` or single fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_bgmv(
        &self,
        dev: &UmaDevice,
        target: &str,
        x: &GpuBuffer,
        y: &GpuBuffer,
        slot_adapters: &[Option<String>],
        y_stride: usize,
    ) {
        let Some(pool) = self.bgmv_pools.get(target) else {
            return;
        };
        let batch = slot_adapters.len();
        let mut a_off = Vec::with_capacity(batch);
        let mut b_off = Vec::with_capacity(batch);
        let mut r_vec = Vec::with_capacity(batch);
        let mut s_vec = Vec::with_capacity(batch);
        let mut any_active = false;
        for name_opt in slot_adapters {
            if let Some(name) = name_opt
                && let Some(&(ao, bo, r, base_sc)) = pool.entries.get(name)
            {
                let u_scale = self.adapters.get(name).map_or(1.0, |a| a.user_scale);
                a_off.push(ao as u32);
                b_off.push(bo as u32);
                r_vec.push(r as u32);
                s_vec.push(base_sc * u_scale);
                any_active = true;
            } else {
                a_off.push(0);
                b_off.push(0);
                r_vec.push(0);
                s_vec.push(0.0);
            }
        }
        if !any_active {
            return;
        }
        let ga_off = dev.create_u32(&a_off);
        let gb_off = dev.create_u32(&b_off);
        let gr = dev.create_u32(&r_vec);
        let gs = dev.create_f32(&s_vec);
        let dt = pool.dtype.to_gpu();
        lora_bgmv_batch_y_strided(
            dev,
            &pool.pool_a_words,
            dt,
            &pool.pool_b_words,
            dt,
            x,
            y,
            &ga_off,
            &gb_off,
            &gr,
            &gs,
            batch,
            pool.in_dim,
            pool.out_dim,
            y_stride,
        );
    }
}

/// Active LoRA dispatch handle threaded into model forward execution.
#[derive(Clone, Copy, Debug)]
pub enum LoraRuntimeContext<'a> {
    Single(&'a LoraAdapter),
    BatchBgmv {
        registry: &'a LoraRegistry,
        slot_adapters: &'a [Option<String>],
    },
}
