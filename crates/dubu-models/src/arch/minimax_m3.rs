use std::time::Instant;

use dubu_core::{DubuShardFile, dequantize_row};
use dubu_dist::CommBackend;
use dubu_gguf::GgufFile;
use dubu_kernels::{
    GpuBuffer, UmaDevice, activation, attention, indexer, moe, norm, rope, uma_quant_kernels,
    uma_quant_v3_kernels,
};
use dubu_kv::{PagedKvCache, SequenceKv};
use half::bf16;

use crate::arch::{
    CpuFrontierFfn, FrontierFfnWeights, PackedMoeProj, add_inplace, copy_slice, cpu_forward_ffn,
    cpu_load_frontier_ffn, cpu_load_matrix, cpu_load_opt_matrix, cpu_matmul, cpu_rms_norm,
    cpu_rope_ex, load_frontier_ffn_weights, load_matrix, load_opt_matrix, load_opt_vec, load_vec,
};
use crate::config::{ModelConfig, ModelError, Result};
use crate::dist::DistContext;
use crate::scope::{LayerOpBreakdown, ScopedRunControl};
use crate::scratch::{ExecutionScratch, WeightMatrix};
use crate::weights::{
    LoadOptions, load_shard_matrix, load_shard_opt_matrix, load_shard_opt_vec,
    load_shard_packed_moe, load_shard_vec, prepare_raw_slice, read_f32_vector, upload_matrix,
};

/// Operator-level GPU + RDMA execution profile for MiniMax M3.1-Flash (`--profile`).
#[derive(Debug, Clone, Default)]
pub struct MiniMaxM3DecodeProfile {
    pub embed_ms: f64,
    pub attn_norm_qkv_ms: f64,
    pub rope_kv_write_ms: f64,
    pub indexer_ms: f64,
    pub attn_ms: f64,
    pub o_proj_ms: f64,
    pub comm_attn_ms: f64,
    pub ffn_norm_ms: f64,
    pub shared_ffn_ms: f64,
    pub moe_router_ms: f64,
    pub moe_experts_ms: f64,
    pub comm_ffn_ms: f64,
    pub lm_head_ms: f64,
    pub total_ms: f64,
    pub comm_bytes: u64,
    pub kernel_launches: u64,
}

#[allow(clippy::large_enum_variant)]
pub enum MiniMaxM3FfnWeights {
    Dense {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
    PackedMoe {
        router: WeightMatrix,
        exp_probs_b: Option<GpuBuffer>,
        gate_exps: PackedMoeProj,
        up_exps: PackedMoeProj,
        down_exps: PackedMoeProj,
        shared_gate: Option<WeightMatrix>,
        shared_up: Option<WeightMatrix>,
        shared_down: Option<WeightMatrix>,
    },
    Legacy(FrontierFfnWeights),
}

impl MiniMaxM3FfnWeights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        match self {
            Self::Dense { gate, up, down } => gate.gpu_bytes() + up.gpu_bytes() + down.gpu_bytes(),
            Self::PackedMoe {
                router,
                gate_exps,
                up_exps,
                down_exps,
                shared_gate,
                shared_up,
                shared_down,
                ..
            } => {
                let mut total = router.gpu_bytes()
                    + gate_exps.active_gpu_bytes(n_experts_used)
                    + up_exps.active_gpu_bytes(n_experts_used)
                    + down_exps.active_gpu_bytes(n_experts_used);
                for m in [shared_gate, shared_up, shared_down].into_iter().flatten() {
                    total += m.gpu_bytes();
                }
                total
            }
            Self::Legacy(f) => f.gpu_bytes(n_experts_used),
        }
    }

    fn expects_fwht_input(&self) -> bool {
        match self {
            Self::Dense { gate, up, .. } => gate.expects_fwht_input() || up.expects_fwht_input(),
            Self::PackedMoe {
                gate_exps,
                up_exps,
                shared_gate,
                shared_up,
                ..
            } => {
                gate_exps.expects_fwht_input()
                    || up_exps.expects_fwht_input()
                    || shared_gate.as_ref().is_some_and(|m| m.expects_fwht_input())
                    || shared_up.as_ref().is_some_and(|m| m.expects_fwht_input())
            }
            Self::Legacy(_) => false,
        }
    }
}

pub struct MiniMaxM3LayerWeights {
    pub global_layer_idx: usize,
    pub attn_norm: GpuBuffer,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub q_norm: GpuBuffer,
    pub k_norm: GpuBuffer,
    pub index_q_proj: Option<WeightMatrix>,
    pub index_k_proj: Option<WeightMatrix>,
    pub index_q_norm: Option<GpuBuffer>,
    pub index_k_norm: Option<GpuBuffer>,
    pub is_msa: bool,
    pub ffn_norm: GpuBuffer,
    pub ffn: MiniMaxM3FfnWeights,
}

pub struct MiniMaxM3Weights {
    pub layers: Vec<MiniMaxM3LayerWeights>,
}

impl MiniMaxM3Weights {
    /// True when weights contain `UProg24` projections or routed MoE layers that support zero-VRAM self-drafting.
    pub fn supports_self_draft(&self) -> bool {
        self.layers.iter().any(|l| {
            matches!(l.ffn, MiniMaxM3FfnWeights::PackedMoe { .. })
                || matches!(l.wq, WeightMatrix::UProg24 { .. })
                || matches!(l.wo, WeightMatrix::UProg24 { .. })
        })
    }

    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = 0u64;
        for l in &self.layers {
            total += l.wq.gpu_bytes()
                + l.wk.gpu_bytes()
                + l.wv.gpu_bytes()
                + l.wo.gpu_bytes()
                + l.ffn.gpu_bytes(n_experts_used);
            if let Some(m) = &l.index_q_proj {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.index_k_proj {
                total += m.gpu_bytes();
            }
        }
        total
    }
}

fn gguf_indexer_names(l: usize) -> ([String; 2], [String; 2], [String; 2], [String; 2]) {
    (
        [
            format!("blk.{l}.indexer.q_proj.weight"),
            format!("blk.{l}.index_q_proj.weight"),
        ],
        [
            format!("blk.{l}.indexer.k_proj.weight"),
            format!("blk.{l}.index_k_proj.weight"),
        ],
        [
            format!("blk.{l}.indexer.q_norm.weight"),
            format!("blk.{l}.index_q_norm.weight"),
        ],
        [
            format!("blk.{l}.indexer.k_norm.weight"),
            format!("blk.{l}.index_k_norm.weight"),
        ],
    )
}

fn first_gguf_key(gguf: &GgufFile, candidates: &[String; 2]) -> Option<String> {
    candidates
        .iter()
        .find(|k| gguf.tensors.contains_key(k.as_str()))
        .cloned()
}

fn first_shard_key(shard: &DubuShardFile, candidates: &[String; 2]) -> Option<String> {
    candidates
        .iter()
        .find(|k| shard.has_tensor(k.as_str()))
        .cloned()
}

/// Load a 2D matrix from GGUF, optionally slicing rows (`axis=Some(0)`) or cols (`axis=Some(1)`) for TP.
pub(super) fn load_gguf_matrix_sharded(
    dev: &UmaDevice,
    gguf: &GgufFile,
    name: &str,
    shard_axis: Option<u8>,
    rank: usize,
    world_size: usize,
    opts: &LoadOptions,
    bytes_out: &mut u64,
) -> Result<WeightMatrix> {
    if world_size <= 1 || shard_axis.is_none() {
        return load_matrix(dev, gguf, name, opts, bytes_out);
    }
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let dt = info.ggml_type.to_dtype()?;
    let raw = gguf.tensor_bytes(name)?;
    let row_bytes = dt.row_bytes(cols)?;

    match shard_axis {
        Some(0) => {
            if !rows.is_multiple_of(world_size) {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name} rows {rows} not divisible by TP world_size={world_size}"
                )));
            }
            let shard_rows = rows / world_size;
            let r0 = rank * shard_rows;
            let prep = prepare_raw_slice(
                name,
                info.ggml_type,
                shard_rows,
                cols,
                &raw[r0 * row_bytes..(r0 + shard_rows) * row_bytes],
                opts.repack_soa,
            )?;
            let wm = upload_matrix(dev, prep);
            *bytes_out += wm.gpu_bytes();
            Ok(wm)
        }
        Some(1) => {
            if !cols.is_multiple_of(world_size) {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name} cols {cols} not divisible by TP world_size={world_size}"
                )));
            }
            let shard_cols = cols / world_size;
            let c0 = rank * shard_cols;
            let mut tmp = vec![0.0f32; cols];
            let mut sub = Vec::with_capacity(rows * shard_cols);
            for r in 0..rows {
                dequantize_row(dt, &raw[r * row_bytes..(r + 1) * row_bytes], &mut tmp)?;
                sub.extend_from_slice(&tmp[c0..c0 + shard_cols]);
            }
            let mut bf_bytes = Vec::with_capacity(sub.len() * 2);
            for &v in &sub {
                bf_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            let buf = dev.create_u32_from_vec_u8(bf_bytes);
            let wm = WeightMatrix::Bf16Packed {
                buf,
                rows,
                cols: shard_cols,
            };
            *bytes_out += wm.gpu_bytes();
            Ok(wm)
        }
        _ => unreachable!(),
    }
}

pub fn load_minimax_m3_weights_shard(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    cfg: &ModelConfig,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<MiniMaxM3Weights> {
    let mm = &cfg.frontier.minimax_m3;
    let layer_range = dist
        .map(|d| d.layer_range.clone())
        .unwrap_or(0..cfg.n_layers);
    let mut ordered_layers: Vec<(u64, usize, usize)> = layer_range
        .enumerate()
        .map(|(slot_idx, l)| {
            let off = [
                format!("blk.{l}.ffn_down_exps.weight"),
                format!("blk.{l}.ffn_down.weight"),
                format!("blk.{l}.attn_q.weight"),
            ]
            .iter()
            .map(|k| shard.tensor_start_offset(k))
            .min()
            .unwrap_or(u64::MAX);
            (off, slot_idx, l)
        })
        .collect();
    ordered_layers.sort_unstable_by_key(|&(off, slot_idx, _)| (off, slot_idx));

    let mut slots: Vec<Option<MiniMaxM3LayerWeights>> =
        (0..ordered_layers.len()).map(|_| None).collect();

    dev.with_persistent_allocations(|| -> Result<()> {
        for (_, slot_idx, l) in ordered_layers {
            let (iq_names, ik_names, iqn_names, ikn_names) = gguf_indexer_names(l);
            let iq_key = first_shard_key(shard, &iq_names);
            let ik_key = first_shard_key(shard, &ik_names);
            let iqn_key = first_shard_key(shard, &iqn_names);
            let ikn_key = first_shard_key(shard, &ikn_names);

            let is_msa = mm.msa_full_pattern.get(l).copied().unwrap_or(false) && iq_key.is_some();

            let index_q_proj = if is_msa {
                if let Some(k) = iq_key.as_deref() {
                    load_shard_opt_matrix(dev, shard, k, bytes)?
                } else {
                    None
                }
            } else {
                None
            };
            let index_k_proj = if is_msa {
                if let Some(k) = ik_key.as_deref() {
                    load_shard_opt_matrix(dev, shard, k, bytes)?
                } else {
                    None
                }
            } else {
                None
            };
            let index_q_norm = if is_msa {
                if let Some(k) = iqn_key.as_deref() {
                    load_shard_opt_vec(dev, shard, k, bytes)?
                } else {
                    None
                }
            } else {
                None
            };
            let index_k_norm = if is_msa {
                if let Some(k) = ikn_key.as_deref() {
                    load_shard_opt_vec(dev, shard, k, bytes)?
                } else {
                    None
                }
            } else {
                None
            };

            let attn_norm =
                load_shard_vec(dev, shard, &format!("blk.{l}.attn_norm.weight"), bytes)?;
            let wq = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_q.weight"), bytes)?;
            let wk = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_k.weight"), bytes)?;
            let wv = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_v.weight"), bytes)?;
            let wo = load_shard_matrix(dev, shard, &format!("blk.{l}.attn_output.weight"), bytes)?;
            let q_norm = load_shard_vec(dev, shard, &format!("blk.{l}.attn_q_norm.weight"), bytes)?;
            let k_norm = load_shard_vec(dev, shard, &format!("blk.{l}.attn_k_norm.weight"), bytes)?;
            let ffn_norm = load_shard_vec(dev, shard, &format!("blk.{l}.ffn_norm.weight"), bytes)?;

            let ffn = if cfg.n_experts == 0 || l < cfg.frontier.n_layer_dense_lead {
                let gate =
                    load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_gate.weight"), bytes)?;
                let up = load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_up.weight"), bytes)?;
                let down =
                    load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_down.weight"), bytes)?;
                if down.cols() != gate.rows() || up.rows() != gate.rows() {
                    return Err(ModelError::Unsupported(format!(
                        "MiniMaxM3 dense layer {l} TP shard shape mismatch: gate={}x{}, up={}x{}, down={}x{}",
                        gate.rows(),
                        gate.cols(),
                        up.rows(),
                        up.cols(),
                        down.rows(),
                        down.cols()
                    )));
                }
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_gate.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_up.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_down.weight"));
                MiniMaxM3FfnWeights::Dense { gate, up, down }
            } else {
                let router =
                    load_shard_matrix(dev, shard, &format!("blk.{l}.ffn_gate_inp.weight"), bytes)?;
                let exp_probs_b =
                    load_shard_opt_vec(dev, shard, &format!("blk.{l}.exp_probs_b.bias"), bytes)?
                        .or(load_shard_opt_vec(
                            dev,
                            shard,
                            &format!("blk.{l}.ffn_exp_probs_b"),
                            bytes,
                        )?);
                let gate_exps = load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                    bytes,
                )?;
                let up_exps = load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_up_exps.weight"),
                    bytes,
                )?;
                let down_exps = load_shard_packed_moe(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_down_exps.weight"),
                    bytes,
                )?;
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_gate_exps.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_up_exps.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_down_exps.weight"));
                let shared_gate = load_shard_opt_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_gate_shexp.weight"),
                    bytes,
                )?;
                let shared_up = load_shard_opt_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_up_shexp.weight"),
                    bytes,
                )?;
                let shared_down = load_shard_opt_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_down_shexp.weight"),
                    bytes,
                )?;
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_up_shexp.weight"));
                shard.advise_dontneed_tensor(&format!("blk.{l}.ffn_down_shexp.weight"));
                MiniMaxM3FfnWeights::PackedMoe {
                    router,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared_gate,
                    shared_up,
                    shared_down,
                }
            };
            shard.advise_dontneed_tensor(&format!("blk.{l}.attn_q.weight"));
            shard.advise_dontneed_tensor(&format!("blk.{l}.attn_k.weight"));
            shard.advise_dontneed_tensor(&format!("blk.{l}.attn_v.weight"));
            shard.advise_dontneed_tensor(&format!("blk.{l}.attn_output.weight"));

            slots[slot_idx] = Some(MiniMaxM3LayerWeights {
                global_layer_idx: l,
                attn_norm,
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
                is_msa,
                ffn_norm,
                ffn,
            });
        }
        Ok(())
    })?;

    let layers = slots
        .into_iter()
        .map(|s| s.expect("layer slot populated"))
        .collect();
    Ok(MiniMaxM3Weights { layers })
}

pub fn load_minimax_m3_weights(
    dev: &UmaDevice,
    gguf: &GgufFile,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<MiniMaxM3Weights> {
    let mm = &cfg.frontier.minimax_m3;
    let layer_range = dist
        .map(|d| d.layer_range.clone())
        .unwrap_or(0..cfg.n_layers);
    let is_tp = dist.is_some_and(|d| d.is_tp());
    let tp_rank = dist.map_or(0, |d| d.rank());
    let tp_ws = dist.map_or(1, |d| d.world_size());

    let mut layers = Vec::with_capacity(layer_range.len());
    for l in layer_range {
        let (iq_names, ik_names, iqn_names, ikn_names) = gguf_indexer_names(l);
        let iq_key = first_gguf_key(gguf, &iq_names);
        let ik_key = first_gguf_key(gguf, &ik_names);
        let iqn_key = first_gguf_key(gguf, &iqn_names);
        let ikn_key = first_gguf_key(gguf, &ikn_names);

        let is_msa = mm.msa_full_pattern.get(l).copied().unwrap_or(false) && iq_key.is_some();
        let iq = if is_msa {
            if let Some(k) = iq_key.as_deref() {
                load_opt_matrix(dev, gguf, k, opts, bytes)?
            } else {
                None
            }
        } else {
            None
        };
        let ik = if is_msa {
            if let Some(k) = ik_key.as_deref() {
                load_opt_matrix(dev, gguf, k, opts, bytes)?
            } else {
                None
            }
        } else {
            None
        };
        let iqn = if is_msa {
            if let Some(k) = iqn_key.as_deref() {
                load_opt_vec(dev, gguf, k, bytes)?
            } else {
                None
            }
        } else {
            None
        };
        let ikn = if is_msa {
            if let Some(k) = ikn_key.as_deref() {
                load_opt_vec(dev, gguf, k, bytes)?
            } else {
                None
            }
        } else {
            None
        };

        let axis0 = if is_tp { Some(0u8) } else { None };
        let axis1 = if is_tp { Some(1u8) } else { None };
        let wq = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("blk.{l}.attn_q.weight"),
            axis0,
            tp_rank,
            tp_ws,
            opts,
            bytes,
        )?;
        let wk = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("blk.{l}.attn_k.weight"),
            axis0,
            tp_rank,
            tp_ws,
            opts,
            bytes,
        )?;
        let wv = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("blk.{l}.attn_v.weight"),
            axis0,
            tp_rank,
            tp_ws,
            opts,
            bytes,
        )?;
        let wo = load_gguf_matrix_sharded(
            dev,
            gguf,
            &format!("blk.{l}.attn_output.weight"),
            axis1,
            tp_rank,
            tp_ws,
            opts,
            bytes,
        )?;

        let ffn = if cfg.n_experts == 0 || l < cfg.frontier.n_layer_dense_lead {
            MiniMaxM3FfnWeights::Dense {
                gate: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("blk.{l}.ffn_gate.weight"),
                    axis0,
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                up: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("blk.{l}.ffn_up.weight"),
                    axis0,
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
                down: load_gguf_matrix_sharded(
                    dev,
                    gguf,
                    &format!("blk.{l}.ffn_down.weight"),
                    axis1,
                    tp_rank,
                    tp_ws,
                    opts,
                    bytes,
                )?,
            }
        } else if is_tp {
            return Err(ModelError::Unsupported(
                "distributed TP MoE on GGUF requires pre-sharded .dubu-shard files (`uma quantize`)"
                    .into(),
            ));
        } else {
            MiniMaxM3FfnWeights::Legacy(load_frontier_ffn_weights(dev, gguf, l, cfg, opts, bytes)?)
        };

        layers.push(MiniMaxM3LayerWeights {
            global_layer_idx: l,
            attn_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_norm.weight"), bytes)?,
            wq,
            wk,
            wv,
            wo,
            q_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_q_norm.weight"), bytes)?,
            k_norm: load_vec(dev, gguf, &format!("blk.{l}.attn_k_norm.weight"), bytes)?,
            index_q_proj: iq,
            index_k_proj: ik,
            index_q_norm: iqn,
            index_k_norm: ikn,
            is_msa,
            ffn_norm: load_vec(dev, gguf, &format!("blk.{l}.ffn_norm.weight"), bytes)?,
            ffn,
        });
    }
    Ok(MiniMaxM3Weights { layers })
}

fn exchange_mm_comm_peer_bf16(
    dev: &UmaDevice,
    comm: &dyn CommBackend,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<bool> {
    if len > 0
        && comm.wire_dtype() == dubu_dist::WireDType::Bf16
        && comm.world_size() >= 2
        && len.is_multiple_of(2)
    {
        uma_quant_kernels::pack_f32_to_bf16_u32(
            dev,
            &scratch.mm_comm_buf,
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

pub(super) fn all_reduce_mm_comm_inplace(
    dev: &UmaDevice,
    comm: &dyn CommBackend,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<Option<GpuBuffer>> {
    if len == 0 {
        return Ok(None);
    }
    if exchange_mm_comm_peer_bf16(dev, comm, scratch, len)? {
        uma_quant_kernels::add_f32_with_bf16_u32(
            dev,
            &scratch.mm_comm_buf,
            &scratch.mm_comm_bf16_rx,
            &scratch.mm_comm_buf,
            len,
        );
        return Ok(None);
    }
    let vals = dev.read_f32(&scratch.mm_comm_buf)?;
    scratch.mm_comm_host.clear();
    scratch.mm_comm_host.extend_from_slice(&vals[..len]);
    comm.all_reduce_sum_f32(&mut scratch.mm_comm_host)
        .map_err(|e| ModelError::Unsupported(e.to_string()))?;
    Ok(Some(dev.create_f32(&scratch.mm_comm_host[..len])))
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    profile: Option<&mut MiniMaxM3DecodeProfile>,
) -> Result<()> {
    gpu_forward_minimax_m3_into_scratch_npu(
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
        profile,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_into_scratch_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    profile: Option<&mut MiniMaxM3DecodeProfile>,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    gpu_forward_minimax_m3_core(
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
        profile,
        None,
        0,
        false,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_verify_last_k_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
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
    gpu_forward_minimax_m3_verify_last_k_into_scratch_npu(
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
pub fn gpu_forward_minimax_m3_verify_last_k_into_scratch_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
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
    gpu_forward_minimax_m3_core(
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
        None,
        verify_k,
        false,
        npu,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_draft_into_scratch(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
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
    gpu_forward_minimax_m3_core(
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
        None,
        0,
        true,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3_scoped(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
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
    gpu_forward_minimax_m3_scoped_npu(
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
pub fn gpu_forward_minimax_m3_scoped_npu(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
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
    gpu_forward_minimax_m3_core(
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
        Some(scoped),
        0,
        false,
        npu,
    )
}

fn try_fused_q8_0_gate_up_swiglu_oai_b1(
    dev: &UmaDevice,
    gate: &WeightMatrix,
    up: &WeightMatrix,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    alpha: f32,
    limit: f32,
) -> bool {
    if batch != 1 || !dev.supports_f16 || !x.len.is_multiple_of(4) {
        return false;
    }
    if let (
        WeightMatrix::Q8_0SoA {
            qs: g_qs,
            scales: g_sc,
            rows: gr,
            cols: gc,
            qs_row_stride_u32: g_qs_stride,
            scales_per_row_u32: g_sc_stride,
        },
        WeightMatrix::Q8_0SoA {
            qs: u_qs,
            scales: u_sc,
            rows: ur,
            cols: uc,
            qs_row_stride_u32: u_qs_stride,
            scales_per_row_u32: u_sc_stride,
        },
    ) = (gate, up)
        && gr == ur
        && gc == uc
        && g_qs_stride == u_qs_stride
        && g_sc_stride == u_sc_stride
        && gc.is_multiple_of(32)
        && g_qs.len.is_multiple_of(4)
        && u_qs.len.is_multiple_of(4)
        && g_qs_stride.is_multiple_of(4)
    {
        dubu_kernels::gemv::gemv_q8_0_soa_gate_up_swiglu_oai_b1(
            dev,
            g_qs,
            g_sc,
            u_qs,
            u_sc,
            x,
            out,
            *gr,
            *gc,
            *g_qs_stride,
            *g_sc_stride,
            alpha,
            limit,
        );
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn gpu_forward_minimax_m3_core(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
    dist: Option<&DistContext>,
    mut profile: Option<&mut MiniMaxM3DecodeProfile>,
    mut scoped: Option<&mut ScopedRunControl<'_>>,
    verify_k: usize,
    draft_only: bool,
    npu: Option<&dubu_npu::NpuSession>,
) -> Result<()> {
    let t_total = Instant::now();
    let launch_start = dev.launch_count();
    let comm_bytes_start = dist
        .map(|d| {
            let s = d.comm.stats();
            s.tx_bytes + s.rx_bytes
        })
        .unwrap_or(0);

    let mut owned_prof =
        if profile.is_none() && scoped.as_ref().is_some_and(|s| s.opts.sync_profile) {
            Some(MiniMaxM3DecodeProfile::default())
        } else {
            None
        };
    let mut profile: Option<&mut MiniMaxM3DecodeProfile> = match profile.take() {
        Some(p) => Some(p),
        None => owned_prof.as_mut(),
    };

    let batch = tokens.len();
    let h = cfg.hidden_size;
    let npu_prefill =
        npu.filter(|n| batch > 1 && batch >= n.config.effective_prefill_min_batch() && !draft_only);
    let hd = cfg.head_dim;
    let eps = cfg.rms_norm_eps;
    let mm = &cfg.frontier.minimax_m3;
    let max_len = kv.config.max_blocks * kv.config.block_size;
    kv.ensure_capacity(dev, seq, start_pos + batch)?;

    let is_tp = dist.is_some_and(|d| d.is_tp());
    let is_pp = dist.is_some_and(|d| d.is_pp());
    let rank = dist.map_or(0, |d| d.rank());
    let world_size = dist.map_or(1, |d| d.world_size());
    let is_q4h = kv.config.dtype.uses_fwht();
    let v_q_bits = kv.config.dtype.v_q_bits();
    let bsize = mm.msa_block_size.max(1);
    let total_tokens = start_pos + batch;

    if is_tp || is_pp {
        scratch.ensure_mm_comm_buf(dev, batch * h);
    }

    let run_embed = scoped.as_ref().is_none_or(|s| s.opts.run_embed);
    let run_lm_head = scoped.as_ref().is_none_or(|s| s.opts.run_lm_head);
    let capture_hidden = scoped.as_ref().is_some_and(|s| s.opts.capture_layer_hidden);

    // 1. Token Embedding or PP Stage Receive
    if run_embed {
        let t_emb = Instant::now();
        if is_pp && rank > 0 {
            let d = dist.unwrap();
            let res_buf = scratch.residual.clone();
            crate::arch::dist_pp_recv_residual(
                dev,
                &*d.comm,
                rank - 1,
                0x4D4D_0001,
                &res_buf,
                scratch,
                batch * h,
            )?;
        } else {
            let tok_buf = scratch.upload_tokens_in_place(dev, tokens);
            if let Some(d) = dist
                && d.vocab_sharded
            {
                token_embd.embed_gather_sharded(
                    dev,
                    &tok_buf,
                    &scratch.mm_comm_buf,
                    batch,
                    d.vocab_offset,
                    d.local_vocab,
                );
                let reduced_fb = all_reduce_mm_comm_inplace(dev, &*d.comm, scratch, batch * h)?;
                let reduced = reduced_fb.as_ref().unwrap_or(&scratch.mm_comm_buf);
                copy_slice(dev, reduced, &scratch.residual, 0, 0, batch * h);
            } else {
                token_embd.embed_gather(dev, &tok_buf, &scratch.residual, batch);
            }
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.embed_ms += t_emb.elapsed().as_secs_f64() * 1e3;
            }
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += token_embd.gpu_bytes();
        }
    }

    let rot_dim = cfg.frontier.rope_dim.min(hd);
    let attn_scale = cfg.frontier.attn_scale.unwrap_or(1.0 / (hd as f32).sqrt());
    let n_blocks = total_tokens.div_ceil(bsize);
    let alpha = cfg.frontier.swiglu_oai_alpha;
    let limit = cfg.frontier.swiglu_oai_limit;

    let mut prev_ffn_peer_bf16 = false;

    for layer in &weights.layers {
        let gl = layer.global_layer_idx;
        if let Some(sc) = scoped.as_ref()
            && !sc.should_run_layer(gl)
        {
            continue;
        }
        let layer_prof_before = profile.as_deref().cloned();
        let layer_launches_before = dev.launch_count();
        let layer_t0 = Instant::now();

        let local_nh = layer.wq.rows() / hd;
        let local_nkv = layer.wk.rows() / hd;
        let kv_head_offset = if is_tp { rank * local_nkv } else { 0 };

        // Step A + B: Attention RMSNorm (+ fused previous-layer FFN AllReduce residual add + FWHT if needed)
        let t_qkv = Instant::now();
        let any_qkv_fwht = layer.wq.expects_fwht_input()
            || layer.wk.expects_fwht_input()
            || layer.wv.expects_fwht_input();
        let can_qkv_b1_dp4a = batch == 1
            && !draft_only
            && h.is_multiple_of(32)
            && scratch.x_q8_qs_alt.len >= (h / 4).next_multiple_of(4)
            && scratch.x_q8_scales_alt.len >= h / 32
            && scratch.x_q8_sums_alt.len >= h / 32
            && (layer.wq.supports_fwht_q8_1_dp4a(dev)
                || layer.wk.supports_fwht_q8_1_dp4a(dev)
                || layer.wv.supports_fwht_q8_1_dp4a(dev));
        let any_qkv_f32_fwht = [&layer.wq, &layer.wk, &layer.wv].into_iter().any(|w| {
            w.expects_fwht_input() && !(can_qkv_b1_dp4a && w.supports_fwht_q8_1_dp4a(dev))
        });
        let mut attn_fwht_q8_alt_ready = false;
        if prev_ffn_peer_bf16 {
            prev_ffn_peer_bf16 = false;
            if can_qkv_b1_dp4a && !any_qkv_f32_fwht {
                norm::fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
                    dev,
                    &scratch.residual,
                    Some(&scratch.mm_comm_buf),
                    Some(&scratch.mm_comm_bf16_rx),
                    &layer.attn_norm,
                    &scratch.normed,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    1,
                    h,
                    eps,
                );
                attn_fwht_q8_alt_ready = true;
            } else if any_qkv_fwht {
                norm::fused_add_comm_bf16_rms_norm_fwht(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    &layer.attn_norm,
                    &scratch.normed,
                    &scratch.mm_normed_fwht,
                    batch,
                    h,
                    eps,
                );
            } else {
                norm::fused_add_comm_bf16_rms_norm(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    &layer.attn_norm,
                    &scratch.normed,
                    batch,
                    h,
                    eps,
                );
            }
        } else if can_qkv_b1_dp4a && !any_qkv_f32_fwht {
            norm::rms_norm_fwht_q8_1_blocksum(
                dev,
                &scratch.residual,
                &layer.attn_norm,
                &scratch.normed,
                &scratch.x_q8_qs_alt,
                &scratch.x_q8_scales_alt,
                &scratch.x_q8_sums_alt,
                1,
                h,
                eps,
            );
            attn_fwht_q8_alt_ready = true;
        } else if any_qkv_fwht {
            norm::rms_norm_fwht(
                dev,
                &scratch.residual,
                &layer.attn_norm,
                &scratch.normed,
                &scratch.mm_normed_fwht,
                batch,
                h,
                eps,
            );
        } else {
            norm::rms_norm(
                dev,
                &scratch.residual,
                &layer.attn_norm,
                &scratch.normed,
                batch,
                h,
                eps,
            );
        }
        let mut normed_q8_ready = false;
        if !attn_fwht_q8_alt_ready
            && npu_prefill.is_some_and(|n| {
                n.should_parallel_split_gemm(
                    dubu_core::DType::F16,
                    batch,
                    layer.wk.rows(),
                    layer.wk.cols(),
                ) || n.should_offload_prefill_gemm(
                    dubu_core::DType::F16,
                    batch,
                    layer.wq.rows(),
                    layer.wq.cols(),
                ) || n.should_offload_prefill_gemm(
                    dubu_core::DType::F16,
                    batch,
                    layer.wk.rows(),
                    layer.wk.cols(),
                ) || n.should_offload_prefill_gemm(
                    dubu_core::DType::F16,
                    batch,
                    layer.wv.rows(),
                    layer.wv.cols(),
                )
            })
        {
            layer.wq.linear_maybe_npu(
                dev,
                npu_prefill,
                &scratch.normed,
                &scratch.q,
                &scratch.partial_scratch,
                batch,
            );
            crate::npu_bridge::linear_pair_gpu_npu(
                dev,
                npu_prefill,
                &layer.wk,
                &layer.wv,
                &scratch.normed,
                &scratch.k,
                &scratch.v,
                &scratch.partial_scratch,
                batch,
                false,
            );
        } else {
            if attn_fwht_q8_alt_ready
                && layer.wq.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.q,
                )
            {
            } else if layer.wq.expects_fwht_input() {
                if draft_only {
                    layer.wq.linear_draft_pre_fwht(
                        dev,
                        &scratch.mm_normed_fwht,
                        &scratch.q,
                        &scratch.partial_scratch,
                        batch,
                    );
                } else {
                    layer.wq.linear_pre_fwht(
                        dev,
                        &scratch.mm_normed_fwht,
                        &scratch.q,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
            } else {
                layer.wq.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.q,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            }
            if attn_fwht_q8_alt_ready
                && layer.wk.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.k,
                )
            {
            } else if layer.wk.expects_fwht_input() {
                layer.wk.linear_pre_fwht(
                    dev,
                    &scratch.mm_normed_fwht,
                    &scratch.k,
                    &scratch.partial_scratch,
                    batch,
                );
            } else {
                layer.wk.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.k,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
                normed_q8_ready = true;
            }
            if attn_fwht_q8_alt_ready
                && layer.wv.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    &scratch.x_q8_qs_alt,
                    &scratch.x_q8_scales_alt,
                    &scratch.x_q8_sums_alt,
                    &scratch.v,
                )
            {
            } else if layer.wv.expects_fwht_input() {
                layer.wv.linear_pre_fwht(
                    dev,
                    &scratch.mm_normed_fwht,
                    &scratch.v,
                    &scratch.partial_scratch,
                    batch,
                );
            } else if normed_q8_ready {
                layer.wv.linear_with_q8_1_reuse_x_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            } else {
                layer.wv.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.normed,
                    &scratch.v,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            }
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.attn_norm_qkv_ms += t_qkv.elapsed().as_secs_f64() * 1e3;
            }
        }

        // Step C: RoPE + KV write + MSA Indexer + Attention + O_proj
        if is_q4h {
            let v_row_stride_u32 = kv.config.layer_v_row_stride_u32(gl);
            let t_rope = Instant::now();
            rope::fused_rope_fwht_kv_asym_write(
                dev,
                &scratch.q,
                &scratch.k,
                &scratch.v,
                Some(&layer.q_norm),
                Some(&layer.k_norm),
                &scratch.mm_q_rot,
                &seq.gpu_table,
                &kv.k_layers[gl],
                &kv.v_layers[gl],
                start_pos,
                batch,
                local_nh,
                local_nkv,
                hd,
                rot_dim,
                kv.config.block_size,
                kv.layer_row_strides[gl],
                v_row_stride_u32,
                cfg.rope_theta,
                eps,
                cfg.rope_neox,
                v_q_bits,
            );
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.rope_kv_write_ms += t_rope.elapsed().as_secs_f64() * 1e3;
                }
            }

            let t_idx = Instant::now();
            let mut msa_ready = false;
            if layer.is_msa
                && let (Some(iq_proj), Some(ik_proj)) = (&layer.index_q_proj, &layer.index_k_proj)
            {
                let idim = mm.msa_indexer_dim;
                let n_iq_heads = iq_proj.rows() / idim;
                let k_sel = mm.msa_top_k.max(1);
                let need_msa = total_tokens > k_sel * bsize;
                let iq_heads_run = if need_msa { n_iq_heads } else { 0 };
                if need_msa {
                    if normed_q8_ready {
                        iq_proj.linear_with_q8_1_reuse_x(
                            dev,
                            &scratch.normed,
                            &scratch.mm_iq,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            batch,
                        );
                    } else {
                        iq_proj.linear_with_q8_1(
                            dev,
                            &scratch.normed,
                            &scratch.mm_iq,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            batch,
                        );
                        normed_q8_ready = true;
                    }
                }
                if normed_q8_ready {
                    ik_proj.linear_with_q8_1_reuse_x(
                        dev,
                        &scratch.normed,
                        &scratch.mm_ik,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                    );
                } else {
                    ik_proj.linear_with_q8_1(
                        dev,
                        &scratch.normed,
                        &scratch.mm_ik,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                    );
                }
                if let (Some(iqn), Some(ikn)) = (&layer.index_q_norm, &layer.index_k_norm) {
                    rope::fused_msa_ik_norm_rope_q4h_write(
                        dev,
                        &scratch.mm_iq,
                        &scratch.mm_ik,
                        iqn,
                        ikn,
                        &scratch.mm_iq_rot,
                        &seq.gpu_table,
                        &kv.indexer_k_layers[gl],
                        start_pos,
                        batch,
                        iq_heads_run,
                        idim,
                        rot_dim.min(idim),
                        kv.config.block_size,
                        kv.indexer_row_strides[gl],
                        cfg.rope_theta,
                        eps,
                        cfg.rope_neox,
                    );
                } else {
                    if need_msa && let Some(iqn) = &layer.index_q_norm {
                        let tmp = dev.empty_f32(batch * n_iq_heads * idim);
                        norm::rms_norm(
                            dev,
                            &scratch.mm_iq,
                            iqn,
                            &tmp,
                            batch * n_iq_heads,
                            idim,
                            eps,
                        );
                        copy_slice(dev, &tmp, &scratch.mm_iq, 0, 0, batch * n_iq_heads * idim);
                    }
                    if let Some(ikn) = &layer.index_k_norm {
                        let tmp = dev.empty_f32(batch * idim);
                        norm::rms_norm(dev, &scratch.mm_ik, ikn, &tmp, batch, idim, eps);
                        copy_slice(dev, &tmp, &scratch.mm_ik, 0, 0, batch * idim);
                    }
                    rope::fused_msa_ik_rope_q4h_write(
                        dev,
                        &scratch.mm_iq,
                        &scratch.mm_ik,
                        &scratch.mm_iq_rot,
                        &seq.gpu_table,
                        &kv.indexer_k_layers[gl],
                        start_pos,
                        batch,
                        iq_heads_run,
                        idim,
                        rot_dim.min(idim),
                        kv.config.block_size,
                        kv.indexer_row_strides[gl],
                        cfg.rope_theta,
                        eps,
                        cfg.rope_neox,
                    );
                }

                // Only run MSA scoring + GPU top-K when total tokens exceed `top_k * block_size`.
                if need_msa {
                    let iq_offset = if is_tp && n_iq_heads > local_nkv {
                        kv_head_offset
                    } else {
                        0
                    };
                    scratch.ensure_mm_msa_scores(
                        dev,
                        batch * local_nkv * n_blocks,
                        batch * local_nkv * k_sel,
                    );
                    indexer::msa_score_blocks_q4h(
                        dev,
                        &scratch.mm_iq_rot,
                        &seq.gpu_table,
                        &kv.indexer_k_layers[gl],
                        &scratch.mm_msa_scores,
                        batch,
                        start_pos,
                        n_iq_heads,
                        iq_offset,
                        local_nkv,
                        idim,
                        kv.config.block_size,
                        kv.indexer_row_strides[gl],
                        bsize,
                        n_blocks,
                        mm.msa_local_blocks,
                    );
                    if n_blocks > 512 {
                        let st_need = batch * local_nkv * n_blocks.div_ceil(256) * k_sel;
                        scratch.ensure_mm_msa_stage(dev, st_need);
                    }
                    indexer::msa_topk_blocks_gpu_ex(
                        dev,
                        &scratch.mm_msa_scores,
                        &scratch.mm_msa_sel_blocks,
                        Some((&scratch.mm_msa_stage_vals, &scratch.mm_msa_stage_idxs)),
                        batch,
                        local_nkv,
                        n_blocks,
                        k_sel,
                    );
                    msa_ready = true;
                }
            }
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.indexer_ms += t_idx.elapsed().as_secs_f64() * 1e3;
                }
            }

            let t_attn = Instant::now();
            let n_splits = if batch <= 8 && total_tokens >= 512 {
                16
            } else if batch <= 8 && total_tokens >= 256 {
                8
            } else if batch <= 8 && total_tokens >= 64 {
                4
            } else {
                1
            };
            if msa_ready {
                if v_q_bits != 4 {
                    return Err(ModelError::Unsupported(format!(
                        "MSA sparse attention requires 4-bit V KV cache (Q4H), got {:?}",
                        kv.config.dtype
                    )));
                }
                let k_sel = mm.msa_top_k.max(1);
                let sp = n_splits.max(1);
                scratch.ensure_mm_attn_partial(
                    dev,
                    batch * local_nh * sp * hd,
                    batch * local_nh * sp * 2,
                );
                uma_quant_kernels::sparse_flash_attention_kv_q4h_split(
                    dev,
                    &scratch.mm_q_rot,
                    &scratch.mm_msa_sel_blocks,
                    &seq.gpu_table,
                    &kv.k_layers[gl],
                    &kv.v_layers[gl],
                    &scratch.mm_attn_partial_out,
                    &scratch.mm_attn_partial_ml,
                    &scratch.mm_attn_out_rot,
                    batch,
                    start_pos,
                    local_nh,
                    local_nkv,
                    hd,
                    kv.config.block_size,
                    bsize,
                    k_sel,
                    kv.layer_row_strides[gl],
                    attn_scale,
                    sp,
                );
            } else if v_q_bits != 4 {
                let sp = n_splits.max(1);
                if sp > 1 {
                    scratch.ensure_mm_attn_partial(
                        dev,
                        batch * local_nh * sp * hd,
                        batch * local_nh * sp * 2,
                    );
                }
                let (po, pm) = if sp > 1 {
                    (
                        Some(&scratch.mm_attn_partial_out),
                        Some(&scratch.mm_attn_partial_ml),
                    )
                } else {
                    (None, None)
                };
                let v_row_stride_u32 = kv.config.layer_v_row_stride_u32(gl);
                if v_q_bits == 3 {
                    uma_quant_v3_kernels::flash_attention_kv_k4v3h_ex(
                        dev,
                        &scratch.mm_q_rot,
                        &seq.gpu_table,
                        &kv.k_layers[gl],
                        &kv.v_layers[gl],
                        &scratch.mm_attn_out_rot,
                        po,
                        pm,
                        batch,
                        start_pos,
                        local_nh,
                        local_nkv,
                        hd,
                        kv.config.block_size,
                        kv.layer_row_strides[gl],
                        v_row_stride_u32,
                        attn_scale,
                        0,
                    );
                } else {
                    uma_quant_v3_kernels::flash_attention_kv_k4v2h_ex(
                        dev,
                        &scratch.mm_q_rot,
                        &seq.gpu_table,
                        &kv.k_layers[gl],
                        &kv.v_layers[gl],
                        &scratch.mm_attn_out_rot,
                        po,
                        pm,
                        batch,
                        start_pos,
                        local_nh,
                        local_nkv,
                        hd,
                        kv.config.block_size,
                        kv.layer_row_strides[gl],
                        v_row_stride_u32,
                        attn_scale,
                        0,
                    );
                }
            } else if n_splits == 1 {
                uma_quant_kernels::flash_attention_kv_q4h(
                    dev,
                    &scratch.mm_q_rot,
                    &seq.gpu_table,
                    &kv.k_layers[gl],
                    &kv.v_layers[gl],
                    &scratch.mm_attn_out_rot,
                    batch,
                    start_pos,
                    local_nh,
                    local_nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[gl],
                    attn_scale,
                );
            } else {
                scratch.ensure_mm_attn_partial(
                    dev,
                    batch * local_nh * n_splits * hd,
                    batch * local_nh * n_splits * 2,
                );
                uma_quant_kernels::flash_attention_kv_q4h_split(
                    dev,
                    &scratch.mm_q_rot,
                    &seq.gpu_table,
                    &kv.k_layers[gl],
                    &kv.v_layers[gl],
                    &scratch.mm_attn_partial_out,
                    &scratch.mm_attn_partial_ml,
                    &scratch.mm_attn_out_rot,
                    batch,
                    start_pos,
                    local_nh,
                    local_nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[gl],
                    attn_scale,
                    n_splits,
                );
            }
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.attn_ms += t_attn.elapsed().as_secs_f64() * 1e3;
                }
            }

            let t_o = Instant::now();
            let o_dst = if is_tp {
                &scratch.mm_comm_buf
            } else {
                &scratch.x
            };
            if layer.wo.expects_fwht_input() {
                if draft_only {
                    layer.wo.linear_draft_pre_fwht(
                        dev,
                        &scratch.mm_attn_out_rot,
                        o_dst,
                        &scratch.partial_scratch,
                        batch,
                    );
                } else {
                    layer.wo.linear_pre_fwht(
                        dev,
                        &scratch.mm_attn_out_rot,
                        o_dst,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
            } else {
                uma_quant_kernels::fwht_rows_block32(
                    dev,
                    &scratch.mm_attn_out_rot,
                    &scratch.attn_out,
                    batch * local_nh * hd,
                );
                layer.wo.linear(
                    dev,
                    &scratch.attn_out,
                    o_dst,
                    &scratch.partial_scratch,
                    batch,
                );
            }
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.o_proj_ms += t_o.elapsed().as_secs_f64() * 1e3;
                }
            }
        } else {
            // Legacy F16 / Q8_0 KV cache path
            let t_rope = Instant::now();
            let mut rcfg = rope::RopeConfig::standard(hd, cfg.rope_theta, cfg.rope_neox);
            rcfg.rot_dim = rot_dim;
            rope::fused_rope_kv_write_ex(
                dev,
                &scratch.q,
                &scratch.k,
                &scratch.v,
                Some(&layer.q_norm),
                Some(&layer.k_norm),
                &seq.gpu_table,
                &kv.k_layers[gl],
                &kv.v_layers[gl],
                start_pos,
                batch,
                local_nh,
                local_nkv,
                hd,
                kv.config.block_size,
                kv.layer_row_strides[gl],
                eps,
                kv.config.dtype.is_q8(),
                rcfg,
            );
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.rope_kv_write_ms += t_rope.elapsed().as_secs_f64() * 1e3;
                }
            }

            let t_idx = Instant::now();
            let mut legacy_sparse: Option<(GpuBuffer, GpuBuffer, usize)> = None;
            if layer.is_msa
                && let (Some(iq_proj), Some(ik_proj)) = (&layer.index_q_proj, &layer.index_k_proj)
            {
                let idim = mm.msa_indexer_dim;
                let n_iq_heads = iq_proj.rows() / idim;
                let need_msa = total_tokens > mm.msa_top_k.max(1) * bsize;
                let iq_buf = &scratch.mm_iq;
                let ik_buf = &scratch.mm_ik;
                if need_msa {
                    iq_proj.linear(
                        dev,
                        &scratch.normed,
                        iq_buf,
                        &scratch.partial_scratch,
                        batch,
                    );
                }
                ik_proj.linear(
                    dev,
                    &scratch.normed,
                    ik_buf,
                    &scratch.partial_scratch,
                    batch,
                );
                if need_msa && let Some(iqn) = &layer.index_q_norm {
                    let tmp = dev.empty_f32(batch * n_iq_heads * idim);
                    norm::rms_norm(dev, iq_buf, iqn, &tmp, batch * n_iq_heads, idim, eps);
                    copy_slice(dev, &tmp, iq_buf, 0, 0, batch * n_iq_heads * idim);
                }
                if let Some(ikn) = &layer.index_k_norm {
                    let tmp = dev.empty_f32(batch * idim);
                    norm::rms_norm(dev, ik_buf, ikn, &tmp, batch, idim, eps);
                    copy_slice(dev, &tmp, ik_buf, 0, 0, batch * idim);
                }
                let mut idx_rcfg = rope::RopeConfig::standard(idim, cfg.rope_theta, cfg.rope_neox);
                idx_rcfg.rot_dim = rot_dim.min(idim);
                if need_msa {
                    rope::rope_apply_inplace(
                        dev, iq_buf, start_pos, batch, n_iq_heads, idim, idx_rcfg,
                    );
                }
                rope::rope_apply_inplace(dev, ik_buf, start_pos, batch, 1, idim, idx_rcfg);

                let ik_cache = seq
                    .indexer_k_raw
                    .entry(gl)
                    .or_insert_with(|| dev.zeros_f32(max_len * idim))
                    .clone();
                copy_slice(dev, ik_buf, &ik_cache, 0, start_pos * idim, batch * idim);

                if need_msa {
                    let iq_local = if n_iq_heads == local_nkv || kv_head_offset == 0 {
                        iq_buf.clone()
                    } else {
                        let tmp = dev.empty_f32(batch * local_nkv * idim);
                        for t in 0..batch {
                            copy_slice(
                                dev,
                                iq_buf,
                                &tmp,
                                (t * n_iq_heads + kv_head_offset) * idim,
                                t * local_nkv * idim,
                                local_nkv * idim,
                            );
                        }
                        tmp
                    };
                    let k_sel = mm.msa_top_k.max(1);
                    scratch.ensure_mm_msa_scores(
                        dev,
                        batch * local_nkv * n_blocks,
                        batch * local_nkv * k_sel,
                    );
                    indexer::msa_score_blocks(
                        dev,
                        &iq_local,
                        &ik_cache,
                        &scratch.mm_msa_scores,
                        batch,
                        start_pos,
                        local_nkv,
                        idim,
                        bsize,
                        n_blocks,
                        mm.msa_local_blocks,
                    );
                    if n_blocks > 512 {
                        let st_need = batch * local_nkv * n_blocks.div_ceil(256) * k_sel;
                        scratch.ensure_mm_msa_stage(dev, st_need);
                    }
                    indexer::msa_topk_blocks_gpu_ex(
                        dev,
                        &scratch.mm_msa_scores,
                        &scratch.mm_msa_sel_blocks,
                        Some((&scratch.mm_msa_stage_vals, &scratch.mm_msa_stage_idxs)),
                        batch,
                        local_nkv,
                        n_blocks,
                        k_sel,
                    );
                    let max_sel = (k_sel * bsize).min(total_tokens).max(1);
                    scratch.ensure_mm_msa_legacy_sel(
                        dev,
                        batch * local_nkv * max_sel,
                        batch * local_nkv,
                    );
                    indexer::msa_expand_topk_blocks_to_pos(
                        dev,
                        &scratch.mm_msa_sel_blocks,
                        &scratch.mm_msa_sel_pos,
                        &scratch.mm_msa_sel_cnt,
                        batch,
                        start_pos,
                        local_nkv,
                        bsize,
                        k_sel,
                        max_sel,
                    );
                    legacy_sparse = Some((
                        scratch.mm_msa_sel_pos.clone(),
                        scratch.mm_msa_sel_cnt.clone(),
                        max_sel,
                    ));
                }
            }
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.indexer_ms += t_idx.elapsed().as_secs_f64() * 1e3;
                }
            }

            let t_attn = Instant::now();
            if let Some((g_sel, g_cnt, max_sel)) = legacy_sparse {
                attention::sparse_flash_attention(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[gl],
                    &kv.v_layers[gl],
                    &g_sel,
                    &g_cnt,
                    &scratch.attn_out,
                    batch,
                    local_nh,
                    local_nkv,
                    local_nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[gl],
                    max_sel,
                    kv.config.dtype.is_q8(),
                    attention::AttnConfig {
                        scale: attn_scale,
                        window_size: 0,
                        sinks: None,
                    },
                );
            } else {
                attention::flash_attention_ex(
                    dev,
                    &scratch.q,
                    &seq.gpu_table,
                    &kv.k_layers[gl],
                    &kv.v_layers[gl],
                    &scratch.attn_out,
                    start_pos,
                    batch,
                    local_nh,
                    local_nkv,
                    hd,
                    kv.config.block_size,
                    kv.layer_row_strides[gl],
                    kv.config.dtype.is_q8(),
                    attention::AttnConfig {
                        scale: attn_scale,
                        window_size: 0,
                        sinks: None,
                    },
                );
            }
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.attn_ms += t_attn.elapsed().as_secs_f64() * 1e3;
                }
            }

            let t_o = Instant::now();
            let o_dst = if is_tp {
                &scratch.mm_comm_buf
            } else {
                &scratch.x
            };
            if npu_prefill.is_some() {
                layer.wo.linear_maybe_npu(
                    dev,
                    npu_prefill,
                    &scratch.attn_out,
                    o_dst,
                    &scratch.partial_scratch,
                    batch,
                );
            } else {
                layer.wo.linear_with_q8_1_blocksum(
                    dev,
                    &scratch.attn_out,
                    o_dst,
                    &scratch.partial_scratch,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    &scratch.x_q8_sums,
                    batch,
                );
            }
            if profile.is_some() {
                let _ = dev.sync();
                if let Some(p) = profile.as_mut() {
                    p.o_proj_ms += t_o.elapsed().as_secs_f64() * 1e3;
                }
            }
        }

        // Step D: TP AllReduce #1 (Attention output)
        let ffn_needs_fwht = layer.ffn.expects_fwht_input();
        let mut attn_peer_bf16 = false;
        let attn_delta_buf = if is_tp {
            let t_c = Instant::now();
            let d = dist.unwrap();
            let reduced_fb = if exchange_mm_comm_peer_bf16(dev, &*d.comm, scratch, batch * h)? {
                attn_peer_bf16 = true;
                None
            } else {
                all_reduce_mm_comm_inplace(dev, &*d.comm, scratch, batch * h)?
            };
            if let Some(p) = profile.as_mut() {
                p.comm_attn_ms += t_c.elapsed().as_secs_f64() * 1e3;
            }
            reduced_fb
        } else {
            None
        };
        let attn_delta = attn_delta_buf.as_ref().unwrap_or(if is_tp {
            &scratch.mm_comm_buf
        } else {
            &scratch.x
        });

        // Step E: Fused Residual Add + FFN Norm (+ FWHT)
        let t_fn = Instant::now();
        let (can_ffn_b1_dp4a, ffn_needs_f32_fwht) = if batch == 1
            && !draft_only
            && h.is_multiple_of(32)
            && scratch.x_q8_qs_alt.len >= (h / 4).next_multiple_of(4)
            && scratch.x_q8_scales_alt.len >= h / 32
            && scratch.x_q8_sums_alt.len >= h / 32
        {
            match &layer.ffn {
                MiniMaxM3FfnWeights::Dense { gate, up, .. } => {
                    let dp4a = gate.supports_fwht_q8_1_dp4a(dev) || up.supports_fwht_q8_1_dp4a(dev);
                    let f32_fwht = [gate, up].into_iter().any(|w| {
                        w.expects_fwht_input() && !(dp4a && w.supports_fwht_q8_1_dp4a(dev))
                    });
                    (dp4a, f32_fwht)
                }
                MiniMaxM3FfnWeights::PackedMoe {
                    gate_exps,
                    up_exps,
                    down_exps,
                    shared_gate,
                    shared_up,
                    ..
                } => {
                    let routed_b1 =
                        super::packed_moe_supports_b1_blocksum(dev, gate_exps, up_exps, down_exps);
                    let sh_g_dp4a = shared_gate
                        .as_ref()
                        .is_some_and(|w| w.supports_fwht_q8_1_dp4a(dev));
                    let sh_u_dp4a = shared_up
                        .as_ref()
                        .is_some_and(|w| w.supports_fwht_q8_1_dp4a(dev));
                    let dp4a = routed_b1 || sh_g_dp4a || sh_u_dp4a;
                    let f32_fwht = (gate_exps.expects_fwht_input() && !routed_b1)
                        || shared_gate.as_ref().is_some_and(|w| {
                            w.expects_fwht_input() && !w.supports_fwht_q8_1_dp4a(dev)
                        })
                        || shared_up.as_ref().is_some_and(|w| {
                            w.expects_fwht_input() && !w.supports_fwht_q8_1_dp4a(dev)
                        });
                    (dp4a, f32_fwht)
                }
                MiniMaxM3FfnWeights::Legacy(_) => (false, ffn_needs_fwht),
            }
        } else {
            (false, ffn_needs_fwht)
        };
        let mut ffn_fwht_q8_alt_ready = false;
        if ffn_needs_fwht {
            if can_ffn_b1_dp4a && !ffn_needs_f32_fwht {
                if attn_peer_bf16 {
                    norm::fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &scratch.residual,
                        Some(&scratch.mm_comm_buf),
                        Some(&scratch.mm_comm_bf16_rx),
                        &layer.ffn_norm,
                        &scratch.normed,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        1,
                        h,
                        eps,
                    );
                } else {
                    norm::fused_add_rms_norm_fwht_q8_1_blocksum(
                        dev,
                        &scratch.residual,
                        attn_delta,
                        &layer.ffn_norm,
                        &scratch.normed,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        1,
                        h,
                        eps,
                    );
                }
                ffn_fwht_q8_alt_ready = true;
            } else if attn_peer_bf16 {
                norm::fused_add_comm_bf16_rms_norm_fwht(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    &layer.ffn_norm,
                    &scratch.normed,
                    &scratch.mm_normed_fwht,
                    batch,
                    h,
                    eps,
                );
            } else {
                norm::fused_add_rms_norm_fwht(
                    dev,
                    &scratch.residual,
                    attn_delta,
                    &layer.ffn_norm,
                    &scratch.normed,
                    &scratch.mm_normed_fwht,
                    batch,
                    h,
                    eps,
                );
            }
        } else if attn_peer_bf16 {
            norm::fused_add_comm_bf16_rms_norm(
                dev,
                &scratch.residual,
                &scratch.mm_comm_buf,
                &scratch.mm_comm_bf16_rx,
                &layer.ffn_norm,
                &scratch.normed,
                batch,
                h,
                eps,
            );
        } else {
            norm::fused_add_rms_norm(
                dev,
                &scratch.residual,
                attn_delta,
                &layer.ffn_norm,
                &scratch.normed,
                batch,
                h,
                eps,
            );
        }
        if profile.is_some() {
            let _ = dev.sync();
            if let Some(p) = profile.as_mut() {
                p.ffn_norm_ms += t_fn.elapsed().as_secs_f64() * 1e3;
            }
        }

        // Step F: Dense Lead or Packed MoE + Shared Expert
        let _wmma_min = moe::moe_wmma_min_batch();
        if batch >= 2 && cfg.n_experts > 0 {
            scratch.ensure_mm_moe_slot_out(dev, batch * cfg.n_experts_used * h);
        }
        let ffn_dst = if is_tp {
            &scratch.mm_comm_buf
        } else {
            &scratch.x
        };
        match &layer.ffn {
            MiniMaxM3FfnWeights::Dense { gate, up, down } => {
                let t_sh = Instant::now();
                if npu_prefill.is_some_and(|n| {
                    n.should_parallel_split_gemm(
                        dubu_core::DType::F16,
                        batch,
                        gate.rows(),
                        gate.cols(),
                    ) || n.should_offload_prefill_gemm(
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
                    activation::fused_swiglu_oai(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        batch * gate.rows(),
                        alpha,
                        limit,
                    );
                } else if !try_fused_q8_0_gate_up_swiglu_oai_b1(
                    dev,
                    gate,
                    up,
                    &scratch.normed,
                    &scratch.gate,
                    batch,
                    alpha,
                    limit,
                ) {
                    let mut ffn_q8_ready = false;
                    if ffn_fwht_q8_alt_ready
                        && gate.linear_prequantized_fwht_q8_1_blocksum(
                            dev,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            &scratch.gate,
                        )
                    {
                    } else if gate.expects_fwht_input() {
                        gate.linear_pre_fwht(
                            dev,
                            &scratch.mm_normed_fwht,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            batch,
                        );
                    } else {
                        gate.linear_with_q8_1_blocksum(
                            dev,
                            &scratch.normed,
                            &scratch.gate,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            batch,
                        );
                        ffn_q8_ready = true;
                    }
                    if ffn_fwht_q8_alt_ready
                        && up.linear_prequantized_fwht_q8_1_blocksum(
                            dev,
                            &scratch.x_q8_qs_alt,
                            &scratch.x_q8_scales_alt,
                            &scratch.x_q8_sums_alt,
                            &scratch.up,
                        )
                    {
                    } else if up.expects_fwht_input() {
                        up.linear_pre_fwht(
                            dev,
                            &scratch.mm_normed_fwht,
                            &scratch.up,
                            &scratch.partial_scratch,
                            batch,
                        );
                    } else if ffn_q8_ready {
                        up.linear_with_q8_1_reuse_x_blocksum(
                            dev,
                            &scratch.normed,
                            &scratch.up,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            batch,
                        );
                    } else {
                        up.linear_with_q8_1_blocksum(
                            dev,
                            &scratch.normed,
                            &scratch.up,
                            &scratch.partial_scratch,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            &scratch.x_q8_sums,
                            batch,
                        );
                    }
                    activation::fused_swiglu_oai(
                        dev,
                        &scratch.gate,
                        &scratch.up,
                        &scratch.gate,
                        batch * gate.rows(),
                        alpha,
                        limit,
                    );
                }
                if npu_prefill.is_some_and(|n| {
                    crate::npu_bridge::try_linear_npu(
                        dev,
                        n,
                        down,
                        &scratch.gate,
                        ffn_dst,
                        batch,
                        false,
                    )
                }) {
                } else if batch == 1 && !draft_only && down.supports_fwht_q8_1_dp4a(dev) {
                    down.linear_with_q8_1_blocksum(
                        dev,
                        &scratch.gate,
                        ffn_dst,
                        &scratch.partial_scratch,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        &scratch.x_q8_sums,
                        1,
                    );
                } else if down.expects_fwht_input() {
                    uma_quant_kernels::fwht_rows_block32(
                        dev,
                        &scratch.gate,
                        &scratch.mm_dense_act_rot,
                        batch * down.cols(),
                    );
                    down.linear_pre_fwht(
                        dev,
                        &scratch.mm_dense_act_rot,
                        ffn_dst,
                        &scratch.partial_scratch,
                        batch,
                    );
                } else {
                    down.linear(dev, &scratch.gate, ffn_dst, &scratch.partial_scratch, batch);
                }
                if profile.is_some() {
                    let _ = dev.sync();
                    if let Some(p) = profile.as_mut() {
                        p.shared_ffn_ms += t_sh.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }
            MiniMaxM3FfnWeights::PackedMoe {
                router,
                exp_probs_b,
                gate_exps,
                up_exps,
                down_exps,
                shared_gate,
                shared_up,
                shared_down,
            } => {
                // 1. Optional shared expert -> `scratch.mm_shared_out`
                let t_sh = Instant::now();
                let mut ffn_q8_ready = false;
                let has_shared =
                    if let (Some(sg), Some(su), Some(sd)) = (shared_gate, shared_up, shared_down) {
                        if let Some(n) = npu_prefill
                            && (n.should_parallel_split_gemm(
                                dubu_core::DType::F16,
                                batch,
                                sg.rows(),
                                sg.cols(),
                            ) || n.should_offload_prefill_gemm(
                                dubu_core::DType::F16,
                                batch,
                                sg.rows(),
                                sg.cols(),
                            ))
                        {
                            n.record_shared_expert_op();
                            crate::npu_bridge::linear_pair_gpu_npu(
                                dev,
                                Some(n),
                                sg,
                                su,
                                &scratch.normed,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.partial_scratch,
                                batch,
                                false,
                            );
                            activation::fused_swiglu_oai(
                                dev,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.gate,
                                batch * sg.rows(),
                                alpha,
                                limit,
                            );
                        } else if !try_fused_q8_0_gate_up_swiglu_oai_b1(
                            dev,
                            sg,
                            su,
                            &scratch.normed,
                            &scratch.gate,
                            batch,
                            alpha,
                            limit,
                        ) {
                            if ffn_fwht_q8_alt_ready
                                && sg.linear_prequantized_fwht_q8_1_blocksum(
                                    dev,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    &scratch.gate,
                                )
                            {
                            } else if sg.expects_fwht_input() {
                                sg.linear_pre_fwht(
                                    dev,
                                    &scratch.mm_normed_fwht,
                                    &scratch.gate,
                                    &scratch.partial_scratch,
                                    batch,
                                );
                            } else {
                                sg.linear_with_q8_1_blocksum(
                                    dev,
                                    &scratch.normed,
                                    &scratch.gate,
                                    &scratch.partial_scratch,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    batch,
                                );
                                ffn_q8_ready = true;
                            }
                            if ffn_fwht_q8_alt_ready
                                && su.linear_prequantized_fwht_q8_1_blocksum(
                                    dev,
                                    &scratch.x_q8_qs_alt,
                                    &scratch.x_q8_scales_alt,
                                    &scratch.x_q8_sums_alt,
                                    &scratch.up,
                                )
                            {
                            } else if su.expects_fwht_input() {
                                su.linear_pre_fwht(
                                    dev,
                                    &scratch.mm_normed_fwht,
                                    &scratch.up,
                                    &scratch.partial_scratch,
                                    batch,
                                );
                            } else if ffn_q8_ready {
                                su.linear_with_q8_1_reuse_x_blocksum(
                                    dev,
                                    &scratch.normed,
                                    &scratch.up,
                                    &scratch.partial_scratch,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    batch,
                                );
                            } else {
                                su.linear_with_q8_1_blocksum(
                                    dev,
                                    &scratch.normed,
                                    &scratch.up,
                                    &scratch.partial_scratch,
                                    &scratch.x_q8_qs,
                                    &scratch.x_q8_scales,
                                    &scratch.x_q8_sums,
                                    batch,
                                );
                                ffn_q8_ready = true;
                            }
                            activation::fused_swiglu_oai(
                                dev,
                                &scratch.gate,
                                &scratch.up,
                                &scratch.gate,
                                batch * sg.rows(),
                                alpha,
                                limit,
                            );
                        }
                        if npu_prefill.is_some_and(|n| {
                            crate::npu_bridge::try_linear_npu(
                                dev,
                                n,
                                sd,
                                &scratch.gate,
                                &scratch.mm_shared_out,
                                batch,
                                false,
                            )
                        }) {
                        } else if batch == 1 && !draft_only && sd.supports_fwht_q8_1_dp4a(dev) {
                            sd.linear_with_q8_1_blocksum(
                                dev,
                                &scratch.gate,
                                &scratch.mm_shared_out,
                                &scratch.partial_scratch,
                                &scratch.x_q8_qs,
                                &scratch.x_q8_scales,
                                &scratch.x_q8_sums,
                                1,
                            );
                        } else if sd.expects_fwht_input() {
                            uma_quant_kernels::fwht_rows_block32(
                                dev,
                                &scratch.gate,
                                &scratch.mm_dense_act_rot,
                                batch * sd.cols(),
                            );
                            sd.linear_pre_fwht(
                                dev,
                                &scratch.mm_dense_act_rot,
                                &scratch.mm_shared_out,
                                &scratch.partial_scratch,
                                batch,
                            );
                        } else {
                            sd.linear(
                                dev,
                                &scratch.gate,
                                &scratch.mm_shared_out,
                                &scratch.partial_scratch,
                                batch,
                            );
                        }
                        true
                    } else {
                        false
                    };
                if profile.is_some() {
                    let _ = dev.sync();
                    if let Some(p) = profile.as_mut() {
                        p.shared_ffn_ms += t_sh.elapsed().as_secs_f64() * 1e3;
                    }
                }

                let _ = ffn_q8_ready;
                let t_rt = Instant::now();
                let active_k = if draft_only {
                    std::env::var("DUBU_SELF_DRAFT_TOP_K")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or((cfg.n_experts_used / 2).max(1))
                        .clamp(1, cfg.n_experts_used)
                } else if let Some(b_exp) = scratch.moe_spec_expert_budget {
                    b_exp.clamp(1, cfg.n_experts_used)
                } else {
                    cfg.n_experts_used
                };
                if batch == 1
                    && cfg.n_experts <= 512
                    && cfg.n_experts * h <= 524_288
                    && let WeightMatrix::F32 { buf: rw_buf, .. } = router
                {
                    moe::moe_router_gemv_topk_sigmoid_bias_b1(
                        dev,
                        rw_buf,
                        &scratch.normed,
                        exp_probs_b.as_ref(),
                        &scratch.mm_moe_top_idx,
                        &scratch.mm_moe_top_w,
                        cfg.n_experts,
                        h,
                        active_k,
                        cfg.frontier.expert_weights_norm,
                        cfg.frontier.expert_weights_scale,
                    );
                } else {
                    router.linear(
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
                        &scratch.mm_moe_top_idx,
                        &scratch.mm_moe_top_w,
                        batch,
                        cfg.n_experts,
                        active_k,
                        cfg.frontier.expert_weights_norm,
                        cfg.frontier.expert_weights_scale,
                    );
                }
                if profile.is_some() {
                    let _ = dev.sync();
                    if let Some(p) = profile.as_mut() {
                        p.moe_router_ms += t_rt.elapsed().as_secs_f64() * 1e3;
                    }
                }

                // 3. Fused zero-drain GPU MoE experts (+ shared expert add)
                let t_ex = Instant::now();
                let d_ff_local = gate_exps.rows_per_expert();
                let shared_opt = has_shared.then_some(&scratch.mm_shared_out);
                let slot_opt = (batch >= 2).then_some(&scratch.mm_moe_slot_out);
                let (gate_staged, up_staged, down_staged, s1_top_idx, s2_top_idx, same_idx) =
                    crate::arch::materialize_active_moe_trio(
                        dev,
                        gate_exps,
                        up_exps,
                        down_exps,
                        &scratch.mm_moe_top_idx,
                        batch * active_k,
                    )?;
                let gate_exps = &*gate_staged;
                let up_exps = &*up_staged;
                let down_exps = &*down_staged;
                let s1_top_idx = &*s1_top_idx;
                let s2_top_idx = &*s2_top_idx;
                if !(batch == 1
                    && same_idx
                    && !draft_only
                    && ffn_fwht_q8_alt_ready
                    && super::try_moe_forward_v3_b1_blocksum(
                        dev,
                        gate_exps,
                        up_exps,
                        down_exps,
                        &scratch.x_q8_qs_alt,
                        &scratch.x_q8_scales_alt,
                        &scratch.x_q8_sums_alt,
                        s1_top_idx,
                        &scratch.mm_moe_top_w,
                        shared_opt,
                        None,
                        ffn_dst,
                        scratch,
                        h,
                        d_ff_local,
                        active_k,
                        alpha,
                        limit,
                        1,
                    ))
                {
                    match (gate_exps, up_exps, down_exps) {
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
                            PackedMoeProj::U3Tmac64 {
                                bitplanes: d_bp,
                                scales: d_sc,
                                ..
                            },
                        ) if same_idx => {
                            moe::moe_forward_u3_tmac_64_zero_drain(
                                dev,
                                g_bp,
                                g_sc,
                                u_bp,
                                u_sc,
                                d_bp,
                                d_sc,
                                &scratch.mm_normed_fwht,
                                s1_top_idx,
                                &scratch.mm_moe_top_w,
                                &scratch.mm_moe_act,
                                &scratch.mm_moe_act_rot,
                                shared_opt,
                                slot_opt,
                                Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                                ffn_dst,
                                batch,
                                h,
                                d_ff_local,
                                active_k,
                                alpha,
                                limit,
                            );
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
                            PackedMoeProj::U2Tmac {
                                bitplanes: d_bp,
                                scales: d_sc,
                                ..
                            },
                        ) if same_idx => {
                            moe::moe_forward_u2_tmac(
                                dev,
                                g_bp,
                                g_sc,
                                u_bp,
                                u_sc,
                                d_bp,
                                d_sc,
                                &scratch.mm_normed_fwht,
                                s1_top_idx,
                                &scratch.mm_moe_top_w,
                                &scratch.mm_moe_act,
                                &scratch.mm_moe_act_rot,
                                shared_opt,
                                ffn_dst,
                                batch,
                                h,
                                d_ff_local,
                                active_k,
                                alpha,
                                limit,
                            );
                        }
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
                            PackedMoeProj::UProg24 {
                                plane_hi: d_hi,
                                plane_lo: d_lo,
                                scales: d_sc,
                                ..
                            },
                        ) if same_idx => {
                            moe::moe_forward_uprog24_ex(
                                dev,
                                g_hi,
                                g_lo,
                                g_sc,
                                u_hi,
                                u_lo,
                                u_sc,
                                d_hi,
                                d_lo,
                                d_sc,
                                &scratch.mm_normed_fwht,
                                s1_top_idx,
                                &scratch.mm_moe_top_w,
                                &scratch.mm_moe_act,
                                &scratch.mm_moe_act_rot,
                                shared_opt,
                                slot_opt,
                                Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                                ffn_dst,
                                batch,
                                h,
                                d_ff_local,
                                active_k,
                                true,
                                alpha,
                                limit,
                                draft_only,
                            );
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
                            PackedMoeProj::UProg24 {
                                plane_hi: d_hi,
                                plane_lo: d_lo,
                                scales: d_sc,
                                ..
                            },
                        ) if same_idx => {
                            moe::moe_forward_u3_tmac_64_uprog24_down(
                                dev,
                                g_bp,
                                g_sc,
                                u_bp,
                                u_sc,
                                d_hi,
                                d_lo,
                                d_sc,
                                &scratch.mm_normed_fwht,
                                s1_top_idx,
                                &scratch.mm_moe_top_w,
                                &scratch.mm_moe_act,
                                &scratch.mm_moe_act_rot,
                                shared_opt,
                                slot_opt,
                                Some((&scratch.mm_moe_tile_meta, &scratch.mm_moe_tile_count)),
                                ffn_dst,
                                batch,
                                h,
                                d_ff_local,
                                active_k,
                                true,
                                alpha,
                                limit,
                                draft_only,
                            );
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
                            PackedMoeProj::U3Sliced {
                                plane_b2: d_b2,
                                plane_b1: d_b1,
                                scales: d_sc,
                                ..
                            },
                        ) if same_idx => {
                            moe::moe_forward_u3_sliced(
                                dev,
                                g_b2,
                                g_b1,
                                g_sc,
                                u_b2,
                                u_b1,
                                u_sc,
                                d_b2,
                                d_b1,
                                d_sc,
                                &scratch.mm_normed_fwht,
                                s1_top_idx,
                                &scratch.mm_moe_top_w,
                                &scratch.mm_moe_act,
                                &scratch.mm_moe_act_rot,
                                shared_opt,
                                ffn_dst,
                                batch,
                                h,
                                d_ff_local,
                                active_k,
                                true,
                                alpha,
                                limit,
                            );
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
                            PackedMoeProj::U2I8 {
                                plane_b2: d_b2,
                                scales: d_sc,
                                ..
                            },
                        ) if same_idx => {
                            moe::moe_forward_u2_i8(
                                dev,
                                g_b2,
                                g_sc,
                                u_b2,
                                u_sc,
                                d_b2,
                                d_sc,
                                &scratch.mm_normed_fwht,
                                s1_top_idx,
                                &scratch.mm_moe_top_w,
                                &scratch.mm_moe_act,
                                &scratch.mm_moe_act_rot,
                                shared_opt,
                                ffn_dst,
                                batch,
                                h,
                                d_ff_local,
                                active_k,
                                true,
                                alpha,
                                limit,
                            );
                        }
                        (
                            PackedMoeProj::U3Tmac64 { .. }
                            | PackedMoeProj::UProg24 { .. }
                            | PackedMoeProj::U3Sliced { .. }
                            | PackedMoeProj::U2I8 { .. },
                            PackedMoeProj::U3Tmac64 { .. }
                            | PackedMoeProj::UProg24 { .. }
                            | PackedMoeProj::U3Sliced { .. }
                            | PackedMoeProj::U2I8 { .. },
                            PackedMoeProj::U3Tmac64 { .. }
                            | PackedMoeProj::UProg24 { .. }
                            | PackedMoeProj::U3Sliced { .. }
                            | PackedMoeProj::U2I8 { .. },
                        ) => {
                            match (gate_exps, up_exps) {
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
                                    moe::moe_stage1_uprog24(
                                        dev,
                                        g_hi,
                                        g_lo,
                                        g_sc,
                                        u_hi,
                                        u_lo,
                                        u_sc,
                                        &scratch.mm_normed_fwht,
                                        s1_top_idx,
                                        &scratch.mm_moe_act,
                                        batch,
                                        h,
                                        d_ff_local,
                                        active_k,
                                        true,
                                        alpha,
                                        limit,
                                    );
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
                                    moe::moe_stage1_u3_tmac_64(
                                        dev,
                                        g_bp,
                                        g_sc,
                                        u_bp,
                                        u_sc,
                                        &scratch.mm_normed_fwht,
                                        s1_top_idx,
                                        &scratch.mm_moe_act,
                                        batch,
                                        h,
                                        d_ff_local,
                                        active_k,
                                        true,
                                        alpha,
                                        limit,
                                    );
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
                                        &scratch.mm_moe_act,
                                        batch,
                                        h,
                                        d_ff_local,
                                        active_k,
                                        alpha,
                                        limit,
                                        1,
                                    );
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
                                        &scratch.mm_moe_act,
                                        batch,
                                        h,
                                        d_ff_local,
                                        active_k,
                                        alpha,
                                        limit,
                                        1,
                                    );
                                }
                                _ => {
                                    return Err(ModelError::Unsupported(
                                        "mismatched gate/up PackedMoeProj in MiniMaxM3".into(),
                                    ));
                                }
                            }
                            dubu_kernels::uma_quant_kernels::fwht_rows_block32(
                                dev,
                                &scratch.mm_moe_act,
                                &scratch.mm_moe_act_rot,
                                batch * active_k * d_ff_local,
                            );
                            match down_exps {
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
                                        &scratch.mm_moe_act_rot,
                                        s2_top_idx,
                                        &scratch.mm_moe_top_w,
                                        shared_opt,
                                        slot_opt,
                                        Some((
                                            &scratch.mm_moe_tile_meta,
                                            &scratch.mm_moe_tile_count,
                                        )),
                                        ffn_dst,
                                        batch,
                                        h,
                                        d_ff_local,
                                        active_k,
                                        draft_only,
                                    );
                                }
                                PackedMoeProj::U3Tmac64 {
                                    bitplanes: d_bp,
                                    scales: d_sc,
                                    ..
                                } => {
                                    moe::moe_stage2_u3_tmac_64(
                                        dev,
                                        d_bp,
                                        d_sc,
                                        &scratch.mm_moe_act_rot,
                                        s2_top_idx,
                                        &scratch.mm_moe_top_w,
                                        shared_opt,
                                        ffn_dst,
                                        batch,
                                        h,
                                        d_ff_local,
                                        active_k,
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
                                        &scratch.mm_moe_act_rot,
                                        s2_top_idx,
                                        &scratch.mm_moe_top_w,
                                        shared_opt,
                                        ffn_dst,
                                        batch,
                                        h,
                                        d_ff_local,
                                        active_k,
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
                                        &scratch.mm_moe_act_rot,
                                        s2_top_idx,
                                        &scratch.mm_moe_top_w,
                                        shared_opt,
                                        ffn_dst,
                                        batch,
                                        h,
                                        d_ff_local,
                                        active_k,
                                    );
                                }
                                _ => unreachable!(),
                            }
                        }
                        _ => {
                            return Err(ModelError::Unsupported(
                                "unsupported PackedMoeProj combination in MiniMaxM3".into(),
                            ));
                        }
                    }
                }
                if profile.is_some() {
                    let _ = dev.sync();
                    if let Some(p) = profile.as_mut() {
                        p.moe_experts_ms += t_ex.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }
            MiniMaxM3FfnWeights::Legacy(f) => {
                let t_ex = Instant::now();
                let ffn_in = scratch.normed.clone();
                let ffn_out = scratch.x.clone();
                crate::arch::gpu_forward_ffn(dev, cfg, f, &ffn_in, None, &ffn_out, batch, scratch)?;
                if profile.is_some() {
                    let _ = dev.sync();
                    if let Some(p) = profile.as_mut() {
                        p.moe_experts_ms += t_ex.elapsed().as_secs_f64() * 1e3;
                    }
                }
            }
        }

        // Step G: TP AllReduce #2 (FFN output) + Step H: Residual Add (fused into next attn_norm / output_norm)
        let mut ffn_peer_bf16 = false;
        let ffn_delta_buf = if is_tp {
            let t_c = Instant::now();
            let d = dist.unwrap();
            let reduced_fb = if exchange_mm_comm_peer_bf16(dev, &*d.comm, scratch, batch * h)? {
                ffn_peer_bf16 = true;
                None
            } else {
                all_reduce_mm_comm_inplace(dev, &*d.comm, scratch, batch * h)?
            };
            if let Some(p) = profile.as_mut() {
                p.comm_ffn_ms += t_c.elapsed().as_secs_f64() * 1e3;
            }
            reduced_fb
        } else {
            None
        };
        if ffn_peer_bf16 {
            if capture_hidden {
                uma_quant_kernels::add_residual_comm_bf16_u32(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    batch * h,
                );
            } else {
                prev_ffn_peer_bf16 = true;
            }
        } else {
            let ffn_delta = ffn_delta_buf.as_ref().unwrap_or(if is_tp {
                &scratch.mm_comm_buf
            } else {
                &scratch.x
            });

            // Step H: Residual Add
            add_inplace(dev, &scratch.residual, ffn_delta, batch * h);
        }

        let layer_kind = match (&layer.ffn, layer.is_msa) {
            (MiniMaxM3FfnWeights::Dense { .. }, _) => "minimax-dense",
            (_, true) => "minimax-moe-msa",
            (_, false) => "minimax-moe",
        };
        let layer_active_bytes = layer.wq.gpu_bytes()
            + layer.wk.gpu_bytes()
            + layer.wv.gpu_bytes()
            + layer.wo.gpu_bytes()
            + layer.ffn.gpu_bytes(cfg.n_experts_used)
            + layer
                .index_q_proj
                .as_ref()
                .map_or(0, WeightMatrix::gpu_bytes)
            + layer
                .index_k_proj
                .as_ref()
                .map_or(0, WeightMatrix::gpu_bytes);

        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += layer_active_bytes;
            if let (Some(before), Some(after)) = (layer_prof_before, profile.as_deref()) {
                let _ = dev.sync();
                let total_ms = layer_t0.elapsed().as_secs_f64() * 1e3;
                sc.profile.layers.push(LayerOpBreakdown {
                    layer_idx: gl,
                    layer_kind: layer_kind.to_owned(),
                    total_ms,
                    attn_norm_qkv_ms: after.attn_norm_qkv_ms - before.attn_norm_qkv_ms,
                    rope_kv_ms: after.rope_kv_write_ms - before.rope_kv_write_ms,
                    indexer_ms: after.indexer_ms - before.indexer_ms,
                    attn_ms: after.attn_ms - before.attn_ms,
                    o_proj_ms: after.o_proj_ms - before.o_proj_ms,
                    ffn_norm_ms: after.ffn_norm_ms - before.ffn_norm_ms,
                    ffn_or_moe_ms: (after.shared_ffn_ms - before.shared_ffn_ms)
                        + (after.moe_router_ms - before.moe_router_ms)
                        + (after.moe_experts_ms - before.moe_experts_ms),
                    comm_ms: (after.comm_attn_ms - before.comm_attn_ms)
                        + (after.comm_ffn_ms - before.comm_ffn_ms),
                    other_ms: 0.0,
                    kernel_launches: dev.launch_count().saturating_sub(layer_launches_before),
                    active_bytes: layer_active_bytes,
                });
            }
            if capture_hidden {
                let full = dev.read_f32(&scratch.residual)?;
                let start = (batch - 1) * h;
                sc.layer_hidden.push((gl, full[start..start + h].to_vec()));
            }
        }
    }

    // Pipeline Parallel handoff for non-final stages
    if is_pp && rank + 1 < world_size {
        if prev_ffn_peer_bf16 {
            uma_quant_kernels::add_residual_comm_bf16_u32(
                dev,
                &scratch.residual,
                &scratch.mm_comm_buf,
                &scratch.mm_comm_bf16_rx,
                batch * h,
            );
        }
        let d = dist.unwrap();
        let res_buf = scratch.residual.clone();
        crate::arch::dist_pp_send_residual(
            dev,
            &*d.comm,
            rank + 1,
            0x4D4D_0001,
            &res_buf,
            scratch,
            batch * h,
        )?;
        seq.seq_len = total_tokens;
        seq.token_history.extend_from_slice(tokens);
        if let Some(p) = profile.as_deref_mut() {
            let _ = dev.sync();
            p.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
            p.kernel_launches = dev.launch_count().saturating_sub(launch_start);
            let comm_now = d.comm.stats();
            p.comm_bytes = (comm_now.tx_bytes + comm_now.rx_bytes).saturating_sub(comm_bytes_start);
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
            sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launch_start);
        }
        return Ok(());
    }

    // Final RMSNorm + LM Head -> `scratch.logits` (lm_batch==1) or `scratch.verify_logits` (lm_batch>1)
    if run_lm_head {
        let t_lm = Instant::now();
        let lm_batch = if verify_k > 0 { verify_k.min(batch) } else { 1 };
        if prev_ffn_peer_bf16 {
            if batch == 1 {
                norm::fused_add_comm_bf16_rms_norm(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    output_norm,
                    &scratch.normed,
                    1,
                    h,
                    eps,
                );
            } else {
                uma_quant_kernels::add_residual_comm_bf16_u32(
                    dev,
                    &scratch.residual,
                    &scratch.mm_comm_buf,
                    &scratch.mm_comm_bf16_rx,
                    batch * h,
                );
                let norm_src = if lm_batch == batch {
                    &scratch.residual
                } else {
                    copy_slice(
                        dev,
                        &scratch.residual,
                        &scratch.x,
                        (batch - lm_batch) * h,
                        0,
                        lm_batch * h,
                    );
                    &scratch.x
                };
                norm::rms_norm(
                    dev,
                    norm_src,
                    output_norm,
                    &scratch.normed,
                    lm_batch,
                    h,
                    eps,
                );
            }
        } else if batch == lm_batch {
            norm::rms_norm(
                dev,
                &scratch.residual,
                output_norm,
                &scratch.normed,
                lm_batch,
                h,
                eps,
            );
        } else {
            copy_slice(
                dev,
                &scratch.residual,
                &scratch.x,
                (batch - lm_batch) * h,
                0,
                lm_batch * h,
            );
            norm::rms_norm(
                dev,
                &scratch.x,
                output_norm,
                &scratch.normed,
                lm_batch,
                h,
                eps,
            );
        }
        let logits_dst = if lm_batch > 1 {
            scratch.ensure_verify_logits(dev, lm_batch, output_head.rows());
            &scratch.verify_logits
        } else {
            &scratch.logits
        };
        output_head.linear(
            dev,
            &scratch.normed,
            logits_dst,
            &scratch.partial_scratch,
            lm_batch,
        );
        if let Some(p) = profile.as_deref_mut() {
            let _ = dev.sync();
            p.lm_head_ms += t_lm.elapsed().as_secs_f64() * 1e3;
        }
        if let Some(sc) = scoped.as_mut() {
            sc.profile.active_bytes += output_head.gpu_bytes();
        }
    } else if prev_ffn_peer_bf16 {
        uma_quant_kernels::add_residual_comm_bf16_u32(
            dev,
            &scratch.residual,
            &scratch.mm_comm_buf,
            &scratch.mm_comm_bf16_rx,
            batch * h,
        );
    }

    seq.seq_len = total_tokens;
    seq.token_history.extend_from_slice(tokens);

    if let Some(p) = profile {
        let _ = dev.sync();
        p.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        p.kernel_launches = dev.launch_count().saturating_sub(launch_start);
        let comm_now = dist
            .map(|d| {
                let s = d.comm.stats();
                s.tx_bytes + s.rx_bytes
            })
            .unwrap_or(0);
        p.comm_bytes = comm_now.saturating_sub(comm_bytes_start);
        if let Some(sc) = scoped.as_mut() {
            sc.profile.embed_ms = p.embed_ms;
            sc.profile.lm_head_ms = p.lm_head_ms;
            sc.profile.total_ms = p.total_ms;
            sc.profile.total_kernel_launches = p.kernel_launches;
        }
    } else if let Some(sc) = scoped.as_mut() {
        sc.profile.total_ms = t_total.elapsed().as_secs_f64() * 1e3;
        sc.profile.total_kernel_launches = dev.launch_count().saturating_sub(launch_start);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn gpu_forward_minimax_m3(
    dev: &UmaDevice,
    cfg: &ModelConfig,
    weights: &MiniMaxM3Weights,
    token_embd: &WeightMatrix,
    output_norm: &GpuBuffer,
    output_head: &WeightMatrix,
    tokens: &[u32],
    kv: &mut PagedKvCache,
    seq: &mut SequenceKv,
    start_pos: usize,
    scratch: &mut ExecutionScratch,
) -> Result<Vec<f32>> {
    gpu_forward_minimax_m3_into_scratch(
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
    )?;
    Ok(dev.read_f32(&scratch.logits)?[..cfg.vocab_size].to_vec())
}

// ---------- CPU Reference for MiniMax M3.1 Flash ----------

pub struct CpuMiniMaxM3Layer {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    index_q_proj: Option<Vec<f32>>,
    index_k_proj: Option<Vec<f32>>,
    index_q_norm: Option<Vec<f32>>,
    index_k_norm: Option<Vec<f32>>,
    is_msa: bool,
    ffn_norm: Vec<f32>,
    ffn: CpuFrontierFfn,
}

pub struct CpuMiniMaxM3Model {
    pub cfg: ModelConfig,
    pub token_embd: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
    pub layers: Vec<CpuMiniMaxM3Layer>,
}

impl CpuMiniMaxM3Model {
    pub fn from_gguf(gguf: &GgufFile, cfg: ModelConfig) -> Result<Self> {
        let mm = &cfg.frontier.minimax_m3;
        let token_embd = cpu_load_matrix(gguf, "token_embd.weight")?;
        let output_norm = read_f32_vector(gguf, "output_norm.weight")?;
        let output = if cfg.tie_word_embeddings {
            token_embd.clone()
        } else {
            cpu_load_matrix(gguf, "output.weight")?
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let (iq_names, ik_names, iqn_names, ikn_names) = gguf_indexer_names(l);
            let iq_key = first_gguf_key(gguf, &iq_names);
            let ik_key = first_gguf_key(gguf, &ik_names);
            let iqn_key = first_gguf_key(gguf, &iqn_names);
            let ikn_key = first_gguf_key(gguf, &ikn_names);

            let is_msa = mm.msa_full_pattern.get(l).copied().unwrap_or(false) && iq_key.is_some();
            layers.push(CpuMiniMaxM3Layer {
                attn_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_norm.weight"))?,
                wq: cpu_load_matrix(gguf, &format!("blk.{l}.attn_q.weight"))?,
                wk: cpu_load_matrix(gguf, &format!("blk.{l}.attn_k.weight"))?,
                wv: cpu_load_matrix(gguf, &format!("blk.{l}.attn_v.weight"))?,
                wo: cpu_load_matrix(gguf, &format!("blk.{l}.attn_output.weight"))?,
                q_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_q_norm.weight"))?,
                k_norm: read_f32_vector(gguf, &format!("blk.{l}.attn_k_norm.weight"))?,
                index_q_proj: if is_msa {
                    if let Some(k) = iq_key.as_deref() {
                        cpu_load_opt_matrix(gguf, k)?
                    } else {
                        None
                    }
                } else {
                    None
                },
                index_k_proj: if is_msa {
                    if let Some(k) = ik_key.as_deref() {
                        cpu_load_opt_matrix(gguf, k)?
                    } else {
                        None
                    }
                } else {
                    None
                },
                index_q_norm: if is_msa {
                    if let Some(k) = iqn_key.as_deref() {
                        Some(read_f32_vector(gguf, k)?)
                    } else {
                        None
                    }
                } else {
                    None
                },
                index_k_norm: if is_msa {
                    if let Some(k) = ikn_key.as_deref() {
                        Some(read_f32_vector(gguf, k)?)
                    } else {
                        None
                    }
                } else {
                    None
                },
                is_msa,
                ffn_norm: read_f32_vector(gguf, &format!("blk.{l}.ffn_norm.weight"))?,
                ffn: cpu_load_frontier_ffn(gguf, l, &cfg)?,
            });
        }
        Ok(Self {
            cfg,
            token_embd,
            output_norm,
            output,
            layers,
        })
    }

    pub fn forward(&self, tokens: &[u32]) -> Vec<f32> {
        let batch = tokens.len();
        let h = self.cfg.hidden_size;
        let nh = self.cfg.n_heads;
        let nkv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let mm = &self.cfg.frontier.minimax_m3;
        let rot_dim = self.cfg.frontier.rope_dim.min(hd);
        let scale = self
            .cfg
            .frontier
            .attn_scale
            .unwrap_or(1.0 / (hd as f32).sqrt());
        let gqa = nh / nkv;

        let mut x = vec![0.0f32; batch * h];
        for (b, &tok) in tokens.iter().enumerate() {
            x[b * h..(b + 1) * h]
                .copy_from_slice(&self.token_embd[(tok as usize) * h..((tok as usize) + 1) * h]);
        }

        for layer in &self.layers {
            let mut normed = vec![0.0f32; batch * h];
            for b in 0..batch {
                normed[b * h..(b + 1) * h].copy_from_slice(&cpu_rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.attn_norm,
                    eps,
                ));
            }
            let mut q = cpu_matmul(&normed, &layer.wq, batch, nh * hd, h);
            let mut k = cpu_matmul(&normed, &layer.wk, batch, nkv * hd, h);
            let v = cpu_matmul(&normed, &layer.wv, batch, nkv * hd, h);

            for b in 0..batch {
                for head in 0..nh {
                    let off = (b * nh + head) * hd;
                    let qn = cpu_rms_norm(&q[off..off + hd], &layer.q_norm, eps);
                    q[off..off + hd].copy_from_slice(&qn);
                    cpu_rope_ex(
                        &mut q[off..off + hd],
                        b,
                        rot_dim,
                        0,
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        false,
                        None,
                    );
                }
                for kh in 0..nkv {
                    let off = (b * nkv + kh) * hd;
                    let kn = cpu_rms_norm(&k[off..off + hd], &layer.k_norm, eps);
                    k[off..off + hd].copy_from_slice(&kn);
                    cpu_rope_ex(
                        &mut k[off..off + hd],
                        b,
                        rot_dim,
                        0,
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        false,
                        None,
                    );
                }
            }

            let mut iq_opt = None;
            let mut ik_opt = None;
            if layer.is_msa
                && let (Some(iqp), Some(ikp)) = (&layer.index_q_proj, &layer.index_k_proj)
            {
                let idim = mm.msa_indexer_dim;
                let n_iq_heads = iqp.len() / (idim * h);
                let mut iq = cpu_matmul(&normed, iqp, batch, n_iq_heads * idim, h);
                let mut ik = cpu_matmul(&normed, ikp, batch, idim, h);
                for b in 0..batch {
                    for kh in 0..n_iq_heads {
                        let off = (b * n_iq_heads + kh) * idim;
                        if let Some(iqn) = &layer.index_q_norm {
                            let nrm = cpu_rms_norm(&iq[off..off + idim], iqn, eps);
                            iq[off..off + idim].copy_from_slice(&nrm);
                        }
                        cpu_rope_ex(
                            &mut iq[off..off + idim],
                            b,
                            rot_dim.min(idim),
                            0,
                            self.cfg.rope_theta,
                            self.cfg.rope_neox,
                            false,
                            None,
                        );
                    }
                    let koff = b * idim;
                    if let Some(ikn) = &layer.index_k_norm {
                        let nrm = cpu_rms_norm(&ik[koff..koff + idim], ikn, eps);
                        ik[koff..koff + idim].copy_from_slice(&nrm);
                    }
                    cpu_rope_ex(
                        &mut ik[koff..koff + idim],
                        b,
                        rot_dim.min(idim),
                        0,
                        self.cfg.rope_theta,
                        self.cfg.rope_neox,
                        false,
                        None,
                    );
                }
                iq_opt = Some((iq, n_iq_heads));
                ik_opt = Some(ik);
            }

            let mut attn = vec![0.0f32; batch * nh * hd];
            let bsize = mm.msa_block_size.max(1);
            for b in 0..batch {
                for head in 0..nh {
                    let kh = head / gqa;
                    let sel: Vec<usize> = if let (Some((iq, n_iq_heads)), Some(ik)) =
                        (&iq_opt, &ik_opt)
                    {
                        let idim = mm.msa_indexer_dim;
                        let n_blocks = (b + 1).div_ceil(bsize);
                        let q_blk = b / bsize;
                        let mut bscores = Vec::with_capacity(n_blocks);
                        for blk in 0..n_blocks {
                            if q_blk - blk < mm.msa_local_blocks {
                                bscores.push(1.0e30);
                            } else {
                                let p0 = blk * bsize;
                                let p1 = ((blk + 1) * bsize).min(b + 1);
                                let mut mx = f32::NEG_INFINITY;
                                for p in p0..p1 {
                                    let q_off = (b * *n_iq_heads + kh) * idim;
                                    let d: f32 = iq[q_off..q_off + idim]
                                        .iter()
                                        .zip(&ik[p * idim..(p + 1) * idim])
                                        .map(|(a, c)| a * c)
                                        .sum();
                                    mx = mx.max(d);
                                }
                                bscores.push(mx);
                            }
                        }
                        let mut chosen = Vec::new();
                        for blk in indexer::select_top_k_indices(&bscores, mm.msa_top_k.max(1)) {
                            for p in blk * bsize..((blk + 1) * bsize).min(b + 1) {
                                chosen.push(p);
                            }
                        }
                        chosen
                    } else {
                        (0..=b).collect()
                    };

                    let qh = &q[(b * nh + head) * hd..(b * nh + head + 1) * hd];
                    let sc: Vec<f32> = sel
                        .iter()
                        .map(|&t| {
                            let kr = &k[(t * nkv + kh) * hd..(t * nkv + kh + 1) * hd];
                            qh.iter().zip(kr.iter()).map(|(a, c)| a * c).sum::<f32>() * scale
                        })
                        .collect();
                    let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let sm: f32 = ex.iter().sum();
                    for (i, &t) in sel.iter().enumerate() {
                        let w = ex[i] / sm;
                        for d in 0..hd {
                            attn[(b * nh + head) * hd + d] += w * v[(t * nkv + kh) * hd + d];
                        }
                    }
                }
            }

            let ao = cpu_matmul(&attn, &layer.wo, batch, h, nh * hd);
            for i in 0..batch * h {
                x[i] += ao[i];
            }
            for b in 0..batch {
                normed[b * h..(b + 1) * h].copy_from_slice(&cpu_rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.ffn_norm,
                    eps,
                ));
            }
            let fo = cpu_forward_ffn(&self.cfg, &layer.ffn, &normed, None, batch);
            for i in 0..batch * h {
                x[i] += fo[i];
            }
        }

        let last = cpu_rms_norm(&x[(batch - 1) * h..], &self.output_norm, eps);
        cpu_matmul(&last, &self.output, 1, self.cfg.vocab_size, h)
    }
}
