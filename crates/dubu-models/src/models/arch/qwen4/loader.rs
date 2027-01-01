use super::*;

use crate::models::arch::{HostEmbeddingTable, PackedMoeProj};
use crate::models::config::{ModelConfig, ModelError, Result};
use crate::models::dist::DistContext;
use crate::models::scratch::WeightMatrix;
use crate::models::weights::LoadOptions;
use dubu_core::core::ShardFile;
use dubu_core::gguf::GgufFile;
use dubu_kernels::kernels::{Device, GpuBuffer};
use std::collections::HashMap;

mod gguf;
mod shard;
pub(super) use gguf::expand_hc_norm;
pub use gguf::load_qwen4_weights;
pub use gguf::load_qwen4_weights_dist;
pub(super) use gguf::try_concat_f32_rows;
pub(super) use gguf::try_concat_q8_0_soa_rows;
pub use shard::load_qwen4_weights_shard;

/// Source abstraction over GGUF files and `.dubu` shards for Qwen4 weight loading.
///
/// Layer traversal lives once in [`load_qwen4_weights_from`]; each source supplies its
/// native tensor read/advise primitives and existing error wording.
trait Qwen4TensorSource {
    fn has_tensor(&self, name: &str) -> bool;
    fn tensor_is_1d(&self, name: &str) -> Result<bool>;
    fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>>;
    fn load_matrix(&self, dev: &Device, name: &str, bytes: &mut u64) -> Result<WeightMatrix>;
    fn load_opt_matrix(
        &self,
        dev: &Device,
        name: &str,
        bytes: &mut u64,
    ) -> Result<Option<WeightMatrix>>;
    fn load_vec(&self, dev: &Device, name: &str, bytes: &mut u64) -> Result<GpuBuffer>;
    fn load_opt_vec(&self, dev: &Device, name: &str, bytes: &mut u64) -> Result<Option<GpuBuffer>>;
    fn load_packed_moe(
        &self,
        dev: &Device,
        weight_name: &str,
        prefix: &str,
        n_exp: usize,
        bytes: &mut u64,
    ) -> Result<PackedMoeProj>;
    fn load_ple_table(
        &self,
        bytes: &mut u64,
        allocatable_uma: u64,
        topo: &dubu_core::core::MemoryTopology,
        names: &[&str],
    ) -> Result<Option<HostEmbeddingTable>>;
    fn missing_required(&self, kind: &str, names: &[&str]) -> ModelError;

    fn load_matrix_any(
        &self,
        dev: &Device,
        names: &[&str],
        bytes: &mut u64,
    ) -> Result<WeightMatrix> {
        for &name in names {
            if self.has_tensor(name) {
                return self.load_matrix(dev, name, bytes);
            }
        }
        Err(self.missing_required("matrix", names))
    }

    fn load_opt_matrix_any(
        &self,
        dev: &Device,
        names: &[&str],
        bytes: &mut u64,
    ) -> Result<Option<WeightMatrix>> {
        for &name in names {
            if self.has_tensor(name) {
                return self.load_opt_matrix(dev, name, bytes);
            }
        }
        Ok(None)
    }

    fn load_vec_any(&self, dev: &Device, names: &[&str], bytes: &mut u64) -> Result<GpuBuffer> {
        for &name in names {
            if self.has_tensor(name) {
                return self.load_vec(dev, name, bytes);
            }
        }
        Err(self.missing_required("vector", names))
    }

    fn load_opt_vec_any(
        &self,
        dev: &Device,
        names: &[&str],
        bytes: &mut u64,
    ) -> Result<Option<GpuBuffer>> {
        for &name in names {
            if self.has_tensor(name) {
                return self.load_opt_vec(dev, name, bytes);
            }
        }
        Ok(None)
    }

    fn load_hc_norm_any(
        &self,
        dev: &Device,
        names: &[&str],
        h: usize,
        hc: usize,
        bytes: &mut u64,
    ) -> Result<GpuBuffer> {
        for &name in names {
            if self.has_tensor(name) {
                let v = self.read_f32_vec(name)?;
                return Ok(expand_hc_norm(dev, v, h, hc, bytes));
            }
        }
        Err(self.missing_required("HC norm", names))
    }

    fn load_1d_or_matrix_opt(
        &self,
        dev: &Device,
        name: &str,
        h: usize,
        bytes: &mut u64,
    ) -> Result<Option<WeightMatrix>> {
        if !self.has_tensor(name) {
            return Ok(None);
        }
        if self.tensor_is_1d(name)? {
            let v = self.read_f32_vec(name)?;
            if v.len() != h {
                return Err(ModelError::Unsupported(format!(
                    "1D tensor {name} length {} does not match hidden size {h}",
                    v.len()
                )));
            }
            *bytes += (v.len() * 4) as u64;
            let words: Vec<u32> = v.iter().map(|f| f.to_bits()).collect();
            Ok(Some(WeightMatrix::F32 {
                buf: dev.create_u32(&words),
                rows: 1,
                cols: h,
            }))
        } else {
            self.load_opt_matrix(dev, name, bytes)
        }
    }
}

fn load_qwen4_hc_mix<S: Qwen4TensorSource>(
    source: &S,
    dev: &Device,
    prefix: &str,
    alt_prefix: Option<&str>,
    cfg: &ModelConfig,
    bytes: &mut u64,
) -> Result<Qwen4HcMixWeights> {
    let h = cfg.hidden_size;
    let hc = cfg.frontier.qwen4.hc_mult.max(1);

    let norm_a = format!("{prefix}_norm.weight");
    let norm_b = alt_prefix.map(|p| format!("{p}_norm.weight"));
    let norm = if let Some(nb) = norm_b.as_deref() {
        source.load_hc_norm_any(dev, &[&norm_a, nb], h, hc, bytes)?
    } else {
        source.load_hc_norm_any(dev, &[&norm_a], h, hc, bytes)?
    };

    let up_a = format!("{prefix}_up.weight");
    let up_b = alt_prefix.map(|p| format!("{p}_up.weight"));
    let up = if let Some(ub) = up_b.as_deref() {
        source.load_matrix_any(dev, &[&up_a, ub], bytes)?
    } else {
        source.load_matrix(dev, &up_a, bytes)?
    };

    let di_a = format!("{prefix}_down_inject.weight");
    let down_inject = match source.load_opt_matrix(dev, &di_a, bytes)? {
        Some(m) => Some(m),
        None => match alt_prefix.map(|p| format!("{p}_down_inject.weight")) {
            Some(di_b) => source.load_opt_matrix(dev, &di_b, bytes)?,
            None => None,
        },
    };
    let (down, inject, hc_lr) = if let Some(ref di) = down_inject {
        (None, None, di.rows().saturating_sub(hc).max(1))
    } else {
        let d_a = format!("{prefix}_down.weight");
        let d_b = alt_prefix.map(|p| format!("{p}_down.weight"));
        let down = if let Some(db) = d_b.as_deref() {
            source.load_matrix_any(dev, &[&d_a, db], bytes)?
        } else {
            source.load_matrix(dev, &d_a, bytes)?
        };
        let inj_a = format!("{prefix}_inject.weight");
        let inject = match source.load_opt_matrix(dev, &inj_a, bytes)? {
            Some(m) => Some(m),
            None => match alt_prefix.map(|p| format!("{p}_inject.weight")) {
                Some(inj_b) => source.load_opt_matrix(dev, &inj_b, bytes)?,
                None => None,
            },
        };
        let lr = down.rows();
        (Some(down), inject, lr)
    };

    let full_channel_gate = up.rows() == hc * h;
    Ok(Qwen4HcMixWeights {
        norm,
        down,
        up,
        inject,
        down_inject,
        hc_lr,
        full_channel_gate,
    })
}

fn load_qwen4_qsa_layer<S: Qwen4TensorSource>(
    source: &S,
    dev: &Device,
    l: usize,
    bytes: &mut u64,
) -> Result<Qwen4AttnWeights> {
    Ok(Qwen4AttnWeights::Qsa {
        wq: source.load_matrix(dev, &format!("blk.{l}.attn_q.weight"), bytes)?,
        wk: source.load_matrix(dev, &format!("blk.{l}.attn_k.weight"), bytes)?,
        wv: source.load_matrix(dev, &format!("blk.{l}.attn_v.weight"), bytes)?,
        wo: source.load_matrix(dev, &format!("blk.{l}.attn_output.weight"), bytes)?,
        q_norm: source.load_vec_any(dev, &[&format!("blk.{l}.attn_q_norm.weight")], bytes)?,
        k_norm: source.load_vec_any(dev, &[&format!("blk.{l}.attn_k_norm.weight")], bytes)?,
        index_q_proj: source.load_opt_matrix_any(
            dev,
            &[
                &format!("blk.{l}.indexer.q_proj.weight"),
                &format!("blk.{l}.attn_indexer_q.weight"),
                &format!("blk.{l}.index_q_proj.weight"),
            ],
            bytes,
        )?,
        index_k_proj: source.load_opt_matrix_any(
            dev,
            &[
                &format!("blk.{l}.indexer.k_proj.weight"),
                &format!("blk.{l}.attn_indexer_k.weight"),
                &format!("blk.{l}.index_k_proj.weight"),
            ],
            bytes,
        )?,
        index_q_norm: source.load_opt_vec_any(
            dev,
            &[
                &format!("blk.{l}.indexer.q_norm.weight"),
                &format!("blk.{l}.attn_indexer_q_norm.weight"),
                &format!("blk.{l}.index_q_norm.weight"),
            ],
            bytes,
        )?,
        index_k_norm: source.load_opt_vec_any(
            dev,
            &[
                &format!("blk.{l}.indexer.k_norm.weight"),
                &format!("blk.{l}.attn_indexer_k_norm.weight"),
                &format!("blk.{l}.index_k_norm.weight"),
            ],
            bytes,
        )?,
    })
}

fn load_qwen4_ffn_hot<S: Qwen4TensorSource>(
    source: &S,
    dev: &Device,
    l: usize,
    cfg: &ModelConfig,
    bytes: &mut u64,
) -> Result<(WeightMatrix, Option<Qwen4SharedExpertWeights>, bool)> {
    let mut router = source.load_matrix(dev, &format!("blk.{l}.ffn_gate_inp.weight"), bytes)?;
    let gate_sh = source.load_opt_matrix(dev, &format!("blk.{l}.ffn_gate_shexp.weight"), bytes)?;
    let up_sh = source.load_opt_matrix(dev, &format!("blk.{l}.ffn_up_shexp.weight"), bytes)?;
    let down_sh = source.load_opt_matrix(dev, &format!("blk.{l}.ffn_down_shexp.weight"), bytes)?;
    let mut router_has_shared_gate = false;
    let shared = match (gate_sh, up_sh, down_sh) {
        (Some(gate), Some(up), Some(down)) => {
            let mut gate_inp = source.load_1d_or_matrix_opt(
                dev,
                &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                cfg.hidden_size,
                bytes,
            )?;
            if let Some(gi) = gate_inp.as_ref()
                && let Some(fused_router) = try_concat_f32_rows(dev, &router, gi)
            {
                router = fused_router;
                gate_inp = None;
                router_has_shared_gate = true;
            }
            Some(Qwen4SharedExpertWeights {
                gate,
                up,
                down,
                gate_inp,
            })
        }
        _ => None,
    };
    Ok((router, shared, router_has_shared_gate))
}

fn load_qwen4_ffn_experts<S: Qwen4TensorSource>(
    source: &S,
    dev: &Device,
    l: usize,
    cfg: &ModelConfig,
    bytes: &mut u64,
) -> Result<(PackedMoeProj, PackedMoeProj, PackedMoeProj)> {
    let n_exp = cfg.n_experts;
    let gate_exps = source.load_packed_moe(
        dev,
        &format!("blk.{l}.ffn_gate_exps.weight"),
        &format!("blk.{l}.ffn_gate"),
        n_exp,
        bytes,
    )?;
    let up_exps = source.load_packed_moe(
        dev,
        &format!("blk.{l}.ffn_up_exps.weight"),
        &format!("blk.{l}.ffn_up"),
        n_exp,
        bytes,
    )?;
    let down_exps = source.load_packed_moe(
        dev,
        &format!("blk.{l}.ffn_down_exps.weight"),
        &format!("blk.{l}.ffn_down"),
        n_exp,
        bytes,
    )?;
    Ok((gate_exps, up_exps, down_exps))
}

fn load_qwen4_ffn<S: Qwen4TensorSource>(
    source: &S,
    dev: &Device,
    l: usize,
    cfg: &ModelConfig,
    bytes: &mut u64,
) -> Result<Qwen4FfnWeights> {
    let (router, shared, router_has_shared_gate) = load_qwen4_ffn_hot(source, dev, l, cfg, bytes)?;
    let (gate_exps, up_exps, down_exps) = load_qwen4_ffn_experts(source, dev, l, cfg, bytes)?;
    Ok(Qwen4FfnWeights {
        router,
        gate_exps,
        up_exps,
        down_exps,
        shared,
        router_has_shared_gate,
    })
}

fn load_qwen4_weights_from<S: Qwen4TensorSource>(
    dev: &Device,
    source: &S,
    cfg: &ModelConfig,
    opts: &LoadOptions,
    dist: Option<&DistContext>,
    bytes: &mut u64,
) -> Result<Qwen4Weights> {
    let q4 = &cfg.frontier.qwen4;
    let hc = q4.hc_mult.max(1);
    let h = cfg.hidden_size;
    let is_pp = dist.is_some_and(|d| d.is_pp());
    let pp_rank = dist.map_or(0, DistContext::rank);
    let pp_ws = dist.map_or(1, DistContext::world_size);
    let layer_range = dist
        .filter(|d| d.is_pp())
        .map_or(0..cfg.n_layers, |d| d.layer_range.clone());

    struct HotLayer {
        attn_hc: Qwen4HcMixWeights,
        attn: Qwen4AttnWeights,
        ffn_hc: Qwen4HcMixWeights,
        router: WeightMatrix,
        shared: Option<Qwen4SharedExpertWeights>,
        router_has_shared_gate: bool,
        ple: Option<Qwen4PleLayerWeights>,
    }

    // Phase 1 (Hot-First): allocate dense attention, DeltaNet, QSA, HC, PLE projections,
    // routers, and shared experts before cold bulk MoE experts so asymmetrical Flex Mode
    // systems place every always-touched tensor in the fast interleaved memory zone.
    let mut hot_layers = Vec::with_capacity(layer_range.len());
    for l in layer_range.clone() {
        let attn_hc =
            load_qwen4_hc_mix(source, dev, &format!("blk.{l}.hc_attn"), None, cfg, bytes)?;
        let is_recr = q4.is_recurrent_layer(l);
        let attn = if is_recr {
            let mut qkv_gate =
                source.load_opt_matrix(dev, &format!("blk.{l}.attn_qkv_gate.weight"), bytes)?;
            let (wqkv, wqkv_gate) = if qkv_gate.is_some() {
                (None, None)
            } else {
                (
                    Some(source.load_matrix(dev, &format!("blk.{l}.attn_qkv.weight"), bytes)?),
                    Some(source.load_matrix(dev, &format!("blk.{l}.attn_gate.weight"), bytes)?),
                )
            };

            let mut beta_alpha =
                source.load_opt_matrix(dev, &format!("blk.{l}.ssm_beta_alpha.weight"), bytes)?;
            let mut qkv_gate_ba_fused = false;
            if let (Some(qg), Some(ba)) = (qkv_gate.as_ref(), beta_alpha.as_ref())
                && let Some(fused_qba) = try_concat_q8_0_soa_rows(dev, qg, ba)
            {
                qkv_gate = Some(fused_qba);
                beta_alpha = None;
                qkv_gate_ba_fused = true;
            }
            let (ssm_beta, ssm_alpha) = if qkv_gate_ba_fused || beta_alpha.is_some() {
                (None, None)
            } else {
                (
                    Some(source.load_matrix(dev, &format!("blk.{l}.ssm_beta.weight"), bytes)?),
                    Some(source.load_matrix(dev, &format!("blk.{l}.ssm_alpha.weight"), bytes)?),
                )
            };

            Qwen4AttnWeights::Linear {
                qkv_gate,
                qkv_gate_ba_fused,
                wqkv,
                wqkv_gate,
                beta_alpha,
                ssm_beta,
                ssm_alpha,
                ssm_dt: source.load_vec_any(dev, &[&format!("blk.{l}.ssm_dt.bias")], bytes)?,
                ssm_a: source.load_vec_any(dev, &[&format!("blk.{l}.ssm_a")], bytes)?,
                ssm_conv1d: source.load_vec_any(
                    dev,
                    &[&format!("blk.{l}.ssm_conv1d.weight")],
                    bytes,
                )?,
                ssm_norm: source.load_vec_any(
                    dev,
                    &[&format!("blk.{l}.ssm_norm.weight")],
                    bytes,
                )?,
                ssm_out: source.load_matrix(dev, &format!("blk.{l}.ssm_out.weight"), bytes)?,
            }
        } else {
            load_qwen4_qsa_layer(source, dev, l, bytes)?
        };

        let ffn_hc = load_qwen4_hc_mix(source, dev, &format!("blk.{l}.hc_ffn"), None, cfg, bytes)?;
        let (router, shared, router_has_shared_gate) =
            load_qwen4_ffn_hot(source, dev, l, cfg, bytes)?;
        let ple = if q4.ple_layers.contains(&l) {
            Some(Qwen4PleLayerWeights {
                key: source.load_matrix(dev, &format!("blk.{l}.ple_key.weight"), bytes)?,
                value: source.load_matrix(dev, &format!("blk.{l}.ple_value.weight"), bytes)?,
                norm_key: source.load_hc_norm_any(
                    dev,
                    &[&format!("blk.{l}.ple_norm_key.weight")],
                    h,
                    hc,
                    bytes,
                )?,
                norm_query: source.load_hc_norm_any(
                    dev,
                    &[&format!("blk.{l}.ple_norm_query.weight")],
                    h,
                    hc,
                    bytes,
                )?,
                norm_conv: source.load_hc_norm_any(
                    dev,
                    &[&format!("blk.{l}.ple_norm_conv.weight")],
                    h,
                    hc,
                    bytes,
                )?,
                conv1d: source.load_vec_any(
                    dev,
                    &[&format!("blk.{l}.ple_conv1d.weight")],
                    bytes,
                )?,
            })
        } else {
            None
        };
        hot_layers.push(HotLayer {
            attn_hc,
            attn,
            ffn_hc,
            router,
            shared,
            router_has_shared_gate,
            ple,
        });
    }

    let need_head = !is_pp || pp_rank + 1 == pp_ws;
    let (hc_head_norm, hc_head_down, hc_head_up) = if need_head {
        (
            source.load_hc_norm_any(
                dev,
                &["output_hc_norm.weight", "hc_head_norm.weight"],
                h,
                hc,
                bytes,
            )?,
            source.load_matrix_any(
                dev,
                &["output_hc_down.weight", "hc_head_down.weight"],
                bytes,
            )?,
            source.load_matrix_any(dev, &["output_hc_up.weight", "hc_head_up.weight"], bytes)?,
        )
    } else {
        (
            dev.zeros_f32(1),
            WeightMatrix::F32 {
                buf: dev.zeros_f32(1),
                rows: 1,
                cols: 1,
            },
            WeightMatrix::F32 {
                buf: dev.zeros_f32(1),
                rows: 1,
                cols: 1,
            },
        )
    };

    // Phase 2: Bulk routed MoE experts (largest weights, sparse top-8/256 access).
    let mut layers = Vec::with_capacity(hot_layers.len());
    for (local_idx, hot) in hot_layers.into_iter().enumerate() {
        let l = layer_range.start + local_idx;
        let (gate_exps, up_exps, down_exps) = load_qwen4_ffn_experts(source, dev, l, cfg, bytes)?;
        layers.push(Qwen4LayerWeights {
            attn_hc: hot.attn_hc,
            attn: hot.attn,
            ffn_hc: hot.ffn_hc,
            ffn: Qwen4FfnWeights {
                router: hot.router,
                gate_exps,
                up_exps,
                down_exps,
                shared: hot.shared,
                router_has_shared_gate: hot.router_has_shared_gate,
            },
            ple: hot.ple,
        });
    }

    // Phase 3: Host/SSD PLE table (topology-aware offload keeps fast dual-channel RAM free on Flex Mode hosts).
    let topo =
        dubu_core::core::MemoryTopology::detect_with_override(opts.memory_channels.as_deref());
    let uma_budget = dubu_core::core::MemoryBudget::for_topology(&topo);
    let allocatable_uma = uma_budget.allocatable_bytes();
    let has_local_ple = layer_range.clone().any(|l| q4.ple_layers.contains(&l));
    let per_layer_tok_embd = if has_local_ple {
        source.load_ple_table(
            bytes,
            allocatable_uma,
            &topo,
            &["per_layer_token_embd.weight", "per_layer_tok_embd.weight"],
        )?
    } else {
        None
    };
    let per_layer_tok_embd_scale =
        if has_local_ple && source.has_tensor("per_layer_token_embd.scale") {
            source
                .read_f32_vec("per_layer_token_embd.scale")?
                .into_iter()
                .next()
                .unwrap_or(1.0)
        } else {
            1.0
        };

    let mtp = if need_head && q4.has_mtp {
        let ml = cfg.n_layers;
        let eh_proj_name = format!("blk.{ml}.nextn.eh_proj.weight");
        if source.has_tensor(&eh_proj_name) {
            let hc_head_norm_mtp = source
                .load_opt_vec_any(
                    dev,
                    &[&format!("blk.{ml}.nextn.hc_head_norm.weight")],
                    bytes,
                )?
                .map(|buf| {
                    // Repeat if synthetic [h] instead of [hc*h]
                    if buf.len == h && hc > 1 {
                        let v = dev.read_f32(&buf).unwrap_or_default();
                        let mut rep = Vec::with_capacity(hc * h);
                        for _ in 0..hc {
                            rep.extend_from_slice(&v);
                        }
                        dev.create_f32(&rep)
                    } else {
                        buf
                    }
                });
            Some(Qwen4MtpWeights {
                enorm: source.load_vec_any(
                    dev,
                    &[&format!("blk.{ml}.nextn.enorm.weight")],
                    bytes,
                )?,
                hnorm: source.load_hc_norm_any(
                    dev,
                    &[&format!("blk.{ml}.nextn.hnorm.weight")],
                    h,
                    hc,
                    bytes,
                )?,
                eh_proj: source.load_matrix(dev, &eh_proj_name, bytes)?,
                hc_head_norm: hc_head_norm_mtp,
                hc_head_down: source.load_opt_matrix(
                    dev,
                    &format!("blk.{ml}.nextn.hc_head_down.weight"),
                    bytes,
                )?,
                hc_head_up: source.load_opt_matrix(
                    dev,
                    &format!("blk.{ml}.nextn.hc_head_up.weight"),
                    bytes,
                )?,
                attn_hc: load_qwen4_hc_mix(
                    source,
                    dev,
                    &format!("blk.{ml}.nextn.hc_attn"),
                    Some(&format!("blk.{ml}.hc_attn")),
                    cfg,
                    bytes,
                )?,
                attn: load_qwen4_qsa_layer(source, dev, ml, bytes)?,
                ffn_hc: load_qwen4_hc_mix(
                    source,
                    dev,
                    &format!("blk.{ml}.nextn.hc_ffn"),
                    Some(&format!("blk.{ml}.hc_ffn")),
                    cfg,
                    bytes,
                )?,
                ffn: load_qwen4_ffn(source, dev, ml, cfg, bytes)?,
            })
        } else {
            None
        }
    } else {
        None
    };

    Ok(Qwen4Weights {
        layers,
        layer_offset: layer_range.start,
        per_layer_tok_embd,
        per_layer_tok_embd_scale,
        hc_head_norm,
        hc_head_down,
        hc_head_up,
        mtp,
        lora_shadow_2d: HashMap::new(),
        lora_shadow_moe: HashMap::new(),
        merged_lora_name: None,
    })
}
