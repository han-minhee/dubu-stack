use super::super::*;

use dubu_core::core::DeviceProfile;
use dubu_kv::kv::{KvCacheConfig, KvDType, LayerKvSpec};

impl ModelConfig {
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Build heterogeneous, shared, tied, recurrent, or looped KV cache configuration for `self`.
    pub fn kv_cache_config(
        &self,
        profile: &DeviceProfile,
        max_seq_len: usize,
        dtype: KvDType,
    ) -> dubu_kv::kv::Result<KvCacheConfig> {
        self.kv_cache_config_dist(profile, max_seq_len, dtype, None)
    }

    /// Build distributed-aware KV cache configuration (per-rank `n_kv_heads` for TP, per-rank layers for PP).
    pub fn kv_cache_config_dist(
        &self,
        profile: &DeviceProfile,
        max_seq_len: usize,
        dtype: KvDType,
        dist: Option<&crate::models::dist::DistContext>,
    ) -> dubu_kv::kv::Result<KvCacheConfig> {
        let mut specs = Vec::new();
        let tp_ws = dist.filter(|d| d.is_tp()).map_or(1, |d| d.world_size());
        let local_n_kv = (self.n_kv_heads / tp_ws).max(1);
        match self.arch {
            ModelArch::Qwen4 => {
                let q4 = &self.frontier.qwen4;
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_recr = q4.is_recurrent_layer(il) || !owned_layer;
                    specs.push(LayerKvSpec {
                        n_kv_heads: self.n_kv_heads,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: is_recr,
                        window_size: 0,
                        indexer_k_dim: 0,
                    });
                }
                if q4.has_mtp {
                    let owns_last = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.rank() + 1 == d.world_size());
                    specs.push(LayerKvSpec {
                        n_kv_heads: self.n_kv_heads,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: !owns_last,
                        window_size: 0,
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::Gemma4 => {
                let g4 = &self.frontier.gemma4;
                let swa_start_shared = self.n_layers.saturating_sub(g4.n_kv_shared_layers);
                let mut last_swa_src = None;
                let mut last_global_src = None;
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_swa = self
                        .frontier
                        .sliding_window_pattern
                        .get(il)
                        .copied()
                        .unwrap_or(false);
                    let n_kv = if is_swa {
                        g4.n_kv_heads_swa
                    } else {
                        g4.n_kv_heads_global
                    };
                    let n_kv = if tp_ws > 1 { n_kv / tp_ws } else { n_kv };
                    let hd = if is_swa {
                        g4.head_dim_swa
                    } else {
                        g4.head_dim_global
                    };
                    let shared_source = if il >= swa_start_shared {
                        if is_swa {
                            last_swa_src
                        } else {
                            last_global_src
                        }
                    } else {
                        if is_swa {
                            last_swa_src = Some(il);
                        } else {
                            last_global_src = Some(il);
                        }
                        None
                    };
                    specs.push(LayerKvSpec {
                        n_kv_heads: n_kv,
                        head_dim: hd,
                        shared_source,
                        // Separate K/V buffers are required even with alternative attention
                        // because the RoPE/KV-write kernel writes K (normed+RoPE) and V
                        // (weightless norm, no RoPE) to distinct buffers.
                        kv_tied_k_v: false,
                        is_recurrent: !owned_layer,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::DeepSeekV41 => {
                let ds = &self.frontier.deepseek41;
                for il in 0..self.n_layers {
                    let src = ds.csa2_kv_src.get(il).copied().unwrap_or(-1);
                    let is_swa = self
                        .frontier
                        .sliding_window_pattern
                        .get(il)
                        .copied()
                        .unwrap_or(false);
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: self.head_dim,
                        shared_source: if src >= 0 { Some(src as usize) } else { None },
                        kv_tied_k_v: true, // MLA latent K == V
                        is_recurrent: false,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::Llada3Live => {
                let ll = &self.frontier.llada3_live;
                let group = ll.layer_group_size.max(1);
                let abs_dim = ll.kv_lora_rank + ll.qk_rope_head_dim;
                for il in 0..self.n_layers {
                    let is_mla = (il + 1).is_multiple_of(group);
                    let is_recr = !is_mla;
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: if is_recr { 1 } else { abs_dim },
                        shared_source: None,
                        kv_tied_k_v: !is_recr,
                        is_recurrent: is_recr,
                        window_size: 0,
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::FishOmni => {
                for il in 0..self.n_layers {
                    let is_full = (il + 1).is_multiple_of(4);
                    specs.push(LayerKvSpec {
                        n_kv_heads: if is_full { self.n_kv_heads } else { 1 },
                        head_dim: if is_full { self.head_dim } else { 1 },
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: !is_full,
                        window_size: 0,
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::Ling3 => {
                let l3 = &self.frontier.ling3;
                let abs_dim = l3.kv_lora_rank + l3.qk_rope_head_dim;
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_csa = l3.is_csa_layer(il);
                    let is_recr = !is_csa || !owned_layer;
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: if is_recr { 1 } else { abs_dim },
                        shared_source: None,
                        kv_tied_k_v: !is_recr,
                        is_recurrent: is_recr,
                        window_size: 0,
                        indexer_k_dim: if is_recr { 0 } else { l3.index_head_dim },
                    });
                }
            }
            ModelArch::Hy4Flash => {
                let hy = &self.frontier.hy4;
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_swa = self
                        .frontier
                        .sliding_window_pattern
                        .get(il)
                        .copied()
                        .unwrap_or(false);
                    let _has_indexer = hy.indexer_types.get(il).copied().unwrap_or(false);
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: true,
                        is_recurrent: !owned_layer,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
                if hy.has_mtp {
                    let owns_last = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.rank() + 1 == d.world_size());
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: true,
                        is_recurrent: !owns_last,
                        window_size: if hy.nextn_is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::Inkling2Loop => {
                let ink = &self.frontier.inkling2;
                let total_visits = ink.total_visits(self.n_layers);
                for visit in 0..total_visits {
                    let phys = ink.physical_layer(self.n_layers, visit);
                    let is_swa = self
                        .frontier
                        .sliding_window_pattern
                        .get(phys)
                        .copied()
                        .unwrap_or(false);
                    specs.push(LayerKvSpec {
                        n_kv_heads: local_n_kv,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: false,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::Ernie55 => {
                let e55 = &self.frontier.ernie55;
                let abs_dim = (e55.kv_lora_rank + self.frontier.rope_dim).max(e55.hca_head_dim);
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_hca = e55.compress_ratios.get(il).copied().unwrap_or(128) != 0;
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: abs_dim,
                        shared_source: None,
                        kv_tied_k_v: true,
                        is_recurrent: !owned_layer,
                        window_size: if is_hca {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::NemoChonk => {
                let nc = &self.frontier.nemochonk;
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_gdp = nc.is_gdp.get(il).copied().unwrap_or(false);
                    let is_recr = is_gdp || !owned_layer;
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: is_recr,
                        window_size: 0,
                        indexer_k_dim: if is_recr { 0 } else { nc.indexer_head_dim },
                    });
                }
                for _ in 0..nc.mtp_layers {
                    let owns_last = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.rank() + 1 == d.world_size());
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: !owns_last,
                        window_size: 0,
                        indexer_k_dim: if owns_last { nc.indexer_head_dim } else { 0 },
                    });
                }
            }
            _ => {
                for il in 0..self.n_layers {
                    let is_swa = self
                        .frontier
                        .sliding_window_pattern
                        .get(il)
                        .copied()
                        .unwrap_or(false);
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let ik_dim = if owned_layer && self.arch == ModelArch::MiniMaxM3 {
                        self.frontier.minimax_m3.msa_indexer_dim
                    } else {
                        0
                    };
                    specs.push(LayerKvSpec {
                        n_kv_heads: local_n_kv,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: !owned_layer,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: ik_dim,
                    });
                }
            }
        }
        KvCacheConfig::heterogeneous(profile, specs, max_seq_len, dtype)
    }

    /// Truncate `n_layers` (for fast partial-model loading) while clamping per-architecture layer
    /// metadata so partial loaders and KV geometry stay valid. Returns the original layer count.
    pub fn truncate_layers(&mut self, max_layers: usize) -> usize {
        let original = self.n_layers;
        if max_layers == 0 || max_layers >= self.n_layers {
            return original;
        }
        self.n_layers = max_layers;
        self.frontier.n_layer_dense_lead = self.frontier.n_layer_dense_lead.min(max_layers);
        self.frontier.gemma4.n_kv_shared_layers = 0;
        self.frontier.qwen4.recurrent_layers.truncate(max_layers);
        self.frontier.qwen4.compress_ratios.truncate(max_layers);
        self.frontier.qwen4.ple_layers.retain(|&l| l < max_layers);
        self.frontier.qwen4.has_mtp = false;
        self.frontier.hy4.head_counts.truncate(max_layers);
        self.frontier.hy4.indexer_types.truncate(max_layers);
        self.frontier.hy4.engram_layers.retain(|&l| l < max_layers);
        self.frontier.hy4.has_mtp = false;
        self.frontier.ernie55.compress_ratios.truncate(max_layers);
        self.frontier.ernie55.has_mtp = false;
        self.frontier.nemochonk.is_gdp.truncate(max_layers);
        self.frontier.nemochonk.layer_ffn_len.truncate(max_layers);
        self.frontier
            .nemochonk
            .layer_expert_ffn_len
            .truncate(max_layers);
        self.frontier.nemochonk.mtp_layers = 0;
        self.frontier.ling3.layer_is_csa.truncate(max_layers);
        self.frontier
            .ling3
            .expert_swiglu_limits
            .truncate(max_layers);
        self.frontier
            .ling3
            .shared_swiglu_limits
            .truncate(max_layers);
        self.frontier.sliding_window_pattern.truncate(max_layers);
        original
    }

    /// Estimate per-component memory footprint for automatic heterogeneous pipeline stage sizing.
    pub fn estimate_memory_for_pp(
        &self,
        kv_context_len: usize,
    ) -> dubu_dist::dist::ModelMemoryEstimate {
        let h = self.hidden_size.max(1) as u64;
        let vocab = self.vocab_size.max(1) as u64;
        // Assume ~0.75 B/param avg across quantized GPU weights (Q4_K / Q8_0 mixed).
        let embed_bytes = (vocab.saturating_mul(h) * 3) / 4;
        // With PP, both rank 0 (embedding) and last rank (lm_head, even when tied) hold vocab weights.
        let lm_head_bytes = embed_bytes;
        let attn_params = h.saturating_mul(self.q_dim().max(self.hidden_size) as u64)
            + 2 * h.saturating_mul(self.kv_dim().max(1) as u64)
            + (self.q_dim().max(self.hidden_size) as u64).saturating_mul(h);
        let ffn_params = if self.arch == ModelArch::NemoChonk {
            // NemoChonk uses 2-matrix (up + down, ReLU²) FFNs with per-layer dense/MoE widths
            // and latent-space routed experts (`moe_latent_size` instead of `hidden_size`).
            let nc = &self.frontier.nemochonk;
            let n_exp = self.n_experts as u64;
            let latent = if nc.moe_latent_size > 0 {
                nc.moe_latent_size as u64
            } else {
                h
            };
            let n_layers = self.n_layers.max(1);
            let mut total_ffn = 0u64;
            for l in 0..n_layers {
                let dense_inter = nc
                    .layer_ffn_len
                    .get(l)
                    .copied()
                    .unwrap_or(self.intermediate_size) as u64;
                let exp_inter =
                    nc.layer_expert_ffn_len
                        .get(l)
                        .copied()
                        .unwrap_or(self.expert_intermediate_size) as u64;
                let layer_dense = 2u64.saturating_mul(h).saturating_mul(dense_inter);
                let layer_moe = if n_exp > 0 && exp_inter > 0 {
                    n_exp
                        .saturating_mul(2u64.saturating_mul(latent).saturating_mul(exp_inter))
                        .saturating_add(2u64.saturating_mul(h).saturating_mul(latent))
                } else {
                    0
                };
                total_ffn = total_ffn.saturating_add(layer_dense.saturating_add(layer_moe));
            }
            total_ffn.div_ceil(n_layers as u64)
        } else if self.n_experts > 0 && self.expert_intermediate_size > 0 {
            let exp_inter = self.expert_intermediate_size as u64;
            let n_exp = self.n_experts as u64;
            let dense_inter = if self.frontier.has_shared_expert {
                self.frontier.shared_intermediate_size as u64
            } else {
                0
            };
            n_exp.saturating_mul(3 * h * exp_inter) + 3 * h * dense_inter
        } else {
            // Never multiply dense `intermediate_size` by `n_experts` when
            // `expert_intermediate_size == 0` (avoids ~10x overestimates on hybrid/MoE configs).
            let inter = self.intermediate_size.max(1) as u64;
            3 * h * inter
        };
        let per_layer_weight_bytes = (((attn_params + ffn_params) * 3) / 4).max(1024 * 1024);
        let kv_per_tok = 2u64
            .saturating_mul(self.n_kv_heads.max(1) as u64)
            .saturating_mul(self.head_dim.max(1) as u64);
        let avg_kv_len = if !self.frontier.sliding_window_pattern.is_empty()
            && self.frontier.sliding_window > 0
        {
            let win = kv_context_len.min(self.frontier.sliding_window) as u64;
            let n_pat = self.frontier.sliding_window_pattern.len().max(1) as u64;
            let sum_len: u64 = self
                .frontier
                .sliding_window_pattern
                .iter()
                .map(|&is_swa| if is_swa { win } else { kv_context_len as u64 })
                .sum();
            sum_len.div_ceil(n_pat)
        } else {
            kv_context_len as u64
        };
        let kv_bytes_per_layer = kv_per_tok.saturating_mul(avg_kv_len);
        let locked_tail_layers = if self.arch == ModelArch::Gemma4 {
            self.frontier.gemma4.n_kv_shared_layers
        } else {
            0
        };
        dubu_dist::dist::ModelMemoryEstimate {
            n_layers: self.n_layers,
            embed_bytes,
            lm_head_bytes,
            per_layer_weight_bytes,
            kv_bytes_per_layer,
            locked_tail_layers,
        }
    }
}
