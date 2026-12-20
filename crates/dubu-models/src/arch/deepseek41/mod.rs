use crate::arch::{FrontierFfnWeights, HostEmbeddingTable};
use crate::scratch::WeightMatrix;
use dubu_core::SsdOffloadStats;
use dubu_kernels::GpuBuffer;

mod cpu;
mod forward;
mod loader;

pub use cpu::CpuDeepSeekLayer;
pub use cpu::CpuDeepSeekMhc;
pub use cpu::CpuDeepSeekV41Model;
pub use forward::gpu_forward_deepseek41;
pub use forward::gpu_forward_deepseek41_dist;
pub use forward::gpu_forward_deepseek41_into_scratch_dist;
pub use forward::gpu_forward_deepseek41_scoped;
pub use loader::load_deepseek41_weights;
pub use loader::load_deepseek41_weights_shard;

#[allow(unused_imports)]
use cpu::cpu_load_mhc;
#[allow(unused_imports)]
use forward::gpu_forward_deepseek41_core;
#[allow(unused_imports)]
use forward::gpu_mhc_mixes_into;
#[allow(unused_imports)]
use loader::load_mhc;
#[allow(unused_imports)]
use loader::load_mhc_shard;
#[allow(unused_imports)]
use loader::read_shard_opt_f32_scalar;

pub struct DeepSeekEngramWeights {
    pub engram_kv: WeightMatrix, // [(hc + 1)*n_embd, ple_n_heads * ple_head_dim]
    pub engram_gate: GpuBuffer,  // [hc, n_embd]
    pub table: Option<EngramTable>,
    pub layer_hash_idx: usize,
}

pub struct DeepSeekMhcWeights {
    pub fn_w: WeightMatrix, // [(2 + hc)*hc, hc*n_embd]
    pub base: GpuBuffer,    // [(2 + hc)*hc]
    pub scale: GpuBuffer,   // [3]
}

pub struct DeepSeekLayerWeights {
    pub attn_norm: GpuBuffer,
    pub attn_sinks: Option<GpuBuffer>,
    pub wq_a: WeightMatrix,
    pub attn_q_a_norm: GpuBuffer,
    pub wq_b: WeightMatrix,
    pub wkv: WeightMatrix,
    pub attn_kv_norm: GpuBuffer,
    pub wo_a: Vec<WeightMatrix>, // `o_groups` slices
    pub wo_b: WeightMatrix,
    pub attn_comp_wkv: Option<WeightMatrix>,
    pub attn_comp_norm: Option<GpuBuffer>,
    pub attn_comp_wgate: Option<WeightMatrix>,
    pub indexer_attn_k: Option<WeightMatrix>,
    pub indexer_k_norm: Option<GpuBuffer>,
    pub indexer_attn_q_b: Option<WeightMatrix>,
    pub indexer_proj: Option<WeightMatrix>,
    pub attn_mhc: DeepSeekMhcWeights,
    pub ffn_mhc: DeepSeekMhcWeights,
    pub engram: Option<DeepSeekEngramWeights>,
    pub ffn_norm: GpuBuffer,
    pub ffn: FrontierFfnWeights,
}

pub enum EngramTable {
    Gpu(Box<WeightMatrix>),
    Offloaded(HostEmbeddingTable),
}

impl EngramTable {
    pub fn resident_ram_bytes(&self) -> u64 {
        match self {
            Self::Gpu(_) => 0,
            Self::Offloaded(t) => t.resident_ram_bytes(),
        }
    }

    pub fn ssd_offload_bytes(&self) -> u64 {
        match self {
            Self::Gpu(_) => 0,
            Self::Offloaded(t) => t.ssd_offload_bytes(),
        }
    }

    pub fn stats(&self) -> Option<SsdOffloadStats> {
        match self {
            Self::Gpu(_) => None,
            Self::Offloaded(t) => t.stats(),
        }
    }
}

pub struct DeepSeekV41Weights {
    pub per_layer_tok_embd: Option<EngramTable>,
    pub per_layer_tok_embd_scale: f32,
    pub layers: Vec<DeepSeekLayerWeights>,
}

impl DeepSeekV41Weights {
    pub fn gpu_bytes(&self, n_experts_used: usize) -> u64 {
        let mut total = 0u64;
        if let Some(EngramTable::Gpu(m)) = &self.per_layer_tok_embd {
            total += m.gpu_bytes();
        }
        for l in &self.layers {
            total += l.wq_a.gpu_bytes()
                + l.wq_b.gpu_bytes()
                + l.wkv.gpu_bytes()
                + l.wo_b.gpu_bytes()
                + l.attn_mhc.fn_w.gpu_bytes()
                + l.ffn_mhc.fn_w.gpu_bytes()
                + l.ffn.gpu_bytes(n_experts_used);
            for w in &l.wo_a {
                total += w.gpu_bytes();
            }
            if let Some(m) = &l.attn_comp_wkv {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.attn_comp_wgate {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.indexer_attn_k {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.indexer_attn_q_b {
                total += m.gpu_bytes();
            }
            if let Some(m) = &l.indexer_proj {
                total += m.gpu_bytes();
            }
            if let Some(eg) = &l.engram {
                total += eg.engram_kv.gpu_bytes();
                if let Some(EngramTable::Gpu(m)) = &eg.table {
                    total += m.gpu_bytes();
                }
            }
        }
        total
    }

    pub fn resident_ram_bytes(&self) -> u64 {
        let mut total = self
            .per_layer_tok_embd
            .as_ref()
            .map_or(0, EngramTable::resident_ram_bytes);
        for l in &self.layers {
            if let Some(eg) = &l.engram
                && let Some(t) = &eg.table
            {
                total += t.resident_ram_bytes();
            }
        }
        total
    }

    pub fn ssd_offload_bytes(&self) -> u64 {
        let mut total = self
            .per_layer_tok_embd
            .as_ref()
            .map_or(0, EngramTable::ssd_offload_bytes);
        for l in &self.layers {
            if let Some(eg) = &l.engram
                && let Some(t) = &eg.table
            {
                total += t.ssd_offload_bytes();
            }
        }
        total
    }

    pub fn ssd_offload_stats(&self) -> Option<SsdOffloadStats> {
        let mut acc = self
            .per_layer_tok_embd
            .as_ref()
            .and_then(EngramTable::stats);
        for l in &self.layers {
            if let Some(eg) = &l.engram
                && let Some(t) = &eg.table
                && let Some(s) = t.stats()
            {
                if let Some(a) = &mut acc {
                    a.cache_hits += s.cache_hits;
                    a.cache_misses += s.cache_misses;
                    a.batch_dedup_hits += s.batch_dedup_hits;
                    a.ssd_reads += s.ssd_reads;
                    a.ssd_coalesced_reads += s.ssd_coalesced_reads;
                    a.ssd_bytes_read += s.ssd_bytes_read;
                    a.prefetch_calls += s.prefetch_calls;
                    a.prefetch_wait_us += s.prefetch_wait_us;
                    a.direct_io_active |= s.direct_io_active;
                    a.dram_cache_bytes += s.dram_cache_bytes;
                    a.ssd_table_bytes += s.ssd_table_bytes;
                } else {
                    acc = Some(s);
                }
            }
        }
        acc
    }
}
