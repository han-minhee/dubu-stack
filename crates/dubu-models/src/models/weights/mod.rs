use crate::models::scratch::{HostMatrixLayout, HostSpilledMatrix, WeightMatrix};
use dubu_core::core::{AsyncBlockStoreBackend, DType, SsdOffloadConfig, SsdOffloadStats};
use dubu_kernels::kernels::{Device, GpuBuffer};
use rayon::prelude::*;

mod gguf;
mod prepare;
mod shard;
mod ssd_offload;
#[cfg(test)]
mod tests;
pub mod topology;

pub use ssd_offload::ColdExpertSsdRuntime;
pub use topology::{LedgerBudgetBinding, ModelTopologyManifest};

pub use prepare::PreparedTensor;
pub use prepare::matrix_q8_0_repack_byte_sizes_tp;
pub use prepare::prepare_matrix_from_gguf;
pub use prepare::prepare_matrix_tp_into;
pub use prepare::prepare_qkv_or_merge_tp_into;
pub use prepare::prepare_raw_slice;
pub use prepare::qkv_q8_0_repack_byte_sizes_tp;
pub use prepare::read_f32_vector;
pub use prepare::set_direct_q4k_device_default;
pub use prepare::upload_matrix;
pub use shard::linux_alloc;
pub use shard::load_shard_matrix;
pub use shard::load_shard_opt_matrix;
pub use shard::load_shard_opt_vec;
pub use shard::load_shard_packed_moe;
pub use shard::load_shard_vec;

use prepare::slice_prepared_rows;

#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Repack quantized matrices into UMA-aligned SoA layout (`qs` + pre-multiplied `scales_mins`).
    pub repack_soa: bool,
    /// Tiered SSD offloading and bounded DRAM hot-cache configuration for Engram / PLE tables.
    pub ssd_offload: SsdOffloadConfig,
    /// Optional GPU weight heap budget (bytes) before excess matrices/MoE banks spill into Host RAM.
    /// Overridden by `DUBU_HOST_SPILL_AFTER_GB` when set.
    pub gpu_weight_budget_bytes: Option<u64>,
    /// Optional `BudgetLedger` domain binding for atomic GPU weight reservation during load.
    pub ledger_budget: Option<LedgerBudgetBinding>,
    /// Memory tier placement policy guiding automatic table offload decisions.
    pub memory_policy: dubu_core::core::MemoryTierPolicy,
    /// Optional explicit memory channel topology override (e.g. `"8G+48G@5600"`).
    pub memory_channels: Option<String>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            repack_soa: true,
            ssd_offload: SsdOffloadConfig::default(),
            gpu_weight_budget_bytes: None,
            ledger_budget: None,
            memory_policy: dubu_core::core::MemoryTierPolicy::Auto,
            memory_channels: None,
        }
    }
}

pub fn begin_device_weight_budget(
    dev: &Device,
    opts: &LoadOptions,
) -> dubu_kernels::kernels::GpuWeightBudgetGuard {
    if let Some(binding) = &opts.ledger_budget {
        dev.begin_ledger_weight_budget(std::sync::Arc::clone(&binding.ledger), binding.domain)
    } else {
        dev.begin_weight_budget(resolve_effective_gpu_weight_budget(opts))
    }
}

/// Resolve the active GPU weight budget from `DUBU_HOST_SPILL_AFTER_GB` or `opts`.
pub fn resolve_effective_gpu_weight_budget(opts: &LoadOptions) -> Option<u64> {
    if let Ok(raw) = std::env::var("DUBU_HOST_SPILL_AFTER_GB") {
        let s = raw.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "0" | "off" | "none" | "false" | "unlimited") {
            return None;
        }
        if let Ok(gb) = s.parse::<f64>()
            && gb.is_finite()
            && gb > 0.0
        {
            return Some((gb * (1024.0 * 1024.0 * 1024.0)) as u64);
        }
    }
    opts.gpu_weight_budget_bytes
}

fn make_dense_matrix_budgeted<'a>(
    dev: &Device,
    layout: HostMatrixLayout,
    rows: usize,
    cols: usize,
    padded_rows: usize,
    planes: Vec<std::borrow::Cow<'a, [u8]>>,
) -> WeightMatrix {
    let est_bytes: u64 = planes.iter().map(|p| p.len() as u64).sum();
    if !dev.try_reserve_gpu_weight_bytes(est_bytes) {
        dev.record_host_spilled_bytes(est_bytes);
        return WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
            layout,
            rows,
            cols,
            padded_rows,
            planes: planes
                .into_iter()
                .map(std::borrow::Cow::into_owned)
                .collect(),
        }));
    }
    let bufs: Vec<GpuBuffer> = planes
        .into_iter()
        .map(|p| match p {
            std::borrow::Cow::Owned(v) => dev.create_u32_from_vec_u8(v),
            std::borrow::Cow::Borrowed(s) => dev.create_u32_from_bytes(s),
        })
        .collect();
    let mut bufs = bufs.into_iter();
    let mut next = || bufs.next().expect("plane count matches matrix layout");
    match layout {
        HostMatrixLayout::F32 => WeightMatrix::F32 {
            buf: next(),
            rows,
            cols,
        },
        HostMatrixLayout::F16Packed => WeightMatrix::F16Packed {
            buf: next(),
            rows,
            cols,
        },
        HostMatrixLayout::Bf16Packed => WeightMatrix::Bf16Packed {
            buf: next(),
            rows,
            cols,
        },
        HostMatrixLayout::Q4_0SoA { scales_per_row_u32 } => WeightMatrix::Q4_0SoA {
            qs: next(),
            scales: next(),
            rows,
            cols,
            scales_per_row_u32,
        },
        HostMatrixLayout::Q8_0SoA {
            qs_row_stride_u32,
            scales_per_row_u32,
        } => WeightMatrix::Q8_0SoA {
            qs: next(),
            scales: next(),
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        },
        HostMatrixLayout::Q4KSoA => WeightMatrix::Q4KSoA {
            qs: next(),
            scales_mins: next(),
            rows,
            cols,
        },
        HostMatrixLayout::Q5KSoA => WeightMatrix::Q5KSoA {
            qs: next(),
            qh: next(),
            scales_mins: next(),
            rows,
            cols,
        },
        HostMatrixLayout::Q6KSoA => WeightMatrix::Q6KSoA {
            ql: next(),
            qh: next(),
            scales: next(),
            rows,
            cols,
        },
        HostMatrixLayout::Q4KDirect => WeightMatrix::Q4KDirect {
            raw_u32: next(),
            rows,
            cols,
        },
        HostMatrixLayout::UProg24 => WeightMatrix::UProg24 {
            plane_hi: next(),
            plane_lo: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::U2I8 => WeightMatrix::U2I8 {
            plane_b2: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::U2I8_64 => WeightMatrix::U2I8_64 {
            plane_b2: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::U3Sliced => WeightMatrix::U3Sliced {
            plane_b2: next(),
            plane_b1: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::USpq3Ldlq => WeightMatrix::USpq3Ldlq {
            plane_b2: next(),
            plane_b1: next(),
            scales: next(),
            outliers: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::URes24 => WeightMatrix::URes24 {
            plane_base: next(),
            scales_base: next(),
            plane_res: next(),
            scales_res: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::UProg45 => WeightMatrix::UProg45 {
            plane_b4: next(),
            plane_b1: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::UProg46 => WeightMatrix::UProg46 {
            plane_b4: next(),
            plane_b2: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::U8H => WeightMatrix::U8H {
            qs: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
    }
}

fn make_q8_0_matrix_or_spilled(
    dev: &Device,
    qs_bytes: &[u8],
    scales_bytes: &[u8],
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> WeightMatrix {
    let est_bytes = (qs_bytes.len() + scales_bytes.len()) as u64;
    let spilled = !dev.try_reserve_gpu_weight_bytes(est_bytes);
    if spilled {
        dev.record_host_spilled_bytes(est_bytes);
    }
    let row_qs_bytes = qs_row_stride_u32 * 4;
    let row_sc_bytes = scales_per_row_u32 * 4;
    let limit = dev.max_alloc_bytes;
    if limit > 0
        && (qs_bytes.len() as u64 > limit || scales_bytes.len() as u64 > limit)
        && rows > 1
        && row_qs_bytes > 0
        && row_sc_bytes > 0
        && qs_bytes.len() == rows * row_qs_bytes
        && scales_bytes.len() == rows * row_sc_bytes
    {
        let safe_bytes = (limit as usize * 3 / 4).max(row_qs_bytes.max(row_sc_bytes));
        let max_by_qs = (safe_bytes / row_qs_bytes).max(1);
        let max_by_sc = (safe_bytes / row_sc_bytes).max(1);
        let raw_chunk = max_by_qs.min(max_by_sc).min(rows);
        let chunk_rows = if raw_chunk >= 64 {
            (raw_chunk & !63).max(64)
        } else {
            raw_chunk
        };
        let mut chunks = Vec::with_capacity(rows.div_ceil(chunk_rows));
        let mut r0 = 0usize;
        while r0 < rows {
            let r1 = (r0 + chunk_rows).min(rows);
            let q_slice = &qs_bytes[r0 * row_qs_bytes..r1 * row_qs_bytes];
            let s_slice = &scales_bytes[r0 * row_sc_bytes..r1 * row_sc_bytes];
            let chunk = if spilled {
                WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
                    layout: HostMatrixLayout::Q8_0SoA {
                        qs_row_stride_u32,
                        scales_per_row_u32,
                    },
                    rows: r1 - r0,
                    cols,
                    padded_rows: r1 - r0,
                    planes: vec![q_slice.to_vec(), s_slice.to_vec()],
                }))
            } else {
                WeightMatrix::Q8_0SoA {
                    qs: dev.create_u32_from_bytes(q_slice),
                    scales: dev.create_u32_from_bytes(s_slice),
                    rows: r1 - r0,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                }
            };
            chunks.push(chunk);
            r0 = r1;
        }
        WeightMatrix::RowChunked {
            chunks,
            rows,
            cols,
            dtype: DType::Q8_0,
        }
    } else if spilled {
        WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
            layout: HostMatrixLayout::Q8_0SoA {
                qs_row_stride_u32,
                scales_per_row_u32,
            },
            rows,
            cols,
            padded_rows: rows,
            planes: vec![qs_bytes.to_vec(), scales_bytes.to_vec()],
        }))
    } else {
        WeightMatrix::Q8_0SoA {
            qs: dev.create_u32_from_bytes(qs_bytes),
            scales: dev.create_u32_from_bytes(scales_bytes),
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        }
    }
}

pub struct ExpertWeights {
    pub gate: WeightMatrix,
    pub up: WeightMatrix,
    pub down: WeightMatrix,
}

#[allow(clippy::large_enum_variant)]
pub enum FfnWeights {
    Dense {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
    Moe {
        router: WeightMatrix,
        experts: Vec<ExpertWeights>,
    },
}

pub struct LayerWeights {
    pub attn_norm: GpuBuffer,
    pub q_proj: WeightMatrix,
    pub k_proj: WeightMatrix,
    pub v_proj: WeightMatrix,
    pub q_bias: Option<GpuBuffer>,
    pub k_bias: Option<GpuBuffer>,
    pub v_bias: Option<GpuBuffer>,
    pub q_norm: Option<GpuBuffer>,
    pub k_norm: Option<GpuBuffer>,
    pub o_proj: WeightMatrix,
    pub ffn_norm: GpuBuffer,
    pub ffn: FfnWeights,
}

pub enum ModelWeightsVariant {
    Standard,
    #[cfg(feature = "model-qwen4")]
    Qwen4(Box<crate::models::arch::qwen4::Qwen4Weights>),
    #[cfg(feature = "model-gemma4")]
    Gemma4(Box<crate::models::arch::gemma4::Gemma4Weights>),
    #[cfg(feature = "model-deepseek41")]
    DeepSeekV41(Box<crate::models::arch::deepseek41::DeepSeekV41Weights>),
    #[cfg(feature = "model-inkling2")]
    Inkling2(Box<crate::models::arch::inkling2::Inkling2Weights>),
    #[cfg(feature = "model-minimax-m3")]
    MiniMaxM3(Box<crate::models::arch::minimax_m3::MiniMaxM3Weights>),
    #[cfg(feature = "model-hy4-flash")]
    Hy4Flash(Box<crate::models::arch::hy4_flash::Hy4FlashWeights>),
    #[cfg(feature = "model-ernie55")]
    Ernie55(Box<crate::models::arch::ernie55::Ernie55Weights>),
    #[cfg(feature = "model-nemochonk")]
    NemoChonk(Box<crate::models::arch::nemochonk::NemoChonkWeights>),
    #[cfg(feature = "model-muse-glimmer")]
    MuseGlimmer(Box<crate::models::arch::muse_glimmer::MuseGlimmerWeights>),
    #[cfg(feature = "model-ling3")]
    Ling3(Box<crate::models::arch::ling3::Ling3Weights>),
}

pub struct TransformerWeights {
    pub token_embd: WeightMatrix,
    pub layers: Vec<LayerWeights>,
    pub output_norm: GpuBuffer,
    pub output: Option<WeightMatrix>,
    pub total_gpu_bytes: u64,
    /// Bytes of weight matrices / MoE expert banks spilled to Host RAM outside WDDM's GPU heap.
    pub host_spilled_bytes: u64,
    pub variant: ModelWeightsVariant,
    /// Global layer index offset (`> 0` for non-first Pipeline Parallel stages).
    pub layer_offset: usize,
    /// Runtime `.dubu` cold-expert & prefill-refinement SSD controller (active only when
    /// the shard carries `SsdColdTail` / `SsdRefinement` spans).
    pub cold_expert_ssd: Option<std::sync::Mutex<ColdExpertSsdRuntime>>,
    /// Logical object catalog and plane breakdown extracted from `.dubu` shards.
    pub topology_manifest: Option<ModelTopologyManifest>,
}

impl TransformerWeights {
    /// Check the `B >= B*` analytical SSD progressive refinement gate on the active device.
    pub fn should_stream_ssd_refinement(&self, dev: &Device, batch: usize) -> bool {
        let Some(rt) = &self.cold_expert_ssd else {
            return false;
        };
        let eff_tflops = (dev.profile.estimated_bandwidth_gbs * 0.14).clamp(1.0, 60.0);
        let ssd_bw_gbs = 7.0;
        rt.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .should_stream_refinement(batch, eff_tflops, ssd_bw_gbs)
    }

    /// Bytes held in host-resident mmap/RAM tables (or bounded DRAM hot cache when SSD-offloaded),
    /// plus weight matrices / MoE banks spilled to Host RAM outside the GPU heap cap.
    pub fn host_resident_bytes(&self) -> u64 {
        let variant_ram: u64 = match &self.variant {
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(g) => g
                .per_layer_tok_embd
                .as_ref()
                .map_or(0, |t| t.resident_ram_bytes()),
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(q) => q
                .per_layer_tok_embd
                .as_ref()
                .map_or(0, |t| t.resident_ram_bytes()),
            #[cfg(feature = "model-deepseek41")]
            ModelWeightsVariant::DeepSeekV41(d) => d.resident_ram_bytes(),
            #[cfg(feature = "model-hy4-flash")]
            ModelWeightsVariant::Hy4Flash(h) => h.host_resident_bytes(),
            _ => 0,
        };
        variant_ram + self.host_spilled_bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_load(
        token_embd: WeightMatrix,
        layers: Vec<LayerWeights>,
        output_norm: GpuBuffer,
        output: Option<WeightMatrix>,
        total_gpu_bytes: u64,
        variant: ModelWeightsVariant,
        layer_offset: usize,
        budget_guard: &dubu_kernels::kernels::GpuWeightBudgetGuard,
        cold_expert_ssd: Option<std::sync::Mutex<ColdExpertSsdRuntime>>,
    ) -> Self {
        let (gpu_reserved, host_spilled_bytes, spilled_count) = budget_guard.stats();
        if host_spilled_bytes > 0 {
            tracing::info!(
                gpu_weight_mib = total_gpu_bytes as f64 / (1024.0 * 1024.0),
                gpu_reserved_mib = gpu_reserved as f64 / (1024.0 * 1024.0),
                host_spilled_mib = host_spilled_bytes as f64 / (1024.0 * 1024.0),
                spilled_tensors = spilled_count,
                "spilled overflow weights to Host RAM to stay within GPU heap budget"
            );
        }
        Self {
            token_embd,
            layers,
            output_norm,
            output,
            total_gpu_bytes,
            host_spilled_bytes,
            variant,
            layer_offset,
            cold_expert_ssd,
            topology_manifest: None,
        }
    }

    pub fn with_topology_manifest(mut self, manifest: Option<ModelTopologyManifest>) -> Self {
        self.topology_manifest = manifest;
        self
    }

    /// Bytes kept offloaded on SSD (excluded from physical RAM admission).
    pub fn ssd_offload_bytes(&self) -> u64 {
        let table_bytes: u64 = match &self.variant {
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(g) => g
                .per_layer_tok_embd
                .as_ref()
                .map_or(0, |t| t.ssd_offload_bytes()),
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(q) => q
                .per_layer_tok_embd
                .as_ref()
                .map_or(0, |t| t.ssd_offload_bytes()),
            #[cfg(feature = "model-deepseek41")]
            ModelWeightsVariant::DeepSeekV41(d) => d.ssd_offload_bytes(),
            #[cfg(feature = "model-hy4-flash")]
            ModelWeightsVariant::Hy4Flash(h) => h.ssd_offload_bytes(),
            _ => 0,
        };
        let cold_bytes = self.cold_expert_ssd.as_ref().map_or(0, |rt| {
            rt.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .cold_bytes_total
        });
        table_bytes.saturating_add(cold_bytes)
    }

    pub fn ssd_offload_stats(&self) -> Option<SsdOffloadStats> {
        let mut base: Option<SsdOffloadStats> = match &self.variant {
            #[cfg(feature = "model-gemma4")]
            ModelWeightsVariant::Gemma4(g) => g.per_layer_tok_embd.as_ref().and_then(|t| t.stats()),
            #[cfg(feature = "model-qwen4")]
            ModelWeightsVariant::Qwen4(q) => q.per_layer_tok_embd.as_ref().and_then(|t| t.stats()),
            #[cfg(feature = "model-deepseek41")]
            ModelWeightsVariant::DeepSeekV41(d) => d.ssd_offload_stats(),
            #[cfg(feature = "model-hy4-flash")]
            ModelWeightsVariant::Hy4Flash(h) => {
                h.per_layer_tok_embd.as_ref().and_then(|t| t.stats())
            }
            _ => None,
        };
        let cold = self.cold_expert_ssd.as_ref().map(|rt| {
            rt.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .stats_snapshot()
        });
        match (base.as_mut(), cold) {
            (Some(b), Some(c)) => {
                b.cache_hits += c.cache_hits;
                b.cache_misses += c.cache_misses;
                b.batch_dedup_hits += c.batch_dedup_hits;
                b.ssd_reads += c.ssd_reads;
                b.ssd_coalesced_reads += c.ssd_coalesced_reads;
                b.ssd_bytes_read += c.ssd_bytes_read;
                b.prefetch_calls += c.prefetch_calls;
                b.prefetch_wait_us += c.prefetch_wait_us;
                b.dram_cache_bytes += c.dram_cache_bytes;
                b.ssd_table_bytes += c.ssd_table_bytes;
                b.ssd_stall_us += c.ssd_stall_us;
                b.ssd_backend = b.ssd_backend.or(c.ssd_backend);
                b.direct_io_active |= c.direct_io_active;
                base
            }
            (None, Some(c)) => Some(c),
            (Some(_), None) => base.map(|mut b| {
                if b.ssd_backend.is_none() {
                    b.ssd_backend = Some(AsyncBlockStoreBackend::detect_for_host());
                }
                b
            }),
            (None, None) => None,
        }
    }
}
