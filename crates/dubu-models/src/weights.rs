use std::path::PathBuf;

use dubu_core::{
    AsyncBlockStore, AsyncBlockStoreBackend, ColdExpertSsdTier, CrossLayerRouterPredictor, DType,
    DirectBlockFile, DubuCacheFile, DubuCacheStreamWriter, DubuCacheTensorSpec, DubuShardFile,
    SsdOffloadConfig, SsdOffloadStats, StorageTier, TierStats, f32_to_f16_bits,
    q8_0_repack_byte_sizes, repack_q4_0, repack_q4_k, repack_q5_k, repack_q6_k,
    repack_q8_0_multi_into, should_stream_ssd_refinement,
};
use dubu_gguf::{GgmlType, GgufFile};
use dubu_kernels::{GpuBuffer, UmaDevice};
use half::{bf16, f16};
use rayon::prelude::*;

use crate::arch::HostMoeLayout;
use crate::config::{ModelArch, ModelConfig, ModelError, Result};
use crate::scratch::{HostMatrixLayout, HostSpilledMatrix, WeightMatrix};

#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Repack quantized matrices into UMA-aligned SoA layout (`qs` + pre-multiplied `scales_mins`).
    pub repack_soa: bool,
    /// Save/load `.dubu-cache` file next to the GGUF so subsequent loads are zero-repack mmap.
    pub use_cache: bool,
    /// Tiered SSD offloading and bounded DRAM hot-cache configuration for Engram / PLE tables.
    pub ssd_offload: SsdOffloadConfig,
    /// Optional GPU weight heap budget (bytes) before excess matrices/MoE banks spill into Host RAM.
    /// Overridden by `DUBU_HOST_SPILL_AFTER_GB` when set.
    pub gpu_weight_budget_bytes: Option<u64>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            repack_soa: true,
            use_cache: true,
            ssd_offload: SsdOffloadConfig::default(),
            gpu_weight_budget_bytes: None,
        }
    }
}

/// Resolve the active GPU weight budget from `DUBU_HOST_SPILL_AFTER_GB` or `opts`.
pub(crate) fn resolve_effective_gpu_weight_budget(opts: &LoadOptions) -> Option<u64> {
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
    dev: &UmaDevice,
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
    let mut bufs: Vec<GpuBuffer> = planes
        .into_iter()
        .map(|p| match p {
            std::borrow::Cow::Owned(v) => dev.create_u32_from_vec_u8(v),
            std::borrow::Cow::Borrowed(s) => dev.create_u32_from_bytes(s),
        })
        .collect();
    let mut next = || bufs.remove(0);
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
        HostMatrixLayout::Uq4Bf => WeightMatrix::Uq4Bf {
            qs: next(),
            scales_mins: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::UProg24 => WeightMatrix::UProg24 {
            plane_hi: next(),
            plane_lo: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::U3Tmac => WeightMatrix::U3Tmac {
            bitplanes: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::U3Tmac64 => WeightMatrix::U3Tmac64 {
            bitplanes: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
        HostMatrixLayout::U2Tmac => WeightMatrix::U2Tmac {
            bitplanes: next(),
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
        HostMatrixLayout::UXshTcq => WeightMatrix::UXshTcq {
            trellis_words: next(),
            scales: next(),
            rows,
            cols,
            padded_rows,
        },
    }
}

fn make_q8_0_matrix_or_spilled(
    dev: &UmaDevice,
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
    Qwen4(Box<crate::arch::qwen4::Qwen4Weights>),
    Gemma4(Box<crate::arch::gemma4::Gemma4Weights>),
    DeepSeekV41(Box<crate::arch::deepseek41::DeepSeekV41Weights>),
    Inkling2(Box<crate::arch::inkling2::Inkling2Weights>),
    MiniMaxM3(Box<crate::arch::minimax_m3::MiniMaxM3Weights>),
    Hy4Flash(Box<crate::arch::hy4_flash::Hy4FlashWeights>),
    Ernie55(Box<crate::arch::ernie55::Ernie55Weights>),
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
    /// Runtime `.dubu-shard` v3 cold-expert & prefill-refinement SSD controller (active only when
    /// the shard carries `SsdColdTail` / `SsdRefinement` spans).
    pub cold_expert_ssd: Option<std::sync::Mutex<ColdExpertSsdRuntime>>,
}

/// Runtime SSD tier controller combining [`AsyncBlockStore`], [`ColdExpertSsdTier`], optional
/// [`CrossLayerRouterPredictor`], and the `B >= B*` progressive refinement gate.
pub struct ColdExpertSsdRuntime {
    pub tier: ColdExpertSsdTier,
    pub predictors: std::collections::HashMap<usize, CrossLayerRouterPredictor>,
    pub has_refinement_planes: bool,
    pub refinement_delta_bpw: f64,
    pub cold_bytes_total: u64,
    pub dram_cache_bytes: u64,
    pub direct_io_active: bool,
    pub registered_clusters: usize,
}

impl ColdExpertSsdRuntime {
    pub fn open_from_shard(shard: &DubuShardFile, cfg: &SsdOffloadConfig) -> Option<Self> {
        let ssd_entries: Vec<&dubu_core::DubuShardTensorEntry> = shard
            .header
            .tensors
            .iter()
            .filter(|t| {
                matches!(
                    t.storage_tier,
                    StorageTier::SsdColdTail | StorageTier::SsdRefinement
                ) && !t.planes.is_empty()
            })
            .collect();
        if ssd_entries.is_empty() {
            return None;
        }
        let file = DirectBlockFile::open_read_only(shard.path(), cfg.use_direct_io).ok()?;
        let direct_io_active = file.is_direct_io();
        let file = std::sync::Arc::new(file);
        let mut max_span = 4096usize;
        let mut cold_bytes_total = 0u64;
        let mut has_refinement_planes = false;
        for entry in &ssd_entries {
            if entry.storage_tier == StorageTier::SsdRefinement {
                has_refinement_planes = true;
            }
            let span = entry
                .expert_cluster_bytes
                .max(entry.total_bytes())
                .min(64 * 1024 * 1024) as usize;
            max_span = max_span.max(span);
            cold_bytes_total = cold_bytes_total.saturating_add(entry.total_bytes());
        }
        let slot_bytes = dubu_core::align_up(max_span, dubu_core::KV_BLOCK_ALIGN_BYTES);
        let store = std::sync::Arc::new(AsyncBlockStore::new(
            file,
            8,
            slot_bytes,
            cfg.effective_io_threads(),
        ));
        let tier1_cap = ((cfg.dram_cache_bytes as usize) / slot_bytes.max(1)).clamp(4, 64);
        let mut tier = ColdExpertSsdTier::new(store, tier1_cap);
        for (idx, entry) in ssd_entries.iter().enumerate() {
            let p0 = &entry.planes[0];
            let span_end = entry
                .planes
                .iter()
                .map(|p| p.offset.saturating_add(p.byte_len))
                .max()
                .unwrap_or(p0.offset + p0.byte_len);
            let byte_len = span_end.saturating_sub(p0.offset) as usize;
            if byte_len > 0 && byte_len <= slot_bytes {
                tier.register_cold_expert(idx, p0.offset, byte_len);
            }
        }
        Some(Self {
            tier,
            predictors: std::collections::HashMap::new(),
            has_refinement_planes,
            refinement_delta_bpw: if has_refinement_planes { 1.0 } else { 0.0 },
            cold_bytes_total,
            dram_cache_bytes: (tier1_cap * slot_bytes) as u64,
            direct_io_active,
            registered_clusters: ssd_entries.len(),
        })
    }

    pub fn install_predictor(&mut self, layer_idx: usize, predictor: CrossLayerRouterPredictor) {
        self.predictors.insert(layer_idx, predictor);
    }

    pub fn prefetch_next_layer_experts(
        &mut self,
        layer_idx: usize,
        hidden: &[f32],
        k_plus_one: usize,
    ) -> usize {
        let Some(pred) = self.predictors.get(&layer_idx) else {
            return 0;
        };
        let top = pred.predict_top_k(hidden, k_plus_one);
        self.tier.prefetch_experts(&top)
    }

    pub fn fetch_cluster(&mut self, cluster_idx: usize) -> Result<std::sync::Arc<Vec<u8>>> {
        self.tier
            .fetch_expert(cluster_idx)
            .map_err(ModelError::Core)
    }

    pub fn should_stream_refinement(
        &self,
        batch: usize,
        effective_tflops: f64,
        ssd_bw_gbs: f64,
    ) -> bool {
        self.has_refinement_planes
            && should_stream_ssd_refinement(
                batch,
                self.refinement_delta_bpw.max(1.0),
                effective_tflops,
                ssd_bw_gbs,
            )
    }

    pub fn backend(&self) -> AsyncBlockStoreBackend {
        self.tier.backend()
    }

    pub fn stats_snapshot(&self) -> SsdOffloadStats {
        let st: TierStats = self.tier.stats();
        SsdOffloadStats {
            cache_hits: st.tier0_hits + st.tier1_hits,
            cache_misses: st.tier2_misses,
            batch_dedup_hits: st.prefetch_hits,
            ssd_reads: st.ssd_reads,
            ssd_coalesced_reads: st.ssd_reads,
            ssd_bytes_read: st.ssd_bytes_read,
            prefetch_calls: st.prefetch_hits,
            prefetch_wait_us: st.ssd_stall_ns / 1000,
            direct_io_active: self.direct_io_active,
            dram_cache_bytes: self.dram_cache_bytes,
            ssd_table_bytes: self.cold_bytes_total,
            ssd_stall_us: st.ssd_stall_ns / 1000,
            ssd_backend: Some(self.tier.backend()),
        }
    }
}

impl TransformerWeights {
    /// Check the `B >= B*` analytical SSD progressive refinement gate on the active device.
    pub fn should_stream_ssd_refinement(&self, dev: &UmaDevice, batch: usize) -> bool {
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
        let variant_ram = match &self.variant {
            ModelWeightsVariant::Gemma4(g) => g
                .per_layer_tok_embd
                .as_ref()
                .map_or(0, |t| t.resident_ram_bytes()),
            ModelWeightsVariant::Qwen4(q) => q
                .per_layer_tok_embd
                .as_ref()
                .map_or(0, |t| t.resident_ram_bytes()),
            ModelWeightsVariant::DeepSeekV41(d) => d.resident_ram_bytes(),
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
        budget_guard: &dubu_kernels::GpuWeightBudgetGuard,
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
        }
    }

    /// Bytes kept offloaded on SSD (excluded from physical RAM admission).
    pub fn ssd_offload_bytes(&self) -> u64 {
        let table_bytes = match &self.variant {
            ModelWeightsVariant::Gemma4(g) => g
                .per_layer_tok_embd
                .as_ref()
                .map_or(0, |t| t.ssd_offload_bytes()),
            ModelWeightsVariant::Qwen4(q) => q
                .per_layer_tok_embd
                .as_ref()
                .map_or(0, |t| t.ssd_offload_bytes()),
            ModelWeightsVariant::DeepSeekV41(d) => d.ssd_offload_bytes(),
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
        let mut base = match &self.variant {
            ModelWeightsVariant::Gemma4(g) => g.per_layer_tok_embd.as_ref().and_then(|t| t.stats()),
            ModelWeightsVariant::Qwen4(q) => q.per_layer_tok_embd.as_ref().and_then(|t| t.stats()),
            ModelWeightsVariant::DeepSeekV41(d) => d.ssd_offload_stats(),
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

pub(crate) struct PreparedTensor {
    name: String,
    dtype: DType,
    rows: usize,
    cols: usize,
    /// Word stream 1 (`f32` words, packed `f16` words, `qs` words, or direct `raw_u32`).
    words_a: Vec<u32>,
    /// Word stream 2 (`scales` or `scales_mins` for SoA, or `qh` for Q5KSoA/Q6KSoA).
    words_b: Vec<u32>,
    /// Optional word stream 3 (`scales_mins` for Q5KSoA, `scales` for Q6KSoA).
    words_c: Vec<u32>,
    /// Zero-copy byte streams (used for parallel page-fault-free `Q8_0` upload).
    bytes_a: Vec<u8>,
    bytes_b: Vec<u8>,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    is_direct_q4k: bool,
}

impl PreparedTensor {
    pub(crate) fn from_words_a(
        name: impl Into<String>,
        dtype: DType,
        rows: usize,
        cols: usize,
        words_a: Vec<u32>,
    ) -> Self {
        Self {
            name: name.into(),
            dtype,
            rows,
            cols,
            words_a,
            words_b: Vec::new(),
            words_c: Vec::new(),
            bytes_a: Vec::new(),
            bytes_b: Vec::new(),
            qs_row_stride_u32: 0,
            scales_per_row_u32: 0,
            is_direct_q4k: false,
        }
    }

    fn from_q8_bytes(
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        bytes_a: Vec<u8>,
        bytes_b: Vec<u8>,
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    ) -> Self {
        Self {
            bytes_a,
            bytes_b,
            qs_row_stride_u32,
            scales_per_row_u32,
            ..Self::from_words_a(name, DType::Q8_0, rows, cols, Vec::new())
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod linux_alloc {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const M_MMAP_THRESHOLD: core::ffi::c_int = -3;
    const M_TRIM_THRESHOLD: core::ffi::c_int = -1;
    static GUARD_DEPTH: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" {
        fn mallopt(param: core::ffi::c_int, value: core::ffi::c_int) -> core::ffi::c_int;
        fn malloc_trim(pad: usize) -> core::ffi::c_int;
    }

    pub struct LinuxLoadAllocGuard;

    impl LinuxLoadAllocGuard {
        pub fn enter() -> Self {
            if GUARD_DEPTH.fetch_add(1, Ordering::SeqCst) == 0 {
                unsafe {
                    let _ = mallopt(M_MMAP_THRESHOLD, 0x7FFF_0000);
                    let _ = mallopt(M_TRIM_THRESHOLD, -1);
                }
            }
            Self
        }
    }

    impl Drop for LinuxLoadAllocGuard {
        fn drop(&mut self) {
            if GUARD_DEPTH.fetch_sub(1, Ordering::SeqCst) == 1 {
                unsafe {
                    let _ = mallopt(M_MMAP_THRESHOLD, 128 << 10);
                    let _ = mallopt(M_TRIM_THRESHOLD, 128 << 10);
                    let _ = malloc_trim(0);
                }
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
mod linux_alloc {
    pub struct LinuxLoadAllocGuard;
    impl LinuxLoadAllocGuard {
        pub fn enter() -> Self {
            Self
        }
    }
}

pub(crate) fn load_shard_vec(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    name: &str,
    bytes_out: &mut u64,
) -> Result<GpuBuffer> {
    let entry = shard.tensor(name)?;
    let raw = shard.plane_bytes(entry, "data")?;
    let buf = match entry.dtype {
        DType::F32 => dev.create_u32_from_bytes(raw),
        DType::BF16 => {
            let f32s: Vec<f32> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_le_bytes(*c).to_f32())
                .collect();
            dev.create_f32(&f32s)
        }
        DType::F16 => {
            let f32s: Vec<f32> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect();
            dev.create_f32(&f32s)
        }
        other => {
            return Err(ModelError::Unsupported(format!(
                "unsupported 1D dubu-shard dtype {other:?} for {name}"
            )));
        }
    };
    *bytes_out += buf.byte_len() as u64;
    Ok(buf)
}

pub(crate) fn load_shard_opt_vec(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    name: &str,
    bytes_out: &mut u64,
) -> Result<Option<GpuBuffer>> {
    if shard.has_tensor(name) {
        Ok(Some(load_shard_vec(dev, shard, name, bytes_out)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn load_shard_matrix(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    name: &str,
    bytes_out: &mut u64,
) -> Result<WeightMatrix> {
    let entry = shard.tensor(name)?;
    if entry.shape.len() != 2 {
        return Err(ModelError::Unsupported(format!(
            "expected 2D shape for dubu-shard matrix {name}, got {:?}",
            entry.shape
        )));
    }
    let rows = entry.shape[0];
    let cols = entry.shape[1];
    let padded_rows = entry.padded_rows;
    let wm = if entry.dtype == DType::Q8_0 {
        let qs_bytes = shard.plane_bytes(entry, "qs")?;
        let scales_bytes = shard.plane_bytes(entry, "scales")?;
        let (qs_row_stride_u32, scales_per_row_u32) =
            dubu_core::repack::q8_0_row_strides(cols, false);
        make_q8_0_matrix_or_spilled(
            dev,
            qs_bytes,
            scales_bytes,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        )
    } else {
        let (layout, planes): (HostMatrixLayout, Vec<std::borrow::Cow<'_, [u8]>>) =
            match entry.dtype {
                DType::F32 => (
                    HostMatrixLayout::F32,
                    vec![std::borrow::Cow::Borrowed(
                        shard.plane_bytes(entry, "data")?,
                    )],
                ),
                DType::F16 => (
                    HostMatrixLayout::F16Packed,
                    vec![std::borrow::Cow::Borrowed(
                        shard.plane_bytes(entry, "data")?,
                    )],
                ),
                DType::BF16 => (
                    HostMatrixLayout::Bf16Packed,
                    vec![std::borrow::Cow::Borrowed(
                        shard.plane_bytes(entry, "data")?,
                    )],
                ),
                DType::UQ4_BF => (
                    HostMatrixLayout::Uq4Bf,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "qs")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales_mins")?),
                    ],
                ),
                DType::U_PROG24 => (
                    HostMatrixLayout::UProg24,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_hi")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_lo")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::U3_TMAC => (
                    HostMatrixLayout::U3Tmac,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "bitplanes")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::U3_TMAC_64 => (
                    HostMatrixLayout::U3Tmac64,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "bitplanes")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::U2_TMAC => (
                    HostMatrixLayout::U2Tmac,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "bitplanes")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::U2_I8 => (
                    HostMatrixLayout::U2I8,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::U2_I8_64 => (
                    HostMatrixLayout::U2I8_64,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::U3_SLICED => (
                    HostMatrixLayout::U3Sliced,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b1")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::U_SPQ3_LDLQ => (
                    HostMatrixLayout::USpq3Ldlq,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b1")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "outliers")?),
                    ],
                ),
                DType::U_RES24 => (
                    HostMatrixLayout::URes24,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_base")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales_base")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_res")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales_res")?),
                    ],
                ),
                DType::U_PROG45 => (
                    HostMatrixLayout::UProg45,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b4")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b1")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::U_PROG46 => (
                    HostMatrixLayout::UProg46,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b4")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::U8_H => (
                    HostMatrixLayout::U8H,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "qs")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::U_XSH_TCQ => (
                    HostMatrixLayout::UXshTcq,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "trellis_words")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                other => {
                    return Err(ModelError::Unsupported(format!(
                        "unsupported 2D dubu-shard dtype {other:?} for {name}"
                    )));
                }
            };
        make_dense_matrix_budgeted(dev, layout, rows, cols, padded_rows, planes)
    };
    *bytes_out += wm.gpu_bytes();
    Ok(wm)
}

pub(crate) fn load_shard_opt_matrix(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    name: &str,
    bytes_out: &mut u64,
) -> Result<Option<WeightMatrix>> {
    if shard.has_tensor(name) {
        Ok(Some(load_shard_matrix(dev, shard, name, bytes_out)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn load_shard_packed_moe(
    dev: &UmaDevice,
    shard: &DubuShardFile,
    name: &str,
    bytes_out: &mut u64,
) -> Result<crate::arch::PackedMoeProj> {
    let entry = shard.tensor(name)?;
    if entry.shape.len() != 3 {
        return Err(ModelError::Unsupported(format!(
            "expected 3D shape [n_experts, rows, cols] for dubu-shard MoE {name}, got {:?}",
            entry.shape
        )));
    }
    let n_experts = entry.shape[0];
    let rows_per_expert = entry.shape[1];
    let cols = entry.shape[2];
    let padded_rows = entry.padded_rows;
    let (layout, planes): (HostMoeLayout, Vec<std::borrow::Cow<'_, [u8]>>) = match entry.dtype {
        DType::U_PROG24 => (
            HostMoeLayout::UProg24,
            vec![
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_hi")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_lo")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
            ],
        ),
        DType::Q8_0 => {
            let (qs_row_stride_u32, scales_per_row_u32) =
                dubu_core::repack::q8_0_row_strides(cols, false);
            (
                HostMoeLayout::Q8_0SoA {
                    qs_row_stride_u32,
                    scales_per_row_u32,
                },
                vec![
                    std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "qs")?),
                    std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                ],
            )
        }
        DType::U3_TMAC_64 => (
            HostMoeLayout::U3Tmac64,
            vec![
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "bitplanes")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
            ],
        ),
        DType::U2_TMAC => (
            HostMoeLayout::U2Tmac,
            vec![
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "bitplanes")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
            ],
        ),
        DType::U3_SLICED => (
            HostMoeLayout::U3Sliced,
            vec![
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b1")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
            ],
        ),
        DType::U2_I8 => (
            HostMoeLayout::U2I8,
            vec![
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
            ],
        ),
        DType::F32 => (
            HostMoeLayout::F32,
            vec![std::borrow::Cow::Borrowed(
                shard.plane_bytes(entry, "data")?,
            )],
        ),
        other => {
            return Err(ModelError::Unsupported(format!(
                "unsupported 3D MoE dubu-shard dtype {other:?} for {name}"
            )));
        }
    };
    Ok(crate::arch::make_moe_proj_budgeted(
        dev,
        layout,
        n_experts,
        rows_per_expert,
        cols,
        padded_rows,
        planes,
        bytes_out,
    ))
}

impl TransformerWeights {
    pub fn load_uma_shard_dist(
        dev: &UmaDevice,
        shard: &DubuShardFile,
        cfg: &ModelConfig,
        opts: &LoadOptions,
        dist: Option<&crate::dist::DistContext>,
    ) -> Result<Self> {
        let _alloc_guard = linux_alloc::LinuxLoadAllocGuard::enter();
        let budget_guard = dev.begin_weight_budget(resolve_effective_gpu_weight_budget(opts));
        if let Some(d) = dist {
            if shard.header.rank != d.rank() || shard.header.world_size != d.world_size() {
                return Err(ModelError::Unsupported(format!(
                    "dubu-shard rank/world ({}/{}) mismatches distributed topology ({}/{})",
                    shard.header.rank,
                    shard.header.world_size,
                    d.rank(),
                    d.world_size()
                )));
            }
        } else if shard.header.world_size != 1 {
            return Err(ModelError::Unsupported(format!(
                "dubu-shard has world_size={} but engine was loaded without distributed comm",
                shard.header.world_size
            )));
        }

        let cold_expert_ssd = ColdExpertSsdRuntime::open_from_shard(shard, &opts.ssd_offload)
            .map(std::sync::Mutex::new);
        let mut total_gpu_bytes = 0u64;
        let (token_embd, output) = dev.with_persistent_allocations(|| -> Result<_> {
            let token_embd = if shard.has_tensor("token_embd.weight") {
                load_shard_matrix(dev, shard, "token_embd.weight", &mut total_gpu_bytes)?
            } else {
                WeightMatrix::F32 {
                    buf: dev.zeros_f32(1),
                    rows: 1,
                    cols: 1,
                }
            };
            let output = if cfg.tie_word_embeddings || !shard.has_tensor("output.weight") {
                None
            } else {
                Some(load_shard_matrix(
                    dev,
                    shard,
                    "output.weight",
                    &mut total_gpu_bytes,
                )?)
            };
            Ok((token_embd, output))
        })?;

        let output_norm = if shard.has_tensor("output_norm.weight") {
            load_shard_vec(dev, shard, "output_norm.weight", &mut total_gpu_bytes)?
        } else {
            dev.zeros_f32(cfg.hidden_size)
        };

        if cfg.arch == ModelArch::MiniMaxM3 {
            let variant = ModelWeightsVariant::MiniMaxM3(Box::new(
                crate::arch::minimax_m3::load_minimax_m3_weights_shard(
                    dev,
                    shard,
                    cfg,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                0,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if matches!(cfg.arch, ModelArch::Inkling2 | ModelArch::Inkling2Loop) {
            let variant = ModelWeightsVariant::Inkling2(Box::new(
                crate::arch::inkling2::load_inkling2_weights_shard(
                    dev,
                    shard,
                    cfg,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            let layer_offset = dist
                .filter(|d| d.is_pp())
                .map_or(0, |d| d.layer_range.start);
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                layer_offset,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::Ernie55 {
            let variant = ModelWeightsVariant::Ernie55(Box::new(
                crate::arch::ernie55::load_ernie55_weights_shard(
                    dev,
                    shard,
                    cfg,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            let layer_offset = dist
                .filter(|d| d.is_pp())
                .map_or(0, |d| d.layer_range.start);
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                layer_offset,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::Qwen4 {
            let variant =
                ModelWeightsVariant::Qwen4(Box::new(crate::arch::qwen4::load_qwen4_weights_shard(
                    dev,
                    shard,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?));
            let layer_offset = dist
                .filter(|d| d.is_pp())
                .map_or(0, |d| d.layer_range.start);
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                layer_offset,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::DeepSeekV41 {
            let variant = ModelWeightsVariant::DeepSeekV41(Box::new(
                crate::arch::deepseek41::load_deepseek41_weights_shard(
                    dev,
                    shard,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                0,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::Gemma4 {
            let variant = ModelWeightsVariant::Gemma4(Box::new(
                crate::arch::gemma4::load_gemma4_weights_shard(
                    dev,
                    shard,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            let layer_offset = dist
                .filter(|d| d.is_pp())
                .map_or(0, |d| d.layer_range.start);
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                layer_offset,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch == ModelArch::Hy4Flash {
            let variant = ModelWeightsVariant::Hy4Flash(Box::new(
                crate::arch::hy4_flash::load_hy4_flash_weights_shard(
                    dev,
                    shard,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            ));
            return Ok(Self::finish_load(
                token_embd,
                Vec::new(),
                output_norm,
                output,
                total_gpu_bytes,
                variant,
                0,
                &budget_guard,
                cold_expert_ssd,
            ));
        }

        if cfg.arch.is_frontier() {
            return Err(ModelError::Unsupported(format!(
                ".dubu-shard v2 runtime loader does not yet support arch {:?}",
                cfg.arch
            )));
        }

        let mut layers = Vec::with_capacity(cfg.n_layers);
        dev.with_persistent_allocations(|| -> Result<()> {
            for l in 0..cfg.n_layers {
                let attn_norm = load_shard_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_norm.weight"),
                    &mut total_gpu_bytes,
                )?;
                let q_proj = load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_q.weight"),
                    &mut total_gpu_bytes,
                )?;
                let k_proj = load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_k.weight"),
                    &mut total_gpu_bytes,
                )?;
                let v_proj = load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_v.weight"),
                    &mut total_gpu_bytes,
                )?;
                let o_proj = load_shard_matrix(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_output.weight"),
                    &mut total_gpu_bytes,
                )?;
                let ffn_norm = load_shard_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.ffn_norm.weight"),
                    &mut total_gpu_bytes,
                )?;
                let q_bias = load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_q.bias"),
                    &mut total_gpu_bytes,
                )?;
                let k_bias = load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_k.bias"),
                    &mut total_gpu_bytes,
                )?;
                let v_bias = load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_v.bias"),
                    &mut total_gpu_bytes,
                )?;
                let q_norm = load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_q_norm.weight"),
                    &mut total_gpu_bytes,
                )?;
                let k_norm = load_shard_opt_vec(
                    dev,
                    shard,
                    &format!("blk.{l}.attn_k_norm.weight"),
                    &mut total_gpu_bytes,
                )?;
                let ffn = if cfg.n_experts > 0 {
                    let router = load_shard_matrix(
                        dev,
                        shard,
                        &format!("blk.{l}.ffn_gate_inp.weight"),
                        &mut total_gpu_bytes,
                    )?;
                    let mut experts = Vec::with_capacity(cfg.n_experts);
                    for e in 0..cfg.n_experts {
                        experts.push(ExpertWeights {
                            gate: load_shard_matrix(
                                dev,
                                shard,
                                &format!("blk.{l}.ffn_gate.{e}.weight"),
                                &mut total_gpu_bytes,
                            )?,
                            up: load_shard_matrix(
                                dev,
                                shard,
                                &format!("blk.{l}.ffn_up.{e}.weight"),
                                &mut total_gpu_bytes,
                            )?,
                            down: load_shard_matrix(
                                dev,
                                shard,
                                &format!("blk.{l}.ffn_down.{e}.weight"),
                                &mut total_gpu_bytes,
                            )?,
                        });
                    }
                    FfnWeights::Moe { router, experts }
                } else {
                    FfnWeights::Dense {
                        gate: load_shard_matrix(
                            dev,
                            shard,
                            &format!("blk.{l}.ffn_gate.weight"),
                            &mut total_gpu_bytes,
                        )?,
                        up: load_shard_matrix(
                            dev,
                            shard,
                            &format!("blk.{l}.ffn_up.weight"),
                            &mut total_gpu_bytes,
                        )?,
                        down: load_shard_matrix(
                            dev,
                            shard,
                            &format!("blk.{l}.ffn_down.weight"),
                            &mut total_gpu_bytes,
                        )?,
                    }
                };
                layers.push(LayerWeights {
                    attn_norm,
                    q_proj,
                    k_proj,
                    v_proj,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    o_proj,
                    ffn_norm,
                    ffn,
                });
            }
            Ok(())
        })?;

        Ok(Self::finish_load(
            token_embd,
            layers,
            output_norm,
            output,
            total_gpu_bytes,
            ModelWeightsVariant::Standard,
            0,
            &budget_guard,
            cold_expert_ssd,
        ))
    }

    pub fn load(
        dev: &UmaDevice,
        gguf: &GgufFile,
        cfg: &ModelConfig,
        opts: &LoadOptions,
    ) -> Result<Self> {
        Self::load_dist(dev, gguf, cfg, opts, None)
    }

    pub fn load_dist(
        dev: &UmaDevice,
        gguf: &GgufFile,
        cfg: &ModelConfig,
        opts: &LoadOptions,
        dist: Option<&crate::dist::DistContext>,
    ) -> Result<Self> {
        let _alloc_guard = linux_alloc::LinuxLoadAllocGuard::enter();
        if cfg.arch.is_frontier() {
            return Self::load_frontier_dist(dev, gguf, cfg, opts, dist);
        }
        let budget_guard = dev.begin_weight_budget(resolve_effective_gpu_weight_budget(opts));
        let is_pp = dist.is_some_and(|d| d.is_pp());
        let is_tp = dist.is_some_and(|d| d.is_tp());
        let tp_rank = if is_tp {
            dist.map_or(0, |d| d.rank())
        } else {
            0
        };
        let tp_ws = if is_tp {
            dist.map_or(1, |d| d.world_size())
        } else {
            1
        };
        let vocab_sharded = is_tp && dist.is_some_and(|d| d.vocab_sharded);
        let cache_path = cache_path_for(gguf);
        let cache = if !is_tp && opts.repack_soa && opts.use_cache && cache_path.exists() {
            DubuCacheFile::open(&cache_path)
                .ok()
                .filter(|c| c.header.source_fingerprint == gguf.fingerprint())
        } else {
            None
        };

        // Load 1D norm/bias vectors directly.
        let mut total_gpu_bytes = 0u64;
        let load_vec_f32 = |name: &str, bytes_acc: &mut u64| -> Result<GpuBuffer> {
            let v = read_f32_vector(gguf, name)?;
            let buf = dev.create_f32(&v);
            *bytes_acc += buf.byte_len() as u64;
            Ok(buf)
        };
        let load_vec_f32_tp = |name: &str, bytes_acc: &mut u64| -> Result<GpuBuffer> {
            let v = read_f32_vector(gguf, name)?;
            let buf = if is_tp {
                if !v.len().is_multiple_of(tp_ws) {
                    return Err(ModelError::Unsupported(format!(
                        "TP={tp_ws} 1D tensor {name} len ({}) must be divisible by {tp_ws}",
                        v.len()
                    )));
                }
                let local = v.len() / tp_ws;
                dev.create_f32(&v[tp_rank * local..(tp_rank + 1) * local])
            } else {
                dev.create_f32(&v)
            };
            *bytes_acc += buf.byte_len() as u64;
            Ok(buf)
        };

        let pp_rank = dist.map_or(0, |d| d.rank());
        let pp_ws = dist.map_or(1, |d| d.world_size());
        let layer_range = dist
            .filter(|d| d.is_pp())
            .map_or(0..cfg.n_layers, |d| d.layer_range.clone());
        let need_embed =
            !is_pp || pp_rank == 0 || (pp_rank + 1 == pp_ws && cfg.tie_word_embeddings);
        let need_output = !is_pp || pp_rank + 1 == pp_ws;

        // Collect all 2D matrix tensor names to prepare/repack in parallel via Rayon.
        let mut matrix_names = Vec::new();
        if need_embed {
            matrix_names.push("token_embd.weight".to_owned());
        }
        if !cfg.tie_word_embeddings && need_output && !vocab_sharded {
            matrix_names.push("output.weight".to_owned());
        }
        for l in layer_range.clone() {
            matrix_names.push(format!("blk.{l}.attn_q.weight"));
            matrix_names.push(format!("blk.{l}.attn_k.weight"));
            matrix_names.push(format!("blk.{l}.attn_v.weight"));
            matrix_names.push(format!("blk.{l}.attn_output.weight"));
            if cfg.n_experts > 0 {
                matrix_names.push(format!("blk.{l}.ffn_gate_inp.weight"));
                for e in 0..cfg.n_experts {
                    matrix_names.push(format!("blk.{l}.ffn_gate.{e}.weight"));
                    matrix_names.push(format!("blk.{l}.ffn_up.{e}.weight"));
                    matrix_names.push(format!("blk.{l}.ffn_down.{e}.weight"));
                }
            } else {
                matrix_names.push(format!("blk.{l}.ffn_gate.weight"));
                matrix_names.push(format!("blk.{l}.ffn_up.weight"));
                matrix_names.push(format!("blk.{l}.ffn_down.weight"));
            }
        }

        let prepare_std_matrix = |name: &str| -> Result<PreparedTensor> {
            if !is_tp {
                return prepare_matrix_from_gguf(gguf, name, opts.repack_soa);
            }
            if name.ends_with("attn_q.weight")
                || name.ends_with("attn_k.weight")
                || name.ends_with("attn_v.weight")
                || name.ends_with("ffn_gate.weight")
                || name.ends_with("ffn_up.weight")
            {
                prepare_matrix_tp_into(
                    gguf,
                    name,
                    tp_rank,
                    tp_ws,
                    false,
                    opts.repack_soa,
                    Vec::new(),
                    Vec::new(),
                )
            } else if name.ends_with("attn_output.weight") || name.ends_with("ffn_down.weight") {
                prepare_matrix_tp_into(
                    gguf,
                    name,
                    tp_rank,
                    tp_ws,
                    true,
                    opts.repack_soa,
                    Vec::new(),
                    Vec::new(),
                )
            } else {
                prepare_matrix_from_gguf(gguf, name, opts.repack_soa)
            }
        };

        let mut uploaded: std::collections::HashMap<String, WeightMatrix> =
            std::collections::HashMap::with_capacity(matrix_names.len());
        const STREAM_BATCH: usize = 8;

        if let Some(ref cfile) = cache {
            let mut map = std::collections::HashMap::with_capacity(cfile.header.tensors.len());
            for entry in &cfile.header.tensors {
                map.insert(entry.name.as_str(), entry);
            }
            let mut misses = Vec::new();
            dev.with_persistent_allocations(|| -> Result<()> {
                for name in &matrix_names {
                    if let Some(&entry) = map.get(name.as_str()) {
                        let (qa, sb) = cfile.tensor_slices(entry)?;
                        let wm = match entry.dtype {
                            DType::Q4_0 => make_dense_matrix_budgeted(
                                dev,
                                HostMatrixLayout::Q4_0SoA {
                                    scales_per_row_u32: (entry.cols / 32).div_ceil(2),
                                },
                                entry.rows,
                                entry.cols,
                                entry.rows,
                                vec![
                                    std::borrow::Cow::Borrowed(qa),
                                    std::borrow::Cow::Borrowed(sb),
                                ],
                            ),
                            DType::Q4_K => make_dense_matrix_budgeted(
                                dev,
                                HostMatrixLayout::Q4KSoA,
                                entry.rows,
                                entry.cols,
                                entry.rows,
                                vec![
                                    std::borrow::Cow::Borrowed(qa),
                                    std::borrow::Cow::Borrowed(sb),
                                ],
                            ),
                            _ => {
                                misses.push(name.clone());
                                continue;
                            }
                        };
                        total_gpu_bytes += wm.gpu_bytes();
                        uploaded.insert(name.clone(), wm);
                    } else {
                        misses.push(name.clone());
                    }
                }
                for chunk in misses.chunks(STREAM_BATCH) {
                    let items = chunk
                        .par_iter()
                        .map(|name| prepare_std_matrix(name))
                        .collect::<Result<Vec<_>>>()?;
                    for p in items {
                        let name = p.name.clone();
                        let wm = upload_matrix(dev, p);
                        total_gpu_bytes += wm.gpu_bytes();
                        uploaded.insert(name, wm);
                    }
                }
                Ok(())
            })?;
        } else {
            let mut cache_writer = if !is_tp && opts.repack_soa && opts.use_cache {
                let mut specs = Vec::new();
                for name in &matrix_names {
                    if let Ok(info) = gguf.tensor_info(name)
                        && let Ok(dt) = info.ggml_type.to_dtype()
                        && let Ok((rows, cols)) = info.matrix_shape()
                    {
                        match dt {
                            DType::Q4_K => {
                                let total_blocks = rows * (cols / 256);
                                specs.push(DubuCacheTensorSpec {
                                    name: name.clone(),
                                    dtype: DType::Q4_K,
                                    rows,
                                    cols,
                                    qs_len_bytes: total_blocks * 32 * 4,
                                    scales_len_bytes: total_blocks * 8 * 4,
                                });
                            }
                            DType::Q4_0 => {
                                let blocks_per_row = cols / 32;
                                specs.push(DubuCacheTensorSpec {
                                    name: name.clone(),
                                    dtype: DType::Q4_0,
                                    rows,
                                    cols,
                                    qs_len_bytes: rows * blocks_per_row * 4 * 4,
                                    scales_len_bytes: rows * blocks_per_row.div_ceil(2) * 4,
                                });
                            }
                            _ => {}
                        }
                    }
                }
                if specs.is_empty() {
                    None
                } else {
                    DubuCacheStreamWriter::create(&cache_path, gguf.fingerprint(), &specs).ok()
                }
            } else {
                None
            };

            dev.with_persistent_allocations(|| -> Result<()> {
                for chunk in matrix_names.chunks(STREAM_BATCH) {
                    let items = chunk
                        .par_iter()
                        .map(|name| prepare_std_matrix(name))
                        .collect::<Result<Vec<_>>>()?;
                    for p in items {
                        if let Some(writer) = cache_writer.as_mut()
                            && matches!(p.dtype, DType::Q4_K | DType::Q4_0)
                            && !p.words_a.is_empty()
                            && !p.is_direct_q4k
                            && writer.write_next(&p.name, &p.words_a, &p.words_b).is_err()
                        {
                            cache_writer = None;
                        }
                        let name = p.name.clone();
                        let wm = upload_matrix(dev, p);
                        total_gpu_bytes += wm.gpu_bytes();
                        uploaded.insert(name, wm);
                    }
                }
                Ok(())
            })?;
            if let Some(writer) = cache_writer {
                let _ = writer.finish();
            }
        }

        let mut take_mat = |name: &str| -> Result<WeightMatrix> {
            uploaded
                .remove(name)
                .ok_or_else(|| ModelError::Unsupported(format!("missing matrix {name}")))
        };

        let token_embd = if need_embed {
            take_mat("token_embd.weight")?
        } else {
            WeightMatrix::F32 {
                buf: dev.zeros_f32(1),
                rows: 1,
                cols: 1,
            }
        };
        let output = if !need_output {
            None
        } else if let Some(d) = dist.filter(|d| d.vocab_sharded) {
            let src = if cfg.tie_word_embeddings {
                "token_embd.weight"
            } else {
                "output.weight"
            };
            let out_p =
                slice_prepared_rows(gguf, src, d.vocab_offset, d.local_vocab, opts.repack_soa)?;
            let out_m = dev.with_persistent_allocations(|| -> Result<WeightMatrix> {
                Ok(upload_matrix(dev, out_p))
            })?;
            total_gpu_bytes += out_m.gpu_bytes();
            Some(out_m)
        } else if cfg.tie_word_embeddings {
            None
        } else {
            Some(take_mat("output.weight")?)
        };
        let output_norm = if need_output {
            load_vec_f32("output_norm.weight", &mut total_gpu_bytes)?
        } else {
            dev.zeros_f32(1)
        };

        let mut layers = Vec::with_capacity(layer_range.len());
        for l in layer_range.clone() {
            let attn_norm =
                load_vec_f32(&format!("blk.{l}.attn_norm.weight"), &mut total_gpu_bytes)?;
            let q_proj = take_mat(&format!("blk.{l}.attn_q.weight"))?;
            let k_proj = take_mat(&format!("blk.{l}.attn_k.weight"))?;
            let v_proj = take_mat(&format!("blk.{l}.attn_v.weight"))?;
            let o_proj = take_mat(&format!("blk.{l}.attn_output.weight"))?;
            let ffn_norm = load_vec_f32(&format!("blk.{l}.ffn_norm.weight"), &mut total_gpu_bytes)?;

            let q_bias = if gguf.tensors.contains_key(&format!("blk.{l}.attn_q.bias")) {
                Some(load_vec_f32_tp(
                    &format!("blk.{l}.attn_q.bias"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };
            let k_bias = if gguf.tensors.contains_key(&format!("blk.{l}.attn_k.bias")) {
                Some(load_vec_f32_tp(
                    &format!("blk.{l}.attn_k.bias"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };
            let v_bias = if gguf.tensors.contains_key(&format!("blk.{l}.attn_v.bias")) {
                Some(load_vec_f32_tp(
                    &format!("blk.{l}.attn_v.bias"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };
            let q_norm = if gguf
                .tensors
                .contains_key(&format!("blk.{l}.attn_q_norm.weight"))
            {
                Some(load_vec_f32(
                    &format!("blk.{l}.attn_q_norm.weight"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };
            let k_norm = if gguf
                .tensors
                .contains_key(&format!("blk.{l}.attn_k_norm.weight"))
            {
                Some(load_vec_f32(
                    &format!("blk.{l}.attn_k_norm.weight"),
                    &mut total_gpu_bytes,
                )?)
            } else {
                None
            };

            let ffn = if cfg.n_experts > 0 {
                let router = take_mat(&format!("blk.{l}.ffn_gate_inp.weight"))?;
                let mut experts = Vec::with_capacity(cfg.n_experts);
                for e in 0..cfg.n_experts {
                    experts.push(ExpertWeights {
                        gate: take_mat(&format!("blk.{l}.ffn_gate.{e}.weight"))?,
                        up: take_mat(&format!("blk.{l}.ffn_up.{e}.weight"))?,
                        down: take_mat(&format!("blk.{l}.ffn_down.{e}.weight"))?,
                    });
                }
                FfnWeights::Moe { router, experts }
            } else {
                FfnWeights::Dense {
                    gate: take_mat(&format!("blk.{l}.ffn_gate.weight"))?,
                    up: take_mat(&format!("blk.{l}.ffn_up.weight"))?,
                    down: take_mat(&format!("blk.{l}.ffn_down.weight"))?,
                }
            };

            layers.push(LayerWeights {
                attn_norm,
                q_proj,
                k_proj,
                v_proj,
                q_bias,
                k_bias,
                v_bias,
                q_norm,
                k_norm,
                o_proj,
                ffn_norm,
                ffn,
            });
        }

        Ok(Self::finish_load(
            token_embd,
            layers,
            output_norm,
            output,
            total_gpu_bytes,
            ModelWeightsVariant::Standard,
            layer_range.start,
            &budget_guard,
            None,
        ))
    }

    fn load_frontier_dist(
        dev: &UmaDevice,
        gguf: &GgufFile,
        cfg: &ModelConfig,
        opts: &LoadOptions,
        dist: Option<&crate::dist::DistContext>,
    ) -> Result<Self> {
        let _alloc_guard = linux_alloc::LinuxLoadAllocGuard::enter();
        let budget_guard = dev.begin_weight_budget(resolve_effective_gpu_weight_budget(opts));
        let is_pp = dist.is_some_and(|d| d.is_pp());
        let pp_rank = dist.map_or(0, |d| d.rank());
        let pp_ws = dist.map_or(1, |d| d.world_size());
        let layer_offset = dist
            .filter(|d| d.is_pp())
            .map_or(0, |d| d.layer_range.start);
        let need_embed =
            !is_pp || pp_rank == 0 || (pp_rank + 1 == pp_ws && cfg.tie_word_embeddings);
        let need_output = !is_pp || pp_rank + 1 == pp_ws;

        let mut total_gpu_bytes = 0u64;
        let (token_embd, output) = dev.with_persistent_allocations(|| -> Result<_> {
            let token_embd = if !need_embed {
                WeightMatrix::F32 {
                    buf: dev.zeros_f32(1),
                    rows: 1,
                    cols: 1,
                }
            } else if let Some(d) = dist
                && d.vocab_sharded
                && matches!(
                    cfg.arch,
                    ModelArch::MiniMaxM3
                        | ModelArch::Hy4Flash
                        | ModelArch::Inkling2
                        | ModelArch::Inkling2Loop
                        | ModelArch::Ernie55
                )
            {
                let info = gguf.tensor_info("token_embd.weight")?;
                let (rows, cols) = info.matrix_shape()?;
                let dt = info.ggml_type.to_dtype()?;
                let raw = gguf.tensor_bytes("token_embd.weight")?;
                let rb = dt.row_bytes(cols)?;
                assert!(d.vocab_offset + d.local_vocab <= rows);
                let mut bf_bytes = Vec::with_capacity(d.local_vocab * cols * 2);
                let mut tmp = vec![0.0f32; cols];
                for r in d.vocab_offset..d.vocab_offset + d.local_vocab {
                    dubu_core::dequantize_row(dt, &raw[r * rb..(r + 1) * rb], &mut tmp)?;
                    for &v in &tmp {
                        bf_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                    }
                }
                let buf = dev.create_u32_from_vec_u8(bf_bytes);
                let m = WeightMatrix::Bf16Packed {
                    buf,
                    rows: d.local_vocab,
                    cols,
                };
                total_gpu_bytes += m.gpu_bytes();
                m
            } else {
                crate::arch::load_matrix(
                    dev,
                    gguf,
                    "token_embd.weight",
                    opts,
                    &mut total_gpu_bytes,
                )?
            };
            let output = if !need_output {
                None
            } else if cfg.tie_word_embeddings {
                if let Some(d) = dist
                    && d.vocab_sharded
                    && cfg.arch == ModelArch::Gemma4
                {
                    let out_p = slice_prepared_rows(
                        gguf,
                        "token_embd.weight",
                        d.vocab_offset,
                        d.local_vocab,
                        opts.repack_soa,
                    )?;
                    let out_m = crate::weights::upload_matrix(dev, out_p);
                    total_gpu_bytes += out_m.gpu_bytes();
                    Some(out_m)
                } else {
                    None
                }
            } else {
                let out_p = if let Some(d) = dist
                    && d.vocab_sharded
                    && matches!(
                        cfg.arch,
                        ModelArch::MiniMaxM3
                            | ModelArch::Hy4Flash
                            | ModelArch::Inkling2
                            | ModelArch::Inkling2Loop
                            | ModelArch::Ernie55
                    ) {
                    slice_prepared_rows(
                        gguf,
                        "output.weight",
                        d.vocab_offset,
                        d.local_vocab,
                        opts.repack_soa,
                    )?
                } else {
                    crate::weights::prepare_matrix_from_gguf(
                        gguf,
                        "output.weight",
                        opts.repack_soa,
                    )?
                };
                let out_m = crate::weights::upload_matrix(dev, out_p);
                total_gpu_bytes += out_m.gpu_bytes();
                Some(out_m)
            };
            Ok((token_embd, output))
        })?;
        let output_norm = if need_output && gguf.tensors.contains_key("output_norm.weight") {
            crate::arch::load_vec(dev, gguf, "output_norm.weight", &mut total_gpu_bytes)?
        } else {
            dev.zeros_f32(cfg.hidden_size)
        };

        let variant = match cfg.arch {
            ModelArch::Qwen4 => {
                ModelWeightsVariant::Qwen4(Box::new(crate::arch::qwen4::load_qwen4_weights_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?))
            }
            ModelArch::Gemma4 => ModelWeightsVariant::Gemma4(Box::new(
                crate::arch::gemma4::load_gemma4_weights_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            )),
            ModelArch::DeepSeekV41 => ModelWeightsVariant::DeepSeekV41(Box::new(
                crate::arch::deepseek41::load_deepseek41_weights(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    &mut total_gpu_bytes,
                )?,
            )),
            ModelArch::Inkling2 | ModelArch::Inkling2Loop => ModelWeightsVariant::Inkling2(
                Box::new(crate::arch::inkling2::load_inkling2_weights_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?),
            ),
            ModelArch::MiniMaxM3 => ModelWeightsVariant::MiniMaxM3(Box::new(
                crate::arch::minimax_m3::load_minimax_m3_weights(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            )),
            ModelArch::Hy4Flash => ModelWeightsVariant::Hy4Flash(Box::new(
                crate::arch::hy4_flash::load_hy4_flash_weights_with_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    &mut total_gpu_bytes,
                    dist,
                )?,
            )),
            ModelArch::Ernie55 => ModelWeightsVariant::Ernie55(Box::new(
                crate::arch::ernie55::load_ernie55_weights_dist(
                    dev,
                    gguf,
                    cfg,
                    opts,
                    dist,
                    &mut total_gpu_bytes,
                )?,
            )),
            _ => unreachable!(),
        };

        Ok(Self::finish_load(
            token_embd,
            Vec::new(),
            output_norm,
            output,
            total_gpu_bytes,
            variant,
            layer_offset,
            &budget_guard,
            None,
        ))
    }
}

pub(crate) fn cache_path_for(gguf: &GgufFile) -> PathBuf {
    let mut p = gguf.path.clone();
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");
    p.set_file_name(format!("{name}.dubu-cache"));
    p
}

pub(crate) fn read_f32_vector(gguf: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let info = gguf.tensor_info(name)?;
    let raw = gguf.tensor_bytes(name)?;
    let n = info.n_elements();
    let mut out = vec![0.0f32; n];
    match info.ggml_type {
        GgmlType::F32 => {
            for (i, c) in raw[..n * 4].as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes(*c);
            }
        }
        GgmlType::F16 => {
            for (i, c) in raw[..n * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16::from_le_bytes(*c).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (i, c) in raw[..n * 2].as_chunks::<2>().0.iter().enumerate() {
                out[i] = bf16::from_le_bytes(*c).to_f32();
            }
        }
        other => {
            return Err(ModelError::Unsupported(format!(
                "1D vector {name} has unsupported type {other:?}"
            )));
        }
    }
    Ok(out)
}

fn q8_0_pad_pow2() -> bool {
    static PAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PAD.get_or_init(|| {
        !matches!(
            std::env::var("UMA_Q8_PAD_POW2")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0") | Some("false") | Some("no")
        )
    })
}

pub(crate) fn matrix_q8_0_repack_byte_sizes_tp(
    gguf: &GgufFile,
    name: &str,
    tp_ws: usize,
    col_split: bool,
) -> (usize, usize) {
    let Ok(info) = gguf.tensor_info(name) else {
        return (0, 0);
    };
    if info.ggml_type != GgmlType::Q8_0 {
        return (0, 0);
    }
    let Ok((rows, cols)) = info.matrix_shape() else {
        return (0, 0);
    };
    let tp = tp_ws.max(1);
    let (local_rows, local_cols) = if col_split {
        (rows, cols / tp)
    } else {
        (rows / tp, cols)
    };
    q8_0_repack_byte_sizes(local_rows, local_cols, q8_0_pad_pow2())
}

pub(crate) fn qkv_q8_0_repack_byte_sizes_tp(
    gguf: &GgufFile,
    q_name: &str,
    k_name: Option<&str>,
    v_name: Option<&str>,
    tp_ws: usize,
    repack_soa: bool,
) -> (usize, usize) {
    let Ok(q_info) = gguf.tensor_info(q_name) else {
        return (0, 0);
    };
    if q_info.ggml_type != GgmlType::Q8_0 {
        return (0, 0);
    }
    let Ok((q_rows, q_cols)) = q_info.matrix_shape() else {
        return (0, 0);
    };
    let tp = tp_ws.max(1);
    let Some(kn) = k_name.filter(|n| gguf.tensors.contains_key(*n)) else {
        return q8_0_repack_byte_sizes(q_rows / tp, q_cols, q8_0_pad_pow2());
    };
    if !repack_soa {
        return (0, 0);
    }
    let Ok(k_info) = gguf.tensor_info(kn) else {
        return (0, 0);
    };
    let Ok((k_rows, k_cols)) = k_info.matrix_shape() else {
        return (0, 0);
    };
    if k_info.ggml_type != GgmlType::Q8_0 || k_cols != q_cols {
        return (0, 0);
    }
    let mut total_rows = (q_rows + k_rows) / tp;
    if let Some(vn) = v_name.filter(|n| gguf.tensors.contains_key(*n)) {
        let Ok(v_info) = gguf.tensor_info(vn) else {
            return (0, 0);
        };
        let Ok((v_rows, v_cols)) = v_info.matrix_shape() else {
            return (0, 0);
        };
        if v_info.ggml_type != GgmlType::Q8_0 || v_cols != q_cols {
            return (0, 0);
        }
        total_rows += v_rows / tp;
    }
    q8_0_repack_byte_sizes(total_rows, q_cols, q8_0_pad_pow2())
}

pub(crate) fn prepare_matrix_into(
    gguf: &GgufFile,
    name: &str,
    repack_soa: bool,
    qs_buf: Vec<u8>,
    sc_buf: Vec<u8>,
) -> Result<PreparedTensor> {
    prepare_matrix_tp_into(gguf, name, 0, 1, false, repack_soa, qs_buf, sc_buf)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_matrix_tp_into(
    gguf: &GgufFile,
    name: &str,
    rank: usize,
    tp_ws: usize,
    col_split: bool,
    repack_soa: bool,
    qs_buf: Vec<u8>,
    sc_buf: Vec<u8>,
) -> Result<PreparedTensor> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let raw = gguf.tensor_bytes(name)?;
    if tp_ws <= 1 {
        return prepare_raw_slice_into(
            name,
            info.ggml_type,
            rows,
            cols,
            raw,
            repack_soa,
            qs_buf,
            sc_buf,
        );
    }
    let dt = info.ggml_type.to_dtype()?;
    if !col_split {
        if !rows.is_multiple_of(tp_ws) {
            return Err(ModelError::Unsupported(format!(
                "TP={tp_ws} column-parallel rows ({rows}) on {name} must be divisible by {tp_ws}"
            )));
        }
        let local_rows = rows / tp_ws;
        let row_off = rank * local_rows;
        let rb = dt.row_bytes(cols)?;
        return prepare_raw_slice_into(
            name,
            info.ggml_type,
            local_rows,
            cols,
            &raw[row_off * rb..(row_off + local_rows) * rb],
            repack_soa,
            qs_buf,
            sc_buf,
        );
    }
    if !cols.is_multiple_of(tp_ws) {
        return Err(ModelError::Unsupported(format!(
            "TP={tp_ws} row-parallel cols ({cols}) on {name} must be divisible by {tp_ws}"
        )));
    }
    let local_cols = cols / tp_ws;
    let col_off = rank * local_cols;
    let full_rb = dt.row_bytes(cols)?;
    let bs = dt.block_size();
    if !local_cols.is_multiple_of(bs) || !col_off.is_multiple_of(bs) {
        return Err(ModelError::Unsupported(format!(
            "TP={tp_ws} col slice ({col_off}+{local_cols}) on {name} must align to block size {bs}"
        )));
    }
    let col_byte_off = (col_off / bs) * dt.block_bytes();
    let local_rb = (local_cols / bs) * dt.block_bytes();
    let mut sliced = Vec::with_capacity(rows * local_rb);
    for r in 0..rows {
        let base = r * full_rb + col_byte_off;
        sliced.extend_from_slice(&raw[base..base + local_rb]);
    }
    prepare_raw_slice_into(
        name,
        info.ggml_type,
        rows,
        local_cols,
        &sliced,
        repack_soa,
        qs_buf,
        sc_buf,
    )
}

fn slice_prepared_rows(
    gguf: &GgufFile,
    name: &str,
    row_offset: usize,
    n_rows: usize,
    repack_soa: bool,
) -> Result<PreparedTensor> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    if row_offset + n_rows > rows {
        return Err(ModelError::Unsupported(format!(
            "slice_prepared_rows out of bounds for {name}: {row_offset}+{n_rows} > {rows}"
        )));
    }
    let dt = info.ggml_type.to_dtype()?;
    let rb = dt.row_bytes(cols)?;
    let raw = gguf.tensor_bytes(name)?;
    prepare_raw_slice(
        name,
        info.ggml_type,
        n_rows,
        cols,
        &raw[row_offset * rb..(row_offset + n_rows) * rb],
        repack_soa,
    )
}

pub(crate) fn prepare_matrix_from_gguf(
    gguf: &GgufFile,
    name: &str,
    repack_soa: bool,
) -> Result<PreparedTensor> {
    prepare_matrix_into(gguf, name, repack_soa, Vec::new(), Vec::new())
}

pub(crate) fn prepare_raw_slice(
    name: &str,
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    raw: &[u8],
    repack_soa: bool,
) -> Result<PreparedTensor> {
    prepare_raw_slice_into(
        name,
        ggml_type,
        rows,
        cols,
        raw,
        repack_soa,
        Vec::new(),
        Vec::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_raw_slice_into(
    name: &str,
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    raw: &[u8],
    repack_soa: bool,
    qs_buf: Vec<u8>,
    sc_buf: Vec<u8>,
) -> Result<PreparedTensor> {
    let dtype = ggml_type.to_dtype()?;

    match dtype {
        DType::F32 => {
            let words: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            Ok(PreparedTensor::from_words_a(
                name,
                DType::F32,
                rows,
                cols,
                words,
            ))
        }
        DType::F16 => {
            if !cols.is_multiple_of(2) {
                // Convert odd-col F16 to F32 for simplicity.
                let words: Vec<u32> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_le_bytes(*c).to_f32().to_bits())
                    .collect();
                return Ok(PreparedTensor::from_words_a(
                    name,
                    DType::F32,
                    rows,
                    cols,
                    words,
                ));
            }
            let words: Vec<u32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            Ok(PreparedTensor::from_words_a(
                name,
                DType::F16,
                rows,
                cols,
                words,
            ))
        }
        DType::BF16 => {
            // Convert BF16 weights to packed F16 on load for fast portable GPU execution.
            let mut words = Vec::with_capacity((rows * cols) / 2);
            for pair in raw.as_chunks::<4>().0 {
                let v0 = bf16::from_le_bytes([pair[0], pair[1]]).to_f32();
                let v1 = bf16::from_le_bytes([pair[2], pair[3]]).to_f32();
                let packed = (f32_to_f16_bits(v0) as u32) | ((f32_to_f16_bits(v1) as u32) << 16);
                words.push(packed);
            }
            Ok(PreparedTensor::from_words_a(
                name,
                DType::F16,
                rows,
                cols,
                words,
            ))
        }
        DType::Q4_0 => {
            let rep = repack_q4_0(raw, rows, cols)?;
            Ok(PreparedTensor {
                words_b: rep.scales,
                scales_per_row_u32: rep.scales_per_row_u32,
                ..PreparedTensor::from_words_a(name, DType::Q4_0, rows, cols, rep.qs)
            })
        }
        DType::Q8_0 => {
            let rep =
                repack_q8_0_multi_into(&[(raw, rows)], cols, q8_0_pad_pow2(), qs_buf, sc_buf)?;
            Ok(PreparedTensor::from_q8_bytes(
                name,
                rows,
                cols,
                rep.qs,
                rep.scales,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            ))
        }
        DType::Q4_K => {
            if repack_soa {
                let rep = repack_q4_k(raw, rows, cols)?;
                Ok(PreparedTensor {
                    words_b: rep.scales_mins,
                    ..PreparedTensor::from_words_a(name, DType::Q4_K, rows, cols, rep.qs)
                })
            } else {
                let pad = (4 - (raw.len() % 4)) % 4;
                let mut words = Vec::with_capacity((raw.len() + pad) / 4);
                for c in raw.chunks(4) {
                    let mut b = [0u8; 4];
                    b[..c.len()].copy_from_slice(c);
                    words.push(u32::from_le_bytes(b));
                }
                Ok(PreparedTensor {
                    is_direct_q4k: true,
                    ..PreparedTensor::from_words_a(name, DType::Q4_K, rows, cols, words)
                })
            }
        }
        DType::Q5_K if repack_soa && cols.is_multiple_of(256) => {
            let rep = repack_q5_k(raw, rows, cols)?;
            Ok(PreparedTensor {
                words_b: rep.qh,
                words_c: rep.scales_mins,
                ..PreparedTensor::from_words_a(name, DType::Q5_K, rows, cols, rep.qs)
            })
        }
        DType::Q6_K if repack_soa && cols.is_multiple_of(256) => {
            let rep = repack_q6_k(raw, rows, cols)?;
            Ok(PreparedTensor {
                words_b: rep.qh,
                words_c: rep.scales,
                ..PreparedTensor::from_words_a(name, DType::Q6_K, rows, cols, rep.ql)
            })
        }
        DType::Q3_K
        | DType::Q5_0
        | DType::Q5_1
        | DType::IQ3_XXS
        | DType::IQ4_NL
        | DType::Q5_K
        | DType::Q6_K
        | DType::NVFP4
        | DType::MXFP4
        | DType::F8_E4M3 => {
            if matches!(
                dtype,
                DType::Q3_K | DType::Q5_0 | DType::Q5_1 | DType::Q5_K | DType::Q6_K
            ) && cols.is_multiple_of(32)
            {
                // Repack non-Q4_K GGML matrices into Q8_0SoA (~8.5 bpw vs 16 bpw F16) to preserve quality
                // and fit 24/32 GB VRAM while using native Q8_0SoA GPU kernels.
                let row_bytes = dtype.row_bytes(cols)?;
                let q8_row_bytes = (cols / 32) * 34;
                let mut f32_row = vec![0.0f32; cols];
                let mut q8_raw = Vec::with_capacity(rows * q8_row_bytes);
                for r in 0..rows {
                    dubu_core::dequantize_row(
                        dtype,
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &mut f32_row,
                    )?;
                    let q8_r = dubu_core::quantize_q8_0_row(&f32_row)?;
                    q8_raw.extend_from_slice(&q8_r);
                }
                let rep = repack_q8_0_multi_into(
                    &[(&q8_raw, rows)],
                    cols,
                    q8_0_pad_pow2(),
                    qs_buf,
                    sc_buf,
                )?;
                Ok(PreparedTensor::from_q8_bytes(
                    name,
                    rows,
                    cols,
                    rep.qs,
                    rep.scales,
                    rep.qs_row_stride_u32,
                    rep.scales_per_row_u32,
                ))
            } else {
                let row_bytes = dtype.row_bytes(cols)?;
                let mut f32_row = vec![0.0f32; cols];
                let mut words = Vec::with_capacity((rows * cols) / 2);
                for r in 0..rows {
                    dubu_core::dequantize_row(
                        dtype,
                        &raw[r * row_bytes..(r + 1) * row_bytes],
                        &mut f32_row,
                    )?;
                    for pair in f32_row.as_chunks::<2>().0 {
                        let packed = (f32_to_f16_bits(pair[0]) as u32)
                            | ((f32_to_f16_bits(pair[1]) as u32) << 16);
                        words.push(packed);
                    }
                }
                Ok(PreparedTensor::from_words_a(
                    name,
                    DType::F16,
                    rows,
                    cols,
                    words,
                ))
            }
        }
        other @ (DType::UQ4_BF
        | DType::U_PROG24
        | DType::U_SPQ3
        | DType::U3_TMAC
        | DType::U3_TMAC_64
        | DType::U2_TMAC
        | DType::U2_I8
        | DType::U2_I8_64
        | DType::U3_SLICED
        | DType::U_SPQ3_LDLQ
        | DType::U_RES24
        | DType::U_PROG45
        | DType::U_PROG46
        | DType::U8_H
        | DType::U_XSH_TCQ) => Err(ModelError::Unsupported(format!(
            "packed UMA dtype {other:?} in {name} must be loaded via .dubu-shard"
        ))),
    }
}

pub(crate) fn upload_matrix(dev: &UmaDevice, p: PreparedTensor) -> WeightMatrix {
    let words_to_bytes = |w: Vec<u32>| -> Vec<u8> { bytemuck::cast_slice(&w).to_vec() };
    match p.dtype {
        DType::F32 => make_dense_matrix_budgeted(
            dev,
            HostMatrixLayout::F32,
            p.rows,
            p.cols,
            p.rows,
            vec![std::borrow::Cow::Owned(words_to_bytes(p.words_a))],
        ),
        DType::F16 => make_dense_matrix_budgeted(
            dev,
            HostMatrixLayout::F16Packed,
            p.rows,
            p.cols,
            p.rows,
            vec![std::borrow::Cow::Owned(words_to_bytes(p.words_a))],
        ),
        DType::Q4_0 => make_dense_matrix_budgeted(
            dev,
            HostMatrixLayout::Q4_0SoA {
                scales_per_row_u32: p.scales_per_row_u32,
            },
            p.rows,
            p.cols,
            p.rows,
            vec![
                std::borrow::Cow::Owned(words_to_bytes(p.words_a)),
                std::borrow::Cow::Owned(words_to_bytes(p.words_b)),
            ],
        ),
        DType::Q8_0 => {
            let qs_row_stride_u32 = if p.qs_row_stride_u32 > 0 {
                p.qs_row_stride_u32
            } else {
                p.cols / 4
            };
            if !p.bytes_a.is_empty() {
                make_q8_0_matrix_or_spilled(
                    dev,
                    &p.bytes_a,
                    &p.bytes_b,
                    p.rows,
                    p.cols,
                    qs_row_stride_u32,
                    p.scales_per_row_u32,
                )
            } else {
                let qb = words_to_bytes(p.words_a);
                let sb = words_to_bytes(p.words_b);
                make_q8_0_matrix_or_spilled(
                    dev,
                    &qb,
                    &sb,
                    p.rows,
                    p.cols,
                    qs_row_stride_u32,
                    p.scales_per_row_u32,
                )
            }
        }
        DType::Q4_K => {
            if p.is_direct_q4k {
                make_dense_matrix_budgeted(
                    dev,
                    HostMatrixLayout::Q4KDirect,
                    p.rows,
                    p.cols,
                    p.rows,
                    vec![std::borrow::Cow::Owned(words_to_bytes(p.words_a))],
                )
            } else {
                make_dense_matrix_budgeted(
                    dev,
                    HostMatrixLayout::Q4KSoA,
                    p.rows,
                    p.cols,
                    p.rows,
                    vec![
                        std::borrow::Cow::Owned(words_to_bytes(p.words_a)),
                        std::borrow::Cow::Owned(words_to_bytes(p.words_b)),
                    ],
                )
            }
        }
        DType::Q5_K => make_dense_matrix_budgeted(
            dev,
            HostMatrixLayout::Q5KSoA,
            p.rows,
            p.cols,
            p.rows,
            vec![
                std::borrow::Cow::Owned(words_to_bytes(p.words_a)),
                std::borrow::Cow::Owned(words_to_bytes(p.words_b)),
                std::borrow::Cow::Owned(words_to_bytes(p.words_c)),
            ],
        ),
        DType::Q6_K => make_dense_matrix_budgeted(
            dev,
            HostMatrixLayout::Q6KSoA,
            p.rows,
            p.cols,
            p.rows,
            vec![
                std::borrow::Cow::Owned(words_to_bytes(p.words_a)),
                std::borrow::Cow::Owned(words_to_bytes(p.words_b)),
                std::borrow::Cow::Owned(words_to_bytes(p.words_c)),
            ],
        ),
        DType::BF16
        | DType::Q3_K
        | DType::Q5_0
        | DType::Q5_1
        | DType::IQ3_XXS
        | DType::IQ4_NL
        | DType::NVFP4
        | DType::MXFP4
        | DType::F8_E4M3 => {
            unreachable!("converted during prepare_matrix_from_gguf")
        }
        other @ (DType::UQ4_BF
        | DType::U_PROG24
        | DType::U_SPQ3
        | DType::U3_TMAC
        | DType::U3_TMAC_64
        | DType::U2_TMAC
        | DType::U2_I8
        | DType::U2_I8_64
        | DType::U3_SLICED
        | DType::U_SPQ3_LDLQ
        | DType::U_RES24
        | DType::U_PROG45
        | DType::U_PROG46
        | DType::U8_H
        | DType::U_XSH_TCQ) => unreachable!("packed UMA dtype {other:?} handled by shard loader"),
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn prepare_qkv_or_merge_tp_into(
    gguf: &GgufFile,
    q_name: &str,
    k_name: Option<&str>,
    v_name: Option<&str>,
    rank: usize,
    tp_ws: usize,
    opts: &LoadOptions,
    qs_buf: Vec<u8>,
    sc_buf: Vec<u8>,
) -> Result<(
    Option<PreparedTensor>,
    Option<PreparedTensor>,
    Option<PreparedTensor>,
    Option<PreparedTensor>,
    bool,
)> {
    let tp = tp_ws.max(1);
    let slice_rows_bytes =
        |name: &str, rows: usize, cols: usize, dt: DType| -> Result<(usize, &[u8])> {
            let raw = gguf.tensor_bytes(name)?;
            if tp == 1 {
                return Ok((rows, raw));
            }
            if !rows.is_multiple_of(tp) {
                return Err(ModelError::Unsupported(format!(
                    "TP={tp} QKV rows ({rows}) on {name} must be divisible by {tp}"
                )));
            }
            let lr = rows / tp;
            let off = rank * lr;
            let rb = dt.row_bytes(cols)?;
            Ok((lr, &raw[off * rb..(off + lr) * rb]))
        };

    let q_info = gguf.tensor_info(q_name)?;
    let (q_rows, q_cols) = q_info.matrix_shape()?;
    let (q_local_rows, q_raw) =
        slice_rows_bytes(q_name, q_rows, q_cols, q_info.ggml_type.to_dtype()?)?;
    let Some(kn) = k_name.filter(|n| gguf.tensors.contains_key(*n)) else {
        let q_prep = prepare_raw_slice_into(
            q_name,
            q_info.ggml_type,
            q_local_rows,
            q_cols,
            q_raw,
            opts.repack_soa,
            qs_buf,
            sc_buf,
        )?;
        return Ok((None, Some(q_prep), None, None, true));
    };

    let k_info = gguf.tensor_info(kn)?;
    let (k_rows, k_cols) = k_info.matrix_shape()?;
    let (k_local_rows, k_raw) = slice_rows_bytes(kn, k_rows, k_cols, k_info.ggml_type.to_dtype()?)?;
    let v_meta = if let Some(vn) = v_name.filter(|n| gguf.tensors.contains_key(*n)) {
        let vi = gguf.tensor_info(vn)?;
        let (vr, vc) = vi.matrix_shape()?;
        let (v_local_rows, v_raw) = slice_rows_bytes(vn, vr, vc, vi.ggml_type.to_dtype()?)?;
        Some((vn, vi, v_local_rows, vc, v_raw))
    } else {
        None
    };
    let tie_k_v = v_meta.is_none();

    if opts.repack_soa
        && q_info.ggml_type == GgmlType::Q8_0
        && k_info.ggml_type == GgmlType::Q8_0
        && k_cols == q_cols
        && v_meta
            .as_ref()
            .is_none_or(|(_, vi, _, vc, _)| vi.ggml_type == GgmlType::Q8_0 && *vc == q_cols)
    {
        let mut parts = Vec::with_capacity(3);
        parts.push((q_raw, q_local_rows));
        parts.push((k_raw, k_local_rows));
        if let Some((_, _, vr, _, v_raw)) = v_meta {
            parts.push((v_raw, vr));
        }
        let rep = repack_q8_0_multi_into(&parts, q_cols, q8_0_pad_pow2(), qs_buf, sc_buf)?;
        let merged = PreparedTensor::from_q8_bytes(
            format!("{q_name}+qkv"),
            rep.rows,
            rep.cols,
            rep.qs,
            rep.scales,
            rep.qs_row_stride_u32,
            rep.scales_per_row_u32,
        );
        return Ok((Some(merged), None, None, None, tie_k_v));
    }

    let q_prep = prepare_raw_slice(
        q_name,
        q_info.ggml_type,
        q_local_rows,
        q_cols,
        q_raw,
        opts.repack_soa,
    )?;
    let k_prep = prepare_raw_slice(
        kn,
        k_info.ggml_type,
        k_local_rows,
        k_cols,
        k_raw,
        opts.repack_soa,
    )?;
    let v_prep = if let Some((vn, vi, vr, vc, v_raw)) = v_meta {
        Some(prepare_raw_slice(
            vn,
            vi.ggml_type,
            vr,
            vc,
            v_raw,
            opts.repack_soa,
        )?)
    } else {
        None
    };

    let can_merge = opts.repack_soa
        && matches!(q_prep.dtype, DType::Q4_0)
        && k_prep.dtype == q_prep.dtype
        && !q_prep.words_b.is_empty()
        && !k_prep.words_b.is_empty()
        && q_prep.cols == k_prep.cols
        && q_prep.scales_per_row_u32 == k_prep.scales_per_row_u32
        && v_prep.as_ref().is_none_or(|vp| {
            vp.dtype == q_prep.dtype
                && !vp.words_b.is_empty()
                && vp.cols == q_prep.cols
                && vp.scales_per_row_u32 == q_prep.scales_per_row_u32
        });

    if can_merge {
        let v_a_len = v_prep.as_ref().map_or(0, |vp| vp.words_a.len());
        let v_b_len = v_prep.as_ref().map_or(0, |vp| vp.words_b.len());
        let mut total_rows = q_prep.rows + k_prep.rows;
        let mut words_a = Vec::with_capacity(q_prep.words_a.len() + k_prep.words_a.len() + v_a_len);
        words_a.extend_from_slice(&q_prep.words_a);
        words_a.extend_from_slice(&k_prep.words_a);
        let mut words_b = Vec::with_capacity(q_prep.words_b.len() + k_prep.words_b.len() + v_b_len);
        words_b.extend_from_slice(&q_prep.words_b);
        words_b.extend_from_slice(&k_prep.words_b);
        if let Some(vp) = v_prep {
            total_rows += vp.rows;
            words_a.extend_from_slice(&vp.words_a);
            words_b.extend_from_slice(&vp.words_b);
        }
        let merged = PreparedTensor {
            words_b,
            scales_per_row_u32: q_prep.scales_per_row_u32,
            ..PreparedTensor::from_words_a(
                format!("{q_name}+qkv"),
                q_prep.dtype,
                total_rows,
                q_prep.cols,
                words_a,
            )
        };
        Ok((Some(merged), None, None, None, tie_k_v))
    } else {
        Ok((None, Some(q_prep), Some(k_prep), v_prep, tie_k_v))
    }
}

#[cfg(test)]
mod ssd_tier_tests {
    use super::*;

    #[test]
    fn cold_expert_ssd_runtime_discovery_prefetch_and_b_star_gate() {
        let dir =
            std::env::temp_dir().join(format!("dubu_models_ssd_tier_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let shard_path = dir.join("rank0.dubu-shard");

        let mut sw = dubu_core::DubuShardWriter::create(
            &shard_path,
            "minimax-m3",
            0,
            1,
            "tp",
            "v3-ladder",
            serde_json::json!({}),
        )
        .unwrap();
        let c0 = vec![0x1Cu8; 4096];
        let c1 = vec![0x2Du8; 4096];
        let ref_slice = vec![0x3Eu8; 4096];
        sw.add_coalesced_expert_cluster(
            "blk.0.ffn_exps.2",
            DType::U2_I8,
            vec![1, 64, 64],
            64,
            Some(0),
            StorageTier::SsdColdTail,
            &c0,
        )
        .unwrap();
        sw.add_coalesced_expert_cluster(
            "blk.0.ffn_exps.3",
            DType::U2_I8,
            vec![1, 64, 64],
            64,
            Some(0),
            StorageTier::SsdColdTail,
            &c1,
        )
        .unwrap();
        sw.add_coalesced_expert_cluster(
            "blk.0.ffn_exps.0.refine",
            DType::U_PROG45,
            vec![1, 64, 64],
            64,
            Some(0),
            StorageTier::SsdRefinement,
            &ref_slice,
        )
        .unwrap();
        sw.finish().unwrap();

        let sf = DubuShardFile::open(&shard_path).unwrap();
        let mut rt = ColdExpertSsdRuntime::open_from_shard(&sf, &SsdOffloadConfig::default())
            .expect("shard with SsdColdTail/SsdRefinement should activate ColdExpertSsdRuntime");
        assert_eq!(rt.registered_clusters, 3);
        assert!(rt.has_refinement_planes);
        assert_eq!(rt.cold_bytes_total, 3 * 4096);
        // Gate B >= B*: decode B=1 must not stream SSD refinement, while B=512 > B* must.
        assert!(!rt.should_stream_refinement(1, 35.0, 14.0));
        assert!(rt.should_stream_refinement(512, 35.0, 14.0));

        // CrossLayerRouterPredictor prefetches cluster 0 for hidden=[0, 1]
        let pred =
            CrossLayerRouterPredictor::new(2, 3, vec![3.0, 1.0, -1.0, 0.0, 0.5, 0.2]).unwrap();
        rt.install_predictor(0, pred);
        let issued = rt.prefetch_next_layer_experts(0, &[1.0, 0.0], 1);
        assert_eq!(issued, 1);
        let got0 = rt.fetch_cluster(0).unwrap();
        assert_eq!(&*got0, &c0);
        let got1 = rt.fetch_cluster(1).unwrap();
        assert_eq!(&*got1, &c1);
        let st = rt.stats_snapshot();
        assert!(st.ssd_reads >= 2);
        assert!(st.ssd_bytes_read >= 8192);
        assert!(st.ssd_backend.is_some());

        drop(rt);
        drop(sf);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
