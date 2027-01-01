use crate::models::config::{ModelError, Result};
use dubu_core::core::{
    AsyncBlockStore, AsyncBlockStoreBackend, ColdExpertSsdTier, CrossLayerRouterPredictor,
    DirectBlockFile, ShardFile, SsdOffloadConfig, SsdOffloadStats, StorageTier, TierStats,
    should_stream_ssd_refinement,
};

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
    pub fn open_from_shard(shard: &ShardFile, cfg: &SsdOffloadConfig) -> Option<Self> {
        let ssd_entries: Vec<&dubu_core::core::ShardTensorEntry> = shard
            .header
            .tensors
            .iter()
            .filter(|t| {
                matches!(
                    t.storage_tier,
                    StorageTier::SsdColdTail | StorageTier::SsdRefinement
                ) && !t.planes.is_empty()
                    && (t.shape.len() >= 3 || t.expert_cluster_bytes > 0)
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
        let slot_bytes = dubu_core::core::align_up(max_span, dubu_core::core::KV_BLOCK_ALIGN_BYTES);
        let num_slots = if cfg!(target_os = "macos") { 2 } else { 8 };
        let store = std::sync::Arc::new(AsyncBlockStore::new(
            file,
            num_slots,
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

    /// Evaluate whether an uncached MoE expert should execute on CPU in place or stage to GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn decide_expert_placement(
        &self,
        batch: u32,
        expert_params: u64,
        expert_bytes: u64,
        cpu_bw: f64,
        cpu_flops: f64,
        gpu_bw: f64,
        gpu_flops: f64,
        link_bw: f64,
        concurrent_streams: u32,
    ) -> dubu_core::plan::ExpertComputeDecision {
        dubu_core::plan::decide_uncached_expert_compute(
            batch,
            expert_params,
            expert_bytes,
            cpu_bw,
            cpu_flops,
            gpu_bw,
            gpu_flops,
            link_bw,
            15.0,
            concurrent_streams,
        )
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
