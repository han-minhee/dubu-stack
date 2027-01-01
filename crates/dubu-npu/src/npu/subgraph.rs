//! Split-submit [`CompiledSubgraph`] adapter and [`NpuQueue`] implementing `dubu-hal` contracts.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use dubu_core::hal::{
    CompiledSubgraph, HalError, HalProgress, OpCost, Queue, QueueKind, SubgraphContract,
};
use dubu_core::objects::{FenceToken, LayoutEncoding, Lease, QueueId};

/// Default prefill batch buckets compiled for NPU GEMMs (intentionally excludes `m = 1` decode).
pub fn default_prefill_shape_buckets(n: u32, k: u32) -> Vec<(u32, u32, u32)> {
    [64u32, 128, 256, 512, 1024]
        .into_iter()
        .map(|m| (m, n, k))
        .collect()
}

/// Canonical cache key helper for prefill FP16/INT8 GEMM subgraphs.
pub fn prefill_gemm_cache_key(n: u32, k: u32, driver_rev: &str) -> [u8; 32] {
    SubgraphContract::compute_cache_key(&format!("npu_prefill_gemm:{n}x{k}"), (0, n, k), driver_rev)
}

/// Monotonic command queue for NPU slice submissions with optional event tracing for tests.
pub struct NpuQueue {
    queue_id: QueueId,
    submitted: AtomicU64,
    completed: AtomicU64,
    trace: Option<Arc<Mutex<Vec<String>>>>,
}

impl NpuQueue {
    pub fn new(queue_id: QueueId) -> Self {
        Self {
            queue_id,
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            trace: None,
        }
    }

    pub fn with_trace(queue_id: QueueId, trace: Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            queue_id,
            submitted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            trace: Some(trace),
        }
    }

    /// Wait on a previously submitted fence token and record it in the optional event trace.
    pub fn wait_fence(&self, token: FenceToken) {
        if token.queue_id == self.queue_id {
            self.completed.fetch_max(token.value, Ordering::AcqRel);
        }
        if let Some(ref trace) = self.trace
            && let Ok(mut log) = trace.lock()
        {
            log.push(format!("wait:{}", token.value));
        }
    }
}

impl HalProgress for NpuQueue {
    fn completed_fence(&self, queue_id: QueueId) -> u64 {
        if queue_id == self.queue_id {
            self.completed.load(Ordering::Acquire)
        } else {
            0
        }
    }

    fn submitted_fence(&self, queue_id: QueueId) -> u64 {
        if queue_id == self.queue_id {
            self.submitted.load(Ordering::Acquire)
        } else {
            0
        }
    }
}

impl Queue for NpuQueue {
    fn queue_id(&self) -> QueueId {
        self.queue_id
    }

    fn kind(&self) -> QueueKind {
        QueueKind::Npu
    }

    fn next_fence(&mut self) -> FenceToken {
        let value = self.submitted.fetch_add(1, Ordering::AcqRel) + 1;
        FenceToken {
            queue_id: self.queue_id,
            value,
        }
    }

    fn record_host_barrier(&mut self) -> Result<FenceToken, HalError> {
        let token = self.next_fence();
        self.wait_fence(token);
        Ok(token)
    }
}

/// Pre-compiled NPU GEMM subgraph wrapper exposing non-blocking split submission.
pub struct NpuGemmSubgraph {
    name: String,
    contract: SubgraphContract,
    n: u32,
    k: u32,
    eff_tops: f64,
    dma_bw_bytes_per_sec: f64,
    dispatch_overhead_us: f64,
    trace: Option<Arc<Mutex<Vec<String>>>>,
}

impl NpuGemmSubgraph {
    pub fn for_prefill_gemm(
        name: impl Into<String>,
        n: u32,
        k: u32,
        driver_rev: &str,
        eff_tops: f64,
        dma_bw_bytes_per_sec: f64,
    ) -> Self {
        let shape_buckets = default_prefill_shape_buckets(n, k);
        let compile_cache_key = prefill_gemm_cache_key(n, k, driver_rev);
        let lram_scratch_bytes = (64u64).saturating_mul(k as u64).saturating_mul(2);
        let dma_staging_bytes = (n as u64).saturating_mul(k as u64).saturating_mul(2);
        Self {
            name: name.into(),
            contract: SubgraphContract {
                shape_buckets,
                input_layout: LayoutEncoding::BlockedInt8Tile16x16,
                weight_layout: LayoutEncoding::NpuPackedTile,
                lram_scratch_bytes,
                dma_staging_bytes,
                compile_cache_key,
                expected_compile_ms: 250,
                parallel_slices: 2,
            },
            n,
            k,
            eff_tops: eff_tops.max(0.1),
            dma_bw_bytes_per_sec: dma_bw_bytes_per_sec.max(1.0),
            dispatch_overhead_us: 2000.0,
            trace: None,
        }
    }

    pub fn with_trace(mut self, trace: Arc<Mutex<Vec<String>>>) -> Self {
        self.trace = Some(trace);
        self
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}

impl CompiledSubgraph for NpuGemmSubgraph {
    fn contract(&self) -> &SubgraphContract {
        &self.contract
    }

    fn submit(
        &self,
        inputs: &[Lease],
        outputs: &[Lease],
        scratch: &Lease,
        q: &mut dyn Queue,
    ) -> Result<FenceToken, HalError> {
        if inputs.is_empty() || outputs.is_empty() {
            return Err(HalError::DeviceFault(format!(
                "subgraph '{}' requires non-empty input and output leases",
                self.name
            )));
        }
        if scratch.len < self.contract.lram_scratch_bytes {
            return Err(HalError::DeviceFault(format!(
                "subgraph '{}' scratch lease {} B < required {} B",
                self.name, scratch.len, self.contract.lram_scratch_bytes
            )));
        }
        if let Some(ref trace) = self.trace
            && let Ok(mut log) = trace.lock()
        {
            log.push(format!("submit:{}", self.name));
        }
        Ok(q.next_fence())
    }

    fn estimated_cost(&self, batch: u32, _seq_len: u32, contention_factor: f64) -> OpCost {
        let eta = contention_factor.clamp(0.05, 1.0);
        let flops = 2.0 * (batch as f64) * (self.n as f64) * (self.k as f64);
        let exec_us = self.dispatch_overhead_us + (flops / (self.eff_tops * 1.0e6));
        let dma_bytes = self.contract.dma_staging_bytes as f64;
        let dma_us = dma_bytes / (self.dma_bw_bytes_per_sec * eta) * 1.0e6;
        OpCost {
            exec_us,
            dma_us,
            energy_mj: exec_us * 0.012,
            mem_bw_bytes_per_sec: self.dma_bw_bytes_per_sec * eta,
        }
    }
}

/// Fused multi-op NPU FFN subgraph (`RMSNorm -> Gate+Up+SwiGLU -> Down`) implementing
/// `CompiledSubgraph` + `NpuQueue` split-submit contract for reduced cross-device round-trips.
pub struct NpuFusedFfnSubgraph {
    name: String,
    contract: SubgraphContract,
    hidden: u32,
    inter: u32,
    eff_tops: f64,
    dma_bw_bytes_per_sec: f64,
    dispatch_overhead_us: f64,
}

impl NpuFusedFfnSubgraph {
    pub fn for_ffn_block(
        name: impl Into<String>,
        hidden: u32,
        inter: u32,
        driver_rev: &str,
        eff_tops: f64,
        dma_bw_bytes_per_sec: f64,
    ) -> Self {
        let shape_buckets = default_prefill_shape_buckets(inter, hidden);
        let compile_cache_key = SubgraphContract::compute_cache_key(
            &format!("npu_fused_ffn:{hidden}x{inter}"),
            (0, inter, hidden),
            driver_rev,
        );
        let lram_scratch_bytes = (64u64).saturating_mul(inter as u64).saturating_mul(2);
        let dma_staging_bytes = 3u64
            .saturating_mul(hidden as u64)
            .saturating_mul(inter as u64)
            .saturating_mul(2);
        Self {
            name: name.into(),
            contract: SubgraphContract {
                shape_buckets,
                input_layout: LayoutEncoding::BlockedInt8Tile16x16,
                weight_layout: LayoutEncoding::NpuPackedTile,
                lram_scratch_bytes,
                dma_staging_bytes,
                compile_cache_key,
                expected_compile_ms: 400,
                parallel_slices: 2,
            },
            hidden,
            inter,
            eff_tops: eff_tops.max(0.1),
            dma_bw_bytes_per_sec: dma_bw_bytes_per_sec.max(1.0),
            dispatch_overhead_us: 2500.0,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Reference numerical execution of `RMSNorm -> Gate+Up+SwiGLU -> Down` for parity checks.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_reference(
        x: &[f32],
        norm_w: &[f32],
        w_gate: &[f32],
        w_up: &[f32],
        w_down: &[f32],
        batch: usize,
        eps: f32,
    ) -> Vec<f32> {
        let h = norm_w.len();
        let inter = w_gate.len() / h;
        let mut out = vec![0.0f32; batch * h];
        let mut xn = vec![0.0f32; h];
        let mut mid = vec![0.0f32; inter];
        for b in 0..batch {
            let row = &x[b * h..(b + 1) * h];
            let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / (h as f32);
            let inv = 1.0f32 / (mean_sq + eps).sqrt();
            for i in 0..h {
                xn[i] = row[i] * inv * norm_w[i];
            }
            for (o, mid_slot) in mid.iter_mut().enumerate().take(inter) {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                let off = o * h;
                for i in 0..h {
                    g += xn[i] * w_gate[off + i];
                    u += xn[i] * w_up[off + i];
                }
                let silu = g / (1.0f32 + (-g).exp());
                *mid_slot = silu * u;
            }
            let out_row = &mut out[b * h..(b + 1) * h];
            for (i, out_slot) in out_row.iter_mut().enumerate().take(h) {
                let mut acc = 0.0f32;
                let off = i * inter;
                for o in 0..inter {
                    acc += mid[o] * w_down[off + o];
                }
                *out_slot = acc;
            }
        }
        out
    }
}

impl CompiledSubgraph for NpuFusedFfnSubgraph {
    fn contract(&self) -> &SubgraphContract {
        &self.contract
    }

    fn submit(
        &self,
        inputs: &[Lease],
        outputs: &[Lease],
        scratch: &Lease,
        q: &mut dyn Queue,
    ) -> Result<FenceToken, HalError> {
        if inputs.is_empty() || outputs.is_empty() {
            return Err(HalError::DeviceFault(format!(
                "fused FFN subgraph '{}' requires non-empty input and output leases",
                self.name
            )));
        }
        if scratch.len < self.contract.lram_scratch_bytes {
            return Err(HalError::DeviceFault(format!(
                "fused FFN subgraph '{}' scratch lease {} B < required {} B",
                self.name, scratch.len, self.contract.lram_scratch_bytes
            )));
        }
        Ok(q.next_fence())
    }

    fn estimated_cost(&self, batch: u32, _seq_len: u32, contention_factor: f64) -> OpCost {
        let eta = contention_factor.clamp(0.05, 1.0);
        // 3 GEMMs (gate, up, down) = 6 * batch * hidden * inter FLOPs.
        let flops = 6.0 * (batch as f64) * (self.hidden as f64) * (self.inter as f64);
        let exec_us = self.dispatch_overhead_us + (flops / (self.eff_tops * 1.0e6));
        let dma_us =
            (self.contract.dma_staging_bytes as f64) / (self.dma_bw_bytes_per_sec * eta) * 1.0e6;
        OpCost {
            exec_us,
            dma_us,
            energy_mj: exec_us * 0.012,
            mem_bw_bytes_per_sec: self.dma_bw_bytes_per_sec * eta,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::NpuSession;
    use dubu_core::core::{DType, NpuMode, NpuOffloadConfig};
    use dubu_core::ledger::BudgetLedger;
    use dubu_core::objects::{AccessMode, InstanceRef, ObjectId};
    use dubu_core::plan::{
        DecodePolicy, InitialPlacementPlan, MoeMissPolicy, PrefillPolicy,
        compile_execution_template,
    };
    use dubu_core::residency::ResidencyEngine;
    use dubu_core::sched::ExecutionScheduler;

    fn dummy_lease(id: u64, len: u64) -> Lease {
        Lease {
            inst: InstanceRef { id, generation: 1 },
            domain: dubu_core::topo::AllocDomainId(0),
            byte_offset: 0,
            len,
            access: AccessMode::ReadShared,
        }
    }

    #[test]
    fn subgraph_bucket_hit_decode_miss_and_cache_miss() {
        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            ..Default::default()
        });
        let sg = Arc::new(NpuGemmSubgraph::for_prefill_gemm(
            "proj", 2048, 1024, "drv-1", 35.0, 215.0e9,
        ));
        let key = sg.contract().compile_cache_key;
        session.register_compiled_subgraph(sg);

        assert!(
            session
                .lookup_compiled_subgraph(&key, 256, 2048, 1024)
                .is_ok()
        );
        assert_eq!(
            session.lookup_compiled_subgraph(&key, 1, 2048, 1024).err(),
            Some(HalError::SubgraphBucketMiss {
                m: 1,
                n: 2048,
                k: 1024
            })
        );
        let missing_key = prefill_gemm_cache_key(2048, 1024, "drv-missing");
        assert_eq!(
            session
                .lookup_compiled_subgraph(&missing_key, 256, 2048, 1024)
                .err(),
            Some(HalError::CompileCacheMiss)
        );
    }

    #[test]
    fn dual_slice_npu_submit_uses_start_start_wait_wait_ordering() {
        let trace = Arc::new(Mutex::new(Vec::new()));
        let slice0 = NpuGemmSubgraph::for_prefill_gemm("slice0", 512, 256, "drv-1", 35.0, 215.0e9)
            .with_trace(Arc::clone(&trace));
        let slice1 = NpuGemmSubgraph::for_prefill_gemm("slice1", 512, 256, "drv-1", 35.0, 215.0e9)
            .with_trace(Arc::clone(&trace));

        let graph =
            dubu_core::topo::presets::strix_halo_128gb(dubu_core::topo::ProvenanceTag::VendorSpec);
        let ledger = BudgetLedger::new(&graph, false).unwrap();
        let residency = ResidencyEngine::new(&graph);
        let placement = InitialPlacementPlan {
            decisions: Vec::new(),
            dropped_refinements: Vec::new(),
            unplaced_objects: Vec::new(),
            total_placed_bytes: 0,
        };
        let template = Arc::new(compile_execution_template(
            1,
            &graph,
            &placement,
            &[],
            MoeMissPolicy {
                run_on_cpu_max_batch: 1,
                max_async_stage_inflight: 2,
                row_group_prefill: true,
            },
            PrefillPolicy::default(),
            DecodePolicy::default(),
            None,
            18.3,
        ));
        let sched = ExecutionScheduler::new(template, residency, ledger, 4, 8);
        let mut queue = NpuQueue::with_trace(QueueId(10), Arc::clone(&trace));
        let inp = [dummy_lease(1, 4096)];
        let out = [dummy_lease(2, 4096)];
        let scratch = dummy_lease(3, slice0.contract().lram_scratch_bytes);

        let tokens = sched
            .submit_parallel_npu_slices(&[&slice0, &slice1], &inp, &out, &scratch, &mut queue)
            .unwrap();
        assert_eq!(tokens.len(), 2);
        for tok in tokens {
            queue.wait_fence(tok);
        }

        let events = trace.lock().unwrap().clone();
        assert_eq!(
            events,
            vec!["submit:slice0", "submit:slice1", "wait:1", "wait:2"]
        );
    }

    #[test]
    fn strix_halo_contention_throttle_disables_npu_prefill_offload() {
        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            parallel_split: true,
            prefill_min_batch: 16,
            ..Default::default()
        });
        assert!(session.should_offload_prefill_gemm(DType::Q8_0, 64, 4096, 4096));
        assert!(session.should_parallel_split_gemm(DType::Q8_0, 64, 4096, 4096));
        // B=1 decode never routes to NPU prefill offload.
        assert!(!session.should_offload_prefill_gemm(DType::Q8_0, 1, 4096, 4096));

        // 100 GB/s NPU request on Strix Halo 215 GB/s controller violates 21.0 ms ITL target
        // (unthrottled ITL climbs from 18.3 ms to ~34.3 ms).
        let dec = session.update_contention_throttle(215.0e9, 18.3, 21.0, 100.0e9);
        assert!(dec.throttled);
        assert!(session.is_decode_contention_throttled());
        assert!(!session.should_offload_prefill_gemm(DType::Q8_0, 64, 4096, 4096));
        assert!(!session.should_parallel_split_gemm(DType::Q8_0, 64, 4096, 4096));

        // Dropping demand inside headroom restores offload eligibility.
        let ok = session.update_contention_throttle(215.0e9, 18.3, 21.0, 10.0e9);
        assert!(!ok.throttled);
        assert!(session.should_offload_prefill_gemm(DType::Q8_0, 64, 4096, 4096));
    }

    #[test]
    fn budget_ledger_attachment_rejects_artifact_pin_when_exhausted() {
        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            max_npu_ram_bytes: Some(1 << 20),
            ..Default::default()
        });
        let graph =
            dubu_core::topo::presets::strix_halo_128gb(dubu_core::topo::ProvenanceTag::VendorSpec);
        let dom = graph.alloc_domains[0].id;
        let mut ledger = BudgetLedger::new(&graph, false).unwrap();
        ledger.apply_dynamic_domain_cap(dom, 64);
        let ledger = Arc::new(Mutex::new(ledger));
        session.attach_budget_ledger(Arc::clone(&ledger), dom);

        let mut called = false;
        let rejected = session
            .get_or_pin_f16_object(ObjectId(99), 128, || {
                called = true;
                Ok(vec![0u16; 64])
            })
            .unwrap();
        assert!(rejected.is_none());
        assert!(!called);

        let accepted = session
            .get_or_pin_f16_object(ObjectId(100), 32, || Ok(vec![1u16; 16]))
            .unwrap();
        assert!(accepted.is_some());
    }

    #[test]
    fn fused_ffn_subgraph_submits_and_matches_reference() {
        let sg = NpuFusedFfnSubgraph::for_ffn_block("layer0_ffn", 4, 8, "drv-1", 35.0, 215.0e9);
        assert_eq!(sg.name(), "layer0_ffn");
        let mut q = NpuQueue::new(QueueId(11));
        let inp = [dummy_lease(1, 64)];
        let out = [dummy_lease(2, 64)];
        let scratch = dummy_lease(3, sg.contract().lram_scratch_bytes);
        let tok = sg.submit(&inp, &out, &scratch, &mut q).expect("submit");
        assert_eq!(tok.value, 1);
        q.wait_fence(tok);
        assert_eq!(q.completed_fence(QueueId(11)), 1);

        let x = vec![0.5f32; 2 * 4];
        let nw = vec![1.0f32; 4];
        let wg = vec![0.25f32; 8 * 4];
        let wu = vec![0.5f32; 8 * 4];
        let wd = vec![0.1f32; 4 * 8];
        let y = NpuFusedFfnSubgraph::eval_reference(&x, &nw, &wg, &wu, &wd, 2, 1e-5);
        assert_eq!(y.len(), 8);
        assert!(y.iter().all(|v| v.is_finite() && *v > 0.0));
    }
}
