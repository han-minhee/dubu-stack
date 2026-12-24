use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;

use crate::hal::{
    CompiledSubgraph, HalError, HalProgress, OpCost, Queue, QueueKind, StorageCapabilities,
    StorageIoBackend, StorageIoCompletion, StorageIoOp, StoragePathKind, SubgraphContract,
    TransportBackend, TransportCapabilities, TransportCompletion,
};
use crate::objects::{FenceToken, Lease, QueueId};
use crate::topo::{
    AllocDomain, AllocDomainId, BackingGroupId, BackingKind, ProvenanceTag, ResourceGraph,
    TopoError, TransferMechanism,
};
use serde::{Deserialize, Serialize};

use crate::sim::clock::SimClock;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FaultInjectionConfig {
    pub out_of_order_cqe_prob: f64,
    pub max_cqe_delay_us: u64,
    pub transient_io_error_prob: f64,
    pub cgroup_shrink_events: Vec<(u64, AllocDomainId, u64)>,
    pub nic_drop_events: Vec<(u64, u64)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceTraceEvent {
    pub slice_idx: u8,
    pub is_wait: bool,
    pub timestamp_ns: u64,
}

struct SimInner {
    clock: SimClock,
    submitted_fences: BTreeMap<QueueId, u64>,
    completed_fences: BTreeMap<QueueId, u64>,
    pending_io: Vec<(u64, StorageIoCompletion)>,
    next_req_id: u64,
    next_transport_id: u64,
    transport_completions: VecDeque<TransportCompletion>,
    pub slice_trace: Vec<SliceTraceEvent>,
    pub active_nic_drop_until_ns: u64,
}

/// Deterministic virtual topology backend quarantined strictly to `ProvenanceTag::Simulated`.
pub struct VirtualTopologyBackend {
    pub provenance: ProvenanceTag,
    pub graph: ResourceGraph,
    pub faults: FaultInjectionConfig,
    remote_domain: AllocDomain,
    inner: Mutex<SimInner>,
}

impl VirtualTopologyBackend {
    pub fn new(
        graph: ResourceGraph,
        seed: u64,
        faults: FaultInjectionConfig,
    ) -> Result<Self, TopoError> {
        if !graph.has_simulated_provenance() {
            return Err(TopoError::InvalidConfig(
                "VirtualTopologyBackend requires a ResourceGraph tagged ProvenanceTag::Simulated"
                    .into(),
            ));
        }
        graph.validate(true)?;
        let remote_domain = AllocDomain {
            id: AllocDomainId(999),
            name: "sim_remote".to_owned(),
            backing: graph
                .backing_groups
                .iter()
                .find(|b| b.kind == BackingKind::Remote)
                .map_or(BackingGroupId(0), |b| b.id),
            alignment_bytes: 4096,
            domain_cap_bytes: None,
            pinned_dma_capable: false,
            direct_io_capable: false,
            supports_inline_bypass: false,
            virtual_addr_space: 99,
        };
        Ok(Self {
            provenance: ProvenanceTag::Simulated { seed, model_ver: 1 },
            graph,
            faults,
            remote_domain,
            inner: Mutex::new(SimInner {
                clock: SimClock::new(seed),
                submitted_fences: BTreeMap::new(),
                completed_fences: BTreeMap::new(),
                pending_io: Vec::new(),
                next_req_id: 1,
                next_transport_id: 1,
                transport_completions: VecDeque::new(),
                slice_trace: Vec::new(),
                active_nic_drop_until_ns: 0,
            }),
        })
    }

    pub fn advance_time_ns(&self, delta_ns: u64) {
        let mut st = self.inner.lock().unwrap();
        st.clock.advance_ns(delta_ns);
    }

    pub fn complete_fence(&self, queue_id: QueueId, value: u64) {
        let mut st = self.inner.lock().unwrap();
        let entry = st.completed_fences.entry(queue_id).or_insert(0);
        *entry = (*entry).max(value);
    }

    pub fn record_slice_event(&self, slice_idx: u8, is_wait: bool, step_ns: u64) {
        let mut st = self.inner.lock().unwrap();
        st.clock.advance_ns(step_ns);
        let ts = st.clock.now_ns();
        st.slice_trace.push(SliceTraceEvent {
            slice_idx,
            is_wait,
            timestamp_ns: ts,
        });
    }

    pub fn slice_trace(&self) -> Vec<SliceTraceEvent> {
        self.inner.lock().unwrap().slice_trace.clone()
    }

    pub fn inject_nic_drop(&self, duration_ns: u64) {
        let mut st = self.inner.lock().unwrap();
        st.active_nic_drop_until_ns = st.clock.now_ns().saturating_add(duration_ns);
    }

    pub fn make_queue(&self, qid: QueueId, kind: QueueKind) -> SimQueueHandle<'_> {
        SimQueueHandle {
            backend: self,
            qid,
            kind,
        }
    }
}

pub struct SimQueueHandle<'a> {
    backend: &'a VirtualTopologyBackend,
    qid: QueueId,
    kind: QueueKind,
}

impl Queue for SimQueueHandle<'_> {
    fn queue_id(&self) -> QueueId {
        self.qid
    }

    fn kind(&self) -> QueueKind {
        self.kind
    }

    fn next_fence(&mut self) -> FenceToken {
        let mut st = self.backend.inner.lock().unwrap();
        let entry = st.submitted_fences.entry(self.qid).or_insert(0);
        *entry += 1;
        FenceToken {
            queue_id: self.qid,
            value: *entry,
        }
    }

    fn record_host_barrier(&mut self) -> Result<FenceToken, HalError> {
        let tok = self.next_fence();
        self.backend.complete_fence(self.qid, tok.value);
        Ok(tok)
    }
}

impl HalProgress for VirtualTopologyBackend {
    fn completed_fence(&self, queue_id: QueueId) -> u64 {
        self.inner
            .lock()
            .unwrap()
            .completed_fences
            .get(&queue_id)
            .copied()
            .unwrap_or(0)
    }

    fn submitted_fence(&self, queue_id: QueueId) -> u64 {
        self.inner
            .lock()
            .unwrap()
            .submitted_fences
            .get(&queue_id)
            .copied()
            .unwrap_or(0)
    }
}

impl StorageIoBackend for VirtualTopologyBackend {
    fn capabilities(&self) -> StorageCapabilities {
        StorageCapabilities {
            direct_io_verified: true,
            io_uring_verified: true,
            io_uring_cmd_verified: true,
            gds_verified: false,
            inline_file_bypass_verified: true,
            block_align_bytes: 4096,
        }
    }

    fn submit(&self, op: StorageIoOp, prefer_direct: bool) -> Result<u64, HalError> {
        let mut st = self.inner.lock().unwrap();
        let req_id = st.next_req_id;
        st.next_req_id += 1;
        let (inst, bytes) = match op {
            StorageIoOp::Read { len, dst_inst, .. } => (dst_inst, len),
            StorageIoOp::Write { data, src_inst, .. } => (src_inst, data.len()),
        };
        let fail = st.clock.next_f64() < self.faults.transient_io_error_prob;
        let delay_ns = if st.clock.next_f64() < self.faults.out_of_order_cqe_prob {
            let max_ns = self.faults.max_cqe_delay_us.max(1) * 1000;
            st.clock.next_u64() % max_ns
        } else {
            1000
        };
        let due_ns = st.clock.now_ns().saturating_add(delay_ns);
        let cqe = StorageIoCompletion {
            req_id,
            inst,
            bytes,
            path_used: if prefer_direct {
                StoragePathKind::LinuxIoUringCmd
            } else {
                StoragePathKind::BufferedPageCache
            },
            result: if fail {
                Err(HalError::Io("injected transient I/O error".into()))
            } else {
                Ok(())
            },
        };
        st.pending_io.push((due_ns, cqe));
        Ok(req_id)
    }

    fn poll_completions(&self, out: &mut Vec<StorageIoCompletion>) {
        let mut st = self.inner.lock().unwrap();
        let now = st.clock.now_ns();
        let mut still = Vec::new();
        let mut ready = Vec::new();
        for (due, cqe) in st.pending_io.drain(..) {
            if due <= now {
                ready.push((due, cqe));
            } else {
                still.push((due, cqe));
            }
        }
        ready.sort_by_key(|(due, cqe)| (*due, cqe.req_id));
        for (_, cqe) in ready {
            out.push(cqe);
        }
        st.pending_io = still;
    }

    fn cancel(&self, req_id: u64) {
        let mut st = self.inner.lock().unwrap();
        st.pending_io.retain(|(_, cqe)| cqe.req_id != req_id);
    }
}

impl TransportBackend for VirtualTopologyBackend {
    fn capabilities(&self) -> TransportCapabilities {
        TransportCapabilities {
            mechanism: TransferMechanism::Usb4Rdma,
            verified: true,
            supports_gpudirect_rdma: false,
            max_msg_bytes: 256 << 20,
            eff_bw_bytes_per_sec: 4.5e9,
            fixed_latency_us: 12.0,
        }
    }

    fn remote_alloc_domain(&self) -> AllocDomain {
        self.remote_domain.clone()
    }

    fn submit_send(&self, src: &Lease, payload: &[u8]) -> Result<u64, HalError> {
        let mut st = self.inner.lock().unwrap();
        if st.clock.now_ns() < st.active_nic_drop_until_ns {
            return Err(HalError::TransportDisconnected(
                "injected NIC link drop".into(),
            ));
        }
        let req_id = st.next_transport_id;
        st.next_transport_id += 1;
        st.transport_completions.push_back(TransportCompletion {
            req_id,
            inst: src.inst,
            bytes: payload.len(),
            result: Ok(()),
        });
        Ok(req_id)
    }

    fn submit_recv(&self, dst: &Lease) -> Result<u64, HalError> {
        let mut st = self.inner.lock().unwrap();
        if st.clock.now_ns() < st.active_nic_drop_until_ns {
            return Err(HalError::TransportDisconnected(
                "injected NIC link drop".into(),
            ));
        }
        let req_id = st.next_transport_id;
        st.next_transport_id += 1;
        st.transport_completions.push_back(TransportCompletion {
            req_id,
            inst: dst.inst,
            bytes: dst.len as usize,
            result: Ok(()),
        });
        Ok(req_id)
    }

    fn poll_completions(&self, out: &mut Vec<TransportCompletion>) {
        let mut st = self.inner.lock().unwrap();
        while let Some(c) = st.transport_completions.pop_front() {
            out.push(c);
        }
    }
}

/// Simulated NPU slice recording exact submit/wait order for dual-slice overlap verification.
pub struct SimNpuSlice<'a> {
    pub slice_idx: u8,
    pub contract: SubgraphContract,
    pub backend: &'a VirtualTopologyBackend,
}

impl CompiledSubgraph for SimNpuSlice<'_> {
    fn contract(&self) -> &SubgraphContract {
        &self.contract
    }

    fn submit(
        &self,
        _inputs: &[Lease],
        _outputs: &[Lease],
        _scratch: &Lease,
        q: &mut dyn Queue,
    ) -> Result<FenceToken, HalError> {
        self.backend
            .record_slice_event(self.slice_idx, false, 10_000);
        Ok(q.next_fence())
    }

    fn estimated_cost(&self, batch: u32, _seq_len: u32, contention_factor: f64) -> OpCost {
        let eta = contention_factor.clamp(0.1, 1.0);
        OpCost {
            exec_us: (batch as f64 * 1.5) / eta,
            dma_us: 200.0,
            energy_mj: batch as f64 * 0.05,
            mem_bw_bytes_per_sec: 30.0e9 * eta,
        }
    }
}
