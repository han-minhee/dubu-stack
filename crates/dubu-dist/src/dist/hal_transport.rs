//! Coarse-object explicit remote [`TransportBackend`] adapter and peer `ResourceGraph` builder.
//!
//! No distributed shared memory (DSM) or page-faulting semantics are exposed.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use dubu_core::hal::{HalError, TransportBackend, TransportCapabilities, TransportCompletion};
use dubu_core::objects::Lease;
use dubu_core::topo::{
    AllocDomain, AllocDomainId, BackingGroup, BackingGroupId, BackingKind, CoherenceMode,
    ComputeKind, ComputeNode, ComputeNodeId, ContentionGroup, ContentionGroupId, ContentionKind,
    InlineContentionGroups, LinkEdge, LinkId, MappingAlias, ProvenanceTag, ResourceGraph,
    TransferMechanism,
};

use crate::dist::hetero::NodeCapability;
use crate::dist::net::PeerLinkInfo;
use crate::dist::types::{CommBackend, DistError};

pub const COARSE_OBJ_TAG_BASE: u64 = 0xD0B0_0000_0000_0000;

fn transport_mechanism_for_name(name: &str) -> TransferMechanism {
    match name {
        "usb4-rdma" | "rdma" | "windows-nd2" | "nd2" => TransferMechanism::Usb4Rdma,
        "usb4-ip" | "usb4" => TransferMechanism::Usb4Ip,
        "roce" => TransferMechanism::Roce,
        _ => TransferMechanism::Tcp,
    }
}

fn map_dist_err(err: DistError) -> HalError {
    let msg = err.to_string();
    let lower = msg.to_ascii_lowercase();
    if lower.contains("disconnect")
        || lower.contains("closed")
        || lower.contains("reset")
        || lower.contains("broken pipe")
        || lower.contains("eof")
    {
        HalError::TransportDisconnected(msg)
    } else {
        HalError::Io(msg)
    }
}

fn object_tag(inst_id: u64) -> u64 {
    COARSE_OBJ_TAG_BASE | (inst_id & 0x0000_FFFF_FFFF_FFFF)
}

/// Adapts a [`CommBackend`] into `dubu-hal`'s coarse-object explicit [`TransportBackend`].
pub struct CommTransportAdapter {
    comm: Arc<dyn CommBackend>,
    peer_rank: usize,
    remote_domain: AllocDomain,
    caps: TransportCapabilities,
    next_req_id: AtomicU64,
    completions: Mutex<VecDeque<TransportCompletion>>,
    received_payloads: Mutex<HashMap<u64, Vec<u8>>>,
}

impl CommTransportAdapter {
    pub fn new(
        comm: Arc<dyn CommBackend>,
        peer_rank: usize,
        remote_domain: AllocDomain,
        eff_bw_bytes_per_sec: f64,
        fixed_latency_us: f64,
    ) -> Self {
        let mechanism = transport_mechanism_for_name(comm.transport_name());
        let supports_gpudirect_rdma = matches!(mechanism, TransferMechanism::Roce);
        let caps = TransportCapabilities {
            mechanism,
            verified: true,
            supports_gpudirect_rdma,
            max_msg_bytes: 256 * 1024 * 1024,
            eff_bw_bytes_per_sec: eff_bw_bytes_per_sec.max(1.0),
            fixed_latency_us: fixed_latency_us.max(0.0),
        };
        Self {
            comm,
            peer_rank,
            remote_domain,
            caps,
            next_req_id: AtomicU64::new(1),
            completions: Mutex::new(VecDeque::new()),
            received_payloads: Mutex::new(HashMap::new()),
        }
    }

    /// Take the payload buffer populated by a completed [`submit_recv`](TransportBackend::submit_recv).
    pub fn take_received_payload(&self, req_id: u64) -> Option<Vec<u8>> {
        self.received_payloads
            .lock()
            .ok()
            .and_then(|mut map| map.remove(&req_id))
    }

    pub fn peer_rank(&self) -> usize {
        self.peer_rank
    }
}

impl TransportBackend for CommTransportAdapter {
    fn capabilities(&self) -> TransportCapabilities {
        self.caps.clone()
    }

    fn remote_alloc_domain(&self) -> AllocDomain {
        self.remote_domain.clone()
    }

    fn submit_send(&self, src: &Lease, payload: &[u8]) -> Result<u64, HalError> {
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let tag = object_tag(src.inst.id);
        let res = self
            .comm
            .send_bytes(self.peer_rank, tag, payload)
            .map_err(map_dist_err);
        let out_res = res.clone();
        if let Ok(mut q) = self.completions.lock() {
            q.push_back(TransportCompletion {
                req_id,
                inst: src.inst,
                bytes: payload.len(),
                result: res,
            });
        }
        out_res.map(|()| req_id)
    }

    fn submit_recv(&self, dst: &Lease) -> Result<u64, HalError> {
        let req_id = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        let len = usize::try_from(dst.len)
            .map_err(|_| HalError::Io(format!("recv length {} overflows usize", dst.len)))?;
        let mut buf = vec![0u8; len];
        let tag = object_tag(dst.inst.id);
        let res = self
            .comm
            .recv_bytes(self.peer_rank, tag, &mut buf)
            .map_err(map_dist_err);
        let out_res = res.clone();
        if res.is_ok()
            && let Ok(mut map) = self.received_payloads.lock()
        {
            map.insert(req_id, buf);
        }
        if let Ok(mut q) = self.completions.lock() {
            q.push_back(TransportCompletion {
                req_id,
                inst: dst.inst,
                bytes: len,
                result: res,
            });
        }
        out_res.map(|()| req_id)
    }

    fn poll_completions(&self, out: &mut Vec<TransportCompletion>) {
        if let Ok(mut q) = self.completions.lock() {
            while let Some(cqe) = q.pop_front() {
                out.push(cqe);
            }
        }
    }
}

/// Register remote cluster peers as explicit [`BackingKind::Remote`] domains reachable only via
/// verified [`CoherenceMode::NoneExplicitCopyOnly`] links sharing a `NicPort` [`ContentionGroup`].
pub fn attach_cluster_peers_to_graph(
    graph: &mut ResourceGraph,
    local_rank: usize,
    peers: &[NodeCapability],
    links: &[PeerLinkInfo],
    transport_name: &str,
) -> Vec<AllocDomainId> {
    let Some(local_dom_id) = graph.alloc_domains.first().map(|d| d.id) else {
        return Vec::new();
    };
    let mechanism = transport_mechanism_for_name(transport_name);

    let mut next_bg = graph
        .backing_groups
        .iter()
        .map(|b| b.id.0 + 1)
        .max()
        .unwrap_or(0);
    let mut next_dom = graph
        .alloc_domains
        .iter()
        .map(|d| d.id.0 + 1)
        .max()
        .unwrap_or(0);
    let mut next_node = graph
        .compute_nodes
        .iter()
        .map(|n| n.id.0 + 1)
        .max()
        .unwrap_or(0);
    let mut next_cg = graph
        .contention_groups
        .iter()
        .map(|g| g.id.0 + 1)
        .max()
        .unwrap_or(0);
    let mut next_link = graph.links.iter().map(|l| l.id.0 + 1).max().unwrap_or(0);

    let mut added_domains = Vec::new();
    let has_remote = (0..peers.len()).any(|r| r != local_rank);
    if !has_remote {
        return added_domains;
    }

    let max_link_gbps = links
        .iter()
        .map(|l| l.link_speed_gbps)
        .fold(0.0f64, f64::max)
        .max(10.0);
    let nic_cg_id = ContentionGroupId(next_cg);
    next_cg += 1;
    let _ = next_cg;
    graph.contention_groups.push(ContentionGroup {
        id: nic_cg_id,
        name: format!("nic_port_{transport_name}"),
        kind: ContentionKind::NicPort,
        agg_bw_bytes_per_sec: (max_link_gbps * 1.0e9 / 8.0).max(1.0e8),
        max_power_watts: None,
        active_load_ewma: 0.0,
    });

    for (rank, cap) in peers.iter().enumerate() {
        if rank == local_rank {
            continue;
        }
        let link_info = links.iter().find(|l| l.peer_rank == rank);
        let eff_bw = link_info
            .map(|l| l.link_speed_gbps * 1.0e9 / 8.0)
            .filter(|&bw| bw.is_finite() && bw > 0.0)
            .unwrap_or(match mechanism {
                TransferMechanism::Usb4Rdma => 4.0e9,
                TransferMechanism::Usb4Ip => 2.5e9,
                TransferMechanism::Roce => 12.5e9,
                _ => 1.0e9,
            });
        let fixed_lat_us = match mechanism {
            TransferMechanism::Usb4Rdma | TransferMechanism::Roce => 5.0,
            TransferMechanism::Usb4Ip => 25.0,
            _ => 50.0,
        };

        let bg_id = BackingGroupId(next_bg);
        next_bg += 1;
        let phys = cap.allocatable_bytes.max(4096);
        graph.backing_groups.push(BackingGroup {
            id: bg_id,
            name: format!("remote_rank_{rank}_{}", cap.node_name),
            kind: BackingKind::Remote,
            physical_bytes: phys,
            os_reserved_bytes: 0,
            endurance_budget_bytes_per_day: None,
            allocatable_subregions: true,
            fast_interleaved_bytes: None,
            slow_tail_bytes: 0,
            provenance: ProvenanceTag::OsDiscovery {
                source: "dubu_dist".to_owned(),
            },
        });

        let dom_id = AllocDomainId(next_dom);
        next_dom += 1;
        graph.alloc_domains.push(AllocDomain {
            id: dom_id,
            name: format!("remote_rank_{rank}_domain"),
            backing: bg_id,
            alignment_bytes: 4096,
            domain_cap_bytes: Some(phys),
            pinned_dma_capable: false,
            direct_io_capable: false,
            supports_inline_bypass: false,
            virtual_addr_space: dom_id.0,
        });

        let node_id = ComputeNodeId(next_node);
        next_node += 1;
        graph.compute_nodes.push(ComputeNode {
            id: node_id,
            name: format!("remote_rank_{rank}_{}", cap.device_name),
            kind: ComputeKind::RemoteWorker,
            effective_tflops_fp16: cap.compute_tflops.max(0.1),
            effective_tops_int8: (cap.compute_tflops * 2.0).max(0.2),
            dispatch_overhead_us: fixed_lat_us,
            max_power_watts: None,
            contention_groups: InlineContentionGroups::from([nic_cg_id]),
            provenance: ProvenanceTag::OsDiscovery {
                source: "dubu_dist".to_owned(),
            },
        });

        graph.mapping_aliases.push(MappingAlias {
            compute: node_id,
            domain: dom_id,
            coherence: CoherenceMode::NoneExplicitCopyOnly,
            effective_bw_bytes_per_sec: eff_bw,
            fixed_latency_us: fixed_lat_us,
        });

        let tx_id = LinkId(next_link);
        next_link += 1;
        let rx_id = LinkId(next_link);
        next_link += 1;
        let cgs = InlineContentionGroups::from([nic_cg_id]);
        graph.links.push(LinkEdge {
            id: tx_id,
            name: format!("rank_{local_rank}_to_rank_{rank}_{transport_name}"),
            src: local_dom_id,
            dst: dom_id,
            mechanism,
            coherence: CoherenceMode::NoneExplicitCopyOnly,
            eff_bw_bytes_per_sec: eff_bw,
            fixed_latency_us: fixed_lat_us,
            min_efficient_bytes: 4096,
            max_queue_depth: 64,
            contention_groups: cgs,
            supports_multi_hop: false,
            verified: true,
            provenance: ProvenanceTag::OsDiscovery {
                source: "dubu_dist".to_owned(),
            },
        });
        graph.links.push(LinkEdge {
            id: rx_id,
            name: format!("rank_{rank}_to_rank_{local_rank}_{transport_name}"),
            src: dom_id,
            dst: local_dom_id,
            mechanism,
            coherence: CoherenceMode::NoneExplicitCopyOnly,
            eff_bw_bytes_per_sec: eff_bw,
            fixed_latency_us: fixed_lat_us,
            min_efficient_bytes: 4096,
            max_queue_depth: 64,
            contention_groups: cgs,
            supports_multi_hop: false,
            verified: true,
            provenance: ProvenanceTag::OsDiscovery {
                source: "dubu_dist".to_owned(),
            },
        });

        added_domains.push(dom_id);
    }

    added_domains
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist::inproc::create_inproc_world;
    use crate::dist::net::PeerLinkKind;
    use crate::dist::types::WireDType;
    use dubu_core::objects::{AccessMode, InstanceRef};

    #[test]
    fn comm_transport_adapter_transfers_4k_coarse_kv_object() {
        let world = create_inproc_world(2, WireDType::Bf16);
        let remote_dom = AllocDomain {
            id: AllocDomainId(1),
            name: "remote_kv".to_owned(),
            backing: BackingGroupId(1),
            alignment_bytes: 4096,
            domain_cap_bytes: Some(1 << 20),
            pinned_dma_capable: false,
            direct_io_capable: false,
            supports_inline_bypass: false,
            virtual_addr_space: 1,
        };
        let tx = Arc::new(CommTransportAdapter::new(
            world[0].clone(),
            1,
            remote_dom.clone(),
            5.0e9,
            10.0,
        ));
        let rx = Arc::new(CommTransportAdapter::new(
            world[1].clone(),
            0,
            remote_dom,
            5.0e9,
            10.0,
        ));

        let payload: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
        let src_lease = Lease {
            inst: InstanceRef {
                id: 42,
                generation: 1,
            },
            domain: AllocDomainId(0),
            byte_offset: 0,
            len: 4096,
            access: AccessMode::ReadShared,
        };
        let dst_lease = Lease {
            inst: InstanceRef {
                id: 42,
                generation: 1,
            },
            domain: AllocDomainId(1),
            byte_offset: 0,
            len: 4096,
            access: AccessMode::WriteExclusive,
        };

        let recv_handle = std::thread::spawn({
            let rx = Arc::clone(&rx);
            move || rx.submit_recv(&dst_lease).unwrap()
        });
        let tx_req = tx.submit_send(&src_lease, &payload).unwrap();
        let rx_req = recv_handle.join().unwrap();

        let mut tx_cqes = Vec::new();
        let mut rx_cqes = Vec::new();
        tx.poll_completions(&mut tx_cqes);
        rx.poll_completions(&mut rx_cqes);
        assert_eq!(tx_cqes.len(), 1);
        assert_eq!(tx_cqes[0].req_id, tx_req);
        assert!(tx_cqes[0].result.is_ok());
        assert_eq!(rx_cqes.len(), 1);
        assert_eq!(rx_cqes[0].req_id, rx_req);
        assert!(rx_cqes[0].result.is_ok());
        assert_eq!(rx.take_received_payload(rx_req).unwrap(), payload);
    }

    #[test]
    fn attach_cluster_peers_produces_valid_non_uma_routable_graph() {
        let mut graph = dubu_core::topo::presets::strix_halo_128gb(ProvenanceTag::VendorSpec);
        let peers = vec![
            NodeCapability {
                node_name: "local".to_owned(),
                device_name: "strix".to_owned(),
                allocatable_bytes: 96u64 << 30,
                compute_tflops: 59.0,
                ..Default::default()
            },
            NodeCapability {
                node_name: "peer1".to_owned(),
                device_name: "mac-studio".to_owned(),
                allocatable_bytes: 128u64 << 30,
                compute_tflops: 54.0,
                ..Default::default()
            },
        ];
        let links = vec![PeerLinkInfo {
            peer_rank: 1,
            kind: PeerLinkKind::Usb4Rdma,
            local_addr: "169.254.1.1".to_owned(),
            remote_addr: "169.254.1.2".to_owned(),
            stripes: 1,
            link_speed_gbps: 40.0,
        }];
        let added = attach_cluster_peers_to_graph(&mut graph, 0, &peers, &links, "usb4-rdma");
        assert_eq!(added.len(), 1);
        graph.validate(false).expect("valid physical cluster graph");
        let local_dom = graph.alloc_domains[0].id;
        let route = graph
            .best_route(local_dom, added[0], 64 * 1024)
            .expect("route to remote peer");
        assert!(!route.is_zero_copy_alias);
        assert_eq!(route.hops.len(), 1);
        let back = graph
            .best_route(added[0], local_dom, 64 * 1024)
            .expect("route back from remote peer");
        assert!(!back.is_zero_copy_alias);
    }

    #[test]
    fn dropped_peer_returns_transport_disconnected() {
        let mut world = create_inproc_world(2, WireDType::Bf16);
        let peer1 = world.pop().unwrap();
        let rank0 = world.pop().unwrap();
        drop(peer1);

        let remote_dom = AllocDomain {
            id: AllocDomainId(1),
            name: "remote".to_owned(),
            backing: BackingGroupId(1),
            alignment_bytes: 4096,
            domain_cap_bytes: Some(1 << 20),
            pinned_dma_capable: false,
            direct_io_capable: false,
            supports_inline_bypass: false,
            virtual_addr_space: 1,
        };
        let tx = CommTransportAdapter::new(rank0, 1, remote_dom, 5.0e9, 10.0);
        let src_lease = Lease {
            inst: InstanceRef {
                id: 7,
                generation: 1,
            },
            domain: AllocDomainId(0),
            byte_offset: 0,
            len: 64,
            access: AccessMode::ReadShared,
        };
        let err = tx.submit_send(&src_lease, &[0u8; 64]).unwrap_err();
        assert!(
            matches!(err, HalError::TransportDisconnected(_)),
            "expected TransportDisconnected, got {err:?}"
        );
    }
}
