//! Capability-driven RDMA / USB4v2 / Thunderbolt 5 transport descriptor and
//! Mooncake/NIXL-style `1P:1D` state-transfer data-plane abstraction.

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::dist::pd_disagg::{LinkProfile, LinkTransport};
use crate::dist::types::{CommBackend, DistError, Result};

/// Tag namespace reserved for live `1P:1D` KV/GDN state transfers over `CommBackend`.
pub const STATE_XFER_TAG_BASE: u64 = 0x5044_0000_0000_0000;

/// Default chunk granularity (64 KiB) matching `pd_disagg` transfer accounting.
pub const STATE_XFER_CHUNK_BYTES: usize = 64 * 1024;

/// Link generation class used for scheduling, striping, and disaggregation decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum LinkGeneration {
    /// USB4 v1 / Thunderbolt 3/4 symmetric 40 Gbps (2x20G).
    Usb4v1_40G,
    /// USB4 v2 symmetric 80 Gbps (2x40G PAM-3).
    Usb4v2_80G,
    /// Thunderbolt 5 / USB4 v2 asymmetric 120 Gbps TX / 40 Gbps RX (or vice versa).
    Tb5Asymmetric120_40G,
    /// Standard RoCEv2 / InfiniBand 100 Gbps verbs link.
    VerbsRoce100G,
    /// Standard RoCEv2 / InfiniBand 400 Gbps verbs link.
    VerbsRoce400G,
    /// Generic TCP / Ethernet fallback.
    Tcp,
}

impl LinkGeneration {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Usb4v1_40G => "usb4v1-40g",
            Self::Usb4v2_80G => "usb4v2-80g",
            Self::Tb5Asymmetric120_40G => "tb5-asym-120-40g",
            Self::VerbsRoce100G => "roce-100g",
            Self::VerbsRoce400G => "roce-400g",
            Self::Tcp => "tcp",
        }
    }
}

/// Capability-driven descriptor for USB4v1, USB4v2 (80G), Thunderbolt 5 (80/120G),
/// macOS TB5 `ibv_*` verbs, and RoCEv2 transports.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RdmaTransportDescriptor {
    pub generation: LinkGeneration,
    /// Nominal per-link ceiling (40, 80, 120, 100, 400, ...).
    pub link_rate_gbps: u32,
    /// Measured or negotiated transmit direction speed in Gbps.
    pub tx_gbps: f64,
    /// Measured or negotiated receive direction speed in Gbps.
    pub rx_gbps: f64,
    /// True when transmit and receive negotiated speeds match within 1%.
    pub symmetric: bool,
    /// True when hardware/driver supports zero-copy DMA-BUF MR registration.
    pub zero_copy_dmabuf: bool,
    /// True for `libibverbs` / `AppleThunderboltRDMA` (`ibv_*`) native verbs links.
    pub verbs_rdma: bool,
    /// True when completions avoid OS interrupt wakeups via polled hardware doorbells.
    pub hardware_doorbell: bool,
    /// Number of bonded physical rails/cables aggregated by this transport.
    pub multi_rail_count: u8,
    /// Max inline immediate/small write payload in bytes (0 if unsupported).
    pub max_inline_bytes: u32,
    /// Nominal small-message RTT in microseconds.
    pub nominal_rtt_us: f64,
}

impl RdmaTransportDescriptor {
    /// Classify a negotiated link from directional speeds and driver flags.
    #[allow(clippy::too_many_arguments)]
    pub fn classify(
        tx_gbps: f64,
        rx_gbps: f64,
        zero_copy_dmabuf: bool,
        verbs_rdma: bool,
        hardware_doorbell: bool,
        multi_rail_count: u8,
        max_inline_bytes: u32,
        nominal_rtt_us: f64,
    ) -> Self {
        let tx = tx_gbps.max(0.0);
        let rx = rx_gbps.max(0.0);
        let max_dir = tx.max(rx);
        let min_dir = tx.min(rx);
        let symmetric = max_dir <= 0.0 || (max_dir - min_dir) / max_dir <= 0.01;

        let (generation, link_rate_gbps) = if verbs_rdma && max_dir >= 350.0 {
            (LinkGeneration::VerbsRoce400G, 400)
        } else if verbs_rdma && (95.0..110.0).contains(&max_dir) && symmetric {
            (LinkGeneration::VerbsRoce100G, 100)
        } else if !symmetric && max_dir >= 100.0 && min_dir >= 30.0 {
            (LinkGeneration::Tb5Asymmetric120_40G, 120)
        } else if max_dir >= 70.0 {
            (LinkGeneration::Usb4v2_80G, 80)
        } else if max_dir >= 15.0 {
            (LinkGeneration::Usb4v1_40G, 40)
        } else {
            (
                LinkGeneration::Tcp,
                max_dir.round().clamp(1.0, 1000.0) as u32,
            )
        };

        Self {
            generation,
            link_rate_gbps,
            tx_gbps: tx,
            rx_gbps: rx,
            symmetric,
            zero_copy_dmabuf,
            verbs_rdma,
            hardware_doorbell,
            multi_rail_count: multi_rail_count.max(1),
            max_inline_bytes,
            nominal_rtt_us: nominal_rtt_us.max(0.0),
        }
    }

    pub fn usb4_v1_40g(zero_copy_dmabuf: bool, multi_rail_count: u8) -> Self {
        Self::classify(
            40.0,
            40.0,
            zero_copy_dmabuf,
            false,
            true,
            multi_rail_count,
            256,
            22.0,
        )
    }

    /// Windows 11 `microsoft/windows-usb4-rdma` NDv2 (`ndprov.dll`) descriptor.
    pub fn windows_nd2_40g(multi_rail_count: u8) -> Self {
        Self::classify(40.0, 40.0, false, true, true, multi_rail_count, 0, 18.0)
    }

    pub fn usb4_v2_80g(zero_copy_dmabuf: bool, verbs_rdma: bool, multi_rail_count: u8) -> Self {
        Self::classify(
            80.0,
            80.0,
            zero_copy_dmabuf,
            verbs_rdma,
            true,
            multi_rail_count,
            512,
            12.0,
        )
    }

    /// Thunderbolt 5 asymmetric link (e.g., 120 Gbps prefill->decode, 40 Gbps return).
    pub fn tb5_asymmetric(tx_gbps: f64, rx_gbps: f64, verbs_rdma: bool) -> Self {
        Self::classify(tx_gbps, rx_gbps, true, verbs_rdma, true, 1, 512, 10.0)
    }

    pub fn is_tb5_or_usb4v2(&self) -> bool {
        matches!(
            self.generation,
            LinkGeneration::Usb4v2_80G | LinkGeneration::Tb5Asymmetric120_40G
        )
    }

    /// Aggregate effective TX bytes/sec across bonded rails (with 0.85 protocol efficiency).
    pub fn effective_tx_bytes_per_sec(&self) -> f64 {
        (self.tx_gbps * 1e9 / 8.0) * f64::from(self.multi_rail_count) * 0.85
    }

    /// Aggregate effective RX bytes/sec across bonded rails (with 0.85 protocol efficiency).
    pub fn effective_rx_bytes_per_sec(&self) -> f64 {
        (self.rx_gbps * 1e9 / 8.0) * f64::from(self.multi_rail_count) * 0.85
    }

    /// Recommend stream stripe count for bulk transfers (scales with link rate and rails).
    pub fn recommended_stripes(&self) -> usize {
        let per_rail = if self.link_rate_gbps >= 80 { 4 } else { 2 };
        (per_rail * usize::from(self.multi_rail_count)).clamp(1, 16)
    }

    /// Project this hardware descriptor into a `pd_disagg::LinkProfile` using TX bandwidth
    /// (suitable when prefill -> decode rides the fast direction of an asymmetric TB5 link).
    pub fn to_pd_link_profile(&self) -> LinkProfile {
        let transport = match self.generation {
            LinkGeneration::Tb5Asymmetric120_40G => LinkTransport::Tb5Asymmetric,
            LinkGeneration::Usb4v2_80G => LinkTransport::Usb4v2_80G,
            LinkGeneration::VerbsRoce100G | LinkGeneration::VerbsRoce400G => {
                LinkTransport::VerbsRdma
            }
            LinkGeneration::Usb4v1_40G if self.zero_copy_dmabuf || self.hardware_doorbell => {
                LinkTransport::Usb4Stream
            }
            _ => LinkTransport::Usb4Ip,
        };
        LinkProfile {
            transport,
            bandwidth_bytes_per_sec: self.effective_tx_bytes_per_sec().max(1.0),
            latency_rtt_secs: (self.nominal_rtt_us * 1e-6).max(0.0),
        }
    }
}

/// Future-proof RDMA transport trait shared by USB4v1 `USB4STREAM`, USB4v2 80G,
/// Thunderbolt 5 120/40G, macOS TB5 `ibv_*` verbs, and RoCEv2 backends.
pub trait RdmaTransport: Send + Sync {
    fn descriptor(&self) -> RdmaTransportDescriptor;
    fn transport_name(&self) -> &'static str;
    fn supports_dmabuf(&self) -> bool {
        self.descriptor().zero_copy_dmabuf
    }
    fn max_inline_bytes(&self) -> u32 {
        self.descriptor().max_inline_bytes
    }
    /// Optimal stripe count for a transfer of `payload_bytes`.
    fn stripe_count_for(&self, payload_bytes: usize) -> usize {
        if payload_bytes < 64 * 1024 {
            1
        } else {
            self.descriptor().recommended_stripes()
        }
    }
}

/// Payload class for disaggregated `1P:1D` prefill -> decode transfers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StateTransferKind {
    KvCachePage,
    GdnRecurrentState,
    MlaCompressedKv,
    PrefillMetadata,
}

impl StateTransferKind {
    pub const fn tag_code(self) -> u64 {
        match self {
            Self::KvCachePage => 1,
            Self::GdnRecurrentState => 2,
            Self::MlaCompressedKv => 3,
            Self::PrefillMetadata => 4,
        }
    }
}

/// Request descriptor for a single explicit KV/GDN state object transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateTransferRequest {
    pub request_id: u64,
    pub layer_index: u32,
    pub kind: StateTransferKind,
    pub peer_rank: usize,
    pub total_bytes: usize,
}

impl StateTransferRequest {
    /// Deterministic wire tag isolating `(kind, layer_index, chunk_index)` streams.
    pub const fn chunk_tag(self, chunk_index: u32) -> u64 {
        STATE_XFER_TAG_BASE
            | ((self.kind.tag_code() & 0xF) << 44)
            | ((self.layer_index as u64 & 0xFFF) << 32)
            | ((self.request_id & 0xFFFF) << 16)
            | (chunk_index as u64 & 0xFFFF)
    }
}

/// Completed transfer telemetry returned by [`StateTransferBackend`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StateTransferReceipt {
    pub request_id: u64,
    pub kind: StateTransferKind,
    pub bytes: usize,
    pub chunks: usize,
    pub elapsed_us: u64,
}

impl StateTransferReceipt {
    pub fn throughput_gbs(&self) -> f64 {
        if self.elapsed_us == 0 {
            return 0.0;
        }
        (self.bytes as f64 / 1e9) / (self.elapsed_us as f64 * 1e-6)
    }
}

/// Mooncake / NIXL-style `1P:1D` state transfer data-plane trait.
///
/// Decouples paged KV cache and GDN recurrent state streaming from the concrete
/// transport (`usb4-rdma`, `usb4-ip` 4-stripe, TB5 120/40G, or `ibv_*` verbs).
pub trait StateTransferBackend: Send + Sync {
    fn descriptor(&self) -> RdmaTransportDescriptor;
    fn send_state(&self, req: StateTransferRequest, payload: &[u8])
    -> Result<StateTransferReceipt>;
    fn recv_state(&self, req: StateTransferRequest, out: &mut [u8])
    -> Result<StateTransferReceipt>;
}

/// Concrete `StateTransferBackend` backed by any `Arc<dyn CommBackend>`.
///
/// Streams large KV/GDN objects in bounded [`STATE_XFER_CHUNK_BYTES`] chunks so
/// small control messages and concurrent requests stay responsive.
pub struct CommStateTransfer {
    comm: Arc<dyn CommBackend>,
    descriptor: RdmaTransportDescriptor,
    chunk_bytes: usize,
}

impl CommStateTransfer {
    pub fn new(comm: Arc<dyn CommBackend>, descriptor: RdmaTransportDescriptor) -> Self {
        Self {
            comm,
            descriptor,
            chunk_bytes: STATE_XFER_CHUNK_BYTES,
        }
    }

    pub fn with_chunk_bytes(mut self, chunk_bytes: usize) -> Self {
        self.chunk_bytes = chunk_bytes.max(1024);
        self
    }
}

impl RdmaTransport for CommStateTransfer {
    fn descriptor(&self) -> RdmaTransportDescriptor {
        self.descriptor
    }

    fn transport_name(&self) -> &'static str {
        self.comm.transport_name()
    }
}

impl StateTransferBackend for CommStateTransfer {
    fn descriptor(&self) -> RdmaTransportDescriptor {
        self.descriptor
    }

    fn send_state(
        &self,
        req: StateTransferRequest,
        payload: &[u8],
    ) -> Result<StateTransferReceipt> {
        if payload.len() != req.total_bytes {
            return Err(DistError::InvalidArg(format!(
                "state transfer send len {} != req.total_bytes {}",
                payload.len(),
                req.total_bytes
            )));
        }
        let t0 = Instant::now();
        let mut chunks = 0usize;
        for (idx, slice) in payload.chunks(self.chunk_bytes).enumerate() {
            let chunk_idx = u32::try_from(idx)
                .map_err(|_| DistError::InvalidArg("state transfer chunk index overflow".into()))?;
            let tag = req.chunk_tag(chunk_idx);
            self.comm.send_bytes(req.peer_rank, tag, slice)?;
            chunks += 1;
        }
        Ok(StateTransferReceipt {
            request_id: req.request_id,
            kind: req.kind,
            bytes: payload.len(),
            chunks,
            elapsed_us: t0.elapsed().as_micros() as u64,
        })
    }

    fn recv_state(
        &self,
        req: StateTransferRequest,
        out: &mut [u8],
    ) -> Result<StateTransferReceipt> {
        if out.len() != req.total_bytes {
            return Err(DistError::InvalidArg(format!(
                "state transfer recv len {} != req.total_bytes {}",
                out.len(),
                req.total_bytes
            )));
        }
        let t0 = Instant::now();
        let mut chunks = 0usize;
        for (idx, slice) in out.chunks_mut(self.chunk_bytes).enumerate() {
            let chunk_idx = u32::try_from(idx)
                .map_err(|_| DistError::InvalidArg("state transfer chunk index overflow".into()))?;
            let tag = req.chunk_tag(chunk_idx);
            self.comm.recv_bytes(req.peer_rank, tag, slice)?;
            chunks += 1;
        }
        Ok(StateTransferReceipt {
            request_id: req.request_id,
            kind: req.kind,
            bytes: out.len(),
            chunks,
            elapsed_us: t0.elapsed().as_micros() as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist::inproc::create_inproc_world;
    use crate::dist::types::WireDType;

    #[test]
    fn classifies_usb4v1_usb4v2_tb5_asym_and_roce_links() {
        let v1 = RdmaTransportDescriptor::usb4_v1_40g(true, 2);
        assert_eq!(v1.generation, LinkGeneration::Usb4v1_40G);
        assert_eq!(v1.link_rate_gbps, 40);
        assert!(v1.symmetric);
        assert!(!v1.is_tb5_or_usb4v2());
        assert_eq!(v1.recommended_stripes(), 4);

        let v2 = RdmaTransportDescriptor::usb4_v2_80g(true, false, 1);
        assert_eq!(v2.generation, LinkGeneration::Usb4v2_80G);
        assert_eq!(v2.link_rate_gbps, 80);
        assert!(v2.symmetric);
        assert!(v2.is_tb5_or_usb4v2());
        assert_eq!(v2.recommended_stripes(), 4);
        assert_eq!(v2.to_pd_link_profile().transport, LinkTransport::Usb4v2_80G);

        let tb5 = RdmaTransportDescriptor::tb5_asymmetric(120.0, 40.0, true);
        assert_eq!(tb5.generation, LinkGeneration::Tb5Asymmetric120_40G);
        assert_eq!(tb5.link_rate_gbps, 120);
        assert!(!tb5.symmetric);
        assert!(tb5.verbs_rdma);
        assert!(tb5.is_tb5_or_usb4v2());
        assert!(tb5.effective_tx_bytes_per_sec() > tb5.effective_rx_bytes_per_sec() * 2.5);
        assert_eq!(
            tb5.to_pd_link_profile().transport,
            LinkTransport::Tb5Asymmetric
        );

        let roce = RdmaTransportDescriptor::classify(100.0, 100.0, true, true, true, 1, 256, 3.0);
        assert_eq!(roce.generation, LinkGeneration::VerbsRoce100G);
        assert_eq!(
            roce.to_pd_link_profile().transport,
            LinkTransport::VerbsRdma
        );
    }

    #[test]
    fn comm_state_transfer_streams_kv_and_gdn_chunks_cleanly() {
        let world = create_inproc_world(2, WireDType::Bf16);
        let desc = RdmaTransportDescriptor::usb4_v2_80g(true, false, 1);
        let prefill =
            Arc::new(CommStateTransfer::new(world[0].clone(), desc).with_chunk_bytes(4096));
        let decode =
            Arc::new(CommStateTransfer::new(world[1].clone(), desc).with_chunk_bytes(4096));

        let payload: Vec<u8> = (0..(10 * 1024 + 37)).map(|i| (i * 7 % 253) as u8).collect();
        let req_tx = StateTransferRequest {
            request_id: 99,
            layer_index: 12,
            kind: StateTransferKind::GdnRecurrentState,
            peer_rank: 1,
            total_bytes: payload.len(),
        };
        let req_rx = StateTransferRequest {
            peer_rank: 0,
            ..req_tx
        };

        let rx_handle = std::thread::spawn({
            let decode = Arc::clone(&decode);
            let len = payload.len();
            move || {
                let mut buf = vec![0u8; len];
                let receipt = decode.recv_state(req_rx, &mut buf).unwrap();
                (buf, receipt)
            }
        });
        let tx_receipt = prefill.send_state(req_tx, &payload).unwrap();
        let (received, rx_receipt) = rx_handle.join().unwrap();

        assert_eq!(received, payload);
        assert_eq!(tx_receipt.chunks, 3);
        assert_eq!(rx_receipt.chunks, 3);
        assert_eq!(tx_receipt.bytes, payload.len());
        assert_eq!(rx_receipt.bytes, payload.len());
        assert_eq!(prefill.stripe_count_for(1024), 1);
        assert_eq!(prefill.stripe_count_for(256 * 1024), 4);
    }
}
