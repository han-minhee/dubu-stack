use crate::dist::net::{PeerLinkInfo, PeerLinkKind};
use crate::dist::tcp::{TcpComm, TcpConnectOptions};
use crate::dist::{CommBackend, CommStats, NodeCapability, Result, WireDType};

#[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
mod rdma_edges {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use usb4_rdma_core::{
        AccessFlags, CompletionQueue, Context, EndpointHandle, OwnedMr, ProtectionDomain,
        QueuePair, WcStatus, WorkCompletion,
    };

    use super::*;
    use crate::dist::DistError;

    const HYBRID_RDMA_EXCHANGE_TAG: u64 = 0x4859_4252;
    const HYBRID_MR_BYTES: usize = 32 * 1024 * 1024;

    pub(super) struct RdmaEdge {
        qp: QueuePair,
        send_cq: CompletionQueue,
        recv_cq: CompletionQueue,
    }

    pub(super) struct RdmaMesh {
        _ctx: Context,
        _pd: ProtectionDomain,
        send_mr: OwnedMr,
        recv_mr: OwnedMr,
        edges: Vec<Option<RdmaEdge>>,
        next_wr_id: AtomicU64,
        io_lock: Mutex<()>,
    }

    fn map_err(err: usb4_rdma_core::Error) -> DistError {
        DistError::Protocol(format!("hybrid usb4-rdma error: {err}"))
    }

    fn check_wc(wc: WorkCompletion, what: &str) -> Result<()> {
        if wc.status == WcStatus::Success {
            Ok(())
        } else {
            Err(DistError::Protocol(format!(
                "{what} failed with status {:?}",
                wc.status
            )))
        }
    }

    impl RdmaMesh {
        pub(super) fn connect_edges(
            tcp: &TcpComm,
            socket_path: &str,
            caps: &[NodeCapability],
        ) -> Result<Option<Self>> {
            let rank = tcp.rank();
            let ws = tcp.world_size();
            let rdma_peers: Vec<usize> = (0..ws)
                .filter(|&r| r != rank && caps.get(r).is_some_and(|c| c.has_usb4_rdma))
                .collect();
            if rdma_peers.is_empty() || !caps.get(rank).is_some_and(|c| c.has_usb4_rdma) {
                return Ok(None);
            }

            let ctx = Context::open(socket_path).map_err(map_err)?;
            let pd = ctx.alloc_pd();
            let access = AccessFlags::LOCAL_READ
                | AccessFlags::LOCAL_WRITE
                | AccessFlags::REMOTE_READ
                | AccessFlags::REMOTE_WRITE;
            let send_mr = pd.alloc_mr(HYBRID_MR_BYTES, access).map_err(map_err)?;
            let recv_mr = pd.alloc_mr(HYBRID_MR_BYTES, access).map_err(map_err)?;
            let listener = pd.listen().map_err(map_err)?;
            let local_handle = listener.handle().to_bytes();

            let mut remote_handles: Vec<Option<[u8; 20]>> = (0..ws).map(|_| None).collect();
            for &peer in &rdma_peers {
                let mut r_handle = [0u8; 20];
                if rank < peer {
                    tcp.peer_send_tagged(peer, HYBRID_RDMA_EXCHANGE_TAG, &local_handle)?;
                    tcp.peer_recv_tagged(peer, HYBRID_RDMA_EXCHANGE_TAG, &mut r_handle)?;
                } else {
                    tcp.peer_recv_tagged(peer, HYBRID_RDMA_EXCHANGE_TAG, &mut r_handle)?;
                    tcp.peer_send_tagged(peer, HYBRID_RDMA_EXCHANGE_TAG, &local_handle)?;
                }
                remote_handles[peer] = Some(r_handle);
            }

            let mut edges: Vec<Option<RdmaEdge>> = (0..ws).map(|_| None).collect();
            for &peer in &rdma_peers {
                if peer > rank {
                    let send_cq = ctx.create_cq().map_err(map_err)?;
                    let recv_cq = ctx.create_cq().map_err(map_err)?;
                    let rh = EndpointHandle::from_bytes(remote_handles[peer].as_ref().unwrap())
                        .map_err(map_err)?;
                    let qp = pd.connect(&rh, &send_cq, &recv_cq).map_err(map_err)?;
                    let r_bytes = (rank as u32).to_le_bytes();
                    send_mr.write_bytes(0, &r_bytes).map_err(map_err)?;
                    qp.post_send(1, &send_mr, 0..4, HYBRID_RDMA_EXCHANGE_TAG)
                        .map_err(map_err)?;
                    let wc = send_cq
                        .poll_blocking(Duration::from_secs(15))
                        .map_err(map_err)?;
                    check_wc(wc, "hybrid rdma handshake send")?;
                    edges[peer] = Some(RdmaEdge {
                        qp,
                        send_cq,
                        recv_cq,
                    });
                }
            }

            let lower_rdma = rdma_peers.iter().filter(|&&p| p < rank).count();
            for _ in 0..lower_rdma {
                let send_cq = ctx.create_cq().map_err(map_err)?;
                let recv_cq = ctx.create_cq().map_err(map_err)?;
                let qp = listener
                    .accept(&send_cq, &recv_cq, Duration::from_secs(30))
                    .map_err(map_err)?;
                qp.post_recv(1, &recv_mr, 0..4, HYBRID_RDMA_EXCHANGE_TAG)
                    .map_err(map_err)?;
                let wc = recv_cq
                    .poll_blocking(Duration::from_secs(15))
                    .map_err(map_err)?;
                check_wc(wc, "hybrid rdma handshake recv")?;
                let mut r_bytes = [0u8; 4];
                recv_mr.read_bytes(0, &mut r_bytes).map_err(map_err)?;
                let peer_rank = u32::from_le_bytes(r_bytes) as usize;
                edges[peer_rank] = Some(RdmaEdge {
                    qp,
                    send_cq,
                    recv_cq,
                });
            }

            Ok(Some(Self {
                _ctx: ctx,
                _pd: pd,
                send_mr,
                recv_mr,
                edges,
                next_wr_id: AtomicU64::new(10),
                io_lock: Mutex::new(()),
            }))
        }

        pub(super) fn has_edge(&self, peer: usize) -> bool {
            self.edges.get(peer).is_some_and(Option::is_some)
        }

        pub(super) fn send_bytes(&self, dst: usize, tag: u64, data: &[u8]) -> Result<()> {
            let _g = self
                .io_lock
                .lock()
                .map_err(|_| DistError::Protocol("hybrid rdma lock poisoned".into()))?;
            let edge = self.edges[dst].as_ref().expect("checked");
            let cap = self.send_mr.len();
            let mut off = 0usize;
            while off < data.len() {
                let chunk = (data.len() - off).min(cap);
                self.send_mr
                    .write_bytes(0, &data[off..off + chunk])
                    .map_err(map_err)?;
                let wr = self.next_wr_id.fetch_add(1, Ordering::Relaxed);
                edge.qp
                    .post_send(wr, &self.send_mr, 0..chunk, tag)
                    .map_err(map_err)?;
                let wc = edge
                    .send_cq
                    .poll_blocking(Duration::from_secs(60))
                    .map_err(map_err)?;
                check_wc(wc, "hybrid rdma send")?;
                off += chunk;
            }
            Ok(())
        }

        pub(super) fn recv_bytes(&self, src: usize, tag: u64, buf: &mut [u8]) -> Result<()> {
            let _g = self
                .io_lock
                .lock()
                .map_err(|_| DistError::Protocol("hybrid rdma lock poisoned".into()))?;
            let edge = self.edges[src].as_ref().expect("checked");
            let cap = self.recv_mr.len();
            let mut off = 0usize;
            while off < buf.len() {
                let chunk = (buf.len() - off).min(cap);
                let wr = self.next_wr_id.fetch_add(1, Ordering::Relaxed);
                edge.qp
                    .post_standing_recv(wr, &self.recv_mr, 0..chunk, tag)
                    .map_err(map_err)?;
                let wc = edge
                    .recv_cq
                    .poll_blocking(Duration::from_secs(600))
                    .map_err(map_err)?;
                check_wc(wc, "hybrid rdma recv")?;
                self.recv_mr
                    .read_bytes(0, &mut buf[off..off + chunk])
                    .map_err(map_err)?;
                off += chunk;
            }
            Ok(())
        }
    }
}

/// Hybrid transport automatically routing RDMA-capable node pairs over `usb4-rdma`
/// (on Linux when both peers expose a `usb4-rdma` daemon), upgrading cross-OS USB4/Thunderbolt
/// pairs to multi-stream `usb4-ip`, and falling back to full-mesh `TCP_NODELAY` over LAN.
pub struct HybridComm {
    tcp: TcpComm,
    #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
    rdma: Option<rdma_edges::RdmaMesh>,
    peer_links: Vec<PeerLinkInfo>,
    transport_label: &'static str,
}

impl HybridComm {
    pub fn connect(
        rank: usize,
        world_size: usize,
        usb4_socket: Option<&str>,
        bootstrap_addr: &str,
        wire: WireDType,
        local_cap: Option<NodeCapability>,
    ) -> Result<Self> {
        Self::connect_with_usb4_addr(
            rank,
            world_size,
            usb4_socket,
            None,
            bootstrap_addr,
            wire,
            local_cap,
        )
    }

    pub fn connect_with_usb4_addr(
        rank: usize,
        world_size: usize,
        usb4_socket: Option<&str>,
        explicit_usb4_addr: Option<&str>,
        bootstrap_addr: &str,
        wire: WireDType,
        local_cap: Option<NodeCapability>,
    ) -> Result<Self> {
        #[allow(unused_mut)]
        let mut cap = local_cap.unwrap_or_default();
        #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
        let resolved_sock = usb4_socket
            .map(ToOwned::to_owned)
            .or_else(|| std::env::var("USB4_RDMA_SOCKET").ok())
            .or_else(|| std::env::var("DUBU_USB4_SOCKET").ok())
            .filter(|p| !p.is_empty() && std::path::Path::new(p).exists());
        #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
        if resolved_sock.is_some() {
            cap.has_usb4_rdma = true;
        }
        #[cfg(not(all(target_os = "linux", feature = "usb4-rdma")))]
        let _ = usb4_socket;

        let tcp = TcpComm::connect_with_options(
            rank,
            world_size,
            bootstrap_addr,
            wire,
            Some(cap),
            TcpConnectOptions {
                allow_usb4_upgrade: true,
                require_usb4_ip: false,
                explicit_usb4_addr: explicit_usb4_addr.map(ToOwned::to_owned),
            },
        )?;

        #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
        let rdma = if let Some(ref sock) = resolved_sock {
            rdma_edges::RdmaMesh::connect_edges(&tcp, sock, tcp.peer_capabilities()).unwrap_or(None)
        } else {
            None
        };

        #[allow(unused_mut)]
        let mut peer_links = tcp.peer_links().to_vec();
        #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
        if let Some(ref r) = rdma {
            for link in &mut peer_links {
                if r.has_edge(link.peer_rank) {
                    link.kind = PeerLinkKind::Usb4Rdma;
                    link.stripes = 1;
                    link.link_speed_gbps = link.link_speed_gbps.max(40.0);
                }
            }
        }

        let has_rdma = peer_links.iter().any(|l| l.kind == PeerLinkKind::Usb4Rdma);
        let has_usb4_ip = peer_links.iter().any(|l| l.kind == PeerLinkKind::Usb4Ip);
        let has_tcp = peer_links.iter().any(|l| l.kind == PeerLinkKind::Tcp);
        let transport_label = match (has_rdma, has_usb4_ip, has_tcp) {
            (true, false, false) => "usb4-rdma",
            (true, true, false) => "hybrid-usb4-rdma-ip",
            (true, _, true) => "hybrid-usb4-tcp",
            (false, true, false) => "usb4-ip",
            (false, true, true) => "hybrid-usb4-ip",
            (false, false, _) => "hybrid-tcp",
        };

        Ok(Self {
            tcp,
            #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
            rdma,
            peer_links,
            transport_label,
        })
    }

    pub fn has_rdma_link(&self, peer: usize) -> bool {
        #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
        {
            self.rdma.as_ref().is_some_and(|r| r.has_edge(peer))
        }
        #[cfg(not(all(target_os = "linux", feature = "usb4-rdma")))]
        {
            let _ = peer;
            false
        }
    }
}

impl CommBackend for HybridComm {
    fn rank(&self) -> usize {
        self.tcp.rank()
    }

    fn world_size(&self) -> usize {
        self.tcp.world_size()
    }

    fn transport_name(&self) -> &'static str {
        self.transport_label
    }

    fn wire_dtype(&self) -> WireDType {
        self.tcp.wire_dtype()
    }

    fn peer_capabilities(&self) -> &[NodeCapability] {
        self.tcp.peer_capabilities()
    }

    fn peer_links(&self) -> &[PeerLinkInfo] {
        &self.peer_links
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        self.tcp.all_reduce_sum_f32(data)
    }

    fn all_reduce_argmax(&self, val: f32, idx: u32) -> Result<(f32, u32)> {
        self.tcp.all_reduce_argmax(val, idx)
    }

    fn all_reduce_argmax_batch(
        &self,
        vals: &[f32],
        idxs: &[u32],
        out: &mut [(f32, u32)],
    ) -> Result<()> {
        self.tcp.all_reduce_argmax_batch(vals, idxs, out)
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<()> {
        self.tcp.all_gather_f32(send, recv)
    }

    fn broadcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        self.tcp.broadcast_bytes(root, buf)
    }

    fn broadcast_cmd_vec(&self, root: usize, data: Vec<u8>) -> Result<Vec<u8>> {
        self.tcp.broadcast_cmd_vec(root, data)
    }

    fn send_bytes(&self, dst_rank: usize, tag: u64, data: &[u8]) -> Result<()> {
        #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
        if let Some(ref rdma) = self.rdma
            && rdma.has_edge(dst_rank)
        {
            return rdma.send_bytes(dst_rank, tag, data);
        }
        self.tcp.send_bytes(dst_rank, tag, data)
    }

    fn recv_bytes(&self, src_rank: usize, tag: u64, buf: &mut [u8]) -> Result<()> {
        #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
        if let Some(ref rdma) = self.rdma
            && rdma.has_edge(src_rank)
        {
            return rdma.recv_bytes(src_rank, tag, buf);
        }
        self.tcp.recv_bytes(src_rank, tag, buf)
    }

    fn barrier(&self) -> Result<()> {
        self.tcp.barrier()
    }

    fn exchange_peer_bytes(&self, send: &[u8], recv: &mut [u8]) -> Result<()> {
        self.tcp.exchange_peer_bytes(send, recv)
    }

    fn exchange_peer_bytes_in_place_recv(
        &self,
        send: &[u8],
        on_recv: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        self.tcp.exchange_peer_bytes_in_place_recv(send, on_recv)
    }

    fn exchange_all_peers_bf16_sum_in_place(
        &self,
        send_bf16: &[u8],
        on_peer_sum: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        self.tcp
            .exchange_all_peers_bf16_sum_in_place(send_bf16, on_peer_sum)
    }

    fn stats(&self) -> CommStats {
        self.tcp.stats()
    }

    fn reset_stats(&self) {
        self.tcp.reset_stats()
    }
}
