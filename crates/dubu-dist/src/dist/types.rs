use crate::dist::command::{MAX_BROADCAST_BYTES, MAX_CMD_FRAME_BYTES, decode_cmd_frame_len};
use crate::dist::hetero::{HeteroPolicy, NodeCapability};
use crate::dist::net::PeerLinkInfo;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DistError {
    #[error("distributed transport I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("distributed protocol error: {0}")]
    Protocol(String),
    #[error("distributed timeout: {0}")]
    Timeout(String),
    #[error("unsupported distributed configuration: {0}")]
    Unsupported(String),
    #[error("invalid argument: {0}")]
    InvalidArg(String),
}

pub type Result<T> = std::result::Result<T, DistError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ParallelMode {
    #[default]
    None,
    TensorParallel,
    PipelineParallel,
    /// Automatically choose TP (homogeneous RDMA) or heterogeneous PP based on cluster specs.
    Auto,
}

impl ParallelMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "single" | "local" => Ok(Self::None),
            "tp" | "tensor" | "tensor-parallel" | "tensor_parallel" => Ok(Self::TensorParallel),
            "pp" | "pipeline" | "pipeline-parallel" | "pipeline_parallel" => {
                Ok(Self::PipelineParallel)
            }
            "auto" => Ok(Self::Auto),
            other => Err(DistError::InvalidArg(format!(
                "unknown dist-mode '{other}' (expected none, tp, pp, or auto)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TransportKind {
    #[default]
    Usb4Rdma,
    /// Windows 11 `microsoft/windows-usb4-rdma` NDv2 (`ndprov.dll`) two-sided RDMA.
    WindowsNd2,
    /// Cross-OS USB4 transport: prefers `usb4-rdma` on Linux (or `windows-nd2` on Windows)
    /// when configured/detected, else `usb4-ip` (Windows USB4NET / macOS Thunderbolt Bridge / Linux thunderbolt-net).
    Usb4,
    /// Direct USB4 / Thunderbolt IP transport (Windows USB4NET, macOS Thunderbolt Bridge, Linux).
    Usb4Ip,
    Tcp,
    InProcess,
    /// Automatically bridge Linux `usb4-rdma` / Windows NDv2 links with USB4-IP / TCP across heterogeneous nodes.
    Auto,
}

impl TransportKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" | "hybrid" => Ok(Self::Auto),
            "usb4" => Ok(Self::Usb4),
            "nd2" | "windows-nd2" | "usb4-nd2" | "networkdirect" => Ok(Self::WindowsNd2),
            "usb4-ip" | "usb4net" | "thunderbolt" | "tb-ip" => Ok(Self::Usb4Ip),
            "usb4-rdma" | "rdma" => Ok(Self::Usb4Rdma),
            "tcp" | "eth" | "ethernet" => Ok(Self::Tcp),
            "inproc" | "in-process" => Ok(Self::InProcess),
            other => Err(DistError::InvalidArg(format!(
                "unknown transport '{other}' (expected auto, usb4, nd2, usb4-ip, usb4-rdma, tcp, or inproc)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::WindowsNd2 => "windows-nd2",
            Self::Usb4 => "usb4",
            Self::Usb4Ip => "usb4-ip",
            Self::Usb4Rdma => "usb4-rdma",
            Self::Tcp => "tcp",
            Self::InProcess => "in-process",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum WireDType {
    F32,
    #[default]
    Bf16,
}

impl WireDType {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "bf16" => Ok(Self::Bf16),
            other => Err(DistError::InvalidArg(format!(
                "unknown wire-dtype '{other}' (expected f32 or bf16)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistConfig {
    pub mode: ParallelMode,
    pub transport: TransportKind,
    pub wire_dtype: WireDType,
    pub rank: usize,
    pub world_size: usize,
    pub bootstrap_addr: String,
    pub usb4_socket: Option<String>,
    #[serde(default)]
    pub usb4_addr: Option<String>,
    pub layer_split: Option<Vec<usize>>,
    #[serde(default)]
    pub hetero_policy: HeteroPolicy,
}

impl Default for DistConfig {
    fn default() -> Self {
        Self {
            mode: ParallelMode::None,
            transport: TransportKind::Usb4Rdma,
            wire_dtype: WireDType::Bf16,
            rank: 0,
            world_size: 1,
            bootstrap_addr: "127.0.0.1:42100".to_owned(),
            usb4_socket: None,
            usb4_addr: None,
            layer_split: None,
            hetero_policy: HeteroPolicy::Balanced,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CommStats {
    pub ops: u64,
    pub allreduce_calls: u64,
    pub tx_bytes: u64,
    pub rx_bytes: u64,
    pub total_comm_us: u64,
}

#[derive(Debug, Default)]
pub struct AtomicCommStats {
    pub ops: AtomicU64,
    pub allreduce_calls: AtomicU64,
    pub tx_bytes: AtomicU64,
    pub rx_bytes: AtomicU64,
    pub total_comm_us: AtomicU64,
}

impl AtomicCommStats {
    pub fn record(&self, is_allreduce: bool, tx: u64, rx: u64, elapsed_us: u64) {
        self.ops.fetch_add(1, Ordering::Relaxed);
        if is_allreduce {
            self.allreduce_calls.fetch_add(1, Ordering::Relaxed);
        }
        self.tx_bytes.fetch_add(tx, Ordering::Relaxed);
        self.rx_bytes.fetch_add(rx, Ordering::Relaxed);
        self.total_comm_us.fetch_add(elapsed_us, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> CommStats {
        CommStats {
            ops: self.ops.load(Ordering::Relaxed),
            allreduce_calls: self.allreduce_calls.load(Ordering::Relaxed),
            tx_bytes: self.tx_bytes.load(Ordering::Relaxed),
            rx_bytes: self.rx_bytes.load(Ordering::Relaxed),
            total_comm_us: self.total_comm_us.load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        self.ops.store(0, Ordering::Relaxed);
        self.allreduce_calls.store(0, Ordering::Relaxed);
        self.tx_bytes.store(0, Ordering::Relaxed);
        self.rx_bytes.store(0, Ordering::Relaxed);
        self.total_comm_us.store(0, Ordering::Relaxed);
    }
}

/// Collective and point-to-point communication backend for distributed UMA inference.
pub trait CommBackend: Send + Sync {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    fn transport_name(&self) -> &'static str;
    fn wire_dtype(&self) -> WireDType;
    fn peer_capabilities(&self) -> &[NodeCapability] {
        &[]
    }
    fn peer_links(&self) -> &[PeerLinkInfo] {
        &[]
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()>;
    fn all_reduce_argmax(&self, val: f32, idx: u32) -> Result<(f32, u32)>;
    fn all_reduce_argmax_batch(
        &self,
        vals: &[f32],
        idxs: &[u32],
        out: &mut [(f32, u32)],
    ) -> Result<()> {
        if vals.len() != idxs.len() || vals.len() != out.len() {
            return Err(DistError::InvalidArg(
                "all_reduce_argmax_batch slice length mismatch".into(),
            ));
        }
        for i in 0..vals.len() {
            out[i] = self.all_reduce_argmax(vals[i], idxs[i])?;
        }
        Ok(())
    }
    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<()>;
    fn broadcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()>;
    fn send_bytes(&self, dst_rank: usize, tag: u64, data: &[u8]) -> Result<()>;
    fn recv_bytes(&self, src_rank: usize, tag: u64, buf: &mut [u8]) -> Result<()>;
    fn barrier(&self) -> Result<()>;

    /// Full-duplex raw-byte peer exchange (`world_size == 2`) without CPU float conversions.
    fn exchange_peer_bytes(&self, _send: &[u8], _recv: &mut [u8]) -> Result<()> {
        Err(DistError::Unsupported(format!(
            "{} does not implement raw exchange_peer_bytes",
            self.transport_name()
        )))
    }

    /// Full-duplex raw-byte peer exchange (`world_size == 2`) invoking `on_recv` directly
    /// on the received transport slice when supported to avoid an extra host copy.
    fn exchange_peer_bytes_in_place_recv(
        &self,
        send: &[u8],
        on_recv: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        let mut tmp = vec![0u8; send.len()];
        self.exchange_peer_bytes(send, &mut tmp)?;
        on_recv(&tmp);
        Ok(())
    }

    /// Zero-staging full-duplex peer exchange (`world_size == 2`): `fill_send` writes directly
    /// into the registered send MR slice and `on_recv` reads directly from the recv MR slice.
    fn exchange_peer_bytes_direct(
        &self,
        _nbytes: usize,
        _fill_send: &mut dyn FnMut(&mut [u8]) -> Result<()>,
        _on_recv: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        Err(DistError::Unsupported(format!(
            "{} does not implement exchange_peer_bytes_direct",
            self.transport_name()
        )))
    }

    /// Optional raw pointers `(send_ptr, send_len, recv_ptr, recv_len)` to pinned/shared RDMA MRs
    /// for coherent UMA GPU direct pack/unpack.
    fn rdma_mr_ptrs(&self) -> Option<(*mut u8, usize, *const u8, usize)> {
        None
    }

    /// Post full-duplex `RDMA_WRITE_WITH_IMM` for `nbytes` already populated in
    /// `send_mr[0..nbytes]` (`world_size == 2`), wait for send+recv completion, refill
    /// standing imm recvs, and return the byte offset inside `recv_mr` where peer data landed.
    fn exchange_peer_mr_raw(&self, _nbytes: usize) -> Result<usize> {
        Err(DistError::Unsupported(format!(
            "{} does not implement exchange_peer_mr_raw",
            self.transport_name()
        )))
    }

    /// Exchange BF16 partials across all `world_size >= 2` ranks and invoke `on_peer_sum`
    /// with the summed BF16 contributions from all remote peers (`N - 1` peers, excluding self).
    fn exchange_all_peers_bf16_sum_in_place(
        &self,
        send_bf16: &[u8],
        on_peer_sum: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        if self.world_size() == 2 {
            return self.exchange_peer_bytes_in_place_recv(send_bf16, on_peer_sum);
        }
        Err(DistError::Unsupported(format!(
            "{} does not implement multi-peer exchange_all_peers_bf16_sum_in_place",
            self.transport_name()
        )))
    }

    fn stats(&self) -> CommStats;
    fn reset_stats(&self);

    /// Broadcast a variable-length frame from `root` to all peers (`rank == root` supplies `data`).
    fn broadcast_vec(&self, root: usize, data: Vec<u8>) -> Result<Vec<u8>> {
        if self.rank() == root && data.len() > MAX_BROADCAST_BYTES {
            return Err(DistError::Protocol(format!(
                "broadcast payload {} exceeds max {MAX_BROADCAST_BYTES}",
                data.len()
            )));
        }
        let mut len_buf = if self.rank() == root {
            (data.len() as u64).to_le_bytes()
        } else {
            [0u8; 8]
        };
        self.broadcast_bytes(root, &mut len_buf)?;
        let len_u64 = u64::from_le_bytes(len_buf);
        let len = usize::try_from(len_u64).map_err(|_| {
            DistError::Protocol(format!("broadcast frame length {len_u64} overflows usize"))
        })?;
        if len > MAX_BROADCAST_BYTES {
            return Err(DistError::Protocol(format!(
                "broadcast frame length {len} exceeds max {MAX_BROADCAST_BYTES}"
            )));
        }
        let mut out = if self.rank() == root {
            data
        } else {
            vec![0u8; len]
        };
        if len > 0 {
            self.broadcast_bytes(root, &mut out)?;
        }
        Ok(out)
    }

    /// Broadcast or wait indefinitely for a control-plane command frame from `root`.
    /// Idle worker ranks block waiting for the length header without a fixed idle timeout,
    /// while still returning transport disconnect/reset errors immediately.
    fn broadcast_cmd_vec(&self, root: usize, data: Vec<u8>) -> Result<Vec<u8>> {
        if self.rank() == root && data.len() > MAX_CMD_FRAME_BYTES {
            return Err(DistError::Protocol(format!(
                "command frame {} exceeds max {MAX_CMD_FRAME_BYTES}",
                data.len()
            )));
        }
        let mut len_buf = if self.rank() == root {
            (data.len() as u64).to_le_bytes()
        } else {
            [0u8; 8]
        };
        self.broadcast_bytes(root, &mut len_buf)?;
        let len = decode_cmd_frame_len(len_buf)?;
        let mut out = if self.rank() == root {
            data
        } else {
            vec![0u8; len]
        };
        if len > 0 {
            self.broadcast_bytes(root, &mut out)?;
        }
        Ok(out)
    }
}
