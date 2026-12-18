use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use thiserror::Error;

pub mod bootstrap;
pub mod hetero;
pub mod hybrid;
pub mod inproc;
pub mod net;
pub mod tcp;
#[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
pub mod usb4;

pub use hetero::{
    HeteroPolicy, LayerSplitPlan, ModelMemoryEstimate, NodeCapability,
    compute_heterogeneous_layer_split, recommend_parallel_mode,
};
pub use net::{PeerLinkInfo, PeerLinkKind, Usb4Interface, Usb4LinkKind};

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
    /// Cross-OS USB4 transport: prefers `usb4-rdma` on Linux when configured, else `usb4-ip`
    /// (Windows USB4NET / macOS Thunderbolt Bridge / Linux thunderbolt-net).
    Usb4,
    /// Direct USB4 / Thunderbolt IP transport (Windows USB4NET, macOS Thunderbolt Bridge, Linux).
    Usb4Ip,
    Tcp,
    InProcess,
    /// Automatically bridge Linux `usb4-rdma` links with USB4-IP / TCP across heterogeneous OS/HW nodes.
    Auto,
}

impl TransportKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" | "hybrid" => Ok(Self::Auto),
            "usb4" => Ok(Self::Usb4),
            "usb4-ip" | "usb4net" | "thunderbolt" | "tb-ip" => Ok(Self::Usb4Ip),
            "usb4-rdma" | "rdma" => Ok(Self::Usb4Rdma),
            "tcp" | "eth" | "ethernet" => Ok(Self::Tcp),
            "inproc" | "in-process" => Ok(Self::InProcess),
            other => Err(DistError::InvalidArg(format!(
                "unknown transport '{other}' (expected auto, usb4, usb4-ip, usb4-rdma, tcp, or inproc)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "hybrid",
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

const MAX_BROADCAST_BYTES: usize = 256 * 1024 * 1024;
pub(crate) const MAX_CMD_FRAME_BYTES: usize = 64 * 1024 * 1024;

pub(crate) fn decode_cmd_frame_len(len_buf: [u8; 8]) -> Result<usize> {
    let len_u64 = u64::from_le_bytes(len_buf);
    let len = usize::try_from(len_u64).map_err(|_| {
        DistError::Protocol(format!("command frame length {len_u64} overflows usize"))
    })?;
    if len > MAX_CMD_FRAME_BYTES {
        return Err(DistError::Protocol(format!(
            "command frame too large: {len}"
        )));
    }
    Ok(len)
}

#[inline]
pub(crate) fn encode_argmax_pair(val: f32, idx: u32) -> [u8; 8] {
    let mut buf = [0u8; 8];
    buf[0..4].copy_from_slice(&val.to_le_bytes());
    buf[4..8].copy_from_slice(&idx.to_le_bytes());
    buf
}

#[inline]
pub(crate) fn reduce_argmax_pair(bytes: &[u8], best_v: &mut f32, best_i: &mut u32) {
    let pv = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let pi = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if argmax_better(pv, pi, *best_v, *best_i) {
        *best_v = pv;
        *best_i = pi;
    }
}

pub(crate) fn validate_argmax_batch(
    vals: &[f32],
    idxs: &[u32],
    out: &[(f32, u32)],
) -> Result<usize> {
    if vals.len() != idxs.len() || vals.len() != out.len() {
        return Err(DistError::InvalidArg(
            "all_reduce_argmax_batch slice length mismatch".into(),
        ));
    }
    Ok(vals.len())
}

pub(crate) fn pack_argmax_batch(
    vals: &[f32],
    idxs: &[u32],
    out: &mut [(f32, u32)],
    buf: &mut [u8],
) {
    for i in 0..vals.len() {
        buf[i * 8..i * 8 + 8].copy_from_slice(&encode_argmax_pair(vals[i], idxs[i]));
        out[i] = (vals[i], idxs[i]);
    }
}

pub(crate) fn reduce_argmax_batch(bytes: &[u8], out: &mut [(f32, u32)]) {
    for (i, slot) in out.iter_mut().enumerate() {
        reduce_argmax_pair(&bytes[i * 8..i * 8 + 8], &mut slot.0, &mut slot.1);
    }
}

/// Deterministic NaN-safe argmax comparison shared across all collective backends.
#[inline]
pub fn argmax_better(cand_v: f32, cand_i: u32, best_v: f32, best_i: u32) -> bool {
    match (cand_v.is_nan(), best_v.is_nan()) {
        (true, true) => cand_i < best_i,
        (true, false) => false,
        (false, true) => true,
        (false, false) => cand_v > best_v || (cand_v == best_v && cand_i < best_i),
    }
}

/// Control-plane message broadcast by rank 0 to lockstep worker processes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerCommand {
    Forward {
        tokens: Vec<u32>,
        start_pos: usize,
        need_logits: bool,
        need_argmax: bool,
    },
    ProfileDecode {
        token: u32,
        start_pos: usize,
    },
    ProfilePrefill {
        tokens: Vec<u32>,
        start_pos: usize,
    },
    ResetKv,
    Shutdown,
    ForwardVerify {
        tokens: Vec<u32>,
        start_pos: usize,
        k_return: usize,
        need_logits: bool,
    },
    ForwardDraft {
        tokens: Vec<u32>,
        start_pos: usize,
        need_logits: bool,
        need_argmax: bool,
    },
    RollbackKv {
        target_len: usize,
    },
    MatchPrefix {
        hashes: Vec<u64>,
    },
    CommitPrefix {
        tokens: Vec<u32>,
    },
    CopyMtpHidden {
        tok_idx: usize,
    },
    ForwardMtp {
        prev_token: u32,
        mtp_pos: usize,
    },
    ForwardScoped {
        tokens: Vec<u32>,
        layer_indices: Option<Vec<usize>>,
        run_embed: bool,
        run_lm_head: bool,
    },
    CompactKv {
        sink_tokens: usize,
        recent_tokens: usize,
        budget_tokens: usize,
        policy: u8,
    },
    BatchInit {
        n_slots: usize,
    },
    BatchPrefillSlot {
        slot: usize,
        tokens: Vec<u32>,
        start_pos: usize,
        is_last: bool,
        need_argmax: bool,
    },
    BatchDecodeStep {
        active_slots: Vec<usize>,
        tokens: Vec<u32>,
    },
    BatchDecodePpMicro {
        micro0_slots: Vec<usize>,
        micro0_tokens: Vec<u32>,
        micro1_slots: Vec<usize>,
        micro1_tokens: Vec<u32>,
    },
    BatchFree,
    BatchPrefillPpPipeline {
        prompts: Vec<Vec<u32>>,
        need_argmax: bool,
    },
    BatchDecodePpStream {
        micro0_slots: Vec<usize>,
        micro0_tokens: Vec<u32>,
        micro1_slots: Vec<usize>,
        micro1_tokens: Vec<u32>,
        max_steps: usize,
    },
}

#[inline]
fn encode_usize_as_u32_vec(out: &mut Vec<u8>, vals: &[usize]) {
    out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&(v as u32).to_le_bytes());
    }
}

#[inline]
fn encode_u32_vec(out: &mut Vec<u8>, vals: &[u32]) {
    out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn decode_u32_slice(bytes: &[u8], off: &mut usize, what: &str) -> Result<Vec<u32>> {
    if bytes.len() < *off + 4 {
        return Err(DistError::Protocol(format!("truncated {what} count")));
    }
    let cnt = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap()) as usize;
    *off += 4;
    let byte_len = cnt
        .checked_mul(4)
        .ok_or_else(|| DistError::Protocol(format!("{what} length overflow")))?;
    let end = off
        .checked_add(byte_len)
        .ok_or_else(|| DistError::Protocol(format!("{what} offset overflow")))?;
    if bytes.len() < end {
        return Err(DistError::Protocol(format!("{what} slice truncated")));
    }
    let mut out = Vec::with_capacity(cnt);
    for c in bytes[*off..end].as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*c));
    }
    *off = end;
    Ok(out)
}

fn decode_usize_slice(bytes: &[u8], off: &mut usize, what: &str) -> Result<Vec<usize>> {
    let raw = decode_u32_slice(bytes, off, what)?;
    Ok(raw.into_iter().map(|v| v as usize).collect())
}

impl WorkerCommand {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        match self {
            Self::Forward {
                tokens,
                start_pos,
                need_logits,
                need_argmax,
            } => {
                out.push(1);
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.push(u8::from(*need_logits));
                out.push(u8::from(*need_argmax));
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            Self::ProfileDecode { token, start_pos } => {
                out.push(2);
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.extend_from_slice(&token.to_le_bytes());
            }
            Self::ProfilePrefill { tokens, start_pos } => {
                out.push(3);
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            Self::ResetKv => out.push(4),
            Self::Shutdown => out.push(5),
            Self::ForwardVerify {
                tokens,
                start_pos,
                k_return,
                need_logits,
            } => {
                out.push(6);
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.extend_from_slice(&(*k_return as u32).to_le_bytes());
                out.push(u8::from(*need_logits));
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            Self::ForwardDraft {
                tokens,
                start_pos,
                need_logits,
                need_argmax,
            } => {
                out.push(7);
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.push(u8::from(*need_logits));
                out.push(u8::from(*need_argmax));
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            Self::RollbackKv { target_len } => {
                out.push(8);
                out.extend_from_slice(&(*target_len as u64).to_le_bytes());
            }
            Self::MatchPrefix { hashes } => {
                out.push(9);
                out.extend_from_slice(&(hashes.len() as u32).to_le_bytes());
                for &h in hashes {
                    out.extend_from_slice(&h.to_le_bytes());
                }
            }
            Self::CommitPrefix { tokens } => {
                out.push(10);
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            Self::CopyMtpHidden { tok_idx } => {
                out.push(11);
                out.extend_from_slice(&(*tok_idx as u64).to_le_bytes());
            }
            Self::ForwardMtp {
                prev_token,
                mtp_pos,
            } => {
                out.push(12);
                out.extend_from_slice(&prev_token.to_le_bytes());
                out.extend_from_slice(&(*mtp_pos as u64).to_le_bytes());
            }
            Self::ForwardScoped {
                tokens,
                layer_indices,
                run_embed,
                run_lm_head,
            } => {
                out.push(13);
                out.push(u8::from(*run_embed));
                out.push(u8::from(*run_lm_head));
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
                match layer_indices {
                    None => out.extend_from_slice(&u32::MAX.to_le_bytes()),
                    Some(layers) => {
                        out.extend_from_slice(&(layers.len() as u32).to_le_bytes());
                        for &l in layers {
                            out.extend_from_slice(&(l as u32).to_le_bytes());
                        }
                    }
                }
            }
            Self::CompactKv {
                sink_tokens,
                recent_tokens,
                budget_tokens,
                policy,
            } => {
                out.push(14);
                out.push(*policy);
                out.extend_from_slice(&(*sink_tokens as u64).to_le_bytes());
                out.extend_from_slice(&(*recent_tokens as u64).to_le_bytes());
                out.extend_from_slice(&(*budget_tokens as u64).to_le_bytes());
            }
            Self::BatchInit { n_slots } => {
                out.push(15);
                out.extend_from_slice(&(*n_slots as u32).to_le_bytes());
            }
            Self::BatchPrefillSlot {
                slot,
                tokens,
                start_pos,
                is_last,
                need_argmax,
            } => {
                out.push(16);
                out.extend_from_slice(&(*slot as u32).to_le_bytes());
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.push(u8::from(*is_last));
                out.push(u8::from(*need_argmax));
                encode_u32_vec(&mut out, tokens);
            }
            Self::BatchDecodeStep {
                active_slots,
                tokens,
            } => {
                out.push(17);
                encode_usize_as_u32_vec(&mut out, active_slots);
                encode_u32_vec(&mut out, tokens);
            }
            Self::BatchDecodePpMicro {
                micro0_slots,
                micro0_tokens,
                micro1_slots,
                micro1_tokens,
            } => {
                out.push(18);
                encode_usize_as_u32_vec(&mut out, micro0_slots);
                encode_u32_vec(&mut out, micro0_tokens);
                encode_usize_as_u32_vec(&mut out, micro1_slots);
                encode_u32_vec(&mut out, micro1_tokens);
            }
            Self::BatchFree => out.push(19),
            Self::BatchPrefillPpPipeline {
                prompts,
                need_argmax,
            } => {
                out.push(20);
                out.push(u8::from(*need_argmax));
                out.extend_from_slice(&(prompts.len() as u32).to_le_bytes());
                for p in prompts {
                    encode_u32_vec(&mut out, p);
                }
            }
            Self::BatchDecodePpStream {
                micro0_slots,
                micro0_tokens,
                micro1_slots,
                micro1_tokens,
                max_steps,
            } => {
                out.push(21);
                out.extend_from_slice(&(*max_steps as u32).to_le_bytes());
                encode_usize_as_u32_vec(&mut out, micro0_slots);
                encode_u32_vec(&mut out, micro0_tokens);
                encode_usize_as_u32_vec(&mut out, micro1_slots);
                encode_u32_vec(&mut out, micro1_tokens);
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let Some(&tag) = bytes.first() else {
            return Err(DistError::Protocol("empty worker command".into()));
        };
        match tag {
            1 | 7 => {
                if bytes.len() < 15 {
                    return Err(DistError::Protocol("truncated Forward command".into()));
                }
                let start_pos = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                let need_logits = bytes[9] != 0;
                let need_argmax = bytes[10] != 0;
                let n_tok = u32::from_le_bytes(bytes[11..15].try_into().unwrap()) as usize;
                if bytes.len() != 15 + n_tok * 4 {
                    return Err(DistError::Protocol("Forward token length mismatch".into()));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[15..].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                if tag == 1 {
                    Ok(Self::Forward {
                        tokens,
                        start_pos,
                        need_logits,
                        need_argmax,
                    })
                } else {
                    Ok(Self::ForwardDraft {
                        tokens,
                        start_pos,
                        need_logits,
                        need_argmax,
                    })
                }
            }
            2 => {
                if bytes.len() != 13 {
                    return Err(DistError::Protocol("invalid ProfileDecode command".into()));
                }
                let start_pos = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                let token = u32::from_le_bytes(bytes[9..13].try_into().unwrap());
                Ok(Self::ProfileDecode { token, start_pos })
            }
            3 => {
                if bytes.len() < 13 {
                    return Err(DistError::Protocol(
                        "truncated ProfilePrefill command".into(),
                    ));
                }
                let start_pos = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                let n_tok = u32::from_le_bytes(bytes[9..13].try_into().unwrap()) as usize;
                let expected = n_tok
                    .checked_mul(4)
                    .and_then(|v| 13usize.checked_add(v))
                    .ok_or_else(|| DistError::Protocol("ProfilePrefill length overflow".into()))?;
                if bytes.len() != expected {
                    return Err(DistError::Protocol(
                        "ProfilePrefill token length mismatch".into(),
                    ));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[13..].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                Ok(Self::ProfilePrefill { tokens, start_pos })
            }
            4 => {
                if bytes.len() != 1 {
                    return Err(DistError::Protocol("invalid ResetKv command".into()));
                }
                Ok(Self::ResetKv)
            }
            5 => {
                if bytes.len() != 1 {
                    return Err(DistError::Protocol("invalid Shutdown command".into()));
                }
                Ok(Self::Shutdown)
            }
            6 => {
                if bytes.len() < 18 {
                    return Err(DistError::Protocol(
                        "truncated ForwardVerify command".into(),
                    ));
                }
                let start_pos = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                let k_return = u32::from_le_bytes(bytes[9..13].try_into().unwrap()) as usize;
                let need_logits = bytes[13] != 0;
                let n_tok = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
                let expected = n_tok
                    .checked_mul(4)
                    .and_then(|v| 18usize.checked_add(v))
                    .ok_or_else(|| DistError::Protocol("ForwardVerify length overflow".into()))?;
                if bytes.len() != expected {
                    return Err(DistError::Protocol(
                        "ForwardVerify token length mismatch".into(),
                    ));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[18..].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                Ok(Self::ForwardVerify {
                    tokens,
                    start_pos,
                    k_return,
                    need_logits,
                })
            }
            8 => {
                if bytes.len() != 9 {
                    return Err(DistError::Protocol("invalid RollbackKv command".into()));
                }
                let target_len = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                Ok(Self::RollbackKv { target_len })
            }
            9 => {
                if bytes.len() < 5 {
                    return Err(DistError::Protocol("truncated MatchPrefix command".into()));
                }
                let n_hashes = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                let expected = n_hashes
                    .checked_mul(8)
                    .and_then(|v| 5usize.checked_add(v))
                    .ok_or_else(|| DistError::Protocol("MatchPrefix length overflow".into()))?;
                if bytes.len() != expected {
                    return Err(DistError::Protocol(
                        "MatchPrefix hash length mismatch".into(),
                    ));
                }
                let mut hashes = Vec::with_capacity(n_hashes);
                for c in bytes[5..].as_chunks::<8>().0 {
                    hashes.push(u64::from_le_bytes(*c));
                }
                Ok(Self::MatchPrefix { hashes })
            }
            10 => {
                if bytes.len() < 5 {
                    return Err(DistError::Protocol("truncated CommitPrefix command".into()));
                }
                let n_tok = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                let expected = n_tok
                    .checked_mul(4)
                    .and_then(|v| 5usize.checked_add(v))
                    .ok_or_else(|| DistError::Protocol("CommitPrefix length overflow".into()))?;
                if bytes.len() != expected {
                    return Err(DistError::Protocol(
                        "CommitPrefix token length mismatch".into(),
                    ));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[5..].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                Ok(Self::CommitPrefix { tokens })
            }
            11 => {
                if bytes.len() != 9 {
                    return Err(DistError::Protocol("invalid CopyMtpHidden command".into()));
                }
                let tok_idx = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                Ok(Self::CopyMtpHidden { tok_idx })
            }
            12 => {
                if bytes.len() != 13 {
                    return Err(DistError::Protocol("invalid ForwardMtp command".into()));
                }
                let prev_token = u32::from_le_bytes(bytes[1..5].try_into().unwrap());
                let mtp_pos = u64::from_le_bytes(bytes[5..13].try_into().unwrap()) as usize;
                Ok(Self::ForwardMtp {
                    prev_token,
                    mtp_pos,
                })
            }
            13 => {
                if bytes.len() < 11 {
                    return Err(DistError::Protocol(
                        "truncated ForwardScoped command".into(),
                    ));
                }
                let run_embed = bytes[1] != 0;
                let run_lm_head = bytes[2] != 0;
                let n_tok = u32::from_le_bytes(bytes[3..7].try_into().unwrap()) as usize;
                let layer_hdr_off = 7 + n_tok * 4;
                if bytes.len() < layer_hdr_off + 4 {
                    return Err(DistError::Protocol(
                        "ForwardScoped token length mismatch".into(),
                    ));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[7..layer_hdr_off].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                let layer_cnt =
                    u32::from_le_bytes(bytes[layer_hdr_off..layer_hdr_off + 4].try_into().unwrap());
                let rest = &bytes[layer_hdr_off + 4..];
                let layer_indices = if layer_cnt == u32::MAX {
                    if !rest.is_empty() {
                        return Err(DistError::Protocol(
                            "ForwardScoped trailing bytes mismatch".into(),
                        ));
                    }
                    None
                } else {
                    let cnt = layer_cnt as usize;
                    if rest.len() != cnt * 4 {
                        return Err(DistError::Protocol(
                            "ForwardScoped layer list mismatch".into(),
                        ));
                    }
                    let mut layers = Vec::with_capacity(cnt);
                    for c in rest.as_chunks::<4>().0 {
                        layers.push(u32::from_le_bytes(*c) as usize);
                    }
                    Some(layers)
                };
                Ok(Self::ForwardScoped {
                    tokens,
                    layer_indices,
                    run_embed,
                    run_lm_head,
                })
            }
            14 => {
                if bytes.len() != 26 {
                    return Err(DistError::Protocol("invalid CompactKv command".into()));
                }
                let policy = bytes[1];
                let sink_tokens = u64::from_le_bytes(bytes[2..10].try_into().unwrap()) as usize;
                let recent_tokens = u64::from_le_bytes(bytes[10..18].try_into().unwrap()) as usize;
                let budget_tokens = u64::from_le_bytes(bytes[18..26].try_into().unwrap()) as usize;
                Ok(Self::CompactKv {
                    sink_tokens,
                    recent_tokens,
                    budget_tokens,
                    policy,
                })
            }
            15 => {
                if bytes.len() != 5 {
                    return Err(DistError::Protocol("invalid BatchInit command".into()));
                }
                let n_slots = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                Ok(Self::BatchInit { n_slots })
            }
            16 => {
                if bytes.len() < 19 {
                    return Err(DistError::Protocol(
                        "truncated BatchPrefillSlot command".into(),
                    ));
                }
                let slot = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                let start_pos = u64::from_le_bytes(bytes[5..13].try_into().unwrap()) as usize;
                let is_last = bytes[13] != 0;
                let need_argmax = bytes[14] != 0;
                let mut off = 15usize;
                let tokens = decode_u32_slice(bytes, &mut off, "BatchPrefillSlot tokens")?;
                if off != bytes.len() {
                    return Err(DistError::Protocol(
                        "BatchPrefillSlot trailing bytes".into(),
                    ));
                }
                Ok(Self::BatchPrefillSlot {
                    slot,
                    tokens,
                    start_pos,
                    is_last,
                    need_argmax,
                })
            }
            17 => {
                let mut off = 1usize;
                let active_slots = decode_usize_slice(bytes, &mut off, "BatchDecodeStep slots")?;
                let tokens = decode_u32_slice(bytes, &mut off, "BatchDecodeStep tokens")?;
                if off != bytes.len() {
                    return Err(DistError::Protocol("BatchDecodeStep trailing bytes".into()));
                }
                Ok(Self::BatchDecodeStep {
                    active_slots,
                    tokens,
                })
            }
            18 => {
                let mut off = 1usize;
                let micro0_slots =
                    decode_usize_slice(bytes, &mut off, "BatchDecodePpMicro m0_slots")?;
                let micro0_tokens =
                    decode_u32_slice(bytes, &mut off, "BatchDecodePpMicro m0_toks")?;
                let micro1_slots =
                    decode_usize_slice(bytes, &mut off, "BatchDecodePpMicro m1_slots")?;
                let micro1_tokens =
                    decode_u32_slice(bytes, &mut off, "BatchDecodePpMicro m1_toks")?;
                if off != bytes.len() {
                    return Err(DistError::Protocol(
                        "BatchDecodePpMicro trailing bytes".into(),
                    ));
                }
                Ok(Self::BatchDecodePpMicro {
                    micro0_slots,
                    micro0_tokens,
                    micro1_slots,
                    micro1_tokens,
                })
            }
            19 => {
                if bytes.len() != 1 {
                    return Err(DistError::Protocol("invalid BatchFree command".into()));
                }
                Ok(Self::BatchFree)
            }
            20 => {
                if bytes.len() < 6 {
                    return Err(DistError::Protocol(
                        "truncated BatchPrefillPpPipeline command".into(),
                    ));
                }
                let need_argmax = bytes[1] != 0;
                let n_prompts = u32::from_le_bytes(bytes[2..6].try_into().unwrap()) as usize;
                let mut off = 6usize;
                let mut prompts = Vec::with_capacity(n_prompts.min(1024));
                for _ in 0..n_prompts {
                    prompts.push(decode_u32_slice(
                        bytes,
                        &mut off,
                        "BatchPrefillPpPipeline prompt",
                    )?);
                }
                if off != bytes.len() {
                    return Err(DistError::Protocol(
                        "BatchPrefillPpPipeline trailing bytes".into(),
                    ));
                }
                Ok(Self::BatchPrefillPpPipeline {
                    prompts,
                    need_argmax,
                })
            }
            21 => {
                if bytes.len() < 5 {
                    return Err(DistError::Protocol(
                        "truncated BatchDecodePpStream command".into(),
                    ));
                }
                let max_steps = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                let mut off = 5usize;
                let micro0_slots =
                    decode_usize_slice(bytes, &mut off, "BatchDecodePpStream m0_slots")?;
                let micro0_tokens =
                    decode_u32_slice(bytes, &mut off, "BatchDecodePpStream m0_toks")?;
                let micro1_slots =
                    decode_usize_slice(bytes, &mut off, "BatchDecodePpStream m1_slots")?;
                let micro1_tokens =
                    decode_u32_slice(bytes, &mut off, "BatchDecodePpStream m1_toks")?;
                if micro0_slots.len() != micro0_tokens.len()
                    || micro1_slots.len() != micro1_tokens.len()
                {
                    return Err(DistError::Protocol(
                        "BatchDecodePpStream slot/token length mismatch".into(),
                    ));
                }
                if off != bytes.len() {
                    return Err(DistError::Protocol(
                        "BatchDecodePpStream trailing bytes".into(),
                    ));
                }
                Ok(Self::BatchDecodePpStream {
                    micro0_slots,
                    micro0_tokens,
                    micro1_slots,
                    micro1_tokens,
                    max_steps,
                })
            }
            other => Err(DistError::Protocol(format!(
                "unknown worker command tag {other}"
            ))),
        }
    }
}

/// Compute `(half_cap, slot_cap)` non-overlapping ping-pong RDMA receive layout for `world_size` ranks.
#[inline]
pub fn peer_slot_layout(
    recv_mr_len: usize,
    peer_mr_len: usize,
    world_size: usize,
) -> (usize, usize) {
    let half_cap = recv_mr_len.min(peer_mr_len) / 2;
    let slot_cap = if world_size <= 2 {
        half_cap
    } else {
        (half_cap / world_size.max(1)) & !1usize
    };
    (half_cap, slot_cap)
}

/// Non-overlapping receive-buffer byte offset for `(rank_idx, slot ∈ {0, 1})`.
#[inline]
pub fn peer_slot_offset(rank_idx: usize, slot: usize, slot_cap: usize) -> usize {
    (rank_idx * 2 + (slot & 1)) * slot_cap
}

#[inline]
pub(crate) fn f32_to_bf16_bits_fast(v: f32) -> u16 {
    let bits = v.to_bits();
    // Preserve NaN payload with quiet bit forced; match IEEE-754 RNE for finite/inf/subnormal values.
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        ((bits >> 16) as u16) | 0x0040
    } else {
        let rounding_bias = 0x7FFFu32.wrapping_add((bits >> 16) & 1);
        (bits.wrapping_add(rounding_bias) >> 16) as u16
    }
}

#[inline]
pub(crate) fn bf16_bits_to_f32_fast(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Sum zero or more peer BF16 byte slices in F32 precision and pack the result into `out` as BF16.
pub fn sum_bf16_slices_to_bf16(slices: &[&[u8]], out: &mut [u8]) {
    if out.is_empty() || slices.is_empty() {
        out.fill(0);
        return;
    }
    if slices.len() == 1 {
        let copy_len = out.len().min(slices[0].len());
        out[..copy_len].copy_from_slice(&slices[0][..copy_len]);
        return;
    }
    if slices.len() == 2 {
        let n_bytes = out.len().min(slices[0].len()).min(slices[1].len());
        for ((dst, a), b) in out[..n_bytes]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(slices[0][..n_bytes].as_chunks::<2>().0.iter())
            .zip(slices[1][..n_bytes].as_chunks::<2>().0.iter())
        {
            let va = bf16_bits_to_f32_fast(u16::from_le_bytes(*a));
            let vb = bf16_bits_to_f32_fast(u16::from_le_bytes(*b));
            *dst = f32_to_bf16_bits_fast(va + vb).to_le_bytes();
        }
        return;
    }
    let n_elems = out.len() / 2;
    let mut acc = vec![0.0f32; n_elems];
    for s in slices {
        debug_assert_eq!(s.len(), n_elems * 2);
        for (c, a) in s.as_chunks::<2>().0.iter().zip(acc.iter_mut()) {
            *a += bf16_bits_to_f32_fast(u16::from_le_bytes(*c));
        }
    }
    for (c, &v) in out.as_chunks_mut::<2>().0.iter_mut().zip(acc.iter()) {
        *c = f32_to_bf16_bits_fast(v).to_le_bytes();
    }
}

/// Encode `[f32]` into wire bytes (`F32` or `BF16` little-endian) and simultaneously write
/// wire-rounded `[f32]` into `rounded_dst` in a single pass.
#[inline]
pub fn pack_and_round_wire_floats(
    src: &[f32],
    wire: WireDType,
    wire_dst: &mut [u8],
    rounded_dst: &mut [f32],
) {
    debug_assert_eq!(src.len(), rounded_dst.len());
    match wire {
        WireDType::F32 => {
            debug_assert_eq!(wire_dst.len(), src.len() * 4);
            for ((c, &v), r) in wire_dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.iter())
                .zip(rounded_dst.iter_mut())
            {
                *c = v.to_le_bytes();
                *r = v;
            }
        }
        WireDType::Bf16 => {
            debug_assert_eq!(wire_dst.len(), src.len() * 2);
            for ((c, &v), r) in wire_dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.iter())
                .zip(rounded_dst.iter_mut())
            {
                let b = f32_to_bf16_bits_fast(v);
                *c = b.to_le_bytes();
                *r = bf16_bits_to_f32_fast(b);
            }
        }
    }
}

/// Encode `[f32]` into wire bytes (`F32` or `BF16` little-endian).
#[inline]
pub fn pack_wire_floats(src: &[f32], wire: WireDType, dst: &mut [u8]) {
    match wire {
        WireDType::F32 => {
            debug_assert_eq!(dst.len(), src.len() * 4);
            for (c, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.iter()) {
                *c = v.to_le_bytes();
            }
        }
        WireDType::Bf16 => {
            debug_assert_eq!(dst.len(), src.len() * 2);
            for (c, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src.iter()) {
                *c = f32_to_bf16_bits_fast(v).to_le_bytes();
            }
        }
    }
}

/// Add decoded wire bytes into `dst`.
#[inline]
pub fn add_wire_floats(src: &[u8], wire: WireDType, dst: &mut [f32]) {
    match wire {
        WireDType::F32 => {
            debug_assert_eq!(src.len(), dst.len() * 4);
            for (c, out) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                *out += f32::from_le_bytes(*c);
            }
        }
        WireDType::Bf16 => {
            debug_assert_eq!(src.len(), dst.len() * 2);
            for (c, out) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *out += bf16_bits_to_f32_fast(u16::from_le_bytes(*c));
            }
        }
    }
}

/// Decode wire bytes into `dst` (overwrite).
#[inline]
pub fn unpack_wire_floats(src: &[u8], wire: WireDType, dst: &mut [f32]) {
    match wire {
        WireDType::F32 => {
            debug_assert_eq!(src.len(), dst.len() * 4);
            for (c, out) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                *out = f32::from_le_bytes(*c);
            }
        }
        WireDType::Bf16 => {
            debug_assert_eq!(src.len(), dst.len() * 2);
            for (c, out) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *out = bf16_bits_to_f32_fast(u16::from_le_bytes(*c));
            }
        }
    }
}

#[inline]
pub const fn wire_elem_bytes(wire: WireDType) -> usize {
    match wire {
        WireDType::F32 => 4,
        WireDType::Bf16 => 2,
    }
}

/// Pack `data` (`f32`) according to `comm.wire_dtype()` and send point-to-point to `dst_rank`.
pub fn send_activations_f32(
    comm: &dyn CommBackend,
    dst_rank: usize,
    tag: u64,
    data: &[f32],
) -> Result<()> {
    let wire = comm.wire_dtype();
    let mut packed = vec![0u8; data.len() * wire_elem_bytes(wire)];
    pack_wire_floats(data, wire, &mut packed);
    comm.send_bytes(dst_rank, tag, &packed)
}

/// Receive `n_elems` floats over `comm.wire_dtype()` point-to-point from `src_rank` and unpack to `f32`.
pub fn recv_activations_f32(
    comm: &dyn CommBackend,
    src_rank: usize,
    tag: u64,
    n_elems: usize,
) -> Result<Vec<f32>> {
    let wire = comm.wire_dtype();
    let mut raw = vec![0u8; n_elems * wire_elem_bytes(wire)];
    comm.recv_bytes(src_rank, tag, &mut raw)?;
    let mut out = vec![0.0f32; n_elems];
    unpack_wire_floats(&raw, wire, &mut out);
    Ok(out)
}

/// Initialize a `CommBackend` from a `DistConfig`.
pub fn init_comm(cfg: &DistConfig) -> Result<Option<Arc<dyn CommBackend>>> {
    init_comm_with_capability(cfg, None)
}

/// Initialize a `CommBackend` from a `DistConfig`, advertising `local_cap` to all cluster ranks.
pub fn init_comm_with_capability(
    cfg: &DistConfig,
    local_cap: Option<NodeCapability>,
) -> Result<Option<Arc<dyn CommBackend>>> {
    if cfg.world_size <= 1 || cfg.mode == ParallelMode::None {
        return Ok(None);
    }
    if cfg.rank >= cfg.world_size {
        return Err(DistError::InvalidArg(format!(
            "rank {} must be < world_size {}",
            cfg.rank, cfg.world_size
        )));
    }
    match cfg.transport {
        TransportKind::Auto => {
            let comm = hybrid::HybridComm::connect_with_usb4_addr(
                cfg.rank,
                cfg.world_size,
                cfg.usb4_socket.as_deref(),
                cfg.usb4_addr.as_deref(),
                &cfg.bootstrap_addr,
                cfg.wire_dtype,
                local_cap,
            )?;
            Ok(Some(Arc::new(comm)))
        }
        TransportKind::Tcp => {
            let comm = tcp::TcpComm::connect_with_options(
                cfg.rank,
                cfg.world_size,
                &cfg.bootstrap_addr,
                cfg.wire_dtype,
                local_cap,
                tcp::TcpConnectOptions {
                    allow_usb4_upgrade: false,
                    require_usb4_ip: false,
                    explicit_usb4_addr: None,
                },
            )?;
            Ok(Some(Arc::new(comm)))
        }
        TransportKind::Usb4Ip => {
            let comm = tcp::TcpComm::connect_with_options(
                cfg.rank,
                cfg.world_size,
                &cfg.bootstrap_addr,
                cfg.wire_dtype,
                local_cap,
                tcp::TcpConnectOptions {
                    allow_usb4_upgrade: true,
                    require_usb4_ip: true,
                    explicit_usb4_addr: cfg.usb4_addr.clone(),
                },
            )?;
            Ok(Some(Arc::new(comm)))
        }
        TransportKind::Usb4 => {
            #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
            {
                let sock = cfg
                    .usb4_socket
                    .clone()
                    .or_else(|| std::env::var("USB4_RDMA_SOCKET").ok())
                    .or_else(|| std::env::var("DUBU_USB4_SOCKET").ok())
                    .filter(|p| !p.is_empty() && std::path::Path::new(p).exists());
                if let Some(sock) = sock {
                    let comm = usb4::Usb4Comm::connect_with_capability(
                        cfg.rank,
                        cfg.world_size,
                        &sock,
                        &cfg.bootstrap_addr,
                        cfg.wire_dtype,
                        local_cap,
                    )?;
                    return Ok(Some(Arc::new(comm)));
                }
            }
            let comm = tcp::TcpComm::connect_with_options(
                cfg.rank,
                cfg.world_size,
                &cfg.bootstrap_addr,
                cfg.wire_dtype,
                local_cap,
                tcp::TcpConnectOptions {
                    allow_usb4_upgrade: true,
                    require_usb4_ip: true,
                    explicit_usb4_addr: cfg.usb4_addr.clone(),
                },
            )?;
            Ok(Some(Arc::new(comm)))
        }
        TransportKind::Usb4Rdma => {
            #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
            {
                let sock = cfg
                    .usb4_socket
                    .clone()
                    .or_else(|| std::env::var("USB4_RDMA_SOCKET").ok())
                    .ok_or_else(|| {
                        DistError::InvalidArg(
                            "usb4-rdma transport requires --usb4-socket or USB4_RDMA_SOCKET".into(),
                        )
                    })?;
                let comm = usb4::Usb4Comm::connect_with_capability(
                    cfg.rank,
                    cfg.world_size,
                    &sock,
                    &cfg.bootstrap_addr,
                    cfg.wire_dtype,
                    local_cap,
                )?;
                Ok(Some(Arc::new(comm)))
            }
            #[cfg(not(all(target_os = "linux", feature = "usb4-rdma")))]
            {
                Err(DistError::Unsupported(
                    "usb4-rdma transport requires Linux build with --features usb4-rdma (use --transport usb4 or --transport usb4-ip on Windows/macOS)".into(),
                ))
            }
        }
        TransportKind::InProcess => Err(DistError::Unsupported(
            "InProcess transport must be created with inproc::create_inproc_world".into(),
        )),
    }
}

#[derive(Debug, Clone)]
pub struct RdmaBenchRow {
    pub elems: usize,
    pub wire_bytes: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub bw_gbs: f64,
}

/// Measure collective `all_reduce_sum_f32` latency and bandwidth across payloads.
pub fn bench_allreduce(
    comm: &dyn CommBackend,
    elem_counts: &[usize],
    iters: usize,
) -> Result<Vec<RdmaBenchRow>> {
    let iters = iters.max(1);
    let mut rows = Vec::with_capacity(elem_counts.len());
    let elem_sz = wire_elem_bytes(comm.wire_dtype());
    for &n in elem_counts {
        let mut buf: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        // Warmup
        for _ in 0..5 {
            comm.all_reduce_sum_f32(&mut buf)?;
        }
        comm.barrier()?;
        let mut lats = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            comm.all_reduce_sum_f32(&mut buf)?;
            lats.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        lats.sort_by(f64::total_cmp);
        let p50 = lats[lats.len() / 2];
        let p95 = lats[((lats.len() * 95) / 100).min(lats.len() - 1)];
        let wire_bytes = n * elem_sz;
        let bw_gbs = (wire_bytes as f64) / (p50 * 1e-6) / 1e9;
        rows.push(RdmaBenchRow {
            elems: n,
            wire_bytes,
            p50_us: p50,
            p95_us: p95,
            bw_gbs,
        });
    }
    Ok(rows)
}

#[derive(Debug, Clone)]
pub struct P2pBenchRow {
    pub bytes: usize,
    pub half_rtt_us: f64,
    pub p95_half_rtt_us: f64,
    pub fwd_bw_gbs: f64,
    pub rev_bw_gbs: f64,
}

/// Measure point-to-point activation ping-pong latency (half-RTT) and directional streaming bandwidth
/// between rank 0 and rank 1 (other ranks participate in barriers).
pub fn bench_p2p_activations(
    comm: &dyn CommBackend,
    byte_sizes: &[usize],
    iters: usize,
) -> Result<Vec<P2pBenchRow>> {
    if comm.world_size() < 2 {
        return Err(DistError::InvalidArg(
            "bench_p2p_activations requires world_size >= 2".into(),
        ));
    }
    const P2P_BENCH_TAG: u64 = 0x5032_5042;
    const P2P_ACK_TAG: u64 = 0x5032_5043;
    let iters = iters.max(1);
    let bw_iters = (iters / 4).clamp(4, 16);
    let rank = comm.rank();
    let mut rows = Vec::with_capacity(byte_sizes.len());

    for &nbytes in byte_sizes {
        let mut lats = Vec::with_capacity(iters);
        let mut fwd_bw_gbs = 0.0f64;
        let mut rev_bw_gbs = 0.0f64;

        if rank == 0 || rank == 1 {
            let send = vec![0x5Au8; nbytes];
            let mut recv = vec![0u8; nbytes];
            let mut ack = [0u8; 1];

            for _ in 0..3 {
                if rank == 0 {
                    comm.send_bytes(1, P2P_BENCH_TAG, &send)?;
                    comm.recv_bytes(1, P2P_BENCH_TAG, &mut recv)?;
                } else {
                    comm.recv_bytes(0, P2P_BENCH_TAG, &mut recv)?;
                    comm.send_bytes(0, P2P_BENCH_TAG, &send)?;
                }
            }
            for _ in 0..iters {
                let t0 = Instant::now();
                if rank == 0 {
                    comm.send_bytes(1, P2P_BENCH_TAG, &send)?;
                    comm.recv_bytes(1, P2P_BENCH_TAG, &mut recv)?;
                } else {
                    comm.recv_bytes(0, P2P_BENCH_TAG, &mut recv)?;
                    comm.send_bytes(0, P2P_BENCH_TAG, &send)?;
                }
                lats.push((t0.elapsed().as_secs_f64() * 1e6) * 0.5);
            }

            // Rank 0 -> Rank 1 sustained unidirectional streaming
            for _ in 0..2 {
                if rank == 0 {
                    comm.send_bytes(1, P2P_BENCH_TAG, &send)?;
                    comm.recv_bytes(1, P2P_ACK_TAG, &mut ack)?;
                } else {
                    comm.recv_bytes(0, P2P_BENCH_TAG, &mut recv)?;
                    comm.send_bytes(0, P2P_ACK_TAG, &[1])?;
                }
            }
            let t_fwd = Instant::now();
            if rank == 0 {
                for _ in 0..bw_iters {
                    comm.send_bytes(1, P2P_BENCH_TAG, &send)?;
                }
                comm.recv_bytes(1, P2P_ACK_TAG, &mut ack)?;
            } else {
                for _ in 0..bw_iters {
                    comm.recv_bytes(0, P2P_BENCH_TAG, &mut recv)?;
                }
                comm.send_bytes(0, P2P_ACK_TAG, &[1])?;
            }
            let fwd_secs = t_fwd.elapsed().as_secs_f64();
            if fwd_secs > 0.0 {
                fwd_bw_gbs = ((nbytes * bw_iters) as f64) / fwd_secs / 1e9;
            }

            // Rank 1 -> Rank 0 sustained unidirectional streaming
            for _ in 0..2 {
                if rank == 1 {
                    comm.send_bytes(0, P2P_BENCH_TAG, &send)?;
                    comm.recv_bytes(0, P2P_ACK_TAG, &mut ack)?;
                } else {
                    comm.recv_bytes(1, P2P_BENCH_TAG, &mut recv)?;
                    comm.send_bytes(1, P2P_ACK_TAG, &[1])?;
                }
            }
            let t_rev = Instant::now();
            if rank == 1 {
                for _ in 0..bw_iters {
                    comm.send_bytes(0, P2P_BENCH_TAG, &send)?;
                }
                comm.recv_bytes(0, P2P_ACK_TAG, &mut ack)?;
            } else {
                for _ in 0..bw_iters {
                    comm.recv_bytes(1, P2P_BENCH_TAG, &mut recv)?;
                }
                comm.send_bytes(1, P2P_ACK_TAG, &[1])?;
            }
            let rev_secs = t_rev.elapsed().as_secs_f64();
            if rev_secs > 0.0 {
                rev_bw_gbs = ((nbytes * bw_iters) as f64) / rev_secs / 1e9;
            }
        }

        comm.barrier()?;
        if rank == 0 {
            lats.sort_by(f64::total_cmp);
            let p50 = lats[lats.len() / 2];
            let p95 = lats[((lats.len() * 95) / 100).min(lats.len() - 1)];
            rows.push(P2pBenchRow {
                bytes: nbytes,
                half_rtt_us: p50,
                p95_half_rtt_us: p95,
                fwd_bw_gbs,
                rev_bw_gbs,
            });
        }
    }
    Ok(rows)
}

#[derive(Debug, Clone)]
pub struct RawExchangeBenchRow {
    pub bytes: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub bidir_bw_gbs: f64,
}

/// Measure full-duplex raw-byte `exchange_all_peers_bf16_sum_in_place` latency and bidirectional
/// wire bandwidth (the exact transport primitive used by GPU Tensor Parallel AllReduce).
pub fn bench_raw_exchange(
    comm: &dyn CommBackend,
    byte_sizes: &[usize],
    iters: usize,
) -> Result<Vec<RawExchangeBenchRow>> {
    let iters = iters.max(1);
    let mut rows = Vec::with_capacity(byte_sizes.len());
    for &nbytes in byte_sizes {
        let send = vec![0x3Cu8; nbytes];
        let mut sink = 0u8;
        for _ in 0..5 {
            comm.exchange_all_peers_bf16_sum_in_place(&send, &mut |rx| {
                if let Some(&b) = rx.first() {
                    sink ^= b;
                }
            })?;
        }
        comm.barrier()?;
        let mut lats = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            comm.exchange_all_peers_bf16_sum_in_place(&send, &mut |rx| {
                if let Some(&b) = rx.first() {
                    sink ^= b;
                }
            })?;
            lats.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        std::hint::black_box(sink);
        lats.sort_by(f64::total_cmp);
        let p50 = lats[lats.len() / 2];
        let p95 = lats[((lats.len() * 95) / 100).min(lats.len() - 1)];
        // Full-duplex bidirectional aggregate bytes moved per exchange (TX + RX).
        let bidir_bw_gbs = ((nbytes * 2) as f64) / (p50 * 1e-6) / 1e9;
        rows.push(RawExchangeBenchRow {
            bytes: nbytes,
            p50_us: p50,
            p95_us: p95,
            bidir_bw_gbs,
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::bf16;

    #[test]
    fn worker_command_roundtrip() {
        let cmds = vec![
            WorkerCommand::Forward {
                tokens: vec![1, 42, 999],
                start_pos: 128,
                need_logits: true,
                need_argmax: false,
            },
            WorkerCommand::ProfileDecode {
                token: 7,
                start_pos: 5,
            },
            WorkerCommand::ProfilePrefill {
                tokens: vec![10, 20, 30, 40],
                start_pos: 0,
            },
            WorkerCommand::ResetKv,
            WorkerCommand::Shutdown,
            WorkerCommand::ForwardVerify {
                tokens: vec![11, 22, 33, 44],
                start_pos: 512,
                k_return: 4,
                need_logits: false,
            },
            WorkerCommand::ForwardDraft {
                tokens: vec![55],
                start_pos: 600,
                need_logits: false,
                need_argmax: true,
            },
            WorkerCommand::RollbackKv { target_len: 598 },
            WorkerCommand::MatchPrefix {
                hashes: vec![0xdead_beef_cafe_babe, 0x0123_4567_89ab_cdef],
            },
            WorkerCommand::CommitPrefix {
                tokens: vec![1, 2, 3],
            },
            WorkerCommand::CopyMtpHidden { tok_idx: 2 },
            WorkerCommand::ForwardMtp {
                prev_token: 42,
                mtp_pos: 17,
            },
            WorkerCommand::ForwardScoped {
                tokens: vec![10, 20],
                layer_indices: Some(vec![0, 1, 5]),
                run_embed: true,
                run_lm_head: false,
            },
            WorkerCommand::ForwardScoped {
                tokens: vec![10],
                layer_indices: None,
                run_embed: false,
                run_lm_head: true,
            },
            WorkerCommand::BatchInit { n_slots: 8 },
            WorkerCommand::BatchPrefillSlot {
                slot: 3,
                tokens: vec![1, 2, 3, 4],
                start_pos: 16,
                is_last: true,
                need_argmax: true,
            },
            WorkerCommand::BatchDecodeStep {
                active_slots: vec![0, 2, 5],
                tokens: vec![100, 200, 300],
            },
            WorkerCommand::BatchDecodePpMicro {
                micro0_slots: vec![0, 1],
                micro0_tokens: vec![11, 22],
                micro1_slots: vec![2, 3],
                micro1_tokens: vec![33, 44],
            },
            WorkerCommand::BatchFree,
            WorkerCommand::BatchPrefillPpPipeline {
                prompts: vec![vec![1, 2, 3], vec![4, 5]],
                need_argmax: true,
            },
            WorkerCommand::BatchDecodePpStream {
                micro0_slots: vec![0, 1],
                micro0_tokens: vec![11, 22],
                micro1_slots: vec![2, 3],
                micro1_tokens: vec![33, 44],
                max_steps: 16,
            },
        ];
        for c in cmds {
            let enc = c.encode();
            let dec = WorkerCommand::decode(&enc).unwrap();
            assert_eq!(dec, c);
        }
    }

    #[test]
    fn usb4_slot_layout_non_overlapping_4_and_8_ranks() {
        let recv_len = 64 * 1024 * 1024;
        for ws in [2usize, 4, 8] {
            let (half_cap, slot_cap) = peer_slot_layout(recv_len, recv_len, ws);
            assert_eq!(half_cap, recv_len / 2);
            assert_eq!(slot_cap % 2, 0);
            if ws >= 3 {
                let mut intervals = Vec::new();
                for r in 0..ws {
                    for slot in 0..2 {
                        let start = peer_slot_offset(r, slot, slot_cap);
                        let end = start + slot_cap;
                        assert!(end <= recv_len);
                        intervals.push((start, end));
                    }
                }
                intervals.sort_unstable();
                for w in intervals.windows(2) {
                    assert!(w[0].1 <= w[1].0, "overlapping slots: {w:?}");
                }
            }
        }
    }

    #[test]
    fn inproc_4node_allreduce_and_bf16_peer_sum() {
        let comms = inproc::create_inproc_world(4, WireDType::Bf16);
        let handles: Vec<_> = comms
            .into_iter()
            .enumerate()
            .map(|(r, c)| {
                std::thread::spawn(move || {
                    let mut v = vec![(r + 1) as f32; 8];
                    c.all_reduce_sum_f32(&mut v).unwrap();
                    assert_eq!(v, vec![10.0f32; 8]);

                    let send_vals = [(r + 1) as f32; 6];
                    let mut send_bf16 = vec![0u8; 12];
                    pack_wire_floats(&send_vals, WireDType::Bf16, &mut send_bf16);
                    let mut got_peer = Vec::new();
                    c.exchange_all_peers_bf16_sum_in_place(&send_bf16, &mut |b| {
                        got_peer.extend_from_slice(b);
                    })
                    .unwrap();
                    let mut peer_floats = vec![0.0f32; 6];
                    unpack_wire_floats(&got_peer, WireDType::Bf16, &mut peer_floats);
                    let expected = (10 - (r + 1)) as f32;
                    assert_eq!(peer_floats, vec![expected; 6]);
                    c.barrier().unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn tcp_4node_allreduce_and_bf16_peer_sum() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let addr = format!("127.0.0.1:{port}");
        let handles: Vec<_> = (0..4usize)
            .map(|r| {
                let addr = addr.clone();
                std::thread::spawn(move || {
                    let c = tcp::TcpComm::connect(r, 4, &addr, WireDType::Bf16).unwrap();
                    let mut v = vec![(r + 1) as f32; 8];
                    c.all_reduce_sum_f32(&mut v).unwrap();
                    assert_eq!(v, vec![10.0f32; 8]);

                    let send_vals = [(r + 1) as f32; 4];
                    let mut send_bf16 = vec![0u8; 8];
                    pack_wire_floats(&send_vals, WireDType::Bf16, &mut send_bf16);
                    let mut got_peer = Vec::new();
                    c.exchange_all_peers_bf16_sum_in_place(&send_bf16, &mut |b| {
                        got_peer.extend_from_slice(b);
                    })
                    .unwrap();
                    let mut peer_floats = vec![0.0f32; 4];
                    unpack_wire_floats(&got_peer, WireDType::Bf16, &mut peer_floats);
                    let expected = (10 - (r + 1)) as f32;
                    assert_eq!(peer_floats, vec![expected; 4]);
                    c.barrier().unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn bootstrap_peer_capability_roundtrip_and_legacy_compat() {
        let cap = NodeCapability {
            node_name: "gorgon-node".into(),
            device_name: "AMD Radeon 8060S (Gorgon Halo)".into(),
            backend: "rocm-hip".into(),
            family: "AmdRdnaUma".into(),
            allocatable_bytes: 180 * (1u64 << 30),
            bandwidth_gbs: 307.2,
            compute_tflops: 64.0,
            has_usb4_rdma: true,
            ..NodeCapability::default()
        };
        let peer = bootstrap::BootstrapPeer {
            rank: 2,
            endpoint_handle: [7u8; 20],
            mr_rkey: 0x1234,
            mr_len: 4096,
            tcp_addr: "192.0.2.20:42101".into(),
            capability: Some(cap.clone()),
        };
        let enc = peer.encode();
        let (dec, used) = bootstrap::BootstrapPeer::decode(&enc).unwrap();
        assert_eq!(used, enc.len());
        assert_eq!(dec.rank, 2);
        assert_eq!(dec.tcp_addr, "192.0.2.20:42101");
        assert_eq!(dec.capability.as_ref(), Some(&cap));

        // Legacy frame without trailing cap_len u32
        let mut legacy = Vec::new();
        legacy.extend_from_slice(&1u32.to_le_bytes());
        legacy.extend_from_slice(&[3u8; 20]);
        legacy.extend_from_slice(&99u64.to_le_bytes());
        legacy.extend_from_slice(&512u64.to_le_bytes());
        let addr = b"10.0.0.2:42100";
        legacy.extend_from_slice(&(addr.len() as u32).to_le_bytes());
        legacy.extend_from_slice(addr);
        let (leg_dec, leg_used) = bootstrap::BootstrapPeer::decode(&legacy).unwrap();
        assert_eq!(leg_used, legacy.len());
        assert_eq!(leg_dec.capability, None);
    }

    #[test]
    fn hetero_planner_mixed_gorgon_strix_adreno_mac() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let nodes = vec![
            NodeCapability {
                node_name: "gorgon-192g".into(),
                device_name: "AMD Gorgon Halo".into(),
                backend: "rocm-hip".into(),
                family: "AmdRdnaUma".into(),
                allocatable_bytes: 180 * GIB,
                bandwidth_gbs: 307.2,
                compute_tflops: 64.0,
                has_usb4_rdma: true,
                ..NodeCapability::default()
            },
            NodeCapability {
                node_name: "strix-128g".into(),
                device_name: "AMD Strix Halo".into(),
                backend: "rocm-hip".into(),
                family: "AmdRdnaUma".into(),
                allocatable_bytes: 118 * GIB,
                bandwidth_gbs: 256.0,
                compute_tflops: 59.0,
                has_usb4_rdma: true,
                ..NodeCapability::default()
            },
            NodeCapability {
                node_name: "win-x2-48g".into(),
                device_name: "Adreno X2-90".into(),
                backend: "wgpu".into(),
                family: "QualcommAdreno".into(),
                allocatable_bytes: 43 * GIB,
                bandwidth_gbs: 228.0,
                compute_tflops: 12.0,
                has_usb4_rdma: false,
                ..NodeCapability::default()
            },
            NodeCapability {
                node_name: "mac-m4-24g".into(),
                device_name: "Apple M4".into(),
                backend: "metal-native".into(),
                family: "AppleSilicon".into(),
                allocatable_bytes: 20 * GIB,
                bandwidth_gbs: 120.0,
                compute_tflops: 9.2,
                has_usb4_rdma: false,
                ..NodeCapability::default()
            },
        ];
        // ~240 GiB 64-layer model (~3.5 GiB/layer)
        let model = ModelMemoryEstimate {
            n_layers: 64,
            embed_bytes: 2 * GIB,
            lm_head_bytes: 2 * GIB,
            per_layer_weight_bytes: 3 * GIB,
            kv_bytes_per_layer: GIB / 2,
            locked_tail_layers: 0,
        };
        let plan =
            compute_heterogeneous_layer_split(&model, &nodes, HeteroPolicy::Balanced).unwrap();
        assert_eq!(plan.counts.len(), 4);
        assert_eq!(plan.counts.iter().sum::<usize>(), 64);
        assert!(plan.counts.iter().all(|&c| c >= 1));
        for r in 0..4 {
            assert!(
                plan.est_stage_bytes[r] <= nodes[r].allocatable_bytes,
                "rank {r} exceeded capacity: {} > {}",
                plan.est_stage_bytes[r],
                nodes[r].allocatable_bytes
            );
        }
        // Smallest/slowest mac-m4-24g gets significantly fewer layers than gorgon-192g.
        assert!(plan.counts[0] > plan.counts[3]);
    }

    #[test]
    fn hetero_planner_m5_ultra_and_gb10_plus_oom_and_locked_tail() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let nodes = vec![
            NodeCapability {
                node_name: "m5-ultra".into(),
                device_name: "Apple M5 Ultra".into(),
                backend: "metal-native".into(),
                family: "AppleSilicon".into(),
                allocatable_bytes: 496 * GIB,
                bandwidth_gbs: 1200.0,
                compute_tflops: 260.0,
                has_usb4_rdma: false,
                ..NodeCapability::default()
            },
            NodeCapability {
                node_name: "gb10".into(),
                device_name: "NVIDIA GB10".into(),
                backend: "cuda".into(),
                family: "NvidiaGpu".into(),
                allocatable_bytes: 118 * GIB,
                bandwidth_gbs: 273.0,
                compute_tflops: 250.0,
                has_usb4_rdma: false,
                ..NodeCapability::default()
            },
        ];
        // Gemma4-like model with 10 locked shared-KV tail layers
        let model = ModelMemoryEstimate {
            n_layers: 60,
            embed_bytes: 2 * GIB,
            lm_head_bytes: 2 * GIB,
            per_layer_weight_bytes: 4 * GIB,
            kv_bytes_per_layer: GIB / 4,
            locked_tail_layers: 10,
        };
        let plan =
            compute_heterogeneous_layer_split(&model, &nodes, HeteroPolicy::Bandwidth).unwrap();
        assert_eq!(plan.counts.iter().sum::<usize>(), 60);
        // Locked tail layers + donor KV layer stay co-located on final rank.
        assert!(plan.counts[1] >= 11);
        assert!(plan.counts[0] > plan.counts[1]);

        // OOM check when model doesn't fit anywhere
        let huge = ModelMemoryEstimate {
            n_layers: 200,
            embed_bytes: 4 * GIB,
            lm_head_bytes: 4 * GIB,
            per_layer_weight_bytes: 8 * GIB,
            kv_bytes_per_layer: GIB,
            locked_tail_layers: 0,
        };
        assert!(compute_heterogeneous_layer_split(&huge, &nodes, HeteroPolicy::Memory).is_err());
    }

    #[test]
    fn recommend_parallel_mode_homogeneous_vs_heterogeneous() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let strix_a = NodeCapability {
            node_name: "halo-node-1".into(),
            device_name: "Strix Halo".into(),
            backend: "rocm-hip".into(),
            family: "AmdRdnaUma".into(),
            allocatable_bytes: 118 * GIB,
            bandwidth_gbs: 256.0,
            compute_tflops: 59.0,
            has_usb4_rdma: true,
            ..NodeCapability::default()
        };
        let strix_b = strix_a.clone();
        assert_eq!(
            recommend_parallel_mode(&[strix_a.clone(), strix_b], 100 * GIB),
            ParallelMode::TensorParallel
        );

        let mac = NodeCapability {
            node_name: "mac-node-1".into(),
            device_name: "Apple M4".into(),
            backend: "metal-native".into(),
            family: "AppleSilicon".into(),
            allocatable_bytes: 20 * GIB,
            bandwidth_gbs: 100.8,
            compute_tflops: 9.2,
            has_usb4_rdma: false,
            has_usb4_ip: true,
            usb4_link_gbps: 40.0,
            ..NodeCapability::default()
        };
        assert_eq!(
            recommend_parallel_mode(&[strix_a, mac.clone()], 100 * GIB),
            ParallelMode::PipelineParallel
        );

        let win = NodeCapability {
            node_name: "win-node-1".into(),
            device_name: "Adreno X2-90".into(),
            backend: "wgpu".into(),
            family: "QualcommAdreno".into(),
            allocatable_bytes: 43 * GIB,
            bandwidth_gbs: 118.6,
            compute_tflops: 12.0,
            has_usb4_rdma: false,
            has_usb4_ip: true,
            usb4_link_gbps: 20.0,
            ..NodeCapability::default()
        };
        // USB4-IP nodes without kernel-bypass usb4-rdma select PipelineParallel by default for decode speed.
        assert_eq!(
            recommend_parallel_mode(&[mac.clone(), win.clone()], 4 * GIB),
            ParallelMode::PipelineParallel
        );
        assert_eq!(
            recommend_parallel_mode(&[mac.clone(), win.clone()], 20 * GIB),
            ParallelMode::PipelineParallel
        );
        // Exceeding smallest node's per-rank + 15% headroom keeps PP.
        assert_eq!(
            recommend_parallel_mode(&[mac.clone(), win.clone()], 50 * GIB),
            ParallelMode::PipelineParallel
        );
        // Slow TCP LAN without USB4-IP keeps PP.
        let mut mac_lan = mac;
        mac_lan.has_usb4_ip = false;
        assert_eq!(
            recommend_parallel_mode(&[mac_lan, win], 4 * GIB),
            ParallelMode::PipelineParallel
        );
    }

    #[test]
    fn tcp_3node_hetero_capability_exchange_and_bf16_activations() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let addr = format!("127.0.0.1:{port}");
        let caps = vec![
            NodeCapability {
                node_name: "node0".into(),
                device_name: "Gorgon".into(),
                backend: "rocm-hip".into(),
                family: "AmdRdnaUma".into(),
                allocatable_bytes: 180 * GIB,
                bandwidth_gbs: 307.2,
                compute_tflops: 64.0,
                has_usb4_rdma: false,
                ..NodeCapability::default()
            },
            NodeCapability {
                node_name: "node1".into(),
                device_name: "M4".into(),
                backend: "metal-native".into(),
                family: "AppleSilicon".into(),
                allocatable_bytes: 20 * GIB,
                bandwidth_gbs: 120.0,
                compute_tflops: 9.2,
                has_usb4_rdma: false,
                ..NodeCapability::default()
            },
            NodeCapability {
                node_name: "node2".into(),
                device_name: "X2-90".into(),
                backend: "wgpu".into(),
                family: "QualcommAdreno".into(),
                allocatable_bytes: 40 * GIB,
                bandwidth_gbs: 228.0,
                compute_tflops: 12.0,
                has_usb4_rdma: false,
                ..NodeCapability::default()
            },
        ];

        let handles: Vec<_> = (0..3usize)
            .map(|r| {
                let addr = addr.clone();
                let my_cap = caps[r].clone();
                let exp_caps = caps.clone();
                std::thread::spawn(move || {
                    let c = hybrid::HybridComm::connect(
                        r,
                        3,
                        None,
                        &addr,
                        WireDType::Bf16,
                        Some(my_cap),
                    )
                    .unwrap();
                    assert_eq!(c.peer_capabilities(), exp_caps.as_slice());
                    if r == 0 {
                        send_activations_f32(&c, 1, 0x77, &[1.5, -2.5, 3.0, 0.25]).unwrap();
                    } else if r == 1 {
                        let mut rx = recv_activations_f32(&c, 0, 0x77, 4).unwrap();
                        for v in &mut rx {
                            *v += 1.0;
                        }
                        send_activations_f32(&c, 2, 0x77, &rx).unwrap();
                    } else {
                        let rx = recv_activations_f32(&c, 1, 0x77, 4).unwrap();
                        for (g, e) in rx.iter().zip([2.5f32, -1.5, 4.0, 1.25]) {
                            assert!((g - e).abs() < 2e-2, "got {g} exp {e}");
                        }
                    }
                    c.barrier().unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn fast_bf16_conversion_matches_half_crate() {
        let mut samples = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            1.5,
            std::f32::consts::PI,
            1e-6,
            -1e-6,
            1e-40,
            -1e-40,
            65504.0,
            -65504.0,
            65536.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
        ];
        // Include exact half-way ties to check RNE tie-breaking (even vs odd LSB).
        samples.push(f32::from_bits(0x3F80_8000)); // 1.0 + 0.5 ULP (even LSB -> round down)
        samples.push(f32::from_bits(0x3F81_8000)); // odd LSB -> round up
        samples.push(f32::from_bits(0x3F81_7FFF));
        samples.push(f32::from_bits(0x3F81_8001));
        for i in 0..512 {
            let v = ((i as f32) - 256.0) * 0.0371;
            samples.push(v);
        }
        for &v in &samples {
            let fast = f32_to_bf16_bits_fast(v);
            let ref_bits = bf16::from_f32(v).to_bits();
            if v.is_nan() {
                assert!(bf16::from_bits(fast).is_nan());
            } else {
                assert_eq!(fast, ref_bits, "mismatch for v={v} ({:#010x})", v.to_bits());
            }
        }
    }

    #[test]
    fn transport_kind_parse_and_p2p_bench_smoke() {
        assert_eq!(TransportKind::parse("auto").unwrap(), TransportKind::Auto);
        assert_eq!(TransportKind::parse("usb4").unwrap(), TransportKind::Usb4);
        assert_eq!(
            TransportKind::parse("usb4-ip").unwrap(),
            TransportKind::Usb4Ip
        );
        assert_eq!(
            TransportKind::parse("thunderbolt").unwrap(),
            TransportKind::Usb4Ip
        );
        assert_eq!(
            TransportKind::parse("usb4-rdma").unwrap(),
            TransportKind::Usb4Rdma
        );
        assert_eq!(TransportKind::parse("tcp").unwrap(), TransportKind::Tcp);

        let world = inproc::create_inproc_world(2, WireDType::Bf16);
        let c1 = std::sync::Arc::clone(&world[1]);
        let h1 = std::thread::spawn(move || {
            let rows = bench_p2p_activations(&*c1, &[64, 4096], 2).unwrap();
            assert!(rows.is_empty());
        });
        let rows0 = bench_p2p_activations(&*world[0], &[64, 4096], 2).unwrap();
        h1.join().unwrap();
        assert_eq!(rows0.len(), 2);
        assert_eq!(rows0[0].bytes, 64);
        assert_eq!(rows0[1].bytes, 4096);
    }
}
