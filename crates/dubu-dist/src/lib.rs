use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use half::bf16;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod bootstrap;
pub mod hetero;
pub mod hybrid;
pub mod inproc;
pub mod tcp;
#[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
pub mod usb4;

pub use hetero::{
    HeteroPolicy, LayerSplitPlan, ModelMemoryEstimate, NodeCapability,
    compute_heterogeneous_layer_split, recommend_parallel_mode,
};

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
    Tcp,
    InProcess,
    /// Automatically bridge Linux `usb4-rdma` links with TCP across heterogeneous OS/HW nodes.
    Auto,
}

impl TransportKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" | "hybrid" => Ok(Self::Auto),
            "usb4" | "usb4-rdma" | "rdma" => Ok(Self::Usb4Rdma),
            "tcp" | "eth" | "ethernet" => Ok(Self::Tcp),
            "inproc" | "in-process" => Ok(Self::InProcess),
            other => Err(DistError::InvalidArg(format!(
                "unknown transport '{other}' (expected auto, usb4, tcp, or inproc)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "hybrid",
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
    let n_elems = out.len() / 2;
    let mut acc = vec![0.0f32; n_elems];
    for s in slices {
        debug_assert_eq!(s.len(), n_elems * 2);
        for (c, a) in s.as_chunks::<2>().0.iter().zip(acc.iter_mut()) {
            let bits = u16::from_le_bytes(*c);
            *a += f32::from_bits((bits as u32) << 16);
        }
    }
    for (c, &v) in out.as_chunks_mut::<2>().0.iter_mut().zip(acc.iter()) {
        *c = bf16::from_f32(v).to_bits().to_le_bytes();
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
                *c = bf16::from_f32(v).to_bits().to_le_bytes();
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
                let bits = u16::from_le_bytes(*c);
                *out += f32::from_bits((bits as u32) << 16);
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
                let bits = u16::from_le_bytes(*c);
                *out = f32::from_bits((bits as u32) << 16);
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
            let comm = hybrid::HybridComm::connect(
                cfg.rank,
                cfg.world_size,
                cfg.usb4_socket.as_deref(),
                &cfg.bootstrap_addr,
                cfg.wire_dtype,
                local_cap,
            )?;
            Ok(Some(Arc::new(comm)))
        }
        TransportKind::Tcp => {
            let comm = tcp::TcpComm::connect_with_capability(
                cfg.rank,
                cfg.world_size,
                &cfg.bootstrap_addr,
                cfg.wire_dtype,
                local_cap,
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
                            "usb4 transport requires --usb4-socket or USB4_RDMA_SOCKET".into(),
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
                    "usb4-rdma transport requires Linux build with --features usb4-rdma".into(),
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

#[cfg(test)]
mod tests {
    use super::*;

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
        };
        let peer = bootstrap::BootstrapPeer {
            rank: 2,
            endpoint_handle: [7u8; 20],
            mr_rkey: 0x1234,
            mr_len: 4096,
            tcp_addr: "192.168.1.20:42101".into(),
            capability: Some(cap.clone()),
        };
        let enc = peer.encode();
        let (dec, used) = bootstrap::BootstrapPeer::decode(&enc).unwrap();
        assert_eq!(used, enc.len());
        assert_eq!(dec.rank, 2);
        assert_eq!(dec.tcp_addr, "192.168.1.20:42101");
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
            },
            NodeCapability {
                node_name: "win01-x2-48g".into(),
                device_name: "Adreno X2-90".into(),
                backend: "wgpu".into(),
                family: "QualcommAdreno".into(),
                allocatable_bytes: 43 * GIB,
                bandwidth_gbs: 228.0,
                compute_tflops: 12.0,
                has_usb4_rdma: false,
            },
            NodeCapability {
                node_name: "mac01-m4-24g".into(),
                device_name: "Apple M4".into(),
                backend: "metal-native".into(),
                family: "AppleSilicon".into(),
                allocatable_bytes: 20 * GIB,
                bandwidth_gbs: 120.0,
                compute_tflops: 9.2,
                has_usb4_rdma: false,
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
        // Smallest/slowest mac01 gets significantly fewer layers than gorgon-192g.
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
            node_name: "gpu01".into(),
            device_name: "Strix Halo".into(),
            backend: "rocm-hip".into(),
            family: "AmdRdnaUma".into(),
            allocatable_bytes: 118 * GIB,
            bandwidth_gbs: 256.0,
            compute_tflops: 59.0,
            has_usb4_rdma: true,
        };
        let strix_b = strix_a.clone();
        assert_eq!(
            recommend_parallel_mode(&[strix_a.clone(), strix_b], 100 * GIB),
            ParallelMode::TensorParallel
        );

        let mac = NodeCapability {
            node_name: "mac01".into(),
            device_name: "Apple M4".into(),
            backend: "metal-native".into(),
            family: "AppleSilicon".into(),
            allocatable_bytes: 20 * GIB,
            bandwidth_gbs: 120.0,
            compute_tflops: 9.2,
            has_usb4_rdma: false,
        };
        assert_eq!(
            recommend_parallel_mode(&[strix_a, mac], 100 * GIB),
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
}
