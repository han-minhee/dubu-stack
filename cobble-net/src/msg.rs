//! Control messages exchanged between a coordinator and a worker node.
//!
//! `cobble-core` stays serde-free, so the plain-data types it owns (`Positions`,
//! `LayerSpan`, `StageAssignment`) are mirrored here as `Wire*` structs with
//! `From` conversions. Activations never appear in these enums — they travel in
//! the frame's tensor slot (see [`crate::wire`]).

use cobble_core::{LayerSpan, Positions, StageAssignment};
use serde::{Deserialize, Serialize};

/// Bumped on any incompatible change to these messages or the frame layout.
pub const PROTOCOL_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WirePositions {
    pub start: u64,
    pub len: u64,
}

impl From<Positions> for WirePositions {
    fn from(p: Positions) -> Self {
        Self {
            start: p.start as u64,
            len: p.len as u64,
        }
    }
}

impl From<WirePositions> for Positions {
    fn from(p: WirePositions) -> Self {
        Self {
            start: p.start as usize,
            len: p.len as usize,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireSpan {
    pub start: u64,
    pub end: u64,
}

impl From<LayerSpan> for WireSpan {
    fn from(s: LayerSpan) -> Self {
        Self {
            start: s.start as u64,
            end: s.end as u64,
        }
    }
}

impl From<WireSpan> for LayerSpan {
    fn from(s: WireSpan) -> Self {
        Self {
            start: s.start as usize,
            end: s.end as usize,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireAssignment {
    pub span: WireSpan,
    pub owns_embedding: bool,
    pub owns_head: bool,
}

impl From<&StageAssignment> for WireAssignment {
    fn from(a: &StageAssignment) -> Self {
        Self {
            span: a.span.into(),
            owns_embedding: a.owns_embedding,
            owns_head: a.owns_head,
        }
    }
}

impl From<WireAssignment> for StageAssignment {
    fn from(a: WireAssignment) -> Self {
        Self {
            span: a.span.into(),
            owns_embedding: a.owns_embedding,
            owns_head: a.owns_head,
        }
    }
}

/// The model hyperparameters a worker needs to build its stage. Mirrors
/// `cobble_core::ModelConfig`; sent so a worker can construct a backend without
/// re-reading GGUF metadata it may not have yet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WireModelConfig {
    pub arch: String,
    pub n_layers: u64,
    pub n_heads: u64,
    pub n_kv_heads: u64,
    pub hidden_size: u64,
    pub ffn_hidden: u64,
    pub head_dim: u64,
    pub rope_theta: f32,
    pub rms_eps: f64,
    pub vocab_size: u64,
    pub rope_neox: bool,
    pub qkv_bias: bool,
    pub tied_embeddings: bool,
}

impl From<&cobble_core::ModelConfig> for WireModelConfig {
    fn from(c: &cobble_core::ModelConfig) -> Self {
        Self {
            arch: c.arch.clone(),
            n_layers: c.n_layers as u64,
            n_heads: c.n_heads as u64,
            n_kv_heads: c.n_kv_heads as u64,
            hidden_size: c.hidden_size as u64,
            ffn_hidden: c.ffn_hidden as u64,
            head_dim: c.head_dim as u64,
            rope_theta: c.rope_theta,
            rms_eps: c.rms_eps,
            vocab_size: c.vocab_size as u64,
            rope_neox: c.rope_neox,
            qkv_bias: c.qkv_bias,
            tied_embeddings: c.tied_embeddings,
        }
    }
}

impl From<WireModelConfig> for cobble_core::ModelConfig {
    fn from(c: WireModelConfig) -> Self {
        Self {
            arch: c.arch,
            n_layers: c.n_layers as usize,
            n_heads: c.n_heads as usize,
            n_kv_heads: c.n_kv_heads as usize,
            hidden_size: c.hidden_size as usize,
            ffn_hidden: c.ffn_hidden as usize,
            head_dim: c.head_dim as usize,
            rope_theta: c.rope_theta,
            rms_eps: c.rms_eps,
            vocab_size: c.vocab_size as usize,
            rope_neox: c.rope_neox,
            qkv_bias: c.qkv_bias,
            tied_embeddings: c.tied_embeddings,
        }
    }
}

/// What a node can do, and how fast. Drives asymmetric layer partitioning.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeProfile {
    pub node_name: String,
    pub os: String,
    pub arch: String,
    pub cpu_cores: u32,
    pub total_ram_mb: u64,
    pub avail_ram_mb: u64,
    /// Backend identifiers this node can instantiate, e.g. `["cpu", "openvino"]`.
    pub backends: Vec<String>,
    /// `None` until the node has run its micro-benchmark.
    pub ms_per_layer_per_token: Option<f32>,
    /// `None` on mains-powered nodes.
    pub battery_percent: Option<u8>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Request {
    /// First message on a connection; establishes protocol compatibility and
    /// proves the peer is entitled to join.
    Hello {
        protocol: u32,
        cluster: String,
        credential: Credential,
    },
    /// Prepare a stage. The worker resolves `model_id` against its shard cache
    /// (M1) or a local path (M0, `LocalPath`).
    Load {
        model: ModelSource,
        config: WireModelConfig,
        assignment: WireAssignment,
        /// Backend identifier, e.g. `"cpu"`.
        backend: String,
    },
    /// Run this stage's layers. Frame carries the hidden-state tensor.
    Forward { positions: WirePositions },
    /// Token-embedding lookup; only valid when the stage owns the embedding.
    Embed { tokens: Vec<u32> },
    /// Final norm + LM head; frame carries the last hidden state.
    LmHead,
    /// Drop the KV cache and start a new sequence.
    Reset,
    /// Does this node already hold shard `id`? Asked before shipping ~100 MB.
    HasShard { id: String },
    /// Followed on this same stream by exactly `bytes` raw shard bytes.
    ///
    /// Sent on a stream of its own: QUIC only guarantees ordering *within* a
    /// stream, so a bulk transfer here cannot head-of-line block the decode
    /// steps flowing on a stage's stream.
    PutShard { id: String, bytes: u64 },
    /// Liveness probe; the response round-trip time is the per-hop RTT.
    Ping,
}

/// What a peer presents to prove it may join.
///
/// The join token is single-use and comes from a QR code, so it only ever
/// travels between two devices in the same room. Redeeming one yields a
/// long-lived node key, which is what every later connection presents — a
/// token that stayed valid forever would make a photographed QR code a
/// permanent backdoor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Credential {
    JoinToken(String),
    NodeKey(String),
}

/// How a worker obtains the weights for its assigned span.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelSource {
    /// The GGUF is already on the worker's filesystem at this path. Used by M0
    /// (loopback / shared-filesystem testing) and by nodes with a warm cache.
    LocalPath(String),
    /// Content-addressed shard the coordinator will stream. Resolved against the
    /// worker's cache directory; requested over a separate stream if absent.
    Shard { id: String, bytes: u64 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Response {
    /// Answer to `Hello`.
    Hello {
        protocol: u32,
        node_id: String,
        profile: NodeProfile,
        /// Present when a join token was just redeemed: the long-lived key to
        /// present on future connections, so the one-shot token is never reused.
        issued_key: Option<String>,
    },
    /// Answer to `Load`, `Reset`, `Ping`.
    Ok,
    /// Answer to `Forward`, `Embed`, `LmHead`; frame carries the tensor.
    Tensor,
    /// Answer to `HasShard`.
    ShardStatus { present: bool },
    /// The request failed on the worker. Carries the worker-side display string.
    Err { message: String },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{decode_frame, encode_frame};

    #[test]
    fn positions_and_span_round_trip() {
        let p = Positions { start: 7, len: 3 };
        assert_eq!(Positions::from(WirePositions::from(p)), p);
        let s = LayerSpan { start: 12, end: 24 };
        assert_eq!(LayerSpan::from(WireSpan::from(s)), s);
    }

    #[test]
    fn model_config_round_trip() {
        let cfg = cobble_core::ModelConfig {
            arch: "qwen2".into(),
            n_layers: 24,
            n_heads: 14,
            n_kv_heads: 2,
            hidden_size: 896,
            ffn_hidden: 4864,
            head_dim: 64,
            rope_theta: 1_000_000.0,
            rms_eps: 1e-6,
            vocab_size: 151936,
            rope_neox: true,
            qkv_bias: true,
            tied_embeddings: true,
        };
        let back: cobble_core::ModelConfig = WireModelConfig::from(&cfg).into();
        assert_eq!(back, cfg);
    }

    #[test]
    fn requests_survive_framing() {
        let cases = vec![
            Request::Hello {
                protocol: PROTOCOL_VERSION,
                cluster: "living-room".into(),
                credential: Credential::JoinToken("abc".into()),
            },
            Request::Hello {
                protocol: PROTOCOL_VERSION,
                cluster: "living-room".into(),
                credential: Credential::NodeKey("xyz".into()),
            },
            Request::HasShard {
                id: "m-12-24".into(),
            },
            Request::PutShard {
                id: "m-12-24".into(),
                bytes: 133_169_152,
            },
            Request::Forward {
                positions: WirePositions { start: 0, len: 16 },
            },
            Request::Embed {
                tokens: vec![151644, 872, 198],
            },
            Request::LmHead,
            Request::Reset,
            Request::Ping,
        ];
        for req in cases {
            let buf = encode_frame(&req, None).unwrap();
            let (got, tensor): (Request, _) = decode_frame(&buf).unwrap();
            assert_eq!(got, req);
            assert!(tensor.is_none());
        }
    }
}
