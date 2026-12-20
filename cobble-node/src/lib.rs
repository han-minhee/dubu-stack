//! cobble-node: the runtime a machine runs to take part in a cluster.
//!
//! Two halves, both driven by the same crate so the desktop app, the mobile
//! app, and the headless daemon share one implementation:
//!
//! - [`worker`] — serve pipeline stages to a coordinator over QUIC.
//! - [`remote`] — [`RemoteBackend`], a `cobble_core::Backend` whose layers run
//!   on someone else's machine.
//!
//! The public surface is deliberately plain data plus `async fn`, so it can be
//! wrapped by `tauri::command` on desktop and `flutter_rust_bridge` on mobile
//! without an adapter layer in between.

pub mod auth;
pub mod cache;
pub mod profile;
pub mod remote;
pub mod shard;
pub mod worker;

/// Chunk size for moving shard bytes across the wire. Big enough that a 100 MB
/// transfer is a few hundred writes, small enough to keep a phone's peak
/// allocation trivial.
pub const SHARD_CHUNK: usize = 1 << 20;

/// Upper bound on a shard a node will accept, so a hostile or confused
/// coordinator cannot fill a device's storage.
pub const MAX_SHARD_BYTES: u64 = 64 * 1024 * 1024 * 1024;

pub use auth::{KeyStore, TokenRegistry};
pub use cache::ShardCache;
pub use cobble_net::transport::ServerIdentity;
pub use cobble_net::{JoinTicket, Listener, NodeProfile};
pub use remote::{RemoteBackend, ShardProgress};
pub use worker::{serve, WorkerConfig};

use cobble_core::{Backend, BackendError};

#[derive(Debug, thiserror::Error)]
pub enum NodeError {
    #[error(transparent)]
    Transport(#[from] cobble_net::TransportError),
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error("backend thread failed: {0}")]
    Join(#[from] tokio::task::JoinError),
    #[error("no stage has been loaded on this stream")]
    NoStageLoaded,
    #[error("unknown backend `{0}`")]
    UnknownBackend(String),
    #[error("protocol version mismatch: this node speaks {ours}, peer speaks {theirs}")]
    ProtocolMismatch { ours: u32, theirs: u32 },
    #[error("cluster mismatch: this node belongs to `{ours}`, peer offered `{theirs}`")]
    WrongCluster { ours: String, theirs: String },
    #[error("`{0}` requires a tensor but the frame carried none")]
    MissingTensor(&'static str),
    #[error("peer answered with {0}")]
    UnexpectedResponse(String),
    #[error("remote node: {0}")]
    Remote(String),
    #[error("shard `{0}` is not in this node's cache")]
    ShardUnavailable(String),
    #[error("refusing a {0} byte shard: over the per-shard limit")]
    ShardTooLarge(u64),
    #[error(transparent)]
    Shard(#[from] shard::ShardError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Auth(#[from] auth::AuthError),
    #[error("`{0}` is not a usable node address")]
    BadAddress(String),
    #[error(
        "a blocking Backend call was made from a tokio runtime thread; \
         run the pipeline on a plain thread (see cobble_node::remote)"
    )]
    CalledFromRuntime,
}

/// Instantiate a local backend by its wire identifier.
pub fn make_backend(kind: &str) -> Result<Box<dyn Backend>, NodeError> {
    match kind {
        "cpu" => Ok(Box::new(cobble_backend_cpu::CpuBackend::new())),
        #[cfg(feature = "openvino")]
        "openvino" => Ok(Box::new(cobble_backend_openvino::OpenVinoBackend::new())),
        other => Err(NodeError::UnknownBackend(other.to_string())),
    }
}
