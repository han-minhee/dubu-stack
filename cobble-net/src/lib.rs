//! cobble-net: the wire protocol and QUIC transport that let a pipeline stage
//! live on another machine.
//!
//! The layering mirrors `cobble-core`'s design rule: this crate knows about
//! `TensorData` and `Positions` and nothing else about inference. It has no ML
//! dependencies, so it cross-compiles to Android and iOS along with
//! `cobble-backend-cpu`.

pub mod msg;
pub mod pair;
pub mod transport;
pub mod wire;

pub use msg::{
    Credential, ModelSource, NodeProfile, Request, Response, WireAssignment, WireModelConfig,
    WirePositions, WireSpan, PROTOCOL_VERSION,
};
pub use pair::{JoinTicket, TicketError};
pub use transport::{Connection, Listener, TransportError};

#[derive(Debug, thiserror::Error)]
pub enum WireError {
    #[error("frame ended mid-field")]
    Truncated,
    #[error("unknown dtype tag {0}")]
    UnknownDType(u8),
    #[error("tensor rank {0} exceeds the wire limit")]
    RankTooLarge(usize),
    #[error("dimension {0} does not fit in u32")]
    DimTooLarge(usize),
    #[error("frame of {0} bytes exceeds the wire limit")]
    FrameTooLarge(usize),
    #[error("tensor-present flag was {0}, expected 0 or 1")]
    BadTensorFlag(u8),
    #[error("control message: {0}")]
    Postcard(#[from] postcard::Error),
    #[error(transparent)]
    Tensor(#[from] cobble_core::TensorError),
}
