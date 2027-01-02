//! Distributed tensor/pipeline parallel transport (`auto`, `usb4-ip`, `usb4-rdma`) and hetero split planning.

pub use hetero::{
    ClusterLinkMetrics, HeteroPolicy, LayerSplitPlan, ModelMemoryEstimate, NodeCapability,
    compute_heterogeneous_layer_split, compute_heterogeneous_layer_split_with_link,
    recommend_parallel_mode, recommend_parallel_mode_with_link,
};
pub use net::{PeerLinkInfo, PeerLinkKind, Usb4Interface, Usb4LinkKind};

mod bench;
pub mod bootstrap;
mod command;
pub mod hal_transport;
pub mod hetero;
#[cfg(all(feature = "hip", target_os = "linux"))]
pub mod hiprtc;
pub mod hybrid;
pub mod inproc;
pub mod nd2;
pub mod net;
pub mod pd_disagg;
pub mod tcp;
#[cfg(test)]
mod tests;
pub mod transport;
mod types;
#[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
pub mod usb4;
mod wire;

pub use bench::P2pBenchRow;
pub use bench::RawExchangeBenchRow;
pub use bench::RdmaBenchRow;
pub use bench::bench_allreduce;
pub use bench::bench_p2p_activations;
pub use bench::bench_raw_exchange;
pub use command::MAX_CMD_FRAME_BYTES;
pub use command::WorkerCommand;
pub use command::argmax_better;
#[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
pub use command::decode_cmd_frame_len;
pub use command::encode_argmax_pair;
pub use command::pack_argmax_batch;
pub use command::reduce_argmax_batch;
pub use command::reduce_argmax_pair;
pub use command::validate_argmax_batch;
pub use hal_transport::{COARSE_OBJ_TAG_BASE, CommTransportAdapter, attach_cluster_peers_to_graph};
pub use transport::{
    CommStateTransfer, LinkGeneration, RdmaTransport, RdmaTransportDescriptor,
    STATE_XFER_CHUNK_BYTES, STATE_XFER_TAG_BASE, StateTransferBackend, StateTransferKind,
    StateTransferReceipt, StateTransferRequest,
};
pub use types::AtomicCommStats;
pub use types::CommBackend;
pub use types::CommStats;
pub use types::DistConfig;
pub use types::DistError;
pub use types::ParallelMode;
pub use types::Result;
pub use types::TransportKind;
pub use types::WireDType;
pub use wire::add_wire_floats;
pub use wire::init_comm;
pub use wire::init_comm_with_capability;
pub use wire::pack_and_round_wire_floats;
pub use wire::pack_and_round_wire_floats_in_place;
pub use wire::pack_wire_floats;
pub use wire::peer_slot_layout;
pub use wire::peer_slot_offset;
pub use wire::recv_activations_f32;
pub use wire::send_activations_f32;
pub use wire::sum_bf16_slices_to_bf16;
pub use wire::unpack_wire_floats;
pub use wire::wire_elem_bytes;
