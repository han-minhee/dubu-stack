mod core;
mod decode_batch;
mod wrappers;

pub(crate) use core::gpu_forward_gemma4_core;
pub use decode_batch::BatchedDecodeInfo;
pub use decode_batch::gpu_forward_gemma4_decode_batch;
pub use decode_batch::gpu_forward_gemma4_decode_batch_logits;
pub use decode_batch::gpu_forward_gemma4_verify_last_k;
pub use decode_batch::gpu_forward_gemma4_verify_last_k_into_scratch;
pub use decode_batch::gpu_forward_gemma4_verify_last_k_into_scratch_dist;
pub use decode_batch::gpu_forward_gemma4_verify_last_k_into_scratch_dist_npu;
pub use wrappers::gpu_forward_gemma4;
pub use wrappers::gpu_forward_gemma4_into_scratch;
pub use wrappers::gpu_forward_gemma4_into_scratch_dist;
pub use wrappers::gpu_forward_gemma4_into_scratch_dist_npu;
pub use wrappers::gpu_forward_gemma4_scoped;
pub use wrappers::gpu_forward_gemma4_scoped_dist;
pub use wrappers::gpu_forward_gemma4_scoped_dist_npu;
