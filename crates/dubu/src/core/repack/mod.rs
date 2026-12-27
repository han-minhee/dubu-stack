mod kquants;
mod legacy;

pub use kquants::RepackedQ4K;
pub use kquants::RepackedQ5K;
pub use kquants::RepackedQ6K;
pub use kquants::dequantize_repacked_q4_k_row;
pub use kquants::dequantize_repacked_q5_k_row;
pub use kquants::dequantize_repacked_q6_k_row;
pub use kquants::repack_q5_k;
pub use kquants::repack_q6_k;
pub(crate) use kquants::set_q6k_compact_default;
pub use kquants::{
    Q4K_COMPACT_BYTES_PER_BLOCK, Q4K_COMPACT_SCALE_WORDS_PER_BLOCK, Q4K_LEGACY_BYTES_PER_BLOCK,
    Q4K_LEGACY_SCALE_WORDS_PER_BLOCK, q4k_compact_layout_enabled, q4k_compact_stats, repack_q4_k,
    repack_q4_k_compact, repack_q4_k_legacy, set_q4k_adreno_family_default,
};
pub use legacy::RepackedQ4_0;
pub use legacy::RepackedQ8_0;
pub use legacy::RepackedQ8_0Bytes;
pub use legacy::q8_0_repack_byte_sizes;
pub use legacy::q8_0_row_strides;
pub use legacy::repack_q4_0;
pub use legacy::repack_q8_0;
pub use legacy::repack_q8_0_bytes;
pub use legacy::repack_q8_0_multi_bytes;
pub use legacy::repack_q8_0_multi_into;
