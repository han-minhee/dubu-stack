//! Draft-model-free global suffix speculative decoding and lossless rejection sampling.

mod adaptive;
mod gate;
mod reject;
mod suffix;
#[cfg(test)]
mod tests;

pub use adaptive::QuantTier;
pub(crate) use adaptive::{AdaptiveKController, adaptive_k_requested, quant_tier_from_dtype_bytes};
pub(crate) use gate::{adaptive_ngram_max_k, sparse_moe_ngram_gated, sparse_moe_spec_gate_enabled};
pub use reject::{RejectionResult, SpeculativeRejectionSampler, softmax_filtered_probs};
pub use suffix::{GlobalSuffixTree, SuffixConfig, SuffixStats};
