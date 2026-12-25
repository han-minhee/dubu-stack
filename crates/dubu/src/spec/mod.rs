//! Draft-model-free global suffix speculative decoding and lossless rejection sampling.

mod gate;
mod reject;
mod suffix;
#[cfg(test)]
mod tests;

pub(crate) use gate::{sparse_moe_ngram_gated, sparse_moe_spec_gate_enabled};
pub use reject::{RejectionResult, SpeculativeRejectionSampler, softmax_filtered_probs};
pub use suffix::{GlobalSuffixTree, SuffixConfig, SuffixStats};
