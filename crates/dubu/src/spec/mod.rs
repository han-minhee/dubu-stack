//! Draft-model-free global suffix speculative decoding and lossless rejection sampling.

mod reject;
mod suffix;
#[cfg(test)]
mod tests;

pub use reject::{RejectionResult, SpeculativeRejectionSampler, softmax_filtered_probs};
pub use suffix::{GlobalSuffixTree, SuffixConfig, SuffixStats};
