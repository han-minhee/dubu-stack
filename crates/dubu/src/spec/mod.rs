//! Draft-model-free global suffix speculative decoding and lossless rejection sampling.

mod adaptive;
mod gate;
mod reject;
mod suffix;
#[cfg(test)]
mod tests;

pub use adaptive::QuantTier;
pub(crate) use adaptive::{
    AdaptiveKController, adaptive_k_requested, clamp_draft_k_for_model, model_exact_verify_k,
    quant_tier_from_dtype_bytes,
};
pub(crate) use gate::{
    adaptive_ngram_max_k, context_safe_verify_draft, max_draft_within_single_pass_context,
    sparse_moe_ngram_gated, sparse_moe_spec_gate_enabled, verify_context_single_pass_safe,
};
pub use reject::{RejectionResult, SpeculativeRejectionSampler, softmax_filtered_probs};
pub use suffix::{GlobalSuffixTree, SuffixConfig, SuffixStats};

/// Whether the batcher suffix-speculation validation path is requested by config or
/// `DUBU_SPEC_SUFFIX_BATCHER=1` (accepts `1/true/on/yes`, default off).
#[cfg_attr(not(feature = "_server"), allow(dead_code))]
pub(crate) fn suffix_batcher_requested(config_flag: bool) -> bool {
    config_flag
        || adaptive::parse_env_flag(std::env::var("DUBU_SPEC_SUFFIX_BATCHER").ok().as_deref())
}
