//! Feasibility gate for draft-model-free speculation on sparse MoE models.
//!
//! Graph-captured decode kernels are specialized to a single sequence position
//! (`batch == 1`), so verifying `1 + draft_k` positions always runs a batched,
//! ungraphed forward pass. Dense models amortize the extra weight reads over the
//! accepted tokens, but sparse MoE models route `n_experts_used` experts per token:
//! the verify pass touches up to `(1 + draft_k) * n_experts_used` expert slots and
//! inflates routed-expert weight traffic and launch count. Unless the caller opts
//! into capped verification (`expert_budget`) or a future graph can capture the
//! verify batch, plain single-token decode is faster.

use std::sync::OnceLock;

/// Minimum total routed experts before a layer's fan-out can overwhelm verify amortization.
pub(crate) const MIN_SPARSE_MOE_EXPERTS: usize = 32;
/// Minimum routed experts activated per token for the same fan-out condition.
pub(crate) const MIN_SPARSE_MOE_FANOUT: usize = 4;

/// Whether verifying `1 + draft_k` positions on a model with `n_experts`/`n_experts_used`
/// should be disabled in favor of plain decode.
///
/// Returns `false` (keep speculation) for:
/// - dense models and low fan-out MoE models (including small synthetic fixtures),
/// - callers that explicitly opt into capped-expert verification via `expert_budget`,
/// - future backends/graphs whose captured verify batch fits `1 + draft_k`.
pub(crate) fn sparse_moe_ngram_gated(
    n_experts: usize,
    n_experts_used: usize,
    draft_k: usize,
    max_graphed_verify_batch: usize,
    expert_budget: Option<usize>,
) -> bool {
    if expert_budget.is_some() {
        return false;
    }
    let high_fanout_moe =
        n_experts >= MIN_SPARSE_MOE_EXPERTS && n_experts_used >= MIN_SPARSE_MOE_FANOUT;
    if !high_fanout_moe {
        return false;
    }
    draft_k.saturating_add(1) > max_graphed_verify_batch
}

/// Runtime opt-out for the sparse-MoE gate (`DUBU_SPEC_MOE_GATE=0`).
pub(crate) fn sparse_moe_spec_gate_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("DUBU_SPEC_MOE_GATE").ok().as_deref(),
            Some("0") | Some("off") | Some("false") | Some("no")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gates_high_fanout_sparse_moe_with_ungraphed_verify() {
        // qwen4-35b-a3b-like topology at the default ngram horizon (k=5 => verify batch 6).
        assert!(sparse_moe_ngram_gated(256, 8, 5, 1, None));
        // nemochonk-nano-like / deepseek-like fan-out.
        assert!(sparse_moe_ngram_gated(128, 7, 4, 1, None));
        assert!(sparse_moe_ngram_gated(384, 6, 5, 0, None));
        // Boundary values.
        assert!(sparse_moe_ngram_gated(
            MIN_SPARSE_MOE_EXPERTS,
            MIN_SPARSE_MOE_FANOUT,
            1,
            1,
            None
        ));
        assert!(!sparse_moe_ngram_gated(
            MIN_SPARSE_MOE_EXPERTS - 1,
            MIN_SPARSE_MOE_FANOUT,
            5,
            1,
            None
        ));
        assert!(!sparse_moe_ngram_gated(
            MIN_SPARSE_MOE_EXPERTS,
            MIN_SPARSE_MOE_FANOUT - 1,
            5,
            1,
            None
        ));
    }

    #[test]
    fn keeps_dense_and_small_fixture_models_on_speculation() {
        // Dense models (gemma, muse, llama, starter) never route experts.
        assert!(!sparse_moe_ngram_gated(0, 0, 5, 1, None));
        assert!(!sparse_moe_ngram_gated(0, 0, 5, 0, None));
        // Synthetic engine test fixture (4 experts, top-2) must stay ungated.
        assert!(!sparse_moe_ngram_gated(4, 2, 2, 1, None));
        // Mixtral-style top-2 fan-out is below the fan-out threshold.
        assert!(!sparse_moe_ngram_gated(8, 2, 5, 1, None));
    }

    #[test]
    fn expert_budget_opts_into_verify_and_future_graph_capacity_allows_fit() {
        assert!(!sparse_moe_ngram_gated(256, 8, 5, 1, Some(8)));
        assert!(!sparse_moe_ngram_gated(256, 8, 5, 1, Some(1)));
        // A future verify graph capturing batch 6 would allow the default k=5.
        assert!(!sparse_moe_ngram_gated(256, 8, 5, 6, None));
        assert!(!sparse_moe_ngram_gated(256, 8, 2, 4, None));
        // Larger draft than the captured batch still gates.
        assert!(sparse_moe_ngram_gated(256, 8, 5, 4, None));
        // Degenerate draft horizon verifies only one position.
        assert!(!sparse_moe_ngram_gated(256, 8, 0, 1, None));
    }
}
