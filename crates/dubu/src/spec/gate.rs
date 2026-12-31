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

use super::adaptive::{QuantTier, clamp_draft_k_for_model, effective_max_k};
use crate::kernels::attention::SPLIT_KV_MIN_KV_SPAN;
use crate::models::ModelArch;
use std::sync::OnceLock;

/// Minimum total routed experts before a layer's fan-out can overwhelm verify amortization.
pub(crate) const MIN_SPARSE_MOE_EXPERTS: usize = 32;
/// Minimum routed experts activated per token for the same fan-out condition.
pub(crate) const MIN_SPARSE_MOE_FANOUT: usize = 4;

fn is_high_fanout_sparse_moe(n_experts: usize, n_experts_used: usize) -> bool {
    n_experts >= MIN_SPARSE_MOE_EXPERTS && n_experts_used >= MIN_SPARSE_MOE_FANOUT
}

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
    if !is_high_fanout_sparse_moe(n_experts, n_experts_used) {
        return false;
    }
    draft_k.saturating_add(1) > max_graphed_verify_batch
}

/// Maximum `draft_k` that still fits the captured verify width under the sparse-MoE gate.
///
/// Returns:
/// - `None` when the gate does not constrain `draft_k` (dense/low-fanout MoE or an
///   explicit `expert_budget` opt-in),
/// - `Some(cap)` for high-fan-out sparse MoE without `expert_budget`, where the
///   verify pass may only use `draft_k <= cap = max_graphed_verify_batch - 1`.
///   `Some(0)` means no positive draft width fits, so draft-model-free speculation
///   is disabled entirely.
pub(crate) fn sparse_moe_ngram_draft_cap(
    n_experts: usize,
    n_experts_used: usize,
    max_graphed_verify_batch: usize,
    expert_budget: Option<usize>,
) -> Option<usize> {
    if expert_budget.is_some() {
        return None;
    }
    is_high_fanout_sparse_moe(n_experts, n_experts_used)
        .then(|| max_graphed_verify_batch.saturating_sub(1))
}

/// Adaptive-mode counterpart of [`sparse_moe_ngram_gated`]: returns the largest
/// adaptive draft horizon permitted by the quant tier, verify-width cap,
/// model-specific bit-exact verify envelope, and sparse-MoE gate. `0` means
/// speculation is disabled (plain decode) regardless of the controller's
/// preferred `k`.
pub(crate) fn adaptive_ngram_max_k(
    arch: ModelArch,
    tier: QuantTier,
    verify_cap: usize,
    n_experts: usize,
    n_experts_used: usize,
    max_graphed_verify_batch: usize,
    expert_budget: Option<usize>,
    gate_env_enabled: bool,
) -> usize {
    let gate_cap = gate_env_enabled
        .then(|| {
            sparse_moe_ngram_draft_cap(
                n_experts,
                n_experts_used,
                max_graphed_verify_batch,
                expert_budget,
            )
        })
        .flatten();
    let max_k = effective_max_k(tier, verify_cap, gate_cap);
    clamp_draft_k_for_model(arch, max_k)
}

/// Whether a verify pass starting at `start_pos` over `verify_len` positions stays
/// on the single-pass attention envelope that is bit-exact with batch-1 decode.
///
/// Batch-1 decode switches query attention to split-KV (and its partitioned
/// reduction / `exp2` softmax) once the effective KV span reaches
/// `SPLIT_KV_MIN_KV_SPAN`, while batched verify attention stays single-pass.
/// Batch-1 step at position `p` has KV span `p + 1`; a verify pass writes
/// positions `start_pos..start_pos + verify_len`, so the largest span is
/// `start_pos + verify_len`.
pub(crate) fn verify_context_single_pass_safe(start_pos: usize, verify_len: usize) -> bool {
    start_pos.saturating_add(verify_len) < SPLIT_KV_MIN_KV_SPAN
}

/// Largest draft horizon whose verify pass (`1 + draft_k` positions starting at
/// `start_pos`) remains on the single-pass attention envelope. `0` means
/// speculative verification must be disabled at this context position.
pub(crate) fn max_draft_within_single_pass_context(start_pos: usize) -> usize {
    SPLIT_KV_MIN_KV_SPAN
        .saturating_sub(1)
        .saturating_sub(start_pos)
        .saturating_sub(1)
}

/// Outcome of applying the shared long-context single-pass verify gate to a
/// requested speculative draft horizon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ContextSafeVerify {
    /// Effective draft horizon; `0` means speculation must fall back to plain decode.
    pub draft_k: usize,
    /// Whether the context gate lowered `requested_draft_k`.
    pub trimmed: bool,
}

/// Clamp a speculative draft horizon so every verified position written by the
/// `1 + draft_k` verify pass starting at `checkpoint` stays below
/// `SPLIT_KV_MIN_KV_SPAN`. Shared by every `forward_verify_last_k` caller:
/// direct ngram (greedy + stochastic), MTP, self-draft, NPU/draft-engine, and the
/// batcher suffix path.
pub(crate) fn context_safe_verify_draft(
    checkpoint: usize,
    requested_draft_k: usize,
) -> ContextSafeVerify {
    let draft_k = requested_draft_k.min(max_draft_within_single_pass_context(checkpoint));
    ContextSafeVerify {
        draft_k,
        trimmed: draft_k < requested_draft_k,
    }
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

    #[test]
    fn adaptive_gate_caps_horizon_and_disables_spec_when_verify_batch_is_one() {
        // Current graph-captured decode (`max_graphed_verify_batch == 1`): no positive
        // draft width fits, so adaptive mode must fall back to plain decode.
        for tier in [QuantTier::LowBit, QuantTier::Q8_0] {
            let cap = sparse_moe_ngram_draft_cap(256, 8, 1, None);
            assert_eq!(cap, Some(0));
            let max_k = adaptive_ngram_max_k(ModelArch::Qwen3, tier, 15, 256, 8, 1, None, true);
            assert_eq!(max_k, 0, "gate must disable adaptive spec for {tier:?}");
            let ctl = crate::spec::AdaptiveKController::new(tier, 8);
            assert_eq!(
                ctl.draft_k(max_k),
                0,
                "controller horizon must not bypass a closed gate"
            );
            assert!(sparse_moe_ngram_gated(256, 8, 1, 1, None));
        }
        // Dense and low-fanout fixtures are unconstrained by the gate.
        assert_eq!(sparse_moe_ngram_draft_cap(0, 0, 1, None), None);
        assert_eq!(sparse_moe_ngram_draft_cap(4, 2, 1, None), None);
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Qwen3, QuantTier::LowBit, 15, 4, 2, 1, None, true),
            QuantTier::LowBit.bounds().1
        );
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Qwen3, QuantTier::Q8_0, 15, 0, 0, 1, None, true),
            15
        );
        // Future verify-width graphs allow adaptive k up to the captured width.
        assert_eq!(sparse_moe_ngram_draft_cap(256, 8, 4, None), Some(3));
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Qwen3, QuantTier::Q8_0, 15, 256, 8, 4, None, true),
            3
        );
        assert_eq!(
            adaptive_ngram_max_k(
                ModelArch::Qwen3,
                QuantTier::LowBit,
                15,
                256,
                8,
                6,
                None,
                true
            ),
            5
        );
        // Explicit expert_budget or DUBU_SPEC_MOE_GATE=0 bypasses the gate cap.
        assert_eq!(
            adaptive_ngram_max_k(
                ModelArch::Qwen3,
                QuantTier::Q8_0,
                15,
                256,
                8,
                1,
                Some(8),
                true
            ),
            15
        );
        assert_eq!(
            adaptive_ngram_max_k(
                ModelArch::Qwen3,
                QuantTier::Q8_0,
                15,
                256,
                8,
                1,
                None,
                false
            ),
            15
        );
        // Verify-width cap still bounds Q8_0 to 15 when MAX_SPEC_VERIFY_K=16.
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Qwen3, QuantTier::Q8_0, 15, 0, 0, 1, None, true),
            15
        );
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Qwen3, QuantTier::Q8_0, 4, 0, 0, 1, None, true),
            4
        );
    }

    #[test]
    fn gemma4_adaptive_gate_caps_draft_k_to_seven_verify_k_eight() {
        // Gemma4 LowBit tier max 8 is tightened to draft k=7 (verify_k=8) because
        // verify_k >= 9 switches its Q8_0 projections/lm_head to GEMM.
        assert_eq!(
            adaptive_ngram_max_k(
                ModelArch::Gemma4,
                QuantTier::LowBit,
                15,
                0,
                0,
                1,
                None,
                true
            ),
            7
        );
        // The cap is model-intrinsic: a Q8_0-dominant Gemma4 has the same boundary.
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Gemma4, QuantTier::Q8_0, 15, 0, 0, 1, None, true),
            7
        );
        // Other architectures/tiers are unchanged.
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Qwen3, QuantTier::LowBit, 15, 0, 0, 1, None, true),
            8
        );
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Qwen3, QuantTier::Q8_0, 15, 0, 0, 1, None, true),
            15
        );
        // A tighter sparse-MoE or verify-width cap still wins over the model cap.
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Gemma4, QuantTier::LowBit, 4, 0, 0, 1, None, true),
            4
        );
        assert_eq!(
            adaptive_ngram_max_k(
                ModelArch::Gemma4,
                QuantTier::LowBit,
                15,
                256,
                8,
                4,
                None,
                true
            ),
            3
        );
        assert_eq!(
            adaptive_ngram_max_k(
                ModelArch::Gemma4,
                QuantTier::LowBit,
                15,
                256,
                8,
                1,
                None,
                true
            ),
            0
        );
    }

    #[test]
    fn long_context_single_pass_verify_gate_boundaries() {
        assert_eq!(SPLIT_KV_MIN_KV_SPAN, 64);
        // Verify positions are start_pos..start_pos+verify_len; batch-1 switches to
        // split-KV when the last position's KV span (position + 1) reaches 64.
        assert!(verify_context_single_pass_safe(0, 1));
        assert!(verify_context_single_pass_safe(0, 63));
        assert!(!verify_context_single_pass_safe(0, 64));
        assert!(verify_context_single_pass_safe(61, 2));
        assert!(!verify_context_single_pass_safe(62, 2));
        assert!(verify_context_single_pass_safe(62, 1));
        assert!(!verify_context_single_pass_safe(63, 1));
        assert_eq!(max_draft_within_single_pass_context(0), 62);
        assert_eq!(max_draft_within_single_pass_context(57), 5);
        assert_eq!(max_draft_within_single_pass_context(61), 1);
        assert_eq!(max_draft_within_single_pass_context(62), 0);
        assert_eq!(max_draft_within_single_pass_context(63), 0);
        assert_eq!(max_draft_within_single_pass_context(100), 0);
        assert!(verify_context_single_pass_safe(62, 1));
        for start_pos in 0..80usize {
            let cap = max_draft_within_single_pass_context(start_pos);
            if cap > 0 {
                assert!(verify_context_single_pass_safe(start_pos, 1 + cap));
            }
            // One more draft position than the cap is always unsafe.
            assert!(!verify_context_single_pass_safe(start_pos, 1 + cap + 1));
        }
        // Default 5-draft horizon stays exact through checkpoint 57 (positions 57..62)
        // and is unsafe from checkpoint 58 (last position 63 has KV span 64).
        assert!(verify_context_single_pass_safe(57, 1 + 5));
        assert!(!verify_context_single_pass_safe(58, 1 + 5));
    }

    #[test]
    fn direct_ngram_context_gate_checkpoint_61_allows_1_and_62_disables() {
        let effective = |arch: ModelArch, checkpoint: usize, requested: usize| {
            context_safe_verify_draft(checkpoint, clamp_draft_k_for_model(arch, requested))
        };
        // Gemma4 verify-width cap (draft k <= 7) still applies at short context.
        assert_eq!(clamp_draft_k_for_model(ModelArch::Gemma4, 8), 7);
        let gemma_short = effective(ModelArch::Gemma4, 0, 8);
        assert_eq!(gemma_short.draft_k, 7);
        assert!(
            !gemma_short.trimmed,
            "width cap is applied before context gate"
        );
        let gemma_k5 = effective(ModelArch::Gemma4, 0, 5);
        assert_eq!(gemma_k5.draft_k, 5);
        assert!(!gemma_k5.trimmed);
        // Default k=5 stays untouched through checkpoint 57; checkpoint 58 trims to k=4
        // (verified positions 58..62, largest KV span 63).
        for checkpoint in 0..=57 {
            let gate = effective(ModelArch::Gemma4, checkpoint, 5);
            assert_eq!(gate.draft_k, 5, "checkpoint {checkpoint}");
            assert!(!gate.trimmed);
        }
        let gate58 = effective(ModelArch::Gemma4, 58, 5);
        assert_eq!(gate58.draft_k, 4);
        assert!(gate58.trimmed);
        // Adaptive/capped horizon k=7 trims as it approaches the boundary.
        assert_eq!(effective(ModelArch::Gemma4, 56, 7).draft_k, 6);
        assert_eq!(effective(ModelArch::Gemma4, 57, 7).draft_k, 5);
        assert_eq!(effective(ModelArch::Gemma4, 60, 7).draft_k, 2);
        // Checkpoint 61 allows exactly k=1 (positions 61..62, max KV span 63).
        let gate61 = effective(ModelArch::Gemma4, 61, 7);
        assert_eq!(gate61.draft_k, 1);
        assert!(gate61.trimmed);
        let gate61_one = effective(ModelArch::Gemma4, 61, 1);
        assert_eq!(gate61_one.draft_k, 1);
        assert!(!gate61_one.trimmed);
        assert!(verify_context_single_pass_safe(61, 2));
        assert!(!verify_context_single_pass_safe(61, 3));
        // Checkpoint 62 disables direct-ngram speculation for every requested horizon.
        for requested in 1..=8usize {
            let gate = effective(ModelArch::Gemma4, 62, requested);
            assert_eq!(gate.draft_k, 0, "checkpoint 62 must disable k={requested}");
            assert!(gate.trimmed);
        }
        for checkpoint in 62..100 {
            assert_eq!(effective(ModelArch::Gemma4, checkpoint, 5).draft_k, 0);
            assert_eq!(effective(ModelArch::Gemma4, checkpoint, 8).draft_k, 0);
        }
        // Every effective raw-context draft horizon keeps 1 + draft_k verified
        // positions inside the single-pass envelope for Gemma4 and other arches.
        for checkpoint in 0..80usize {
            for requested in [1usize, 5, 7, 8] {
                for arch in [ModelArch::Gemma4, ModelArch::Qwen3, ModelArch::Llama] {
                    let eff = effective(arch, checkpoint, requested).draft_k;
                    assert!(eff <= requested);
                    if eff > 0 {
                        assert!(verify_context_single_pass_safe(checkpoint, 1 + eff));
                    }
                }
            }
        }
    }

    #[test]
    fn direct_ngram_context_gate_leaves_other_arch_horizons_unchanged() {
        // Only Gemma4 has a model verify-width cap; other architectures keep
        // their requested direct-ngram horizon unchanged.
        assert_eq!(clamp_draft_k_for_model(ModelArch::Gemma4, 15), 7);
        for arch in [
            ModelArch::Qwen3,
            ModelArch::Llama,
            ModelArch::Qwen2,
            ModelArch::Qwen3Moe,
            ModelArch::Mixtral,
            ModelArch::MuseGlimmer,
            ModelArch::NemoChonk,
            ModelArch::DeepSeekV41,
        ] {
            assert_eq!(clamp_draft_k_for_model(arch, 15), 15);
            assert_eq!(clamp_draft_k_for_model(arch, 8), 8);
            // Short-context direct ngram requests are untouched by the context gate.
            let gate5 = context_safe_verify_draft(0, 5);
            assert_eq!(gate5.draft_k, 5);
            assert!(!gate5.trimmed);
            let gate8 = context_safe_verify_draft(54, 8);
            assert_eq!(gate8.draft_k, 8);
            assert!(!gate8.trimmed);
            // Other architectures share the verify-attention risk at the boundary,
            // so the context gate trims/disables them identically.
            assert_eq!(context_safe_verify_draft(61, 5).draft_k, 1);
            assert_eq!(context_safe_verify_draft(62, 5).draft_k, 0);
        }
        // Adaptive ngram bounds for non-Gemma4 architectures stay unchanged.
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Qwen3, QuantTier::LowBit, 15, 0, 0, 1, None, true),
            8
        );
        assert_eq!(
            adaptive_ngram_max_k(ModelArch::Qwen3, QuantTier::Q8_0, 15, 0, 0, 1, None, true),
            15
        );
        assert_eq!(
            adaptive_ngram_max_k(
                ModelArch::Gemma4,
                QuantTier::LowBit,
                15,
                0,
                0,
                1,
                None,
                true
            ),
            7
        );
    }
}
