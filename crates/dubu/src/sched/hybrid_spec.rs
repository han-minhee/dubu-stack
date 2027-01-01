//! Allocation-free-compatible controller coordinating the HybridSpec core:
//! dynamic verification length, router-boundary pruning, block-parallel GDN rebuild planning,
//! and the gated incremental suffix-automaton drafter.

use std::collections::BTreeSet;

use crate::models::speculative_hybrid::{
    DynamicVerifyLengthSelector, GdnRebuildPlan, GdnStateRebuildPlanner,
    IncrementalSuffixAutomaton, RouterBoundaryPlan, RouterBoundaryVerifier, SuffixAutomatonConfig,
    VerifyCostModel, VerifyLengthDecision,
};

/// Non-allocating steady-state telemetry for [`crate::sched::ExecutionScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HybridSpecTelemetry {
    pub decode_steps: u64,
    pub routed_expert_dispatches: u64,
    pub cpu_fallback_experts: u64,
    pub staged_experts: u64,
}

/// Complete plan for one HybridSpec verification step.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridSpecStepPlan {
    pub verify_len_decision: VerifyLengthDecision,
    pub draft_tokens: Vec<u32>,
    pub boundary_plan: RouterBoundaryPlan,
    pub gdn_plan: GdnRebuildPlan,
    pub drafter_gate_active: bool,
}

/// High-level HybridSpec step coordinator used by the decode scheduler.
#[derive(Debug, Clone)]
pub struct HybridSpecController {
    pub selector: DynamicVerifyLengthSelector,
    pub router_verifier: RouterBoundaryVerifier,
    pub drafter: IncrementalSuffixAutomaton,
    gdn_shape: (usize, usize, usize),
    gdn_chunk_size: usize,
    cold_ema_beta: f64,
}

impl HybridSpecController {
    pub fn new(
        cost_model: VerifyCostModel,
        sam_config: SuffixAutomatonConfig,
        gdn_shape: (usize, usize, usize),
        gdn_chunk_size: usize,
    ) -> Self {
        Self {
            selector: DynamicVerifyLengthSelector::new(cost_model),
            router_verifier: RouterBoundaryVerifier::new(),
            drafter: IncrementalSuffixAutomaton::new(sam_config),
            gdn_shape,
            gdn_chunk_size: gdn_chunk_size.max(1),
            cold_ema_beta: 0.2,
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(
            VerifyCostModel::default(),
            SuffixAutomatonConfig::default(),
            (4, 8, 8),
            8,
        )
    }

    /// Plan one verification step:
    /// 1. select optimal verification length `L*`,
    /// 2. propose suffix-automaton drafts (subject to the rolling gate),
    /// 3. prune cold-expert boundary tokens with stage-1 router-only inspection,
    /// 4. plan block-parallel GDN verification for the kept suffix.
    pub fn plan_verify_step(
        &mut self,
        context: &[u32],
        draft_routes: &[&[u32]],
        active_experts: &BTreeSet<u32>,
        seq_len_before: usize,
        max_draft_tokens: usize,
    ) -> HybridSpecStepPlan {
        let verify_len_decision = self.selector.select();
        let optimal_len = verify_len_decision.optimal_len;
        let request = if max_draft_tokens == 0 {
            optimal_len.saturating_add(1)
        } else {
            max_draft_tokens
        };
        let proposal = self.drafter.propose(context, request.max(1));
        let drafter_gate_active = proposal.gate_active;
        let draft_tokens = proposal.emitted;
        let max_verify_routes = draft_tokens.len().min(optimal_len.saturating_add(1));
        let bounded_routes = &draft_routes[..draft_routes.len().min(max_verify_routes)];
        let boundary_plan = self
            .router_verifier
            .plan(bounded_routes, active_experts, optimal_len);
        let verify_len = boundary_plan.kept_len;
        let (n_heads, key_dim, val_dim) = self.gdn_shape;
        let gdn_plan = GdnStateRebuildPlanner::plan(
            seq_len_before,
            verify_len,
            n_heads,
            key_dim,
            val_dim,
            self.gdn_chunk_size,
        );
        HybridSpecStepPlan {
            verify_len_decision,
            draft_tokens,
            boundary_plan,
            gdn_plan,
            drafter_gate_active,
        }
    }

    /// Update acceptance EMA, rolling suffix-automaton gate, and cold-expert stall EWMA from
    /// an observed verification outcome.
    pub fn record_verify_outcome(
        &mut self,
        proposed: usize,
        accepted: usize,
        observed_cold_expert_prob: f64,
        observed_stall_ms: f64,
    ) {
        self.selector.record_step(proposed, accepted);
        self.selector.update_cold_miss_model(
            observed_cold_expert_prob,
            observed_stall_ms,
            self.cold_ema_beta,
        );
        self.drafter.record_step(proposed, accepted);
    }

    /// Record a shadow-probe outcome without emitting speculative drafts.
    pub fn shadow_record_step(&mut self, proposed: usize, accepted: usize) {
        self.drafter.shadow_record_step(proposed, accepted);
    }

    /// Run a shadow probe that scores a raw draft against actual continuations and updates the
    /// rolling gate.
    pub fn check_shadow_hit(
        &mut self,
        context: &[u32],
        max_draft: usize,
        actual_continuation: &[u32],
    ) -> (usize, usize) {
        self.drafter
            .check_shadow_hit(context, max_draft, actual_continuation)
    }

    /// Reset the rolling gate window and re-enable the drafter.
    pub fn reset_gate(&mut self) {
        self.drafter.reset_gate();
    }
}

impl Default for HybridSpecController {
    fn default() -> Self {
        Self::with_defaults()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::speculative_hybrid::{DynamicVerifyLengthSelector, SuffixAutomatonConfig};

    #[test]
    fn controller_plans_step_and_updates_ema_gate_and_cold_cost() {
        let mut controller = HybridSpecController::new(
            VerifyCostModel {
                base_target_ms: 2.0,
                marginal_token_ms: 0.05,
                expected_cold_miss_ms_per_token: 0.2,
                draft_step_ms: 0.08,
                max_draft: 8,
            },
            SuffixAutomatonConfig {
                max_draft: 4,
                min_match_len: 2,
                ..SuffixAutomatonConfig::default()
            },
            (4, 8, 8),
            2,
        );
        controller
            .drafter
            .ingest_tokens(&[1u32, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]);
        let active = BTreeSet::from([1u32, 2, 3, 4]);
        let r: &[u32] = &[1, 2];
        let routes = [r, r, r, r];
        let plan = controller.plan_verify_step(&[1, 2, 3], &routes, &active, 10, 4);
        assert!(plan.drafter_gate_active);
        assert_eq!(plan.draft_tokens, vec![4, 1, 2, 3]);
        // Verification routes are bounded to `L* + 1` (with default alpha=0.5, L*=2 -> 3).
        let expected_bound = plan
            .draft_tokens
            .len()
            .min(plan.verify_len_decision.optimal_len + 1);
        assert_eq!(expected_bound, 3);
        assert_eq!(plan.boundary_plan.kept_len, 3);
        assert_eq!(plan.boundary_plan.pruned_len, 0);
        assert_eq!(plan.gdn_plan.seq_len_before, 10);
        assert_eq!(plan.gdn_plan.verify_len, 3);
        assert_eq!(plan.gdn_plan.chunk_ranges, vec![0..2, 2..3]);
        assert_eq!(plan.gdn_plan.planned_verify_state_writes, 0);
        assert!(plan.verify_len_decision.estimated_tok_per_s.is_finite());

        let alpha_before = controller.selector.alpha();
        controller.record_verify_outcome(4, 4, 0.5, 20.0);
        assert!(controller.selector.alpha() > alpha_before);
        assert_eq!(controller.drafter.rolling_window_len, 1);
        assert_eq!(controller.drafter.rolling_hit_rate, 1.0);
        // EWMA cold cost: 0.8 * 0.2 + 0.2 * (0.5 * 20.0) = 2.16.
        assert!((controller.selector.cost.expected_cold_miss_ms_per_token - 2.16).abs() < 1e-9);

        for _ in 0..16 {
            controller.record_verify_outcome(0, 0, 0.0, 0.0);
        }
        assert_eq!(controller.drafter.rolling_window_len, 16);
        assert!(controller.drafter.rolling_hit_rate <= 0.15);
        assert!(!controller.drafter.gate_active);
        let suppressed = controller.plan_verify_step(&[1, 2, 3], &routes, &active, 10, 4);
        assert!(!suppressed.drafter_gate_active);
        assert!(suppressed.draft_tokens.is_empty());
        assert_eq!(suppressed.boundary_plan.kept_len, 0);
        assert_eq!(suppressed.gdn_plan.verify_len, 0);

        controller.shadow_record_step(4, 4);
        assert!(controller.drafter.gate_active);
        assert!(controller.drafter.rolling_hit_rate > 0.15);
        controller.reset_gate();
        assert!(controller.drafter.gate_active);
        assert_eq!(controller.drafter.rolling_window_len, 0);

        // Explicit selector reset remains ergonomic for external callers.
        controller.selector =
            DynamicVerifyLengthSelector::with_alpha(controller.selector.cost.clone(), 0.75);
        assert!((controller.selector.alpha() - 0.75).abs() < 1e-12);
    }
}
