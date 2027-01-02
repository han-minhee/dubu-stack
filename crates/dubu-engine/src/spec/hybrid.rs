//! Live engine bridge for `dubu_core::sched::{HybridSpecController, IncrementalSuffixAutomaton}`.
//!
//! Replaces repeated O(N) tail scans in `generate/stream.rs` with an O(1)-amortized incremental
//! suffix automaton (SAM) backed by online acceptance/cost control.

use std::collections::BTreeSet;

use dubu_core::sched::speculative_hybrid::{
    IncrementalSuffixAutomaton, SuffixAutomatonConfig, VerifyLengthDecision,
};
use dubu_core::sched::{HybridSpecController, HybridSpecStepPlan};

/// Engine-side drafter pairing an [`IncrementalSuffixAutomaton`] with a [`HybridSpecController`].
#[derive(Debug)]
pub struct HybridSpecDrafter {
    controller: HybridSpecController,
    sam_config: SuffixAutomatonConfig,
    ingested_len: usize,
}

impl HybridSpecDrafter {
    /// Construct a drafter bounded to `max_draft` tokens per step.
    pub fn new(max_draft: usize) -> Self {
        let cfg = SuffixAutomatonConfig {
            max_draft: max_draft.max(1),
            min_match_len: 2,
            activation_threshold: 0.0,
            ..SuffixAutomatonConfig::default()
        };
        Self {
            controller: HybridSpecController::new(
                dubu_core::sched::speculative_hybrid::VerifyCostModel::default(),
                cfg.clone(),
                (4, 8, 8),
                8,
            ),
            sam_config: cfg,
            ingested_len: 0,
        }
    }

    /// Incrementally feed any newly observed tokens into the SAM.
    pub fn sync_history(&mut self, all_tokens: &[u32]) {
        if all_tokens.len() < self.ingested_len {
            // Sequence reset / rolled back past ingested cursor: rebuild the automaton
            // so stale states/transitions from the discarded branch cannot leak drafts.
            self.controller.drafter = IncrementalSuffixAutomaton::new(self.sam_config.clone());
            self.ingested_len = 0;
        }
        if self.ingested_len < all_tokens.len() {
            self.controller
                .drafter
                .ingest_tokens(&all_tokens[self.ingested_len..]);
            self.ingested_len = all_tokens.len();
        }
    }

    /// Plan one verification step using the hybrid cost/acceptance controller.
    pub fn plan_step(
        &mut self,
        context: &[u32],
        draft_routes: &[&[u32]],
        active_experts: &BTreeSet<u32>,
        seq_len_before: usize,
        max_draft: usize,
    ) -> HybridSpecStepPlan {
        self.sync_history(context);
        self.controller.plan_verify_step(
            context,
            draft_routes,
            active_experts,
            seq_len_before,
            max_draft,
        )
    }

    /// Propose up to `max_draft` continuation tokens via the incremental suffix automaton.
    pub fn propose(&mut self, all_tokens: &[u32], max_draft: usize) -> Option<Vec<u32>> {
        if max_draft == 0 || all_tokens.len() < 2 {
            return None;
        }
        self.sync_history(all_tokens);
        let prop = self.controller.drafter.propose(all_tokens, max_draft);
        if prop.emitted.is_empty() {
            None
        } else {
            Some(prop.emitted)
        }
    }

    /// Record the outcome of a speculative verification step to tune future draft lengths.
    pub fn record_outcome(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        self.controller
            .record_verify_outcome(proposed, accepted, 0.0, 0.0);
    }

    pub fn select_verify_len(&self) -> VerifyLengthDecision {
        self.controller.selector.select()
    }

    pub fn proposals(&self) -> u64 {
        self.controller.drafter.proposals()
    }

    pub fn lookups(&self) -> u64 {
        self.controller.drafter.lookups()
    }

    pub fn raw_sam(&self) -> &IncrementalSuffixAutomaton {
        &self.controller.drafter
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_spec_drafter_proposes_repeating_suffix_in_order() {
        let mut drafter = HybridSpecDrafter::new(6);
        let history = [10u32, 20, 30, 40, 50, 99, 10, 20, 30];
        let draft = drafter.propose(&history, 4).expect("expected SAM draft");
        assert_eq!(&draft[..2], &[40, 50]);
        drafter.record_outcome(draft.len(), 2);
        assert!(drafter.lookups() >= 1);
        assert!(drafter.proposals() >= 1);
    }

    #[test]
    fn hybrid_spec_drafter_handles_empty_and_short_context() {
        let mut drafter = HybridSpecDrafter::new(4);
        assert!(drafter.propose(&[], 4).is_none());
        assert!(drafter.propose(&[7], 4).is_none());
        assert!(drafter.propose(&[7, 8, 9], 0).is_none());
    }

    #[test]
    fn hybrid_spec_drafter_rollback_rebuilds_clean_sam() {
        let mut drafter = HybridSpecDrafter::new(4);
        let discarded = [10u32, 20, 30, 40, 50, 60];
        drafter.sync_history(&discarded);
        assert_eq!(drafter.raw_sam().history_len(), discarded.len());

        // Shorter context triggers a full SAM rebuild, not just a gate reset.
        let fresh = [10u32, 20, 30];
        assert!(drafter.propose(&fresh, 4).is_none());
        assert_eq!(drafter.raw_sam().history_len(), fresh.len());
    }
}
