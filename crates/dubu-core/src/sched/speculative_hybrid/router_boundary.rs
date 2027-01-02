use super::*;

// ---------------------------------------------------------------------------
// 2. Two-stage router-boundary verification
// ---------------------------------------------------------------------------

/// Router-boundary pruning outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterBoundaryPlan {
    /// Number of leading draft tokens kept for full target verification.
    pub kept_len: usize,
    /// Number of trailing draft tokens pruned before expert GEMMs run.
    pub pruned_len: usize,
    /// True if pruning was triggered by a cold expert at or beyond the configured boundary.
    pub pruned_boundary_for_cold_expert: bool,
    /// Unique cold experts avoided by pruning.
    pub avoided_cold_experts: Vec<u32>,
    /// Sorted union of resident active experts and all experts of kept tokens.
    pub active_experts_union: Vec<u32>,
}

/// Configurable stage-1 router-boundary verifier.
///
/// `draft_routes[i]` lists the top-k expert selections for speculative position `i`, where
/// position `0` is the first drafted token after the already-verified pivot token (the pivot
/// token itself is not part of `draft_routes`). With `target_len = L*`, the default threshold
/// is `L*`: positions `0..L*` are always kept (so the `L*` verified drafts all run their true
/// experts), and position `L*` (the `(L* + 1)`-th token) is the boundary candidate. It is kept
/// only when every routed expert is already in the union of active experts and kept-prefix
/// experts; otherwise it and everything after it are pruned before expert GEMMs.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RouterBoundaryVerifier {
    pub prune_on_first_cold_after: Option<usize>,
}

impl RouterBoundaryVerifier {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_threshold(threshold: usize) -> Self {
        Self {
            prune_on_first_cold_after: Some(threshold),
        }
    }

    /// Plan verification using this verifier's configured threshold.
    pub fn plan(
        &self,
        draft_routes: &[&[u32]],
        active_experts: &BTreeSet<u32>,
        target_len: usize,
    ) -> RouterBoundaryPlan {
        plan_router_boundary_verify(
            draft_routes,
            active_experts,
            target_len,
            self.prune_on_first_cold_after,
        )
    }
}

/// Plan router-boundary verification.
///
/// Stage 1 is router-only and performs zero expert GEMMs. Positions `< threshold` (default
/// `target_len`) are always kept unconditionally. From `threshold` onward, positions are kept
/// only while all routed experts already belong to `active_experts` union kept-prefix experts;
/// the first token requiring a cold expert triggers pruning of itself and all later tokens.
///
/// Exact greedy parity invariant: kept tokens execute all true top-k experts unmodified, so
/// truncating the suffix cannot alter any kept token's logits or greedy argmax.
pub fn plan_router_boundary_verify(
    draft_routes: &[&[u32]],
    active_experts: &BTreeSet<u32>,
    target_len: usize,
    prune_on_first_cold_after: Option<usize>,
) -> RouterBoundaryPlan {
    let threshold = prune_on_first_cold_after.unwrap_or(target_len);
    let mut union = active_experts.clone();
    let mut kept_len = 0usize;
    let mut pruned_boundary_for_cold_expert = false;
    let mut avoided = BTreeSet::new();

    for (idx, routes) in draft_routes.iter().enumerate() {
        if idx < threshold {
            for &expert in *routes {
                union.insert(expert);
            }
            kept_len = idx + 1;
        } else {
            let cold: Vec<u32> = routes
                .iter()
                .copied()
                .filter(|expert| !union.contains(expert))
                .collect();
            if !cold.is_empty() {
                pruned_boundary_for_cold_expert = true;
                for expert in cold {
                    avoided.insert(expert);
                }
                break;
            }
            for &expert in *routes {
                union.insert(expert);
            }
            kept_len = idx + 1;
        }
    }

    let total = draft_routes.len();
    let pruned_len = total.saturating_sub(kept_len);
    RouterBoundaryPlan {
        kept_len,
        pruned_len,
        pruned_boundary_for_cold_expert,
        avoided_cold_experts: avoided.into_iter().collect(),
        active_experts_union: union.into_iter().collect(),
    }
}
