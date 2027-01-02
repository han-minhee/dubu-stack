use super::*;

// 1. Dynamic verification length selector
// ---------------------------------------------------------------------------

/// Analytical per-token cost model consumed by [`DynamicVerifyLengthSelector`].
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyCostModel {
    /// Fixed dense/attention/GDN layer pass cost.
    pub base_target_ms: f64,
    /// Marginal per-token compute cost.
    pub marginal_token_ms: f64,
    /// Marginal expected cold-expert load cost per verified token.
    pub expected_cold_miss_ms_per_token: f64,
    /// Drafter proposal cost per drafted token.
    pub draft_step_ms: f64,
    /// Hard cap on drafted verification length.
    pub max_draft: usize,
}

impl Default for VerifyCostModel {
    fn default() -> Self {
        Self {
            base_target_ms: 2.0,
            marginal_token_ms: 0.05,
            expected_cold_miss_ms_per_token: 0.2,
            draft_step_ms: 0.08,
            max_draft: 15,
        }
    }
}

/// Decision emitted by [`DynamicVerifyLengthSelector::select`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifyLengthDecision {
    pub optimal_len: usize,
    pub expected_accepted: f64,
    pub estimated_step_ms: f64,
    pub estimated_tok_per_s: f64,
    pub baseline_tok_per_s: f64,
}

/// Selects the verification length maximizing expected accepted tokens per millisecond.
///
/// Tracks an EMA acceptance rate `alpha` plus per-position conditional survival probabilities
/// `p_accept(k)`. Expected accepted tokens for length `L`:
///
/// ```text
/// E[accepted(L)] = 1 + sum_{k=1..=L} prod_{j=1..=k} p_accept(j)
/// ```
///
/// divided by `base_target_ms + (L + 1) * marginal_token_ms
/// + L * expected_cold_miss_ms_per_token + L * draft_step_ms`.
#[derive(Debug, Clone)]
pub struct DynamicVerifyLengthSelector {
    pub cost: VerifyCostModel,
    pub alpha: f64,
    ema_beta: f64,
    p_accept: Vec<f64>,
    updates: u64,
}

impl DynamicVerifyLengthSelector {
    /// Construct a selector with initial uniform acceptance `0.5`.
    pub fn new(cost: VerifyCostModel) -> Self {
        let max_draft = cost.max_draft.min(256);
        let mut selector = Self {
            cost: VerifyCostModel { max_draft, ..cost },
            alpha: 0.5,
            ema_beta: 0.2,
            p_accept: vec![0.5; max_draft + 1],
            updates: 0,
        };
        selector.reset_position_curve(0.5);
        selector
    }

    /// Construct a selector with an explicit uniform initial acceptance `alpha`.
    pub fn with_alpha(cost: VerifyCostModel, alpha: f64) -> Self {
        let mut selector = Self::new(cost);
        let a = sanitize_unit(alpha);
        selector.alpha = a;
        selector.reset_position_curve(a);
        selector
    }

    /// Set the EMA mixing weight used by [`Self::record_step`].
    pub fn set_ema_beta(&mut self, beta: f64) {
        self.ema_beta = if beta.is_finite() {
            beta.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Current acceptance rate EMA.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Conditional acceptance probability for position `k` (1-indexed).
    pub fn p_accept(&self, k: usize) -> f64 {
        if k == 0 || k >= self.p_accept.len() {
            return self.alpha;
        }
        self.p_accept[k]
    }

    /// Number of recorded verification steps.
    pub fn updates(&self) -> u64 {
        self.updates
    }

    /// Reset the per-position survival curve to a uniform value.
    pub fn reset_position_curve(&mut self, alpha: f64) {
        let a = sanitize_unit(alpha);
        self.p_accept.fill(a);
        self.p_accept[0] = 1.0;
    }

    /// Update acceptance EMA and per-position conditional survival probabilities.
    pub fn record_step(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        let proposed_clamped = proposed.min(self.cost.max_draft);
        let accepted_clamped = accepted.min(proposed);
        let obs = accepted_clamped as f64 / proposed as f64;
        let beta = self.ema_beta;
        self.alpha = (1.0 - beta) * self.alpha + beta * obs;
        self.alpha = sanitize_unit(self.alpha);

        // Conditional survival update: positions 1..=accepted succeeded, position
        // accepted+1 was reached and failed; positions beyond were not reached.
        let max_draft = self
            .cost
            .max_draft
            .min(self.p_accept.len().saturating_sub(1));
        let upper = accepted_clamped
            .saturating_add(1)
            .min(proposed_clamped)
            .min(max_draft);
        if upper >= 1 {
            for (offset, slot) in self.p_accept[1..=upper].iter_mut().enumerate() {
                let k = offset + 1;
                let hit = if k <= accepted_clamped { 1.0 } else { 0.0 };
                let prev = *slot;
                *slot = sanitize_unit((1.0 - beta) * prev + beta * hit);
            }
        }
        self.updates = self.updates.saturating_add(1);
    }

    /// Update the expected cold-miss marginal cost from observed activation probability and
    /// stall latency using an EWMA.
    pub fn update_cold_miss_model(
        &mut self,
        cold_activation_prob: f64,
        stall_latency_ms: f64,
        ema_beta: f64,
    ) {
        let prob = sanitize_unit(cold_activation_prob);
        let stall = sanitize_nonneg_finite(stall_latency_ms);
        let observed = prob * stall;
        let beta = if ema_beta.is_finite() {
            ema_beta.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let prev = sanitize_nonneg_finite(self.cost.expected_cold_miss_ms_per_token);
        let next = (1.0 - beta) * prev + beta * observed;
        self.cost.expected_cold_miss_ms_per_token = sanitize_nonneg_finite(next);
    }

    /// Exact geometric expectation for uniform acceptance rate `alpha`.
    pub fn geometric_expected_accepted(alpha: f64, len: usize) -> f64 {
        let a = sanitize_unit(alpha);
        if a == 0.0 {
            return 1.0;
        }
        if (1.0 - a).abs() <= 1e-12 {
            return 1.0 + len as f64;
        }
        let exp = len as f64 + 1.0;
        1.0 + (a - a.powf(exp)) / (1.0 - a)
    }

    /// Expected accepted tokens for verification length `len` under the tracked position curve.
    pub fn expected_accepted(&self, len: usize) -> f64 {
        let max_draft = self
            .cost
            .max_draft
            .min(self.p_accept.len().saturating_sub(1));
        let l = len.min(max_draft);
        let mut sum = 0.0;
        let mut survival = 1.0;
        for k in 1..=l {
            survival *= self.p_accept(k).clamp(0.0, 1.0);
            sum += survival;
        }
        1.0 + sum
    }

    /// Estimated wall time in milliseconds for verification length `len`.
    pub fn total_step_ms(&self, len: usize) -> f64 {
        let base = sanitize_nonneg_finite(self.cost.base_target_ms);
        let marginal = sanitize_nonneg_finite(self.cost.marginal_token_ms);
        let cold = sanitize_nonneg_finite(self.cost.expected_cold_miss_ms_per_token);
        let draft = sanitize_nonneg_finite(self.cost.draft_step_ms);
        let l = len as f64;
        let total = base + (l + 1.0) * marginal + l * cold + l * draft;
        if total.is_finite() { total } else { f64::MAX }
    }

    /// Select `L* in 0..=max_draft` maximizing expected accepted tokens per millisecond.
    pub fn select(&self) -> VerifyLengthDecision {
        let max_draft = self
            .cost
            .max_draft
            .min(self.p_accept.len().saturating_sub(1));
        let baseline_ms = self.total_step_ms(0);
        let baseline_eff_ms = baseline_ms.max(MIN_STEP_MS);
        let baseline_expected = self.expected_accepted(0);
        let baseline_tok_per_s = baseline_expected * 1000.0 / baseline_eff_ms;

        let mut best_len = 0usize;
        let mut best_expected = baseline_expected;
        let mut best_ms = baseline_ms;
        let mut best_efficiency = baseline_expected / baseline_eff_ms;

        for len in 1..=max_draft {
            let expected = self.expected_accepted(len);
            let total_ms = self.total_step_ms(len);
            let efficiency = expected / total_ms.max(MIN_STEP_MS);
            if efficiency > best_efficiency {
                best_len = len;
                best_expected = expected;
                best_ms = total_ms;
                best_efficiency = efficiency;
            }
        }

        let estimated_tok_per_s = best_expected * 1000.0 / best_ms.max(MIN_STEP_MS);
        VerifyLengthDecision {
            optimal_len: best_len,
            expected_accepted: best_expected,
            estimated_step_ms: best_ms,
            estimated_tok_per_s,
            baseline_tok_per_s,
        }
    }
}
