//! Mirostat v2 adaptive-entropy sampling state machine.

use crate::engine::LcgRng;

/// Per-sequence state for Mirostat v2 sampling (`mu` initialized to `2 * tau`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MirostatV2State {
    pub mu: f32,
}

impl MirostatV2State {
    pub fn new(tau: f32) -> Self {
        let eff_tau = if tau.is_finite() { tau.max(0.1) } else { 5.0 };
        Self { mu: 2.0 * eff_tau }
    }
}

/// Sample one token from descending `(token_id, probability)` pairs using Mirostat v2.
pub(super) fn sample_mirostat_v2(
    probs: &[(u32, f32)],
    tau: f32,
    eta: f32,
    state: &mut MirostatV2State,
    rng: &mut LcgRng,
) -> u32 {
    if probs.is_empty() {
        return 0;
    }
    let mut kept = Vec::with_capacity(probs.len());
    for &(id, p) in probs {
        let surprisal = -p.max(1e-12).log2();
        if surprisal <= state.mu || kept.is_empty() {
            kept.push((id, p));
        } else {
            break;
        }
    }
    let sum: f32 = kept.iter().map(|(_, p)| *p).sum();
    let r = rng.next_f32() * sum;
    let mut acc = 0.0f32;
    let mut chosen = kept[0];
    for &entry in &kept {
        acc += entry.1;
        if acc >= r {
            chosen = entry;
            break;
        }
    }
    let p_norm = if sum > 0.0 {
        (chosen.1 / sum).max(1e-12)
    } else {
        1.0
    };
    let observed_surprise = -p_norm.log2();
    let eff_tau = if tau.is_finite() { tau } else { 5.0 };
    let eff_eta = if eta.is_finite() { eta } else { 0.1 };
    state.mu -= eff_eta * (observed_surprise - eff_tau);
    chosen.0
}
