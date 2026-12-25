//! Don't Repeat Yourself (DRY) n-gram sequence repetition penalty.

use std::collections::{HashMap, HashSet};

/// Penalize candidate tokens that extend a recently observed suffix match beyond `allowed_length`.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_dry(
    logits: &mut [f32],
    recent_tokens: &[u32],
    multiplier: f32,
    base: f32,
    allowed_length: usize,
    penalty_last_n: isize,
    breakers: &HashSet<u32>,
) {
    if !multiplier.is_finite()
        || multiplier <= 0.0
        || penalty_last_n == 0
        || recent_tokens.len() < 2
    {
        return;
    }
    let window_len = if penalty_last_n < 0 {
        recent_tokens.len()
    } else {
        (penalty_last_n as usize).min(recent_tokens.len())
    };
    let window = &recent_tokens[recent_tokens.len() - window_len..];
    let last_idx = window.len() - 1;
    let last_tok = window[last_idx];
    if breakers.contains(&last_tok) {
        return;
    }

    let eff_base = if base.is_finite() && base > 1.0 {
        base
    } else {
        1.75
    };
    let allowed = allowed_length.max(1);
    let mut max_match: HashMap<u32, usize> = HashMap::new();

    for i in (0..last_idx).rev() {
        if window[i] != last_tok {
            continue;
        }
        let next_tok = window[i + 1];
        if breakers.contains(&next_tok) {
            continue;
        }
        let mut match_len = 1usize;
        while match_len <= i {
            let a = window[i - match_len];
            let b = window[last_idx - match_len];
            if a != b || breakers.contains(&a) {
                break;
            }
            match_len += 1;
        }
        let entry = max_match.entry(next_tok).or_insert(0);
        if match_len > *entry {
            *entry = match_len;
        }
    }

    for (tok, len) in max_match {
        if len >= allowed
            && let Some(slot) = logits.get_mut(tok as usize)
            && slot.is_finite()
        {
            let exp = (len - allowed) as f32;
            let penalty = multiplier * eff_base.powf(exp);
            if penalty.is_finite() {
                *slot -= penalty;
            }
        }
    }
}
