//! Logit bias and repetition/frequency/presence penalties (llama.cpp / OpenAI semantics).

use std::collections::HashMap;

/// Apply additive `(token_id, bias)` adjustments, skipping out-of-range IDs and non-finite logits.
pub(super) fn apply_logit_bias(logits: &mut [f32], biases: &[(u32, f32)]) {
    for &(tok_id, bias) in biases {
        if let Some(slot) = logits.get_mut(tok_id as usize)
            && slot.is_finite()
        {
            if bias.is_infinite() && bias.is_sign_negative() {
                *slot = f32::NEG_INFINITY;
            } else if bias.is_finite() {
                *slot += bias;
            }
        }
    }
}

/// Apply repetition (multiplicative), frequency (count-scaled additive), and presence penalties.
pub(super) fn apply_penalties(
    logits: &mut [f32],
    recent_tokens: &[u32],
    last_n: usize,
    rep_penalty: f32,
    freq_penalty: f32,
    pres_penalty: f32,
) {
    let has_rep = rep_penalty.is_finite() && (rep_penalty - 1.0).abs() > f32::EPSILON;
    let has_freq = freq_penalty.is_finite() && freq_penalty != 0.0;
    let has_pres = pres_penalty.is_finite() && pres_penalty != 0.0;
    if (!has_rep && !has_freq && !has_pres) || last_n == 0 || recent_tokens.is_empty() {
        return;
    }

    let start = recent_tokens.len().saturating_sub(last_n);
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for &tok in &recent_tokens[start..] {
        *counts.entry(tok).or_insert(0) += 1;
    }

    for (tok, count) in counts {
        let Some(slot) = logits.get_mut(tok as usize) else {
            continue;
        };
        if !slot.is_finite() {
            continue;
        }
        if has_rep && rep_penalty > 0.0 {
            if *slot <= 0.0 {
                *slot *= rep_penalty;
            } else {
                *slot /= rep_penalty;
            }
        }
        if has_freq {
            *slot -= (count as f32) * freq_penalty;
        }
        if has_pres {
            *slot -= pres_penalty;
        }
    }
}
