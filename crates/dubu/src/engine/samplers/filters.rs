//! Token candidate filters (Top-N-Sigma, Min-P, Typical-P, XTC, Dynatemp) and raw logprobs.

use crate::engine::LcgRng;
use crate::engine::samplers::TopLogprob;

/// Keep only candidates within `n_sigma` standard deviations below the maximum finite logit.
pub(super) fn apply_top_n_sigma(pairs: &mut Vec<(u32, f32)>, n_sigma: f32) {
    if !n_sigma.is_finite() || n_sigma <= 0.0 || pairs.len() <= 1 {
        return;
    }
    let n = pairs.len() as f64;
    let mean = pairs.iter().map(|(_, v)| *v as f64).sum::<f64>() / n;
    let var = pairs
        .iter()
        .map(|(_, v)| {
            let d = *v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt() as f32;
    if std <= 0.0 || !std.is_finite() {
        return;
    }
    let max_logit = pairs[0].1;
    let threshold = max_logit - n_sigma * std;
    let keep_len = pairs.iter().take_while(|(_, v)| *v >= threshold).count();
    pairs.truncate(keep_len.max(1));
}

/// Compute entropy-scaled effective temperature over sorted `(token_id, logit)` pairs.
pub(super) fn effective_dynatemp(
    pairs: &[(u32, f32)],
    base_temp: f32,
    range: f32,
    exp: f32,
) -> f32 {
    let base = if base_temp.is_finite() {
        base_temp.max(1e-5)
    } else {
        1.0
    };
    if !range.is_finite() || range <= 0.0 || pairs.len() <= 1 {
        return base;
    }
    let max_l = pairs[0].1;
    let inv_t = 1.0 / base;
    let mut sum = 0.0f64;
    let mut exps = Vec::with_capacity(pairs.len());
    for &(_, l) in pairs {
        let e = (((l - max_l) * inv_t).exp()) as f64;
        exps.push(e);
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return base;
    }
    let mut entropy = 0.0f64;
    for e in exps {
        let p = e / sum;
        if p > 0.0 {
            entropy -= p * p.ln();
        }
    }
    let max_h = (pairs.len() as f64).ln().max(1e-9);
    let norm_h = (entropy / max_h).clamp(0.0, 1.0);
    let eff_exp = if exp.is_finite() && exp > 0.0 {
        exp as f64
    } else {
        1.0
    };
    let min_t = (base - range).max(0.0);
    let max_t = base + range;
    (min_t as f64 + (max_t - min_t) as f64 * norm_h.powf(eff_exp)).max(1e-5) as f32
}

/// Keep probabilities `>= min_p * max_prob` (always keeping at least the top candidate).
pub(super) fn apply_min_p(probs: &mut Vec<(u32, f32)>, min_p: f32) {
    if !min_p.is_finite() || min_p <= 0.0 || probs.len() <= 1 {
        return;
    }
    let max_p = probs[0].1;
    let first = probs[0];
    let thresh = min_p * max_p;
    probs.retain(|&(_, p)| p >= thresh);
    if probs.is_empty() {
        probs.push(first);
    }
}

/// Locally typical sampling: retain tokens closest to distribution entropy up to `typical_p`.
pub(super) fn apply_typical_p(probs: &mut Vec<(u32, f32)>, typical_p: f32) {
    if !typical_p.is_finite() || typical_p >= 1.0 || probs.len() <= 1 {
        return;
    }
    let entropy: f32 = probs
        .iter()
        .map(|&(_, p)| if p > 0.0 { -p * p.ln() } else { 0.0 })
        .sum();
    probs.sort_by(|a, b| {
        let da = (-a.1.max(1e-12).ln() - entropy).abs();
        let db = (-b.1.max(1e-12).ln() - entropy).abs();
        da.total_cmp(&db).then_with(|| a.0.cmp(&b.0))
    });
    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p;
        if cum >= typical_p {
            cutoff = idx + 1;
            break;
        }
    }
    probs.truncate(cutoff.max(1));
}

/// Nucleus (`top_p`) truncation over descending probability pairs.
pub(super) fn apply_top_p(probs: &mut Vec<(u32, f32)>, top_p: f32) {
    if !top_p.is_finite() || top_p >= 1.0 || probs.len() <= 1 {
        return;
    }
    let eff = top_p.clamp(0.0, 1.0);
    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p;
        if cum >= eff {
            cutoff = idx + 1;
            break;
        }
    }
    probs.truncate(cutoff.max(1));
}

/// Exclude Top Choices (XTC): with probability `xtc_probability`, drop all choices with
/// `p >= threshold` except the lowest-probability one above threshold.
pub(super) fn apply_xtc(
    probs: &mut Vec<(u32, f32)>,
    probability: f32,
    threshold: f32,
    rng: &mut LcgRng,
) {
    if !probability.is_finite() || probability <= 0.0 || !threshold.is_finite() || probs.len() <= 1
    {
        return;
    }
    if rng.next_f32() >= probability {
        return;
    }
    let mut above_indices: Vec<usize> = probs
        .iter()
        .enumerate()
        .filter_map(|(i, &(_, p))| (p >= threshold).then_some(i))
        .collect();
    if above_indices.len() < 2 {
        return;
    }
    // Keep the least probable token among those >= threshold (drop the rest).
    above_indices.sort_by(|&a, &b| probs[a].1.total_cmp(&probs[b].1));
    let keep_idx = above_indices[0];
    let mut kept = Vec::with_capacity(probs.len());
    for (idx, &item) in probs.iter().enumerate() {
        if idx == keep_idx || item.1 < threshold {
            kept.push(item);
        }
    }
    *probs = kept;
}

/// Compute exact raw log-probability (`ln softmax(raw_logits)`) for `chosen_id` and `top_k`.
pub fn compute_raw_logprobs(
    raw_logits: &[f32],
    chosen_id: u32,
    top_k: usize,
) -> (f32, Vec<TopLogprob>) {
    let mut max_l = f32::NEG_INFINITY;
    for &v in raw_logits {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    if !max_l.is_finite() {
        return (0.0, Vec::new());
    }
    let mut exp_sum = 0.0f64;
    for &v in raw_logits {
        if v.is_finite() {
            exp_sum += ((v - max_l) as f64).exp();
        }
    }
    let lse = max_l as f64 + exp_sum.max(1e-30).ln();
    let chosen_lp = raw_logits
        .get(chosen_id as usize)
        .copied()
        .filter(|v| v.is_finite())
        .map_or(f32::NEG_INFINITY, |v| (v as f64 - lse) as f32);

    let mut top = Vec::new();
    if top_k > 0 {
        let mut finite: Vec<(u32, f32)> = raw_logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.is_finite().then_some((i as u32, v)))
            .collect();
        let take = top_k.min(finite.len());
        if take > 0 {
            if take < finite.len() {
                finite.select_nth_unstable_by(take - 1, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                finite.truncate(take);
            }
            finite.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            top = finite
                .into_iter()
                .map(|(id, v)| TopLogprob {
                    token_id: id,
                    logprob: (v as f64 - lse) as f32,
                })
                .collect();
        }
    }
    (chosen_lp, top)
}
