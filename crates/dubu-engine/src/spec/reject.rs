//! Exact Leviathan et al. lossless speculative rejection sampler (`temperature >= 0`).

use crate::engine::LcgRng;

/// Outcome of verifying a speculative draft vector against target distributions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectionResult {
    /// Accepted prefix of `draft_tokens`.
    pub accepted_tokens: Vec<u32>,
    pub accepted_count: usize,
    /// Either the resampled correction token at the rejection index, or the bonus token
    /// sampled from `target_probs[draft_len]` when every draft token was accepted.
    pub bonus_or_resampled: u32,
    pub all_accepted: bool,
}

impl RejectionResult {
    /// Emitted sequence in order: `accepted_tokens` followed by `bonus_or_resampled`.
    pub fn emitted_tokens(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.accepted_tokens.len() + 1);
        out.extend_from_slice(&self.accepted_tokens);
        out.push(self.bonus_or_resampled);
        out
    }
}

/// Lossless speculative rejection sampler preserving the exact target distribution.
pub struct SpeculativeRejectionSampler;

impl SpeculativeRejectionSampler {
    /// Verify `draft_tokens` against target probability distributions `target_probs`
    /// (`len >= draft_tokens.len() + 1`).
    ///
    /// When `draft_probs` is `None`, each draft token `d_i` is treated as deterministic
    /// one-hot `q_i(x) = [x == d_i]`, accepting w.p. `p_i(d_i)` and resampling from
    /// `norm(p_i with p_i(d_i) = 0)` on rejection — mathematically exact for `ngram`,
    /// `suffix`, and greedy draft heads.
    pub fn verify_step(
        draft_tokens: &[u32],
        draft_probs: Option<&[Vec<f32>]>,
        target_probs: &[Vec<f32>],
        rng: &mut LcgRng,
    ) -> RejectionResult {
        if target_probs.is_empty() {
            return RejectionResult {
                accepted_tokens: Vec::new(),
                accepted_count: 0,
                bonus_or_resampled: 0,
                all_accepted: true,
            };
        }
        let max_k = draft_tokens.len().min(target_probs.len().saturating_sub(1));
        let k = match draft_probs {
            Some(dp) => max_k.min(dp.len()),
            None => max_k,
        };

        let mut accepted_tokens = Vec::with_capacity(k);
        for (i, &d_tok) in draft_tokens.iter().take(k).enumerate() {
            let p_row = &target_probs[i];
            let p_d = prob_at(p_row, d_tok);
            let q_d = match draft_probs {
                Some(dp) => prob_at(&dp[i], d_tok),
                None => 1.0,
            };

            let accept_prob = if q_d <= 0.0 {
                if p_d > 0.0 { 1.0 } else { 0.0 }
            } else {
                (p_d / q_d).clamp(0.0, 1.0)
            };

            let u = rng.next_f32();
            if u < accept_prob && p_d > 0.0 {
                accepted_tokens.push(d_tok);
            } else {
                let resampled = match draft_probs {
                    Some(dp) => resample_residual(p_row, Some(&dp[i]), d_tok, rng),
                    None => resample_residual(p_row, None, d_tok, rng),
                };
                let accepted_count = accepted_tokens.len();
                return RejectionResult {
                    accepted_tokens,
                    accepted_count,
                    bonus_or_resampled: resampled,
                    all_accepted: false,
                };
            }
        }

        let bonus = sample_categorical(&target_probs[k], rng);
        RejectionResult {
            accepted_tokens,
            accepted_count: k,
            bonus_or_resampled: bonus,
            all_accepted: true,
        }
    }

    /// Greedy exact verification fast path (`temperature <= 0`).
    pub fn verify_greedy(draft_tokens: &[u32], target_argmax: &[u32]) -> RejectionResult {
        if target_argmax.is_empty() {
            return RejectionResult {
                accepted_tokens: Vec::new(),
                accepted_count: 0,
                bonus_or_resampled: 0,
                all_accepted: true,
            };
        }
        let k = draft_tokens
            .len()
            .min(target_argmax.len().saturating_sub(1));
        let mut accepted = 0usize;
        while accepted < k && target_argmax[accepted] == draft_tokens[accepted] {
            accepted += 1;
        }
        RejectionResult {
            accepted_tokens: draft_tokens[..accepted].to_vec(),
            accepted_count: accepted,
            bonus_or_resampled: target_argmax[accepted],
            all_accepted: accepted == k,
        }
    }
}

/// Convert logits into a normalized probability vector applying `temperature`, `top_k`, and `top_p`.
///
/// Entries that are `-Inf` or `NaN` (including grammar-masked tokens) receive probability `0.0`.
pub fn softmax_filtered_probs(logits: &[f32], temp: f32, top_k: usize, top_p: f32) -> Vec<f32> {
    let vocab = logits.len();
    let mut probs = vec![0.0f32; vocab];
    if vocab == 0 {
        return probs;
    }

    if let Some((pos_inf, _)) = logits
        .iter()
        .enumerate()
        .find(|&(_, v)| v.is_infinite() && v.is_sign_positive())
    {
        probs[pos_inf] = 1.0;
        return probs;
    }

    if !temp.is_finite() || temp <= 0.0 {
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v.total_cmp(&best_val).is_gt() {
                best_val = v;
                best_id = i;
            }
        }
        if best_val.is_finite() {
            probs[best_id] = 1.0;
        }
        return probs;
    }

    let mut pairs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.is_finite().then_some((i, v)))
        .collect();
    if pairs.is_empty() {
        return probs;
    }

    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if top_k > 0 && top_k < pairs.len() {
        pairs.truncate(top_k);
    }

    let inv_t = 1.0 / temp.max(1e-5);
    let max_l = pairs[0].1;
    for (_, l) in &mut pairs {
        *l = ((*l - max_l) * inv_t).exp();
    }
    let sum: f32 = pairs.iter().map(|(_, e)| *e).sum();
    if !sum.is_finite() || sum <= 0.0 {
        probs[pairs[0].0] = 1.0;
        return probs;
    }
    for (_, e) in &mut pairs {
        *e /= sum;
    }

    let eff_top_p = if top_p.is_finite() {
        top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut cum = 0.0f32;
    let mut keep = pairs.len();
    for (idx, &(_, p)) in pairs.iter().enumerate() {
        cum += p;
        if cum >= eff_top_p {
            keep = idx + 1;
            break;
        }
    }
    pairs.truncate(keep.max(1));

    let renorm: f32 = pairs.iter().map(|(_, p)| *p).sum();
    if renorm <= 0.0 || !renorm.is_finite() {
        probs[pairs[0].0] = 1.0;
        return probs;
    }
    for &(i, p) in &pairs {
        probs[i] = p / renorm;
    }
    probs
}

fn prob_at(row: &[f32], tok: u32) -> f32 {
    row.get(tok as usize)
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn resample_residual(
    p_row: &[f32],
    q_row: Option<&[f32]>,
    draft_tok: u32,
    rng: &mut LcgRng,
) -> u32 {
    let mut sum = 0.0f32;
    for (i, &p) in p_row.iter().enumerate() {
        let p_clean = if p.is_finite() && p > 0.0 { p } else { 0.0 };
        let q_val = match q_row {
            Some(q) => prob_at(q, i as u32),
            None => {
                if i as u32 == draft_tok {
                    1.0
                } else {
                    0.0
                }
            }
        };
        sum += (p_clean - q_val).max(0.0);
    }
    if sum <= 1e-12 || !sum.is_finite() {
        return sample_categorical(p_row, rng);
    }
    let threshold = rng.next_f32() * sum;
    let mut acc = 0.0f32;
    let mut last_nonzero = 0usize;
    for (i, &p) in p_row.iter().enumerate() {
        let p_clean = if p.is_finite() && p > 0.0 { p } else { 0.0 };
        let q_val = match q_row {
            Some(q) => prob_at(q, i as u32),
            None => {
                if i as u32 == draft_tok {
                    1.0
                } else {
                    0.0
                }
            }
        };
        let w = (p_clean - q_val).max(0.0);
        if w > 0.0 {
            last_nonzero = i;
            acc += w;
            if acc >= threshold {
                return i as u32;
            }
        }
    }
    last_nonzero as u32
}

fn sample_categorical(probs: &[f32], rng: &mut LcgRng) -> u32 {
    let sum: f32 = probs
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if sum <= 0.0 || !sum.is_finite() {
        return 0;
    }
    let r = rng.next_f32() * sum;
    let mut acc = 0.0f32;
    let mut last_nonzero = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p.is_finite() && p > 0.0 {
            last_nonzero = i;
            acc += p;
            if acc >= r {
                return i as u32;
            }
        }
    }
    last_nonzero as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_softmax(logits: &[f32], temp: f32, top_k: usize, top_p: f32) -> Vec<f32> {
        let mut probs = vec![0.0f32; logits.len()];
        if logits.is_empty() {
            return probs;
        }
        if let Some((pos_inf, _)) = logits
            .iter()
            .enumerate()
            .find(|&(_, v)| v.is_infinite() && v.is_sign_positive())
        {
            probs[pos_inf] = 1.0;
            return probs;
        }
        if !temp.is_finite() || temp <= 0.0 {
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v.is_finite() && v.total_cmp(&best_val).is_gt() {
                    best_val = v;
                    best_id = i;
                }
            }
            if best_val.is_finite() {
                probs[best_id] = 1.0;
            }
            return probs;
        }
        let mut pairs: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.is_finite().then_some((i, v)))
            .collect();
        if pairs.is_empty() {
            return probs;
        }
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if top_k > 0 && top_k < pairs.len() {
            pairs.truncate(top_k);
        }
        let inv_t = 1.0 / temp.max(1e-5);
        let max_l = pairs[0].1;
        let mut exps: Vec<(usize, f32)> = pairs
            .iter()
            .map(|&(i, l)| (i, ((l - max_l) * inv_t).exp()))
            .collect();
        let sum: f32 = exps.iter().map(|(_, e)| *e).sum();
        if !sum.is_finite() || sum <= 0.0 {
            probs[pairs[0].0] = 1.0;
            return probs;
        }
        for (_, e) in &mut exps {
            *e /= sum;
        }
        let eff_top_p = if top_p.is_finite() {
            top_p.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mut cum = 0.0f32;
        let mut keep = exps.len();
        for (idx, &(_, p)) in exps.iter().enumerate() {
            cum += p;
            if cum >= eff_top_p {
                keep = idx + 1;
                break;
            }
        }
        exps.truncate(keep.max(1));
        let renorm: f32 = exps.iter().map(|(_, p)| *p).sum();
        if renorm <= 0.0 || !renorm.is_finite() {
            probs[exps[0].0] = 1.0;
            return probs;
        }
        for (i, p) in exps {
            probs[i] = p / renorm;
        }
        probs
    }

    fn reference_resample_residual(
        p_row: &[f32],
        q_row: Option<&[f32]>,
        draft_tok: u32,
        rng: &mut LcgRng,
    ) -> u32 {
        let mut sum = 0.0f32;
        let mut residual = Vec::with_capacity(p_row.len());
        for (i, &p) in p_row.iter().enumerate() {
            let p_clean = if p.is_finite() && p > 0.0 { p } else { 0.0 };
            let q_val = match q_row {
                Some(q) => prob_at(q, i as u32),
                None => {
                    if i as u32 == draft_tok {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
            let r = (p_clean - q_val).max(0.0);
            residual.push(r);
            sum += r;
        }
        if sum <= 1e-12 || !sum.is_finite() {
            return sample_categorical(p_row, rng);
        }
        let r = rng.next_f32() * sum;
        let mut acc = 0.0f32;
        let mut last_nonzero = 0usize;
        for (i, &w) in residual.iter().enumerate() {
            if w > 0.0 {
                last_nonzero = i;
                acc += w;
                if acc >= r {
                    return i as u32;
                }
            }
        }
        last_nonzero as u32
    }

    #[test]
    fn verify_step_clamps_short_target_probs_without_panic() {
        let p = vec![0.2f32, 0.5, 0.3];
        let mut rng = LcgRng::new(7);
        let res = SpeculativeRejectionSampler::verify_step(
            &[0, 1, 2, 1],
            None,
            &[p.clone(), p.clone()],
            &mut rng,
        );
        assert!(res.accepted_count <= 1);
        assert!(res.accepted_tokens.len() <= 1);
        assert!((res.bonus_or_resampled as usize) < p.len());
        let empty =
            SpeculativeRejectionSampler::verify_step(&[0, 1], None, &[], &mut LcgRng::new(8));
        assert!(empty.accepted_tokens.is_empty());
        assert_eq!(empty.accepted_count, 0);
        assert_eq!(empty.bonus_or_resampled, 0);
        assert!(empty.all_accepted);
    }

    #[test]
    fn verify_step_clamps_short_draft_probs_without_panic() {
        let p = vec![0.25f32, 0.25, 0.25, 0.25];
        let q = vec![0.5f32, 0.5];
        let res = SpeculativeRejectionSampler::verify_step(
            &[0, 1, 2],
            Some(std::slice::from_ref(&q)),
            &[p.clone(), p.clone(), p.clone(), p],
            &mut LcgRng::new(9),
        );
        assert!(res.accepted_count <= q.len());
        assert!(res.accepted_tokens.len() <= q.len());
    }

    #[test]
    fn verify_greedy_clamps_short_argmax_without_panic() {
        let res = SpeculativeRejectionSampler::verify_greedy(&[1, 2, 3, 4], &[1, 2]);
        assert!(res.accepted_count <= 1);
        assert_eq!(res.accepted_tokens, vec![1]);
        assert_eq!(res.bonus_or_resampled, 2);
        let empty = SpeculativeRejectionSampler::verify_greedy(&[1, 2], &[]);
        assert_eq!(empty.accepted_count, 0);
        assert_eq!(empty.bonus_or_resampled, 0);
        assert!(empty.accepted_tokens.is_empty());
    }

    #[test]
    fn resample_residual_matches_reference_without_temp_vec() {
        let p_row = vec![0.1f32, 0.35, 0.2, 0.25, 0.1];
        let q_rows = [
            Some(vec![0.2f32, 0.2, 0.2, 0.2, 0.2]),
            Some(vec![0.0f32, 0.5, 0.0, 0.5, 0.0]),
            None,
        ];
        for seed in 0u64..64 {
            for (idx, q_row) in q_rows.iter().enumerate() {
                let draft_tok = (idx % p_row.len()) as u32;
                let expected = reference_resample_residual(
                    &p_row,
                    q_row.as_deref(),
                    draft_tok,
                    &mut LcgRng::new(seed + 100),
                );
                let actual = resample_residual(
                    &p_row,
                    q_row.as_deref(),
                    draft_tok,
                    &mut LcgRng::new(seed + 100),
                );
                assert_eq!(actual, expected, "seed={seed} q_idx={idx}");
            }
        }
        // Zero residual falls back to plain categorical sampling.
        let dominated = vec![1.0f32, 0.0, 0.0];
        assert_eq!(
            resample_residual(&dominated, None, 0, &mut LcgRng::new(5)),
            sample_categorical(&dominated, &mut LcgRng::new(5))
        );
    }

    #[test]
    fn softmax_filtered_probs_matches_reference_inplace() {
        let logits = [1.0f32, 2.5, f32::NEG_INFINITY, 0.5, f32::NAN, -1.0, 2.0];
        for (temp, top_k, top_p) in [
            (1.0f32, 0usize, 1.0f32),
            (0.7, 3, 0.9),
            (1.2, 5, 0.6),
            (0.0, 4, 0.5),
        ] {
            let actual = softmax_filtered_probs(&logits, temp, top_k, top_p);
            let expected = reference_softmax(&logits, temp, top_k, top_p);
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-6,
                    "temp={temp} top_k={top_k} top_p={top_p} idx={i} actual={a} expected={e}"
                );
            }
            assert_eq!(actual[2], 0.0);
            assert_eq!(actual[4], 0.0);
            let sum: f32 = actual.iter().sum();
            assert!((sum - 1.0).abs() <= 1e-5);
        }
    }
}
