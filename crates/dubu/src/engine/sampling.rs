/// O(1)-indexed multi-order Suffix / Prompt Lookup drafter (inspired by Basalt's suffix drafter).
/// Builds a compact recent-window 3-gram hash table over `tokens[..tokens.len()-1]`, probes
/// longest-matching suffixes (up to 16 tokens) first with recency tie-breaking, and falls back
/// to exact 2-gram tail scan for short matches.
pub(crate) fn ngram_draft_smart(tokens: &[u32], max_draft: usize) -> Option<Vec<u32>> {
    ngram_draft_smart_capped(tokens, max_draft, 8)
}

/// Same drafter as [`ngram_draft_smart`] with an explicit maximum horizon cap.
///
/// Fixed-horizon callers keep the historical `8`-token cap; adaptive-k callers pass
/// the verify-width cap so Q8_0 tiers can draft beyond 8 tokens when accepted.
pub(crate) fn ngram_draft_smart_capped(
    tokens: &[u32],
    max_draft: usize,
    cap: usize,
) -> Option<Vec<u32>> {
    let max_draft = max_draft.clamp(1, cap.max(1));
    let len = tokens.len();
    if len < 4 {
        return None;
    }
    let last_pos = len - 1;
    // Fast exact 3-gram hash table over the most recent 8,192 tokens for O(1) candidate lookup.
    const WINDOW: usize = 8192;
    const HASH_BITS: usize = 12;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let win_start = len.saturating_sub(WINDOW);

    let key3 = |a: u32, b: u32, c: u32| -> usize {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((h ^ (h >> 32)) as usize) & (HASH_SIZE - 1)
    };

    if len >= 5 {
        let mut heads = [usize::MAX; HASH_SIZE];
        let mut prev = vec![usize::MAX; last_pos.saturating_sub(win_start)];
        let scan_end = last_pos.saturating_sub(2);
        for pos in win_start..scan_end {
            let h = key3(tokens[pos], tokens[pos + 1], tokens[pos + 2]);
            let local = pos - win_start;
            prev[local] = heads[h];
            heads[h] = pos;
        }
        let target_h = key3(tokens[len - 3], tokens[len - 2], tokens[len - 1]);
        let mut best_match_end = usize::MAX;
        let mut best_match_len = 0usize;
        let mut cur = heads[target_h];
        let mut probes = 0usize;
        while cur != usize::MAX && probes < 64 {
            probes += 1;
            let cand_end = cur + 3;
            if cand_end < last_pos
                && tokens[cur] == tokens[len - 3]
                && tokens[cur + 1] == tokens[len - 2]
                && tokens[cur + 2] == tokens[len - 1]
            {
                let mut mlen = 3usize;
                let max_ext = 16usize.min(cur).min(len - 3);
                while mlen < max_ext && tokens[cur + 3 - 1 - mlen] == tokens[len - 1 - mlen] {
                    mlen += 1;
                }
                if mlen > best_match_len {
                    best_match_len = mlen;
                    best_match_end = cand_end;
                    if best_match_len >= 8 {
                        break;
                    }
                }
            }
            cur = prev[cur - win_start];
        }
        if best_match_len >= 3 {
            let k = match best_match_len {
                6.. => max_draft,
                4..=5 => max_draft.min(6),
                _ => max_draft.min(4),
            };
            let end = (best_match_end + k).min(last_pos);
            if end > best_match_end {
                return Some(tokens[best_match_end..end].to_vec());
            }
        }
    }

    // Fallback: recent 2-gram match.
    let pat0 = tokens[len - 2];
    let pat1 = tokens[len - 1];
    let k2 = max_draft.min(3);
    for i in (win_start..last_pos.saturating_sub(2)).rev() {
        if tokens[i] == pat0 && tokens[i + 1] == pat1 {
            let end = (i + 2 + k2).min(last_pos);
            if end > i + 2 {
                return Some(tokens[i + 2..end].to_vec());
            }
        }
    }
    None
}

/// Exact speculative verification using rejection sampling (`min(1, p_target(x) / p_draft(x))`)
/// plus normalized residual `(p_target - p_draft)_+` sampling on rejection.
/// Preserves the exact target distribution when `draft_probs[i]` matches the draft proposal.
#[allow(dead_code)]
pub(crate) fn verify_speculative_stochastic(
    draft_tokens: &[u32],
    draft_probs: &[f32],
    target_probs_per_pos: &[Vec<(u32, f32)>],
    rng: &mut LcgRng,
) -> (usize, u32) {
    let mut accepted = 0usize;
    for (i, &dt) in draft_tokens.iter().enumerate() {
        let t_dist = &target_probs_per_pos[i];
        let p_t = t_dist
            .iter()
            .find(|&&(id, _)| id == dt)
            .map_or(0.0f32, |&(_, p)| p);
        let p_d = draft_probs.get(i).copied().unwrap_or(1.0f32).max(1e-12);
        let accept_p = (p_t / p_d).clamp(0.0, 1.0);
        if rng.next_f32() < accept_p {
            accepted += 1;
            continue;
        }
        // Sample from normalized residual max(0, p_target - p_draft_at_dt_only).
        let mut residual: Vec<(u32, f32)> = Vec::with_capacity(t_dist.len());
        let mut rsum = 0.0f32;
        for &(id, p) in t_dist {
            let pd = if id == dt { p_d } else { 0.0 };
            let r = (p - pd).max(0.0);
            if r > 0.0 {
                residual.push((id, r));
                rsum += r;
            }
        }
        if rsum > 0.0 && rsum.is_finite() {
            let target = rng.next_f32() * rsum;
            let mut acc = 0.0f32;
            for &(id, r) in &residual {
                acc += r;
                if acc >= target {
                    return (accepted, id);
                }
            }
            return (accepted, residual.last().unwrap().0);
        }
        let fallback = t_dist
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |&(id, _)| id);
        return (accepted, fallback);
    }
    // All draft tokens accepted: sample bonus token from final position's target distribution.
    let bonus_dist = &target_probs_per_pos[draft_tokens.len()];
    let target = rng.next_f32();
    let mut acc = 0.0f32;
    for &(id, p) in bonus_dist {
        acc += p;
        if acc >= target {
            return (accepted, id);
        }
    }
    let fallback = bonus_dist
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0, |&(id, _)| id);
    (accepted, fallback)
}

pub struct LcgRng(u64);

impl LcgRng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub(crate) fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub(crate) fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }
}

pub fn sample_top_k_p_pairs(
    pairs: &mut [(u32, f32)],
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut LcgRng,
) -> u32 {
    if pairs.is_empty() {
        return 0;
    }
    // Any +Inf logit dominates all finite logits without Inf - Inf = NaN.
    if let Some(&(pos_inf_id, _)) = pairs
        .iter()
        .filter(|(_, v)| v.is_infinite() && v.is_sign_positive())
        .min_by_key(|(id, _)| *id)
    {
        return pos_inf_id;
    }
    // Partition finite entries in-place so NaN and -Inf never win via total_cmp, without full-vocab Vec copy.
    let mut n_finite = 0usize;
    for idx in 0..pairs.len() {
        if pairs[idx].1.is_finite() {
            if idx != n_finite {
                pairs.swap(idx, n_finite);
            }
            n_finite += 1;
        }
    }
    if n_finite == 0 {
        return pairs[0].0;
    }
    let finite = &mut pairs[..n_finite];
    if top_k > 0 && top_k < finite.len() {
        finite.select_nth_unstable_by(top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
    }
    let kept_len = if top_k > 0 {
        top_k.min(finite.len())
    } else {
        finite.len()
    };
    let kept = &mut finite[..kept_len];
    kept.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let eff_temp = if temp.is_finite() {
        temp.max(1e-5)
    } else {
        1.0
    };
    let inv_t = 1.0 / eff_temp;
    let mx = kept[0].1;
    // Subtract mx BEFORE scaling by inv_t so huge logits * large inv_t never overflow to Inf/NaN.
    let mut probs: Vec<(u32, f32)> = kept
        .iter()
        .map(|&(i, v)| (i, ((v - mx) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return kept[0].0;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }
    let eff_top_p = if top_p.is_finite() {
        top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (idx, (_, p)) in probs.iter().enumerate() {
        cum += *p;
        if cum >= eff_top_p {
            cutoff = idx + 1;
            break;
        }
    }
    probs.truncate(cutoff.max(1));
    let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let r = rng.next_f32() * renorm;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= r {
            return id;
        }
    }
    probs[0].0
}

/// Compute normalized `(token_id, prob)` entries after temperature, `top_k`, and `top_p`
/// filtering (shared between sampling and exact stochastic speculative verification).
pub(crate) fn top_k_p_probs(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
) -> Vec<(u32, f32)> {
    if logits.is_empty() {
        return Vec::new();
    }
    if let Some((pos_inf_id, _)) = logits
        .iter()
        .enumerate()
        .find(|&(_, v)| v.is_infinite() && v.is_sign_positive())
    {
        return vec![(pos_inf_id as u32, 1.0)];
    }
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|&(_, v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v))
        .collect();
    if pairs.is_empty() {
        return Vec::new();
    }
    if top_k > 0 && top_k < pairs.len() {
        pairs.select_nth_unstable_by(top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
    }
    let kept_len = if top_k > 0 {
        top_k.min(pairs.len())
    } else {
        pairs.len()
    };
    let kept = &mut pairs[..kept_len];
    kept.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let eff_temp = if temp.is_finite() {
        temp.max(1e-5)
    } else {
        1.0
    };
    let inv_t = 1.0 / eff_temp;
    let mx = kept[0].1;
    let mut probs: Vec<(u32, f32)> = kept
        .iter()
        .map(|&(i, v)| (i, ((v - mx) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return vec![(kept[0].0, 1.0)];
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }
    let eff_top_p = if top_p.is_finite() {
        top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (idx, (_, p)) in probs.iter().enumerate() {
        cum += *p;
        if cum >= eff_top_p {
            cutoff = idx + 1;
            break;
        }
    }
    probs.truncate(cutoff.max(1));
    let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
    if renorm > 0.0 && renorm.is_finite() {
        for (_, p) in &mut probs {
            *p /= renorm;
        }
    }
    probs
}

pub fn sample_top_k_p(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut LcgRng,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if top_k == 1 {
        let mut best = (0, f32::NEG_INFINITY);
        for (id, &v) in logits.iter().enumerate() {
            if v == f32::INFINITY {
                return id as u32;
            }
            if v.is_finite() && v.total_cmp(&best.1).is_gt() {
                best = (id as u32, v);
            }
        }
        // Even a single finite candidate consumes one RNG draw.
        if best.1.is_finite() {
            rng.next_f32();
        }
        return best.0;
    }
    if top_k > 1 && top_k <= logits.len() / 2 {
        // Keep the best k from each prefix plus at most k new contenders.
        // Later token IDs lose ties, including at the cutoff.
        let mut pairs = Vec::with_capacity(2 * top_k);
        // The last k scores bound the cutoff even for ascending inputs.
        // Start strictly below their minimum to retain earlier ties.
        let mut floor = logits[logits.len() - top_k..]
            .iter()
            .copied()
            .map(|v| if v.is_finite() { v } else { f32::NEG_INFINITY })
            .fold(f32::INFINITY, f32::min)
            .next_down();
        for (id, &v) in logits.iter().enumerate() {
            if v == f32::INFINITY {
                return id as u32;
            }
            if v.is_finite() && v.total_cmp(&floor).is_gt() {
                pairs.push((id as u32, v));
                if pairs.len() == 2 * top_k {
                    let (_, kth, _) = pairs.select_nth_unstable_by(top_k - 1, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    floor = kth.1;
                    pairs.truncate(top_k);
                }
            }
        }
        return sample_top_k_p_pairs(&mut pairs, temp, top_k, top_p, rng);
    }
    if let Some((pos_inf_id, _)) = logits
        .iter()
        .enumerate()
        .find(|&(_, v)| v.is_infinite() && v.is_sign_positive())
    {
        return pos_inf_id as u32;
    }
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|&(_, v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    sample_top_k_p_pairs(&mut pairs, temp, top_k, top_p, rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_candidates_match_full_sampling_and_rng_state() {
        let mut logits: Vec<_> = (0..4097).map(|i| ((i * 37) % 101) as f32).collect();
        for pass in 0..6 {
            match pass {
                1 => {
                    logits.fill(-0.0);
                    logits[4095] = 0.0;
                }
                2 => {
                    logits.fill(f32::NAN);
                    logits[0] = f32::NEG_INFINITY;
                }
                3 => logits[111] = -10.0,
                4 => logits[4095..].fill(f32::INFINITY),
                5 => {
                    for (id, v) in logits.iter_mut().enumerate() {
                        *v = (id / 5) as f32;
                    }
                }
                _ => {}
            }
            for k in [1, 2, 17, 64, 2048] {
                for p in [0.0, 0.9, 1.0] {
                    let mut pairs: Vec<_> = logits
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (i as u32, v))
                        .collect();
                    let mut a = LcgRng::new(42);
                    let mut b = LcgRng::new(42);
                    assert_eq!(
                        sample_top_k_p(&logits, 0.8, k, p, &mut a),
                        sample_top_k_p_pairs(&mut pairs, 0.8, k, p, &mut b)
                    );
                    assert_eq!(a.next_u32(), b.next_u32());
                }
            }
        }
    }

    #[test]
    fn stochastic_speculative_verification_preserves_target_distribution() {
        let draft = [0u32];
        let draft_probs = [1.0f32];
        let target_dists = vec![vec![(0u32, 0.25f32), (1u32, 0.75f32)], vec![(2u32, 1.0f32)]];
        let mut rng = LcgRng::new(12345);
        let mut c0 = 0usize;
        let mut c1 = 0usize;
        let trials = 4000usize;
        for _ in 0..trials {
            let (acc, tok) =
                verify_speculative_stochastic(&draft, &draft_probs, &target_dists, &mut rng);
            if acc == 1 {
                c0 += 1;
                assert_eq!(tok, 2);
            } else {
                c1 += 1;
                assert_eq!(tok, 1);
            }
        }
        let p0 = c0 as f32 / trials as f32;
        assert!((p0 - 0.25).abs() < 0.03, "expected ~0.25, got {p0}");
        assert_eq!(c0 + c1, trials);
    }
}
