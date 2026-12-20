#[allow(unused_imports)]
use crate::*;

/// Multi-order Prompt Lookup Decoding (PLD++): tries decreasing suffix lengths (`8, 6, 4, 3, 2`)
/// prioritizing longer, more-recent context matches with adaptive draft horizon up to `max_draft`.
pub(crate) fn ngram_draft_smart(tokens: &[u32], max_draft: usize) -> Option<Vec<u32>> {
    let max_draft = max_draft.clamp(1, 6);
    for &n in &[8usize, 6, 4, 3, 2] {
        if tokens.len() < n + 2 {
            continue;
        }
        let pat = &tokens[tokens.len() - n..];
        let k = match n {
            8 | 6 => max_draft,
            4 => max_draft.min(5),
            3 => max_draft.min(4),
            _ => max_draft.min(3),
        };
        for i in (0..tokens.len() - n - 1).rev() {
            if &tokens[i..i + n] == pat {
                let end = (i + n + k).min(tokens.len() - 1);
                if end > i + n {
                    return Some(tokens[i + n..end].to_vec());
                }
            }
        }
    }
    None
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
}
