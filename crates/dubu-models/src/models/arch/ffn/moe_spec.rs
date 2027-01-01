//! Training-free verification-time expert budgeting inspired by MoE-Spec (arXiv 2602).
//!
//! Aggregates routing weights across all `batch` speculative verify tokens, selects the
//! top-`budget` unique experts globally (always retaining each token's highest-weight
//! expert so no token collapses to zero weight), masks out long-tail experts, and
//! renormalizes surviving token routing weights.

/// Apply MoE-Spec expert capacity budgeting in-place over `[batch, k]` routing buffers.
///
/// Returns the number of unique active experts after budgeting.
pub fn apply_moe_spec_expert_budget(
    top_idx: &mut [u32],
    top_w: &mut [f32],
    batch: usize,
    k: usize,
    n_experts: usize,
    budget: usize,
) -> usize {
    if batch == 0 || k == 0 || n_experts == 0 || budget == 0 {
        return 0;
    }
    let total = batch.saturating_mul(k);
    if top_idx.len() < total || top_w.len() < total {
        return 0;
    }

    // Aggregate routing importance score s_e = sum_{t, j: idx[t,j]==e} w[t,j].
    let mut scores = vec![0.0f32; n_experts];
    let mut seen_any = vec![false; n_experts];
    for i in 0..total {
        let e = top_idx[i] as usize;
        let w = top_w[i];
        if e < n_experts && w > 0.0 {
            scores[e] += w;
            seen_any[e] = true;
        }
    }
    let unique_before = seen_any.iter().filter(|&&b| b).count();
    if unique_before <= budget {
        return unique_before;
    }

    let mut ranked: Vec<(usize, f32)> = seen_any
        .iter()
        .enumerate()
        .filter(|(_, seen)| **seen)
        .map(|(e, _)| (e, scores[e]))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut keep = vec![false; n_experts];
    for &(e, _) in ranked.iter().take(budget) {
        keep[e] = true;
    }

    // Guarantee each token keeps at least its highest-weight expert even if budget < batch.
    for t in 0..batch {
        let row = t * k;
        let mut has_kept = false;
        let mut best_j = 0usize;
        let mut best_w = -1.0f32;
        for j in 0..k {
            let e = top_idx[row + j] as usize;
            let w = top_w[row + j];
            if e < n_experts && keep[e] && w > 0.0 {
                has_kept = true;
            }
            if e < n_experts && w > best_w {
                best_w = w;
                best_j = j;
            }
        }
        if !has_kept && best_w > 0.0 {
            let e = top_idx[row + best_j] as usize;
            if e < n_experts {
                keep[e] = true;
            }
        }
    }

    // Remap non-kept slots to the token's best kept expert, zero their weights, and
    // renormalize surviving weights to preserve each token's original weight sum.
    for t in 0..batch {
        let row = t * k;
        let mut orig_sum = 0.0f32;
        let mut kept_sum = 0.0f32;
        let mut best_kept_expert = 0usize;
        let mut best_kept_w = -1.0f32;
        for j in 0..k {
            let e = top_idx[row + j] as usize;
            let w = top_w[row + j].max(0.0);
            orig_sum += w;
            if e < n_experts && keep[e] {
                kept_sum += w;
                if w > best_kept_w {
                    best_kept_w = w;
                    best_kept_expert = e;
                }
            }
        }
        for j in 0..k {
            let e = top_idx[row + j] as usize;
            if !(e < n_experts && keep[e]) {
                top_w[row + j] = 0.0;
                top_idx[row + j] = best_kept_expert as u32;
            }
        }
        if kept_sum > 0.0 && orig_sum > 0.0 {
            let scale = orig_sum / kept_sum;
            for j in 0..k {
                if top_w[row + j] > 0.0 {
                    top_w[row + j] *= scale;
                }
            }
        }
    }

    keep.iter().filter(|&&b| b).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn budget_caps_unique_experts_and_renormalizes_weights() {
        // 3 tokens, top-2 out of 8 experts. Experts 0 and 1 dominate globally.
        let mut idx = vec![0u32, 2, 0, 3, 1, 4];
        let mut w = vec![0.7f32, 0.3, 0.6, 0.4, 0.8, 0.2];
        let active = apply_moe_spec_expert_budget(&mut idx, &mut w, 3, 2, 8, 2);
        assert_eq!(active, 2);
        // Experts 2, 3, 4 remapped to each token's best kept expert and zeroed.
        assert_eq!(w, vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        assert_eq!(idx, vec![0, 0, 0, 0, 1, 1]);
        let unique: BTreeSet<u32> = idx.iter().copied().collect();
        assert_eq!(unique.len(), active);
    }

    #[test]
    fn budget_preserves_each_tokens_top_expert_when_disjoint() {
        let mut idx = vec![0u32, 1, 2, 3];
        let mut w = vec![0.9f32, 0.1, 0.8, 0.2];
        let active = apply_moe_spec_expert_budget(&mut idx, &mut w, 2, 2, 8, 1);
        // Token 1's top-1 expert (2) is preserved so no token collapses to zero weight.
        assert_eq!(active, 2);
        assert!((w[0] - 1.0).abs() < 1e-6 && w[1] == 0.0);
        assert!((w[2] - 1.0).abs() < 1e-6 && w[3] == 0.0);
        assert_eq!(idx, vec![0, 0, 2, 2]);
        let unique: BTreeSet<u32> = idx.iter().copied().collect();
        assert_eq!(unique.len(), active);
    }
}
