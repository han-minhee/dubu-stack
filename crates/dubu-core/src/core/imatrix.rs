use std::collections::HashMap;

use crate::core::dtype::{CoreError, Result};

/// Diagonal Fisher/activation-variance entry for one weight projection (`*.in_sum2` / `*.counts`).
#[derive(Debug, Clone)]
pub struct ImatrixEntry {
    /// Flattened `[n_experts * cols]` accumulated squared input activations.
    pub in_sum2: Vec<f32>,
    /// Per-expert calibration token/call counts (`len == n_experts`, `1` for 2D dense tensors).
    pub counts: Vec<f32>,
}

/// Collection of calibration importance matrices indexed by normalized tensor base name.
#[derive(Debug, Clone, Default)]
pub struct ImatrixTable {
    entries: HashMap<String, ImatrixEntry>,
}

impl ImatrixTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn insert(
        &mut self,
        base_name: impl Into<String>,
        in_sum2: Vec<f32>,
        counts: Vec<f32>,
    ) -> Result<()> {
        if counts.is_empty() {
            return Err(CoreError::ShapeMismatch(
                "imatrix counts must be non-empty".into(),
            ));
        }
        if !in_sum2.len().is_multiple_of(counts.len()) {
            return Err(CoreError::ShapeMismatch(format!(
                "imatrix in_sum2 len {} is not divisible by expert count {}",
                in_sum2.len(),
                counts.len()
            )));
        }
        self.entries.insert(
            normalize_imatrix_key(&base_name.into()),
            ImatrixEntry { in_sum2, counts },
        );
        Ok(())
    }

    /// Return normalized diagonal importance vector of length `cols` for a projection
    /// (`expert_idx` selects one slice when `counts.len() > 1`).
    ///
    /// Returns `None` if no matching entry exists or calibration count for that expert is 0.
    pub fn row_importance(
        &self,
        tensor_name: &str,
        total_cols: usize,
        expert_idx: Option<usize>,
    ) -> Option<Vec<f32>> {
        let key = normalize_imatrix_key(tensor_name);
        let entry = self.entries.get(&key)?;
        let n_exp = entry.counts.len();
        if entry.in_sum2.len() != n_exp * total_cols {
            return None;
        }
        let exp = expert_idx.unwrap_or(0);
        if exp >= n_exp {
            return None;
        }
        let count = entry.counts[exp];
        if !count.is_finite() || count <= 0.0 {
            return None;
        }
        let slice = &entry.in_sum2[exp * total_cols..(exp + 1) * total_cols];
        let inv_count = 1.0 / count;
        let mut imp = Vec::with_capacity(total_cols);
        let mut sum = 0.0f64;
        for &v in slice {
            let w = (v * inv_count).max(0.0);
            sum += w as f64;
            imp.push(w);
        }
        if sum <= 0.0 {
            return None;
        }
        // Stabilize near-zero channels at 1e-4 * mean so bitplane optimization remains well-conditioned.
        let floor = ((sum / total_cols as f64) as f32) * 1e-4;
        for v in &mut imp {
            if *v < floor {
                *v = floor;
            }
        }
        Some(imp)
    }

    /// Return importance slice for a row-parallel shard holding columns `[col_start .. col_start + shard_cols]`.
    pub fn shard_importance(
        &self,
        tensor_name: &str,
        total_cols: usize,
        col_start: usize,
        shard_cols: usize,
        expert_idx: Option<usize>,
    ) -> Option<Vec<f32>> {
        let full = self.row_importance(tensor_name, total_cols, expert_idx)?;
        if col_start + shard_cols > full.len() {
            return None;
        }
        Some(full[col_start..col_start + shard_cols].to_vec())
    }

    /// Compute a scalar sensitivity score for a projection from its diagonal activation variance.
    ///
    /// Combines mean activation variance with the log peak-to-mean ratio so tensors with heavy
    /// channel outliers score higher during budget-constrained mixed-precision planning.
    pub fn tensor_sensitivity_score(
        &self,
        tensor_name: &str,
        total_cols: usize,
        expert_idx: Option<usize>,
    ) -> Option<f64> {
        let imp = self.row_importance(tensor_name, total_cols, expert_idx)?;
        if imp.is_empty() {
            return None;
        }
        let mut sum = 0.0f64;
        let mut max_v = 0.0f64;
        for &v in &imp {
            let vf = v as f64;
            sum += vf;
            if vf > max_v {
                max_v = vf;
            }
        }
        let mean = sum / (imp.len() as f64);
        if !mean.is_finite() || mean <= 0.0 {
            return None;
        }
        let peak_ratio = (max_v / mean.max(1e-12)).max(1.0);
        Some(mean * (1.0 + peak_ratio.ln().max(0.0)))
    }

    /// Compute a bounded multiplicative sensitivity boost (`>= 1.0`) aggregated across experts.
    ///
    /// Returns `1.0` when no imatrix entry exists for `tensor_name`.
    pub fn tensor_sensitivity_boost(
        &self,
        tensor_name: &str,
        total_cols: usize,
        n_experts: usize,
    ) -> f64 {
        let n_exp = n_experts.max(1);
        let mut sum_boost = 0.0f64;
        let mut count = 0usize;
        for exp_idx in 0..n_exp {
            let exp_opt = if n_experts > 1 { Some(exp_idx) } else { None };
            let Some(imp) = self.row_importance(tensor_name, total_cols, exp_opt) else {
                continue;
            };
            if imp.is_empty() {
                continue;
            }
            let mut sum = 0.0f64;
            let mut max_v = 0.0f64;
            for &v in &imp {
                let vf = v as f64;
                sum += vf;
                if vf > max_v {
                    max_v = vf;
                }
            }
            let mean = sum / (imp.len() as f64);
            if mean.is_finite() && mean > 0.0 {
                let ratio_ln = (max_v / mean.max(1e-12)).max(1.0).ln().clamp(0.0, 8.0);
                sum_boost += 1.0 + 0.25 * ratio_ln;
                count += 1;
            }
        }
        if count == 0 {
            1.0
        } else {
            sum_boost / (count as f64)
        }
    }

    /// Return normalized per-expert routing probabilities from recorded calibration counts.
    ///
    /// Returns `None` if no entry exists, `counts.len() != n_experts`, or total count is `<= 0`.
    pub fn expert_router_probs(&self, tensor_name: &str, n_experts: usize) -> Option<Vec<f64>> {
        if n_experts == 0 {
            return None;
        }
        let key = normalize_imatrix_key(tensor_name);
        let entry = self.entries.get(&key)?;
        if entry.counts.len() != n_experts {
            return None;
        }
        let mut probs = Vec::with_capacity(n_experts);
        let mut sum = 0.0f64;
        for &c in &entry.counts {
            let v = if c.is_finite() && c > 0.0 {
                c as f64
            } else {
                0.0
            };
            probs.push(v);
            sum += v;
        }
        if sum <= 0.0 {
            return None;
        }
        for p in &mut probs {
            *p /= sum;
        }
        Some(probs)
    }
}

fn normalize_imatrix_key(name: &str) -> String {
    let mut s = name.strip_suffix(".weight").unwrap_or(name);
    s = s.strip_suffix(".in_sum2").unwrap_or(s);
    s = s.strip_suffix(".counts").unwrap_or(s);
    s.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensitivity_score_and_boost_rank_outlier_channels_higher() {
        let mut table = ImatrixTable::new();
        let uniform = vec![10.0f32; 64];
        let mut spiky = vec![10.0f32; 64];
        spiky[5] = 10_000.0;

        table
            .insert("blk.0.attn_q.weight", uniform, vec![10.0])
            .unwrap();
        table
            .insert("blk.0.attn_v.weight", spiky, vec![10.0])
            .unwrap();

        let s_uni = table
            .tensor_sensitivity_score("blk.0.attn_q.weight", 64, None)
            .unwrap();
        let s_spk = table
            .tensor_sensitivity_score("blk.0.attn_v.weight", 64, None)
            .unwrap();
        assert!(s_spk > s_uni * 5.0, "spiky={s_spk} vs uni={s_uni}");

        let b_uni = table.tensor_sensitivity_boost("blk.0.attn_q.weight", 64, 1);
        let b_spk = table.tensor_sensitivity_boost("blk.0.attn_v.weight", 64, 1);
        assert!((b_uni - 1.0).abs() < 1e-6);
        assert!(b_spk > b_uni + 0.5, "b_spk={b_spk} vs b_uni={b_uni}");
        assert!((table.tensor_sensitivity_boost("blk.99.missing", 64, 1) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn expert_router_probs_extracts_empirical_counts_and_normalizes() {
        let mut table = ImatrixTable::new();
        table
            .insert(
                "blk.4.ffn_gate_exps.weight",
                vec![1.0f32; 4 * 16],
                vec![50.0, 30.0, 15.0, 5.0],
            )
            .unwrap();
        let probs = table
            .expert_router_probs("blk.4.ffn_gate_exps.weight", 4)
            .unwrap();
        assert_eq!(probs.len(), 4);
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((probs[0] - 0.50).abs() < 1e-12);
        assert!((probs[1] - 0.30).abs() < 1e-12);
        assert!((probs[2] - 0.15).abs() < 1e-12);
        assert!((probs[3] - 0.05).abs() < 1e-12);
        assert!(
            table
                .expert_router_probs("blk.4.ffn_gate_exps.weight", 8)
                .is_none()
        );
        assert!(
            table
                .expert_router_probs("blk.99.missing.weight", 4)
                .is_none()
        );
        table
            .insert(
                "blk.5.ffn_gate_exps.weight",
                vec![1.0f32; 2 * 8],
                vec![0.0, f32::NAN],
            )
            .unwrap();
        assert!(
            table
                .expert_router_probs("blk.5.ffn_gate_exps.weight", 2)
                .is_none()
        );
    }
}
