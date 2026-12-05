use std::collections::HashMap;

use crate::dtype::{CoreError, Result};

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
}

fn normalize_imatrix_key(name: &str) -> String {
    let mut s = name.strip_suffix(".weight").unwrap_or(name);
    s = s.strip_suffix(".in_sum2").unwrap_or(s);
    s = s.strip_suffix(".counts").unwrap_or(s);
    s.to_string()
}
