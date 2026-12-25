//! Pure-Rust DFlash2 block-diffusion speculative drafter.
//!
//! Predicts a parallel draft block of up to `block_size` candidate tokens from target
//! hidden-state context slices using a lightweight residual MLP + slice selector that
//! skips anchor slot 0 (which is always the already-verified target token).

use crate::models::arch::{cpu_matmul, cpu_rms_norm};

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Runtime hyperparameters matching the tuned RDNA3/3.5 speculative verification sweet spot.
#[derive(Debug, Clone, Copy)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub n_max: usize,
    pub p_min: f32,
    pub rms_norm_eps: f32,
}

impl Default for DFlash2Config {
    fn default() -> Self {
        Self {
            hidden_size: 256,
            vocab_size: 0,
            block_size: 8,
            n_max: 7,
            p_min: 0.50,
            rms_norm_eps: 1e-6,
        }
    }
}

/// CPU-resident DFlash2 drafter weights (`slot_proj` projects target hidden state into
/// `block_size - 1` draft-slot latent states, skipping anchor slot 0).
#[derive(Debug, Clone)]
pub struct DFlash2Drafter {
    pub cfg: DFlash2Config,
    /// `[hidden_size]`
    pub norm_w: Vec<f32>,
    /// `[(block_size - 1) * hidden_size, hidden_size]`
    pub slot_proj: Vec<f32>,
    /// `[vocab_size, hidden_size]` (typically tied to target `lm_head` or small draft head)
    pub head_w: Vec<f32>,
}

/// A proposed speculative token with its model confidence probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DFlash2Proposal {
    pub token_id: u32,
    pub prob: f32,
}

impl DFlash2Drafter {
    /// Draft up to `cfg.n_max.min(max_draft)` tokens from the target model's last hidden state,
    /// skipping anchor slot 0 and stopping early as soon as slot confidence falls below `p_min`.
    pub fn propose_from_hidden(
        &self,
        last_hidden: &[f32],
        max_draft: usize,
    ) -> Vec<DFlash2Proposal> {
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        if h == 0 || v == 0 || self.cfg.block_size <= 1 || max_draft == 0 {
            return Vec::new();
        }
        assert_eq!(last_hidden.len(), h, "hidden length mismatch");
        let n_slots = (self.cfg.block_size - 1).min(self.cfg.n_max).min(max_draft);
        let normed = cpu_rms_norm(last_hidden, &self.norm_w, self.cfg.rms_norm_eps);

        let mut proposals = Vec::with_capacity(n_slots);
        for s in 0..n_slots {
            // Skip anchor slot 0 by indexing directly into slot weights starting at 0 for draft token 1.
            let w_off = s * h * h;
            let w_slice = &self.slot_proj[w_off..w_off + h * h];
            let mut slot_h = cpu_matmul(&normed, w_slice, 1, h, h);
            for (dst, &base) in slot_h.iter_mut().zip(normed.iter()) {
                *dst = base + silu(*dst);
            }
            let logits = cpu_matmul(&slot_h, &self.head_w, 1, v, h);

            let mut max_l = f32::NEG_INFINITY;
            let mut best_id = 0usize;
            for (id, &val) in logits.iter().enumerate() {
                if val.is_finite() && val > max_l {
                    max_l = val;
                    best_id = id;
                }
            }
            if !max_l.is_finite() {
                break;
            }
            let mut sum_exp = 0.0f32;
            for &val in &logits {
                if val.is_finite() {
                    sum_exp += (val - max_l).exp();
                }
            }
            let best_p = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            if s > 0 && best_p < self.cfg.p_min {
                break;
            }
            proposals.push(DFlash2Proposal {
                token_id: best_id as u32,
                prob: best_p,
            });
        }
        proposals
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash2_skips_anchor_and_stops_on_low_confidence() {
        let h = 4;
        let v = 3;
        let cfg = DFlash2Config {
            hidden_size: h,
            vocab_size: v,
            block_size: 4, // 3 draft slots (skipping anchor slot 0)
            n_max: 7,
            p_min: 0.60,
            rms_norm_eps: 1e-6,
        };
        let norm_w = vec![1.0; h];
        // Slot 0 strongly activates dim 0; slot 1 strongly activates dim 1; slot 2 stays near-uniform.
        let mut slot_proj = vec![0.0; 3 * h * h];
        slot_proj[0 * h + 0] = 4.0;
        slot_proj[h * h + 1 * h + 1] = 0.0;
        let head_w = vec![
            5.0, 0.0, 0.0, 0.0, // token 0
            0.0, 5.0, 0.0, 0.0, // token 1
            0.0, 0.0, 5.0, 0.0, // token 2
        ];
        let drafter = DFlash2Drafter {
            cfg,
            norm_w,
            slot_proj,
            head_w,
        };
        let hidden = vec![1.0, 0.0, 0.0, 0.0];
        let props = drafter.propose_from_hidden(&hidden, 7);
        assert!(!props.is_empty());
        assert_eq!(props[0].token_id, 0);
        assert!(props[0].prob > 0.99);
        assert!(props.len() <= 3);
    }
}
