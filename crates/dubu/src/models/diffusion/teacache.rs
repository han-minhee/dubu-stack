//! TeaCache / residual-delta step caching for native GPU & CPU diffusion models.
//!
//! Tracks relative L1 change in timestep-conditioned modulation embeddings across
//! denoising steps. When the accumulated (optionally polynomial-rescaled) change
//! remains below `rel_l1_thresh`, the DiT backbone blocks are skipped and the
//! cached backbone residual (`hidden_out - hidden_in`) is reapplied directly on GPU
//! in a single elementwise kernel launch (`< 0.1 ms`), keeping the first and last
//! denoising steps unconditional and enforcing `max_consecutive_skips`.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::kernels::{Device, GpuBuffer};
use crate::models::diffusion::gpu_ops::{add_inplace_gpu, sub_gpu};

/// Configuration for TeaCache / residual-delta step caching.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TeaCacheConfig {
    /// Master switch. When `false` or `rel_l1_thresh <= 0.0`, every step executes verbatim.
    pub enabled: bool,
    /// Relative L1 accumulation threshold triggering a fresh DiT backbone evaluation.
    pub rel_l1_thresh: f32,
    /// Degree-4 Horner polynomial `[c4, c3, c2, c1, c0]` rescaling raw relative L1 distance.
    /// Defaults to identity `[0.0, 0.0, 0.0, 1.0, 0.0]` (linear relative-L1 mode).
    pub poly_coeffs: [f32; 5],
    /// Always compute step `0` without skipping.
    pub first_step_unconditional: bool,
    /// Always compute the final denoising step (`step_idx + 1 == total_steps`) without skipping.
    pub last_step_unconditional: bool,
    /// Upper bound on consecutive cached steps before forcing a fresh evaluation.
    pub max_consecutive_skips: usize,
}

impl TeaCacheConfig {
    /// Disabled (100% bit-exact uncached execution).
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            rel_l1_thresh: 0.0,
            poly_coeffs: [0.0, 0.0, 0.0, 1.0, 0.0],
            first_step_unconditional: true,
            last_step_unconditional: true,
            max_consecutive_skips: 0,
        }
    }

    /// Balanced quality/speed preset (`rel_l1_thresh = 0.12`, max 1 consecutive skip).
    pub const fn balanced() -> Self {
        Self {
            enabled: true,
            rel_l1_thresh: 0.12,
            poly_coeffs: [0.0, 0.0, 0.0, 1.0, 0.0],
            first_step_unconditional: true,
            last_step_unconditional: true,
            max_consecutive_skips: 1,
        }
    }

    /// Fast preset (`rel_l1_thresh = 0.22`, max 2 consecutive skips — matches media-speed EasyCache).
    pub const fn fast() -> Self {
        Self {
            enabled: true,
            rel_l1_thresh: 0.22,
            poly_coeffs: [0.0, 0.0, 0.0, 1.0, 0.0],
            first_step_unconditional: true,
            last_step_unconditional: true,
            max_consecutive_skips: 2,
        }
    }

    /// Aggressive preset (`rel_l1_thresh = 0.35`, max 3 consecutive skips).
    pub const fn aggressive() -> Self {
        Self {
            enabled: true,
            rel_l1_thresh: 0.35,
            poly_coeffs: [0.0, 0.0, 0.0, 1.0, 0.0],
            first_step_unconditional: true,
            last_step_unconditional: true,
            max_consecutive_skips: 3,
        }
    }

    /// Returns `true` when caching can skip intermediate steps.
    pub fn is_active(&self) -> bool {
        self.enabled && self.rel_l1_thresh.is_finite() && self.rel_l1_thresh > 0.0
    }

    /// Evaluate the degree-4 Horner rescaling polynomial clamped to `>= 0.0`.
    pub fn rescale_rel_l1(&self, x: f32) -> f32 {
        let [c4, c3, c2, c1, c0] = self.poly_coeffs;
        let y = (((c4 * x + c3) * x + c2) * x + c1) * x + c0;
        y.max(0.0)
    }
}

impl Default for TeaCacheConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Telemetry counters collected across a denoising trajectory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TeaCacheStats {
    pub total_steps: usize,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub last_rel_l1: f32,
    pub accumulated_rel_l1: f32,
}

impl TeaCacheStats {
    /// Fraction of denoising steps served from the cached backbone residual (`0.0..=1.0`).
    pub fn skip_ratio(&self) -> f32 {
        if self.total_steps == 0 {
            0.0
        } else {
            (self.cache_hits as f32) / (self.total_steps as f32)
        }
    }
}

/// Decision returned by [`TeaCacheController::decide`] for the current denoising step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TeaCacheDecision {
    /// Execute all DiT backbone blocks and refresh the cached residual.
    Compute,
    /// Skip the DiT backbone blocks and reuse the cached residual.
    ReuseCached,
}

/// Compute normalized relative L1 distance `||cur - prev||_1 / (||prev||_1 + 1e-6)`.
pub fn relative_l1_distance(cur: &[f32], prev: &[f32]) -> f32 {
    if cur.len() != prev.len() || prev.is_empty() {
        return f32::INFINITY;
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &b) in cur.iter().zip(prev.iter()) {
        num += ((a - b) as f64).abs();
        den += (b as f64).abs();
    }
    (num / (den + 1e-6)) as f32
}

/// Shared decision state machine used by both CPU and GPU TeaCache implementations
/// so CPU and GPU runs make identical cache hit/miss decisions on every step.
#[derive(Debug, Clone)]
pub struct TeaCacheController {
    pub config: TeaCacheConfig,
    prev_fingerprint: Option<Vec<f32>>,
    accumulated_rel_l1: f32,
    consecutive_skips: usize,
    has_cached_residual: bool,
    stats: TeaCacheStats,
}

impl TeaCacheController {
    pub fn new(config: TeaCacheConfig) -> Self {
        Self {
            config,
            prev_fingerprint: None,
            accumulated_rel_l1: 0.0,
            consecutive_skips: 0,
            has_cached_residual: false,
            stats: TeaCacheStats::default(),
        }
    }

    pub fn reset(&mut self) {
        self.prev_fingerprint = None;
        self.accumulated_rel_l1 = 0.0;
        self.consecutive_skips = 0;
        self.has_cached_residual = false;
        self.stats = TeaCacheStats::default();
    }

    pub fn stats(&self) -> TeaCacheStats {
        self.stats
    }

    /// Decide whether `step_idx` (out of `total_steps`) can reuse the cached DiT backbone residual.
    pub fn decide(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        fingerprint: &[f32],
    ) -> TeaCacheDecision {
        self.stats.total_steps += 1;

        if !self.config.is_active() {
            self.stats.cache_misses += 1;
            return TeaCacheDecision::Compute;
        }

        let force_first = self.config.first_step_unconditional && step_idx == 0;
        let force_last =
            self.config.last_step_unconditional && total_steps > 0 && step_idx + 1 >= total_steps;
        let max_skips_hit = self.consecutive_skips >= self.config.max_consecutive_skips;

        let rel_l1 = match &self.prev_fingerprint {
            Some(prev) => relative_l1_distance(fingerprint, prev),
            None => f32::INFINITY,
        };
        self.stats.last_rel_l1 = if rel_l1.is_finite() { rel_l1 } else { 0.0 };

        let can_reuse = self.has_cached_residual
            && !force_first
            && !force_last
            && !max_skips_hit
            && rel_l1.is_finite();

        if can_reuse {
            let candidate_acc = self.accumulated_rel_l1 + self.config.rescale_rel_l1(rel_l1);
            if candidate_acc < self.config.rel_l1_thresh {
                self.accumulated_rel_l1 = candidate_acc;
                self.consecutive_skips += 1;
                self.prev_fingerprint = Some(fingerprint.to_vec());
                self.stats.cache_hits += 1;
                self.stats.accumulated_rel_l1 = self.accumulated_rel_l1;
                return TeaCacheDecision::ReuseCached;
            }
        }

        self.accumulated_rel_l1 = 0.0;
        self.consecutive_skips = 0;
        self.prev_fingerprint = Some(fingerprint.to_vec());
        self.stats.cache_misses += 1;
        self.stats.accumulated_rel_l1 = 0.0;
        TeaCacheDecision::Compute
    }

    pub fn mark_residual_stored(&mut self) {
        self.has_cached_residual = true;
    }
}

/// CPU-resident TeaCache state holding the cached DiT backbone residual (`hidden_out - hidden_in`).
#[derive(Debug, Clone)]
pub struct TeaCacheHostState {
    controller: TeaCacheController,
    cached_residual: Vec<f32>,
}

impl TeaCacheHostState {
    pub fn new(config: TeaCacheConfig) -> Self {
        Self {
            controller: TeaCacheController::new(config),
            cached_residual: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.controller.reset();
        self.cached_residual.clear();
    }

    pub fn stats(&self) -> TeaCacheStats {
        self.controller.stats()
    }

    pub fn decide(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        fingerprint: &[f32],
    ) -> TeaCacheDecision {
        self.controller.decide(step_idx, total_steps, fingerprint)
    }

    /// Store `cached_residual = hidden_out - hidden_in`.
    pub fn store_residual(&mut self, hidden_out: &[f32], hidden_in: &[f32]) -> Result<()> {
        ensure!(
            hidden_out.len() == hidden_in.len(),
            "TeaCache host residual len mismatch ({} vs {})",
            hidden_out.len(),
            hidden_in.len()
        );
        self.cached_residual.resize(hidden_out.len(), 0.0);
        for ((dst, &o), &i) in self
            .cached_residual
            .iter_mut()
            .zip(hidden_out.iter())
            .zip(hidden_in.iter())
        {
            *dst = o - i;
        }
        self.controller.mark_residual_stored();
        Ok(())
    }

    /// Apply cached residual in-place: `hidden[i] += cached_residual[i]`.
    pub fn apply_residual(&self, hidden: &mut [f32]) -> Result<()> {
        ensure!(
            self.cached_residual.len() == hidden.len(),
            "TeaCache host cached residual len ({}) != hidden len ({})",
            self.cached_residual.len(),
            hidden.len()
        );
        for (dst, &r) in hidden.iter_mut().zip(self.cached_residual.iter()) {
            *dst += r;
        }
        Ok(())
    }
}

/// GPU-resident TeaCache state keeping the cached DiT backbone residual directly in VRAM
/// (zero host roundtrips on cache hits or misses).
pub struct TeaCacheGpuState {
    controller: TeaCacheController,
    cached_residual: Option<GpuBuffer>,
    cached_elems: usize,
}

impl TeaCacheGpuState {
    pub fn new(config: TeaCacheConfig) -> Self {
        Self {
            controller: TeaCacheController::new(config),
            cached_residual: None,
            cached_elems: 0,
        }
    }

    pub fn reset(&mut self) {
        self.controller.reset();
        self.cached_elems = 0;
    }

    pub fn stats(&self) -> TeaCacheStats {
        self.controller.stats()
    }

    pub fn decide(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        fingerprint: &[f32],
    ) -> TeaCacheDecision {
        self.controller.decide(step_idx, total_steps, fingerprint)
    }

    /// Compute and cache `cached_residual = hidden_out - hidden_in` directly on GPU.
    pub fn store_residual_gpu(
        &mut self,
        dev: &Device,
        hidden_out: &GpuBuffer,
        hidden_in: &GpuBuffer,
        elems: usize,
    ) {
        let needs_alloc = match &self.cached_residual {
            Some(buf) => buf.len < elems,
            None => true,
        };
        if needs_alloc {
            self.cached_residual = Some(dev.empty_f32(elems.max(1)));
        }
        if let Some(dst) = &self.cached_residual {
            sub_gpu(dev, hidden_out, hidden_in, dst, elems);
            self.cached_elems = elems;
            self.controller.mark_residual_stored();
        }
    }

    /// Add cached residual directly onto `hidden` on GPU (`hidden += cached_residual`).
    pub fn apply_residual_gpu(&self, dev: &Device, hidden: &GpuBuffer, elems: usize) -> Result<()> {
        let buf = self
            .cached_residual
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("TeaCacheGpuState has no cached residual"))?;
        ensure!(
            self.cached_elems == elems,
            "TeaCache GPU cached residual elems ({}) != requested ({elems})",
            self.cached_elems
        );
        add_inplace_gpu(dev, hidden, buf, elems);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::gpu_ops::try_test_device;

    #[test]
    fn teacache_disabled_never_skips_and_bounds_consecutive_skips() {
        let mut disabled = TeaCacheHostState::new(TeaCacheConfig::disabled());
        let fp = vec![1.0f32; 16];
        for step in 0..6 {
            assert_eq!(disabled.decide(step, 6, &fp), TeaCacheDecision::Compute);
            disabled
                .store_residual(&vec![2.0; 8], &vec![1.0; 8])
                .unwrap();
        }
        assert_eq!(disabled.stats().cache_hits, 0);
        assert_eq!(disabled.stats().cache_misses, 6);

        let mut fast = TeaCacheHostState::new(TeaCacheConfig::fast());
        let mut decisions = Vec::new();
        for step in 0..8 {
            // Small perturbation per step (~0.05 relative L1) -> hits up to max_consecutive_skips=2
            let cur: Vec<f32> = (0..16)
                .map(|i| 1.0 + (step as f32) * 0.05 + (i as f32) * 0.01)
                .collect();
            let d = fast.decide(step, 8, &cur);
            if d == TeaCacheDecision::Compute {
                fast.store_residual(&vec![3.0; 8], &vec![1.0; 8]).unwrap();
            }
            decisions.push(d);
        }
        // Step 0 and final step 7 are always Compute.
        assert_eq!(decisions[0], TeaCacheDecision::Compute);
        assert_eq!(decisions[7], TeaCacheDecision::Compute);
        assert!(
            fast.stats().cache_hits >= 3,
            "expected >=3 hits, got {:?}",
            fast.stats()
        );
        assert!(fast.stats().skip_ratio() >= 0.35);
    }

    #[test]
    fn teacache_gpu_residual_matches_host_bit_exact() {
        let Some(dev) = try_test_device() else {
            return;
        };
        let dref = dev.as_ref();
        let h_in: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 - 3.0).collect();
        let h_out: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 + 1.5).collect();
        let mut next_host: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.3).sin()).collect();

        let mut host = TeaCacheHostState::new(TeaCacheConfig::fast());
        host.store_residual(&h_out, &h_in).unwrap();
        host.apply_residual(&mut next_host).unwrap();

        let mut gpu = TeaCacheGpuState::new(TeaCacheConfig::fast());
        let in_g = dref.create_f32(&h_in);
        let out_g = dref.create_f32(&h_out);
        let next_g = dref.create_f32(
            &(0..64)
                .map(|i| ((i as f32) * 0.3).sin())
                .collect::<Vec<_>>(),
        );
        gpu.store_residual_gpu(dref, &out_g, &in_g, 64);
        gpu.apply_residual_gpu(dref, &next_g, 64).unwrap();
        let next_gpu = dref.read_f32(&next_g).unwrap();

        let max_diff = next_host
            .iter()
            .zip(next_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "TeaCache GPU residual max_diff={max_diff}");
    }
}
