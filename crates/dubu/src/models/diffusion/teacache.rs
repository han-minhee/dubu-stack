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
use std::collections::VecDeque;

use crate::kernels::{Device, GpuBuffer};
use crate::models::diffusion::gpu_ops::{add_inplace_gpu, sub_gpu};

/// Feature forecasting order for residual step caching.
///
/// `ZeroOrder` is classic TeaCache residual reuse. `FirstOrder` and `SecondOrder`
/// apply TaylorSeer finite-difference extrapolation over the most recent computed
/// backbone residuals, permitting longer skip runs with lower trajectory drift.
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForecastOrder {
    #[default]
    ZeroOrder,
    FirstOrder,
    SecondOrder,
}

/// Configuration for TeaCache / TaylorSeer residual-delta step caching.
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
    /// Residual forecasting order (defaults to `ZeroOrder` for exact TeaCache compatibility).
    #[serde(default)]
    pub forecast_order: ForecastOrder,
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
            forecast_order: ForecastOrder::ZeroOrder,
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
            forecast_order: ForecastOrder::ZeroOrder,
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
            forecast_order: ForecastOrder::ZeroOrder,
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
            forecast_order: ForecastOrder::ZeroOrder,
        }
    }

    /// TaylorSeer 2nd-order finite-difference forecasting preset (`max_consecutive_skips = 3`).
    pub const fn taylor_seer() -> Self {
        Self {
            enabled: true,
            rel_l1_thresh: 0.28,
            poly_coeffs: [0.0, 0.0, 0.0, 1.0, 0.0],
            first_step_unconditional: true,
            last_step_unconditional: true,
            max_consecutive_skips: 3,
            forecast_order: ForecastOrder::SecondOrder,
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

/// Configuration for TaylorSeer finite-difference feature forecasting.
///
/// `order` is strictly supported for `1` (linear backward difference) and `2`
/// (quadratic Newton/Lagrange extrapolation). Distilled models with `total_steps <= 4`
/// are auto-disabled through the default `min_steps_to_enable = 5` guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaylorSeerConfig {
    /// Forecasting order: `1` (linear) or `2` (quadratic). Other values auto-disable forecasting.
    pub order: usize,
    /// Number of leading full-evaluation steps before forecasting is allowed.
    pub warmup_steps: usize,
    /// Maximum number of steps ahead of the latest full evaluation that may be forecast.
    pub forecast_interval: usize,
    /// Total number of denoising steps in the active trajectory.
    pub total_steps: usize,
    /// Minimum trajectory length required before forecasting activates (default `5`).
    pub min_steps_to_enable: usize,
}

impl Default for TaylorSeerConfig {
    fn default() -> Self {
        Self {
            order: 2,
            warmup_steps: 1,
            forecast_interval: 1,
            total_steps: 50,
            min_steps_to_enable: 5,
        }
    }
}

impl TaylorSeerConfig {
    /// Construct a configuration for `order` over a `total_steps` trajectory.
    pub fn new(order: usize, total_steps: usize) -> Self {
        Self {
            order,
            total_steps,
            ..Self::default()
        }
    }

    /// Returns `true` when forecasting is active.
    ///
    /// Order must be `1` or `2`, the trajectory must have at least 5 steps (and at least
    /// `min_steps_to_enable`), and `forecast_interval` must be positive.
    pub fn is_enabled(&self) -> bool {
        matches!(self.order, 1 | 2)
            && self.forecast_interval > 0
            && self.total_steps > 4
            && self.total_steps >= self.min_steps_to_enable
    }
}

#[derive(Debug, Clone)]
struct TaylorSeerEntry {
    step: usize,
    feature: Vec<f32>,
}

/// Ring-buffered TaylorSeer feature/residual forecaster over full-evaluation snapshots.
///
/// Stores up to three recent exact `f32` feature slices paired with their evaluation step
/// indices. Order `1` fits a line through the last two evaluations; order `2` uses the
/// exact three-point Lagrange polynomial through the last three evaluations, supporting
/// arbitrary non-uniform evaluation spacing. Forecasts return `None` on disabled configs,
/// insufficient history, non-finite data, or non-finite extrapolations so callers fall back
/// to a full evaluation.
#[derive(Debug, Clone)]
pub struct TaylorSeerForecaster {
    config: TaylorSeerConfig,
    history: VecDeque<TaylorSeerEntry>,
    feature_len: Option<usize>,
}

impl TaylorSeerForecaster {
    pub fn new(config: TaylorSeerConfig) -> Self {
        Self {
            config,
            history: VecDeque::with_capacity(3),
            feature_len: None,
        }
    }

    pub fn config(&self) -> &TaylorSeerConfig {
        &self.config
    }

    pub fn is_enabled(&self) -> bool {
        self.config.is_enabled()
    }

    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    pub fn last_evaluated_step(&self) -> Option<usize> {
        self.history.back().map(|entry| entry.step)
    }

    /// Clear history between prompts/trajectories.
    pub fn reset(&mut self) {
        self.history.clear();
        self.feature_len = None;
    }

    /// Record a full-evaluation feature snapshot at strictly increasing `step_idx`.
    ///
    /// Rejects non-finite features, mismatched feature lengths, and non-monotonic steps
    /// without mutating existing history.
    pub fn record(&mut self, step_idx: usize, feature: &[f32]) -> Result<()> {
        ensure!(
            feature.iter().all(|v| v.is_finite()),
            "TaylorSeer feature contains NaN/Inf"
        );
        if let Some(expected) = self.feature_len {
            ensure!(
                feature.len() == expected,
                "TaylorSeer feature length mismatch ({} vs {expected})",
                feature.len()
            );
        }
        if let Some(last) = self.history.back() {
            ensure!(
                step_idx > last.step,
                "TaylorSeer evaluation steps must be strictly increasing ({step_idx} after {})",
                last.step
            );
        }
        let order = self.config.order.clamp(1, 2);
        let capacity = order + 1;
        while self.history.len() >= capacity {
            self.history.pop_front();
        }
        self.feature_len = Some(feature.len());
        self.history.push_back(TaylorSeerEntry {
            step: step_idx,
            feature: feature.to_vec(),
        });
        Ok(())
    }

    /// Returns `true` when `target_step` can be served by a forecast instead of a full eval.
    pub fn should_forecast(&self, target_step: usize) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let Some(last) = self.history.back() else {
            return false;
        };
        if target_step <= last.step || target_step < self.config.warmup_steps {
            return false;
        }
        let Some(gap) = target_step.checked_sub(last.step) else {
            return false;
        };
        if gap > self.config.forecast_interval {
            return false;
        }
        self.history.len() > self.config.order
    }

    /// Extrapolate the feature vector at `target_step`, or return `None` when a full
    /// evaluation is required. Honors [`TaylorSeerForecaster::should_forecast`].
    pub fn forecast(&self, target_step: usize) -> Option<Vec<f32>> {
        if !self.should_forecast(target_step) {
            return None;
        }
        let last = self.history.back()?;
        let n = last.feature.len();
        if n == 0 {
            return Some(Vec::new());
        }
        let target = target_step as f64;
        let len = self.history.len();
        match self.config.order {
            1 => {
                let e0 = &self.history[len - 2];
                let e1 = &self.history[len - 1];
                let x0 = e0.step as f64;
                let x1 = e1.step as f64;
                let h = x1 - x0;
                if !h.is_finite() || h <= 0.0 {
                    return None;
                }
                let s = (target - x1) / h;
                if !s.is_finite() {
                    return None;
                }
                let c0 = -s;
                let c1 = 1.0 + s;
                let mut out = Vec::with_capacity(n);
                for (&a, &b) in e0.feature.iter().zip(e1.feature.iter()) {
                    let acc = c0 * a as f64 + c1 * b as f64;
                    if !acc.is_finite() {
                        return None;
                    }
                    let value = acc as f32;
                    if !value.is_finite() {
                        return None;
                    }
                    out.push(value);
                }
                Some(out)
            }
            2 => {
                let e0 = &self.history[len - 3];
                let e1 = &self.history[len - 2];
                let e2 = &self.history[len - 1];
                let x0 = e0.step as f64;
                let x1 = e1.step as f64;
                let x2 = e2.step as f64;
                let d01 = x0 - x1;
                let d02 = x0 - x2;
                let d12 = x1 - x2;
                if d01 == 0.0 || d02 == 0.0 || d12 == 0.0 {
                    return None;
                }
                let l0 = ((target - x1) * (target - x2)) / (d01 * d02);
                let l1 = ((target - x0) * (target - x2)) / ((x1 - x0) * d12);
                let l2 = ((target - x0) * (target - x1)) / ((x2 - x0) * (x2 - x1));
                if !(l0.is_finite() && l1.is_finite() && l2.is_finite()) {
                    return None;
                }
                let mut out = Vec::with_capacity(n);
                for ((&a, &b), &c) in e0
                    .feature
                    .iter()
                    .zip(e1.feature.iter())
                    .zip(e2.feature.iter())
                {
                    let acc = l0 * a as f64 + l1 * b as f64 + l2 * c as f64;
                    if !acc.is_finite() {
                        return None;
                    }
                    let value = acc as f32;
                    if !value.is_finite() {
                        return None;
                    }
                    out.push(value);
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// Write a forecast into `out`, returning `Ok(false)` when a full evaluation is needed.
    pub fn forecast_into(&self, target_step: usize, out: &mut [f32]) -> Result<bool> {
        if !self.should_forecast(target_step) {
            return Ok(false);
        }
        match self.forecast(target_step) {
            Some(feature) => {
                ensure!(
                    feature.len() == out.len(),
                    "TaylorSeer forecast length mismatch ({} vs {})",
                    feature.len(),
                    out.len()
                );
                out.copy_from_slice(&feature);
                Ok(true)
            }
            None => Ok(false),
        }
    }
}

/// CPU-resident TeaCache / TaylorSeer state holding up to 3 recent backbone residuals
/// (`hidden_out - hidden_in`) for 0th/1st/2nd-order finite-difference forecasting.
#[derive(Debug, Clone)]
pub struct TeaCacheHostState {
    controller: TeaCacheController,
    cached_residual: Vec<f32>,
    prev_residual_1: Vec<f32>,
    prev_residual_2: Vec<f32>,
    history_depth: usize,
    last_compute_step: Option<usize>,
    prev_compute_gap: usize,
    last_skip_offset: usize,
}

impl TeaCacheHostState {
    pub fn new(config: TeaCacheConfig) -> Self {
        Self {
            controller: TeaCacheController::new(config),
            cached_residual: Vec::new(),
            prev_residual_1: Vec::new(),
            prev_residual_2: Vec::new(),
            history_depth: 0,
            last_compute_step: None,
            prev_compute_gap: 1,
            last_skip_offset: 1,
        }
    }

    pub fn reset(&mut self) {
        self.controller.reset();
        self.cached_residual.clear();
        self.prev_residual_1.clear();
        self.prev_residual_2.clear();
        self.history_depth = 0;
        self.last_compute_step = None;
        self.prev_compute_gap = 1;
        self.last_skip_offset = 1;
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
        let decision = self.controller.decide(step_idx, total_steps, fingerprint);
        if decision == TeaCacheDecision::Compute {
            if let Some(prev) = self.last_compute_step {
                self.prev_compute_gap = step_idx.saturating_sub(prev).max(1);
            }
            self.last_compute_step = Some(step_idx);
            self.last_skip_offset = 1;
        } else {
            self.last_skip_offset = self
                .last_compute_step
                .map_or(1, |prev| step_idx.saturating_sub(prev).max(1));
        }
        decision
    }

    /// Store `cached_residual = hidden_out - hidden_in` and shift finite-difference history.
    pub fn store_residual(&mut self, hidden_out: &[f32], hidden_in: &[f32]) -> Result<()> {
        ensure!(
            hidden_out.len() == hidden_in.len(),
            "TeaCache host residual len mismatch ({} vs {})",
            hidden_out.len(),
            hidden_in.len()
        );
        if self.controller.config.forecast_order != ForecastOrder::ZeroOrder
            && self.cached_residual.len() == hidden_out.len()
        {
            if self.prev_residual_1.len() == hidden_out.len() {
                std::mem::swap(&mut self.prev_residual_2, &mut self.prev_residual_1);
            }
            std::mem::swap(&mut self.prev_residual_1, &mut self.cached_residual);
            self.history_depth = (self.history_depth + 1).min(3);
        } else {
            self.history_depth = 1;
        }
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

    /// Apply cached (or Taylor-extrapolated) residual in-place onto `hidden`.
    pub fn apply_residual(&self, hidden: &mut [f32]) -> Result<()> {
        ensure!(
            self.cached_residual.len() == hidden.len(),
            "TeaCache host cached residual len ({}) != hidden len ({})",
            self.cached_residual.len(),
            hidden.len()
        );
        let dt = (self.last_skip_offset as f32) / (self.prev_compute_gap.max(1) as f32);
        match (self.controller.config.forecast_order, self.history_depth) {
            (ForecastOrder::SecondOrder, d)
                if d >= 3
                    && self.prev_residual_1.len() == hidden.len()
                    && self.prev_residual_2.len() == hidden.len() =>
            {
                let c0 = 1.0 + 1.5 * dt + 0.5 * dt * dt;
                let c1 = -2.0 * dt - dt * dt;
                let c2 = 0.5 * dt + 0.5 * dt * dt;
                for i in 0..hidden.len() {
                    hidden[i] += c0 * self.cached_residual[i]
                        + c1 * self.prev_residual_1[i]
                        + c2 * self.prev_residual_2[i];
                }
            }
            (ForecastOrder::FirstOrder | ForecastOrder::SecondOrder, d)
                if d >= 2 && self.prev_residual_1.len() == hidden.len() =>
            {
                let c0 = 1.0 + dt;
                let c1 = -dt;
                for i in 0..hidden.len() {
                    hidden[i] += c0 * self.cached_residual[i] + c1 * self.prev_residual_1[i];
                }
            }
            _ => {
                for (dst, &r) in hidden.iter_mut().zip(self.cached_residual.iter()) {
                    *dst += r;
                }
            }
        }
        Ok(())
    }
}

/// GPU-resident TeaCache / TaylorSeer state keeping up to 3 recent backbone residuals in VRAM
/// (zero host roundtrips on cache hits or misses).
pub struct TeaCacheGpuState {
    controller: TeaCacheController,
    cached_residual: Option<GpuBuffer>,
    prev_residual_1: Option<GpuBuffer>,
    prev_residual_2: Option<GpuBuffer>,
    history_depth: usize,
    last_compute_step: Option<usize>,
    prev_compute_gap: usize,
    last_skip_offset: usize,
    cached_elems: usize,
}

impl TeaCacheGpuState {
    pub fn new(config: TeaCacheConfig) -> Self {
        Self {
            controller: TeaCacheController::new(config),
            cached_residual: None,
            prev_residual_1: None,
            prev_residual_2: None,
            history_depth: 0,
            last_compute_step: None,
            prev_compute_gap: 1,
            last_skip_offset: 1,
            cached_elems: 0,
        }
    }

    pub fn reset(&mut self) {
        self.controller.reset();
        self.history_depth = 0;
        self.last_compute_step = None;
        self.prev_compute_gap = 1;
        self.last_skip_offset = 1;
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
        let decision = self.controller.decide(step_idx, total_steps, fingerprint);
        if decision == TeaCacheDecision::Compute {
            if let Some(prev) = self.last_compute_step {
                self.prev_compute_gap = step_idx.saturating_sub(prev).max(1);
            }
            self.last_compute_step = Some(step_idx);
            self.last_skip_offset = 1;
        } else {
            self.last_skip_offset = self
                .last_compute_step
                .map_or(1, |prev| step_idx.saturating_sub(prev).max(1));
        }
        decision
    }

    /// Compute and cache `cached_residual = hidden_out - hidden_in` directly on GPU.
    pub fn store_residual_gpu(
        &mut self,
        dev: &Device,
        hidden_out: &GpuBuffer,
        hidden_in: &GpuBuffer,
        elems: usize,
    ) {
        if self.controller.config.forecast_order != ForecastOrder::ZeroOrder
            && self.cached_elems == elems
            && self.cached_residual.is_some()
        {
            if self.prev_residual_1.is_some() {
                std::mem::swap(&mut self.prev_residual_2, &mut self.prev_residual_1);
            }
            std::mem::swap(&mut self.prev_residual_1, &mut self.cached_residual);
            self.history_depth = (self.history_depth + 1).min(3);
        } else {
            self.history_depth = 1;
        }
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

    /// Add cached (or Taylor-extrapolated) residual directly onto `hidden` on GPU.
    pub fn apply_residual_gpu(&self, dev: &Device, hidden: &GpuBuffer, elems: usize) -> Result<()> {
        let r0 = self
            .cached_residual
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("TeaCacheGpuState has no cached residual"))?;
        ensure!(
            self.cached_elems == elems,
            "TeaCache GPU cached residual elems ({}) != requested ({elems})",
            self.cached_elems
        );
        let dt = (self.last_skip_offset as f32) / (self.prev_compute_gap.max(1) as f32);
        match (self.controller.config.forecast_order, self.history_depth) {
            (ForecastOrder::SecondOrder, d)
                if d >= 3
                    && let (Some(r1), Some(r2)) =
                        (self.prev_residual_1.as_ref(), self.prev_residual_2.as_ref())
                    && r1.len >= elems
                    && r2.len >= elems =>
            {
                let c0 = 1.0 + 1.5 * dt + 0.5 * dt * dt;
                let c1 = -2.0 * dt - dt * dt;
                let c2 = 0.5 * dt + 0.5 * dt * dt;
                crate::kernels::sampling::scale_add_f32(dev, hidden, r0, c0, elems);
                crate::kernels::sampling::scale_add_f32(dev, hidden, r1, c1, elems);
                crate::kernels::sampling::scale_add_f32(dev, hidden, r2, c2, elems);
            }
            (ForecastOrder::FirstOrder | ForecastOrder::SecondOrder, d)
                if d >= 2
                    && let Some(r1) = self.prev_residual_1.as_ref()
                    && r1.len >= elems =>
            {
                let c0 = 1.0 + dt;
                let c1 = -dt;
                crate::kernels::sampling::scale_add_f32(dev, hidden, r0, c0, elems);
                crate::kernels::sampling::scale_add_f32(dev, hidden, r1, c1, elems);
            }
            _ => {
                add_inplace_gpu(dev, hidden, r0, elems);
            }
        }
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
            disabled.store_residual(&[2.0; 8], &[1.0; 8]).unwrap();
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
                fast.store_residual(&[3.0; 8], &[1.0; 8]).unwrap();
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
    fn taylor_seer_extrapolates_linear_and_quadratic_trajectories() {
        let mut cfg = TeaCacheConfig::taylor_seer();
        cfg.rel_l1_thresh = 10.0;
        cfg.first_step_unconditional = false;
        cfg.last_step_unconditional = false;
        cfg.max_consecutive_skips = 0;

        let mut st = TeaCacheHostState::new(cfg);
        // r(t) = t^2 + 2t + 1 at t = 0, 1, 2 -> [1, 4, 9]; extrapolated at t = 3 -> 16!
        for t in 0..3 {
            let r = (t * t + 2 * t + 1) as f32;
            assert_eq!(st.decide(t, 5, &[t as f32]), TeaCacheDecision::Compute);
            st.store_residual(&[r], &[0.0]).unwrap();
        }
        cfg.max_consecutive_skips = 2;
        let mut st2 = TeaCacheHostState::new(cfg);
        for t in 0..3 {
            let r = (t * t + 2 * t + 1) as f32;
            if t == 0 {
                assert_eq!(st2.decide(t, 5, &[1.0]), TeaCacheDecision::Compute);
            } else {
                // Force compute by jumping fingerprint exponentially so rel_l1 > rel_l1_thresh.
                let fp = 100.0_f32.powi(t as i32);
                assert_eq!(st2.decide(t, 5, &[fp]), TeaCacheDecision::Compute);
            }
            st2.store_residual(&[r], &[0.0]).unwrap();
        }
        // Step 3 with identical fingerprint hits cache and extrapolates quadratic r(3) = 16.0.
        assert_eq!(st2.decide(3, 5, &[10_000.0]), TeaCacheDecision::ReuseCached);
        let mut h = [0.0f32];
        st2.apply_residual(&mut h).unwrap();
        assert!((h[0] - 16.0).abs() < 1e-4, "expected 16.0, got {}", h[0]);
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

    #[test]
    fn taylor_seer_auto_disables_short_distilled_trajectories() {
        for total_steps in 1..=4 {
            let cfg = TaylorSeerConfig {
                total_steps,
                ..TaylorSeerConfig::default()
            };
            assert!(
                !cfg.is_enabled(),
                "total_steps={total_steps} must auto-disable TaylorSeer"
            );
            let mut fc = TaylorSeerForecaster::new(cfg);
            assert!(!fc.is_enabled());
            for step in 0..=total_steps.min(3) {
                let feature = vec![step as f32, 2.0 * step as f32];
                fc.record(step, &feature).unwrap();
                assert!(fc.forecast(step + 1).is_none());
            }
            assert!(!fc.should_forecast(1));
        }
        let enabled = TaylorSeerConfig {
            total_steps: 5,
            ..TaylorSeerConfig::default()
        };
        assert!(enabled.is_enabled());
        assert!(TaylorSeerConfig::new(1, 10).is_enabled());
        assert!(!TaylorSeerConfig::new(3, 10).is_enabled());
        assert!(!TaylorSeerConfig::new(0, 10).is_enabled());
    }

    #[test]
    fn taylor_seer_exact_linear_and_quadratic_recovery() {
        // Order 1: exact linear recovery over non-uniform step spacing.
        let linear_cfg = TaylorSeerConfig {
            order: 1,
            warmup_steps: 0,
            forecast_interval: 3,
            total_steps: 20,
            min_steps_to_enable: 5,
        };
        let mut lin = TaylorSeerForecaster::new(linear_cfg);
        let f = |t: f32| -> Vec<f32> {
            (0..8)
                .map(|i| (i as f32 + 1.0) * (2.5 * t + 0.75) - (i as f32) * 1.25)
                .collect()
        };
        lin.record(0, &f(0.0)).unwrap();
        lin.record(3, &f(3.0)).unwrap();
        let target = 5usize;
        let pred = lin.forecast(target).unwrap();
        let truth = f(target as f32);
        let max_err = pred
            .iter()
            .zip(truth.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "linear order-1 max_err={max_err}");

        // Order 2: exact quadratic recovery over non-uniform evaluation indices (0, 2, 5).
        let quad_cfg = TaylorSeerConfig {
            order: 2,
            warmup_steps: 0,
            forecast_interval: 8,
            total_steps: 30,
            min_steps_to_enable: 5,
        };
        let mut quad = TaylorSeerForecaster::new(quad_cfg);
        let q = |t: f32| -> Vec<f32> {
            (0..6)
                .map(|i| {
                    let scale = (i as f32 + 1.0) * 0.25;
                    scale * (2.0 * t * t - 3.0 * t + 1.0) + (i as f32) * 0.5
                })
                .collect()
        };
        for t in [0usize, 2, 5] {
            quad.record(t, &q(t as f32)).unwrap();
        }
        for target in [7usize, 8, 11] {
            let pred = quad.forecast(target).unwrap();
            let truth = q(target as f32);
            let max_err = pred
                .iter()
                .zip(truth.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "quadratic order-2 target={target} max_err={max_err}"
            );
        }
    }

    #[test]
    fn taylor_seer_non_uniform_spacing_reset_and_insufficient_history() {
        let cfg = TaylorSeerConfig {
            order: 2,
            warmup_steps: 0,
            forecast_interval: 10,
            total_steps: 25,
            min_steps_to_enable: 5,
        };
        let mut fc = TaylorSeerForecaster::new(cfg);
        assert!(fc.forecast(1).is_none());
        fc.record(0, &[0.0, 0.0]).unwrap();
        assert!(fc.forecast(1).is_none(), "one snapshot must fall back");
        fc.record(4, &[16.0, 32.0]).unwrap();
        assert!(
            fc.forecast(5).is_none(),
            "order-2 needs three snapshots to fall back"
        );
        // r(t) = [t^2, 2t^2] evaluated at t = 0, 4, 9 (non-uniform spacing).
        fc.record(9, &[81.0, 162.0]).unwrap();
        // Note: f(4) = 16 above, so the quadratic fit is exact at t = 14 -> 196.
        let pred = fc.forecast(14).unwrap();
        assert!((pred[0] - 196.0).abs() < 1e-4);
        assert!((pred[1] - 392.0).abs() < 1e-4);

        // Warmup + interval gating.
        let gated_cfg = TaylorSeerConfig {
            order: 1,
            warmup_steps: 2,
            forecast_interval: 2,
            total_steps: 10,
            min_steps_to_enable: 5,
        };
        let mut gated = TaylorSeerForecaster::new(gated_cfg);
        gated.record(0, &[0.0]).unwrap();
        gated.record(1, &[1.0]).unwrap();
        assert!(!gated.should_forecast(1));
        assert!(gated.should_forecast(2));
        assert!(gated.should_forecast(3));
        assert!(!gated.should_forecast(4));

        // Reset between prompts clears history and allows step indices to restart at 0.
        fc.reset();
        assert_eq!(fc.history_len(), 0);
        assert_eq!(fc.last_evaluated_step(), None);
        assert!(fc.forecast(5).is_none());
        fc.record(0, &[4.0, 8.0]).unwrap();
        fc.record(1, &[9.0, 18.0]).unwrap();
        fc.record(2, &[16.0, 32.0]).unwrap();
        let pred = fc.forecast(3).unwrap();
        assert!((pred[0] - 25.0).abs() < 1e-4);
        assert!((pred[1] - 50.0).abs() < 1e-4);
    }

    #[test]
    fn taylor_seer_rejects_nan_and_length_mismatch_safely() {
        let cfg = TaylorSeerConfig {
            order: 2,
            warmup_steps: 0,
            forecast_interval: 4,
            total_steps: 20,
            min_steps_to_enable: 5,
        };
        let mut fc = TaylorSeerForecaster::new(cfg);
        fc.record(0, &[0.0, 1.0]).unwrap();
        assert!(fc.record(1, &[f32::NAN, 1.0]).is_err());
        assert!(fc.record(1, &[1.0, f32::INFINITY]).is_err());
        assert!(
            fc.record(1, &[1.0, 2.0, 3.0]).is_err(),
            "mismatched length must error"
        );
        assert!(
            fc.record(0, &[1.0, 2.0]).is_err(),
            "non-monotonic step must error"
        );
        assert_eq!(
            fc.history_len(),
            1,
            "failed records must not mutate history"
        );
        fc.record(1, &[1.0, 4.0]).unwrap();
        fc.record(2, &[4.0, 9.0]).unwrap();
        let mut wrong_len = [0.0f32; 3];
        assert!(fc.forecast_into(3, &mut wrong_len).is_err());
        let mut right_len = [0.0f32; 2];
        assert!(fc.forecast_into(3, &mut right_len).unwrap());
        assert!((right_len[0] - 9.0).abs() < 1e-4);
        assert!((right_len[1] - 16.0).abs() < 1e-4);

        // Non-finite extrapolation (f32 overflow) falls back to full evaluation.
        let mut huge = TaylorSeerForecaster::new(TaylorSeerConfig {
            order: 1,
            warmup_steps: 0,
            forecast_interval: 10,
            total_steps: 20,
            min_steps_to_enable: 5,
        });
        huge.record(0, &[f32::MAX * 0.5]).unwrap();
        huge.record(1, &[f32::MAX * 0.75]).unwrap();
        assert!(huge.forecast(4).is_none());
    }

    #[test]
    fn taylor_seer_forecast_enforces_should_forecast_gate() {
        let cfg = TaylorSeerConfig {
            order: 1,
            warmup_steps: 0,
            forecast_interval: 2,
            total_steps: 10,
            min_steps_to_enable: 5,
        };
        let mut fc = TaylorSeerForecaster::new(cfg);
        fc.record(0, &[0.0]).unwrap();
        fc.record(1, &[1.0]).unwrap();
        assert!(!fc.should_forecast(4));
        assert!(fc.forecast(4).is_none());
        let mut out = [0.0f32; 1];
        assert!(!fc.forecast_into(4, &mut out).unwrap());
        assert_eq!(out[0], 0.0);

        assert!(fc.should_forecast(2));
        let pred = fc.forecast(2).unwrap();
        assert!((pred[0] - 2.0).abs() < 1e-6);
    }
}
