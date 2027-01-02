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

use crate::models::diffusion::gpu_ops::{add_inplace_gpu, sub_gpu};
use dubu_kernels::kernels::{Device, GpuBuffer};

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

/// Zero-tuning EasyCache transformation-rate estimator configuration (arXiv:2507.02860).
///
/// Tracks the running output-to-input residual transformation rate `k = ||dx_out|| / ||dx_in||`
/// across computed steps and skips evaluation while the accumulated predicted drift stays below
/// `drift_thresh`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EasyCacheConfig {
    pub enabled: bool,
    pub drift_thresh: f32,
    pub warmup_steps: usize,
    pub max_consecutive_skips: usize,
    pub first_step_unconditional: bool,
    pub last_step_unconditional: bool,
}

impl Default for EasyCacheConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            drift_thresh: 0.15,
            warmup_steps: 2,
            max_consecutive_skips: 2,
            first_step_unconditional: true,
            last_step_unconditional: true,
        }
    }
}

impl EasyCacheConfig {
    pub const fn balanced() -> Self {
        Self {
            enabled: true,
            drift_thresh: 0.15,
            warmup_steps: 2,
            max_consecutive_skips: 2,
            first_step_unconditional: true,
            last_step_unconditional: true,
        }
    }

    pub fn is_active(&self) -> bool {
        self.enabled && self.drift_thresh.is_finite() && self.drift_thresh > 0.0
    }
}

/// Stateful transformation-rate controller for EasyCache step reuse.
#[derive(Debug, Clone)]
pub struct EasyCacheController {
    pub config: EasyCacheConfig,
    prev_input_norm: Option<f32>,
    rate_ema: f32,
    accum_drift: f32,
    consecutive_skips: usize,
    computed_steps: usize,
    stats: TeaCacheStats,
}

impl EasyCacheController {
    pub fn new(config: EasyCacheConfig) -> Self {
        Self {
            config,
            prev_input_norm: None,
            rate_ema: 1.0,
            accum_drift: 0.0,
            consecutive_skips: 0,
            computed_steps: 0,
            stats: TeaCacheStats::default(),
        }
    }

    pub fn stats(&self) -> TeaCacheStats {
        self.stats
    }

    /// Observe the input delta magnitude and decide whether to reuse the cached residual.
    pub fn decide(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        input_norm: f32,
    ) -> TeaCacheDecision {
        self.stats.total_steps += 1;
        if !self.config.is_active() {
            self.stats.cache_misses += 1;
            self.computed_steps += 1;
            return TeaCacheDecision::Compute;
        }
        let is_first = step_idx == 0;
        let is_last = total_steps > 0 && step_idx + 1 >= total_steps;
        let prev = self.prev_input_norm.replace(input_norm.abs());
        if (self.config.first_step_unconditional && is_first)
            || (self.config.last_step_unconditional && is_last)
            || self.computed_steps < self.config.warmup_steps
        {
            self.accum_drift = 0.0;
            self.consecutive_skips = 0;
            self.computed_steps += 1;
            self.stats.cache_misses += 1;
            return TeaCacheDecision::Compute;
        }
        let rel_in = match prev {
            Some(p) if p > 1e-6 => (input_norm.abs() - p).abs() / p,
            _ => f32::INFINITY,
        };
        let pred_drift = rel_in * self.rate_ema;
        if rel_in.is_finite()
            && self.consecutive_skips < self.config.max_consecutive_skips
            && self.accum_drift + pred_drift < self.config.drift_thresh
        {
            self.accum_drift += pred_drift;
            self.consecutive_skips += 1;
            self.stats.cache_hits += 1;
            return TeaCacheDecision::ReuseCached;
        }
        self.accum_drift = 0.0;
        self.consecutive_skips = 0;
        self.computed_steps += 1;
        self.stats.cache_misses += 1;
        TeaCacheDecision::Compute
    }

    /// Update the exponential moving average of `||dx_out|| / ||dx_in||` after a computed step.
    pub fn observe_transformation_rate(&mut self, input_delta_norm: f32, output_delta_norm: f32) {
        if input_delta_norm > 1e-6 && output_delta_norm.is_finite() {
            let ratio = (output_delta_norm / input_delta_norm).clamp(0.0, 10.0);
            self.rate_ema = 0.5 * self.rate_ema + 0.5 * ratio;
        }
    }
}

/// Unified step-caching policy across TeaCache, TaylorSeer, and EasyCache.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
#[derive(Default)]
pub enum StepCachePolicy {
    #[default]
    Disabled,
    TeaCache(TeaCacheConfig),
    TaylorSeer(TaylorSeerConfig),
    EasyCache(EasyCacheConfig),
}

impl StepCachePolicy {
    pub fn is_active(&self) -> bool {
        match self {
            Self::Disabled => false,
            Self::TeaCache(cfg) => cfg.is_active(),
            Self::TaylorSeer(cfg) => cfg.is_enabled(),
            Self::EasyCache(cfg) => cfg.is_active(),
        }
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
        self.decide_with_hint(step_idx, total_steps, fingerprint, None)
    }

    /// Shared decision path with an optional TaylorSeer forecast hint:
    /// `Some(true)` allows a forecast-guided reuse when the residual is available and guard
    /// steps permit it; `Some(false)` forces a fresh full evaluation. `None` preserves the
    /// classic relative-L1 threshold behavior.
    pub fn decide_with_hint(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        fingerprint: &[f32],
        forecast_hint: Option<bool>,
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

        let candidate_acc = self.accumulated_rel_l1 + self.config.rescale_rel_l1(rel_l1);
        let reuse = match forecast_hint {
            Some(false) => false,
            Some(true) => can_reuse,
            None => can_reuse && candidate_acc < self.config.rel_l1_thresh,
        };

        if reuse {
            self.accumulated_rel_l1 = candidate_acc;
            self.consecutive_skips += 1;
            self.prev_fingerprint = Some(fingerprint.to_vec());
            self.stats.cache_hits += 1;
            self.stats.accumulated_rel_l1 = self.accumulated_rel_l1;
            return TeaCacheDecision::ReuseCached;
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

    /// Override `total_steps` for the active trajectory.
    pub fn with_total_steps(mut self, total_steps: usize) -> Self {
        self.total_steps = total_steps;
        self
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

/// Telemetry counters for TaylorSeer forecast-gated residual reuse.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaylorSeerStats {
    /// Total number of denoising steps observed.
    pub total_steps: usize,
    /// Whether TaylorSeer forecasting was enabled for this trajectory.
    pub enabled: bool,
    /// `true` when the trajectory was too short (<= 4 steps) or order was invalid.
    pub auto_disabled: bool,
    /// Number of full DiT evaluations recorded in the forecast history.
    pub full_evaluations: usize,
    /// Number of steps where a forecast prediction was compared against the
    /// freshly computed modulation fingerprint.
    pub forecast_checks: usize,
    /// Number of steps skipped using a forecast that matched the fingerprint.
    pub forecast_guided_skips: usize,
    /// Number of steps forced through full evaluation because the forecast diverged.
    pub forecast_forced_computes: usize,
}

impl TaylorSeerStats {
    pub fn new(enabled: bool, total_steps: usize) -> Self {
        Self {
            total_steps,
            enabled,
            auto_disabled: !enabled,
            full_evaluations: 0,
            forecast_checks: 0,
            forecast_guided_skips: 0,
            forecast_forced_computes: 0,
        }
    }

    /// Stats for a short distilled trajectory where TaylorSeer auto-disabled.
    pub fn auto_disabled(total_steps: usize) -> Self {
        Self {
            total_steps,
            enabled: false,
            auto_disabled: true,
            full_evaluations: total_steps,
            forecast_checks: 0,
            forecast_guided_skips: 0,
            forecast_forced_computes: 0,
        }
    }

    /// Resolve a TaylorSeer config against a concrete trajectory length and build
    /// the matching TeaCache config (`disabled` when TaylorSeer auto-disables).
    pub fn for_trajectory(
        taylor_cfg: TaylorSeerConfig,
        total_steps: usize,
    ) -> (bool, TaylorSeerConfig, TeaCacheConfig) {
        let resolved = TaylorSeerConfig {
            total_steps,
            ..taylor_cfg
        };
        let enabled = resolved.is_enabled();
        let cache_cfg = if enabled {
            let mut cfg = TeaCacheConfig::taylor_seer();
            cfg.forecast_order = match resolved.order {
                1 => ForecastOrder::FirstOrder,
                _ => ForecastOrder::SecondOrder,
            };
            cfg
        } else {
            TeaCacheConfig::disabled()
        };
        (enabled, resolved, cache_cfg)
    }

    /// Fraction of denoising steps skipped via TaylorSeer-guided forecasts.
    pub fn skip_ratio(&self) -> f32 {
        if self.total_steps == 0 {
            0.0
        } else {
            (self.forecast_guided_skips as f32) / (self.total_steps as f32)
        }
    }
}

/// Resolve a TaylorSeer trajectory config and matching TeaCache config.
pub fn resolve_taylorseer_cache(
    taylor_cfg: TaylorSeerConfig,
    total_steps: usize,
) -> (bool, TaylorSeerConfig, TeaCacheConfig) {
    TaylorSeerStats::for_trajectory(taylor_cfg, total_steps)
}

#[derive(Debug, Clone)]
struct TaylorSeerEntry {
    step: usize,
    coord: f64,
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
    /// Uses the integer step index as the interpolation coordinate. Prefer
    /// [`TaylorSeerForecaster::record_with_coordinate`] when timesteps are non-uniform.
    pub fn record(&mut self, step_idx: usize, feature: &[f32]) -> Result<()> {
        self.record_with_coordinate(step_idx, step_idx as f64, feature)
    }

    /// Record a full-evaluation feature snapshot at `(step_idx, coordinate)` where
    /// `coordinate` is an actual timestep/sigma or arbitrary non-uniform step coordinate.
    ///
    /// Rejects non-finite features/coordinates, mismatched feature lengths, and
    /// non-monotonic steps/corresponding coordinates without mutating existing history.
    pub fn record_with_coordinate(
        &mut self,
        step_idx: usize,
        coordinate: f64,
        feature: &[f32],
    ) -> Result<()> {
        ensure!(
            coordinate.is_finite(),
            "TaylorSeer coordinate must be finite (got {coordinate})"
        );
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
            ensure!(
                coordinate > last.coord,
                "TaylorSeer evaluation coordinates must be strictly increasing ({coordinate} after {})",
                last.coord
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
            coord: coordinate,
            feature: feature.to_vec(),
        });
        Ok(())
    }

    /// Returns `true` when `target_step` can be served by a forecast instead of a full eval.
    pub fn should_forecast(&self, target_step: usize) -> bool {
        self.should_forecast_with_coordinate(target_step, target_step as f64)
    }

    /// Coordinate-aware variant of [`TaylorSeerForecaster::should_forecast`] for non-uniform
    /// timestep trajectories. `forecast_interval` is measured in timeline steps; coordinate
    /// spacing only affects extrapolation coefficients.
    pub fn should_forecast_with_coordinate(
        &self,
        target_step: usize,
        target_coordinate: f64,
    ) -> bool {
        if !self.is_enabled() || !target_coordinate.is_finite() {
            return false;
        }
        let Some(last) = self.history.back() else {
            return false;
        };
        if target_step <= last.step || target_step < self.config.warmup_steps {
            return false;
        }
        if target_coordinate <= last.coord {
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
        self.forecast_with_coordinate(target_step, target_step as f64)
    }

    /// Extrapolate the feature vector at `(target_step, target_coordinate)` using the
    /// exact Lagrange polynomial over the recorded non-uniform coordinates.
    pub fn forecast_with_coordinate(
        &self,
        target_step: usize,
        target_coordinate: f64,
    ) -> Option<Vec<f32>> {
        if !self.should_forecast_with_coordinate(target_step, target_coordinate) {
            return None;
        }
        let last = self.history.back()?;
        let n = last.feature.len();
        if n == 0 {
            return Some(Vec::new());
        }
        let target = target_coordinate;
        let len = self.history.len();
        match self.config.order {
            1 => {
                let e0 = &self.history[len - 2];
                let e1 = &self.history[len - 1];
                let x0 = e0.coord;
                let x1 = e1.coord;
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
                let x0 = e0.coord;
                let x1 = e1.coord;
                let x2 = e2.coord;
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

fn linear_extrapolation_coeffs(x0: f64, x1: f64, target: f64) -> Option<[f32; 2]> {
    if !(x0.is_finite() && x1.is_finite() && target.is_finite()) || target <= x1 || x1 <= x0 {
        return None;
    }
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
    let c0f = c0 as f32;
    let c1f = c1 as f32;
    (c0f.is_finite() && c1f.is_finite()).then_some([c0f, c1f])
}

fn quadratic_extrapolation_coeffs(x0: f64, x1: f64, x2: f64, target: f64) -> Option<[f32; 3]> {
    if !(x0.is_finite() && x1.is_finite() && x2.is_finite() && target.is_finite())
        || target <= x2
        || x1 <= x0
        || x2 <= x1
    {
        return None;
    }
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
    let coeffs = [l0 as f32, l1 as f32, l2 as f32];
    coeffs.iter().all(|c| c.is_finite()).then_some(coeffs)
}

fn add_zero_order_host(hidden: &mut [f32], residual: &[f32]) {
    for (dst, &r) in hidden.iter_mut().zip(residual.iter()) {
        *dst += r;
    }
}

/// CPU-resident TeaCache / TaylorSeer state holding up to 3 recent backbone residuals
/// (`hidden_out - hidden_in`) keyed by their actual evaluation step indices for
/// 0th/1st/2nd-order finite-difference forecasting over non-uniform step spacing.
#[derive(Debug, Clone)]
pub struct TeaCacheHostState {
    controller: TeaCacheController,
    cached_residual: Vec<f32>,
    prev_residual_1: Vec<f32>,
    prev_residual_2: Vec<f32>,
    history_depth: usize,
    compute_steps: VecDeque<f64>,
    target_coordinate: Option<f64>,
    next_coordinate: Option<f64>,
    taylor: Option<TaylorSeerForecaster>,
    taylor_stats: TaylorSeerStats,
}

impl TeaCacheHostState {
    pub fn new(config: TeaCacheConfig) -> Self {
        Self::with_optional_taylor(config, None)
    }

    /// Construct a host cache state with opt-in TaylorSeer forecast gating.
    pub fn new_with_taylorseer(config: TeaCacheConfig, taylor_cfg: TaylorSeerConfig) -> Self {
        Self::with_optional_taylor(config, Some(taylor_cfg))
    }

    fn with_optional_taylor(config: TeaCacheConfig, taylor_cfg: Option<TaylorSeerConfig>) -> Self {
        let taylor_stats = match taylor_cfg {
            Some(cfg) => TaylorSeerStats::new(cfg.is_enabled(), cfg.total_steps),
            None => TaylorSeerStats::default(),
        };
        Self {
            controller: TeaCacheController::new(config),
            cached_residual: Vec::new(),
            prev_residual_1: Vec::new(),
            prev_residual_2: Vec::new(),
            history_depth: 0,
            compute_steps: VecDeque::with_capacity(3),
            target_coordinate: None,
            next_coordinate: None,
            taylor: taylor_cfg.map(TaylorSeerForecaster::new),
            taylor_stats,
        }
    }

    /// Set an explicit monotonic timeline coordinate (e.g. `-sigma`) for the next
    /// [`TeaCacheHostState::decide`] call so TaylorSeer interpolates over non-uniform
    /// timesteps instead of assuming unit step stride.
    pub fn set_step_coordinate(&mut self, coordinate: Option<f64>) {
        self.next_coordinate = coordinate.filter(|c| c.is_finite());
    }

    pub fn reset(&mut self) {
        self.controller.reset();
        self.cached_residual.clear();
        self.prev_residual_1.clear();
        self.prev_residual_2.clear();
        self.history_depth = 0;
        self.compute_steps.clear();
        self.target_coordinate = None;
        self.next_coordinate = None;
        if let Some(fc) = self.taylor.as_mut() {
            fc.reset();
        }
        if let Some(fc) = self.taylor.as_ref() {
            self.taylor_stats = TaylorSeerStats::new(fc.is_enabled(), fc.config().total_steps);
        }
    }

    pub fn stats(&self) -> TeaCacheStats {
        self.controller.stats()
    }

    pub fn taylor_stats(&self) -> TaylorSeerStats {
        self.taylor_stats
    }

    pub fn decide(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        fingerprint: &[f32],
    ) -> TeaCacheDecision {
        let coordinate = self.next_coordinate.take().unwrap_or(step_idx as f64);
        let mut hint = None;
        if let Some(fc) = self.taylor.as_ref()
            && fc.is_enabled()
            && let Some(prediction) = fc.forecast_with_coordinate(step_idx, coordinate)
        {
            let error = relative_l1_distance(fingerprint, &prediction);
            if error.is_finite() {
                self.taylor_stats.total_steps = total_steps;
                self.taylor_stats.forecast_checks += 1;
                hint = Some(error <= self.controller.config.rel_l1_thresh);
            }
        }
        let decision = self
            .controller
            .decide_with_hint(step_idx, total_steps, fingerprint, hint);
        if self.taylor.is_some() {
            self.taylor_stats.total_steps = total_steps;
        }
        match decision {
            TeaCacheDecision::Compute => {
                if self.taylor.is_some() {
                    self.taylor_stats.full_evaluations += 1;
                }
                if let Some(fc) = self.taylor.as_mut()
                    && fc.is_enabled()
                {
                    let _ = fc.record_with_coordinate(step_idx, coordinate, fingerprint);
                }
                while self.compute_steps.len() >= 3 {
                    self.compute_steps.pop_front();
                }
                self.compute_steps.push_back(coordinate);
                if matches!(hint, Some(false)) {
                    self.taylor_stats.forecast_forced_computes += 1;
                }
            }
            TeaCacheDecision::ReuseCached => {
                if matches!(hint, Some(true)) {
                    self.taylor_stats.forecast_guided_skips += 1;
                }
            }
        }
        self.target_coordinate = Some(coordinate);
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
        let target_coordinate = match (self.target_coordinate, self.compute_steps.back().copied()) {
            (Some(coord), _) => Some(coord),
            (None, Some(last)) => Some(last + 1.0),
            _ => None,
        };
        let steps_len = self.compute_steps.len();
        match (self.controller.config.forecast_order, self.history_depth) {
            (ForecastOrder::SecondOrder, d)
                if d >= 3
                    && steps_len >= 3
                    && self.prev_residual_1.len() == hidden.len()
                    && self.prev_residual_2.len() == hidden.len() =>
            {
                let x0 = self.compute_steps[steps_len - 3];
                let x1 = self.compute_steps[steps_len - 2];
                let x2 = self.compute_steps[steps_len - 1];
                if let Some([c0, c1, c2]) = target_coordinate
                    .and_then(|target| quadratic_extrapolation_coeffs(x0, x1, x2, target))
                {
                    for i in 0..hidden.len() {
                        hidden[i] += c0 * self.prev_residual_2[i]
                            + c1 * self.prev_residual_1[i]
                            + c2 * self.cached_residual[i];
                    }
                } else {
                    add_zero_order_host(hidden, &self.cached_residual);
                }
            }
            (ForecastOrder::FirstOrder | ForecastOrder::SecondOrder, d)
                if d >= 2 && steps_len >= 2 && self.prev_residual_1.len() == hidden.len() =>
            {
                let x0 = self.compute_steps[steps_len - 2];
                let x1 = self.compute_steps[steps_len - 1];
                if let Some([c0, c1]) =
                    target_coordinate.and_then(|target| linear_extrapolation_coeffs(x0, x1, target))
                {
                    for i in 0..hidden.len() {
                        hidden[i] += c0 * self.prev_residual_1[i] + c1 * self.cached_residual[i];
                    }
                } else {
                    add_zero_order_host(hidden, &self.cached_residual);
                }
            }
            _ => add_zero_order_host(hidden, &self.cached_residual),
        }
        Ok(())
    }
}

/// GPU-resident TeaCache / TaylorSeer state keeping up to 3 recent backbone residuals in VRAM
/// (zero host roundtrips on cache hits or misses) keyed by actual evaluation step indices.
pub struct TeaCacheGpuState {
    controller: TeaCacheController,
    cached_residual: Option<GpuBuffer>,
    prev_residual_1: Option<GpuBuffer>,
    prev_residual_2: Option<GpuBuffer>,
    history_depth: usize,
    compute_steps: VecDeque<f64>,
    target_coordinate: Option<f64>,
    next_coordinate: Option<f64>,
    taylor: Option<TaylorSeerForecaster>,
    taylor_stats: TaylorSeerStats,
    cached_elems: usize,
}

impl TeaCacheGpuState {
    pub fn new(config: TeaCacheConfig) -> Self {
        Self::with_optional_taylor(config, None)
    }

    /// Construct a GPU cache state with opt-in TaylorSeer forecast gating.
    pub fn new_with_taylorseer(config: TeaCacheConfig, taylor_cfg: TaylorSeerConfig) -> Self {
        Self::with_optional_taylor(config, Some(taylor_cfg))
    }

    fn with_optional_taylor(config: TeaCacheConfig, taylor_cfg: Option<TaylorSeerConfig>) -> Self {
        let taylor_stats = match taylor_cfg {
            Some(cfg) => TaylorSeerStats::new(cfg.is_enabled(), cfg.total_steps),
            None => TaylorSeerStats::default(),
        };
        Self {
            controller: TeaCacheController::new(config),
            cached_residual: None,
            prev_residual_1: None,
            prev_residual_2: None,
            history_depth: 0,
            compute_steps: VecDeque::with_capacity(3),
            target_coordinate: None,
            next_coordinate: None,
            taylor: taylor_cfg.map(TaylorSeerForecaster::new),
            taylor_stats,
            cached_elems: 0,
        }
    }

    /// Set an explicit monotonic timeline coordinate (e.g. `-sigma`) for the next
    /// [`TeaCacheGpuState::decide`] call so TaylorSeer interpolates over non-uniform
    /// timesteps instead of assuming unit step stride.
    pub fn set_step_coordinate(&mut self, coordinate: Option<f64>) {
        self.next_coordinate = coordinate.filter(|c| c.is_finite());
    }

    pub fn reset(&mut self) {
        self.controller.reset();
        self.history_depth = 0;
        self.compute_steps.clear();
        self.target_coordinate = None;
        self.next_coordinate = None;
        if let Some(fc) = self.taylor.as_mut() {
            fc.reset();
        }
        if let Some(fc) = self.taylor.as_ref() {
            self.taylor_stats = TaylorSeerStats::new(fc.is_enabled(), fc.config().total_steps);
        }
        self.cached_elems = 0;
    }

    pub fn stats(&self) -> TeaCacheStats {
        self.controller.stats()
    }

    pub fn taylor_stats(&self) -> TaylorSeerStats {
        self.taylor_stats
    }

    pub fn decide(
        &mut self,
        step_idx: usize,
        total_steps: usize,
        fingerprint: &[f32],
    ) -> TeaCacheDecision {
        let coordinate = self.next_coordinate.take().unwrap_or(step_idx as f64);
        let mut hint = None;
        if let Some(fc) = self.taylor.as_ref()
            && fc.is_enabled()
            && let Some(prediction) = fc.forecast_with_coordinate(step_idx, coordinate)
        {
            let error = relative_l1_distance(fingerprint, &prediction);
            if error.is_finite() {
                self.taylor_stats.total_steps = total_steps;
                self.taylor_stats.forecast_checks += 1;
                hint = Some(error <= self.controller.config.rel_l1_thresh);
            }
        }
        let decision = self
            .controller
            .decide_with_hint(step_idx, total_steps, fingerprint, hint);
        if self.taylor.is_some() {
            self.taylor_stats.total_steps = total_steps;
        }
        match decision {
            TeaCacheDecision::Compute => {
                if self.taylor.is_some() {
                    self.taylor_stats.full_evaluations += 1;
                }
                if let Some(fc) = self.taylor.as_mut()
                    && fc.is_enabled()
                {
                    let _ = fc.record_with_coordinate(step_idx, coordinate, fingerprint);
                }
                while self.compute_steps.len() >= 3 {
                    self.compute_steps.pop_front();
                }
                self.compute_steps.push_back(coordinate);
                if matches!(hint, Some(false)) {
                    self.taylor_stats.forecast_forced_computes += 1;
                }
            }
            TeaCacheDecision::ReuseCached => {
                if matches!(hint, Some(true)) {
                    self.taylor_stats.forecast_guided_skips += 1;
                }
            }
        }
        self.target_coordinate = Some(coordinate);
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
        let target_coordinate = match (self.target_coordinate, self.compute_steps.back().copied()) {
            (Some(coord), _) => Some(coord),
            (None, Some(last)) => Some(last + 1.0),
            _ => None,
        };
        let steps_len = self.compute_steps.len();
        match (self.controller.config.forecast_order, self.history_depth) {
            (ForecastOrder::SecondOrder, d)
                if d >= 3
                    && steps_len >= 3
                    && let (Some(r1), Some(r2)) =
                        (self.prev_residual_1.as_ref(), self.prev_residual_2.as_ref())
                    && r1.len >= elems
                    && r2.len >= elems =>
            {
                let x0 = self.compute_steps[steps_len - 3];
                let x1 = self.compute_steps[steps_len - 2];
                let x2 = self.compute_steps[steps_len - 1];
                if let Some([c0, c1, c2]) = target_coordinate
                    .and_then(|target| quadratic_extrapolation_coeffs(x0, x1, x2, target))
                {
                    dubu_kernels::kernels::sampling::scale_add_f32(dev, hidden, r2, c0, elems);
                    dubu_kernels::kernels::sampling::scale_add_f32(dev, hidden, r1, c1, elems);
                    dubu_kernels::kernels::sampling::scale_add_f32(dev, hidden, r0, c2, elems);
                } else {
                    add_inplace_gpu(dev, hidden, r0, elems);
                }
            }
            (ForecastOrder::FirstOrder | ForecastOrder::SecondOrder, d)
                if d >= 2
                    && steps_len >= 2
                    && let Some(r1) = self.prev_residual_1.as_ref()
                    && r1.len >= elems =>
            {
                let x0 = self.compute_steps[steps_len - 2];
                let x1 = self.compute_steps[steps_len - 1];
                if let Some([c0, c1]) =
                    target_coordinate.and_then(|target| linear_extrapolation_coeffs(x0, x1, target))
                {
                    dubu_kernels::kernels::sampling::scale_add_f32(dev, hidden, r1, c0, elems);
                    dubu_kernels::kernels::sampling::scale_add_f32(dev, hidden, r0, c1, elems);
                } else {
                    add_inplace_gpu(dev, hidden, r0, elems);
                }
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

    #[test]
    fn taylor_seer_coordinate_extrapolation_handles_non_uniform_timesteps() {
        let cfg = TaylorSeerConfig {
            order: 2,
            warmup_steps: 0,
            forecast_interval: 2,
            total_steps: 12,
            min_steps_to_enable: 5,
        };
        let mut fc = TaylorSeerForecaster::new(cfg);
        let f = |t: f32| -> Vec<f32> {
            (0..4)
                .map(|i| (i as f32 + 1.0) * (3.0 * t * t - 2.0 * t + 0.5))
                .collect()
        };
        // Non-uniform monotonic timeline coordinates (e.g. elapsed progress `-sigma`).
        for (step, coord) in [(0usize, 0.0f64), (2, 0.45), (5, 0.82)] {
            fc.record_with_coordinate(step, coord, &f(coord as f32))
                .unwrap();
        }
        let target_step = 7usize;
        let target_coord = 1.0f64;
        assert!(fc.should_forecast_with_coordinate(target_step, target_coord));
        let pred = fc
            .forecast_with_coordinate(target_step, target_coord)
            .unwrap();
        let truth = f(target_coord as f32);
        let max_err = pred
            .iter()
            .zip(truth.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "coordinate forecast max_err={max_err}");
        // Non-finite and non-monotonic coordinates are rejected safely.
        assert!(fc.record_with_coordinate(9, f64::NAN, &f(0.0)).is_err());
        assert!(fc.record_with_coordinate(9, 0.01, &f(0.0)).is_err());
        assert!(!fc.should_forecast_with_coordinate(7, f64::NAN));
    }

    #[test]
    fn taylor_seer_host_and_gpu_extrapolate_non_uniform_compute_steps() {
        let mut cfg = TeaCacheConfig::taylor_seer();
        cfg.rel_l1_thresh = 10.0;
        cfg.first_step_unconditional = false;
        cfg.last_step_unconditional = false;
        cfg.max_consecutive_skips = 3;
        let r = |t: usize| -> f32 {
            let t = t as f32;
            0.5 * t * t + 3.0 * t - 1.0
        };
        let fp = |k: usize| -> Vec<f32> { vec![10.0f32.powi(k as i32 * 6)] };

        let mut host = TeaCacheHostState::new(cfg);
        for (k, &step) in [0usize, 2, 5].iter().enumerate() {
            assert_eq!(host.decide(step, 8, &fp(k)), TeaCacheDecision::Compute);
            host.store_residual(&[r(step)], &[0.0]).unwrap();
        }
        assert_eq!(host.decide(7, 8, &fp(2)), TeaCacheDecision::ReuseCached);
        let mut h = [0.0f32];
        host.apply_residual(&mut h).unwrap();
        let expected = r(7);
        assert!(
            (h[0] - expected).abs() < 1e-3,
            "host non-uniform extrapolation expected {expected}, got {}",
            h[0]
        );

        let Some(dev) = try_test_device() else {
            return;
        };
        let dref = dev.as_ref();
        let mut gpu = TeaCacheGpuState::new(cfg);
        let zeros = vec![0.0f32; 16];
        let zeros_g = dref.create_f32(&zeros);
        for (k, &step) in [0usize, 2, 5].iter().enumerate() {
            assert_eq!(gpu.decide(step, 8, &fp(k)), TeaCacheDecision::Compute);
            let out_g = dref.create_f32(&[r(step); 16]);
            gpu.store_residual_gpu(dref, &out_g, &zeros_g, 16);
        }
        assert_eq!(gpu.decide(7, 8, &fp(2)), TeaCacheDecision::ReuseCached);
        let hidden_g = dref.create_f32(&zeros);
        gpu.apply_residual_gpu(dref, &hidden_g, 16).unwrap();
        let got = dref.read_f32(&hidden_g).unwrap();
        assert!(
            (got[0] - expected).abs() < 1e-3,
            "gpu non-uniform extrapolation expected {expected}, got {}",
            got[0]
        );
    }

    #[test]
    fn taylor_seer_guides_skips_and_forced_computes_on_synthetic_trajectory() {
        let taylor_cfg = TaylorSeerConfig {
            order: 2,
            warmup_steps: 0,
            forecast_interval: 3,
            total_steps: 8,
            min_steps_to_enable: 5,
        };
        // Classic threshold is intentionally tiny so only forecast-guided skips reuse.
        let mut tc_cfg = TeaCacheConfig::taylor_seer();
        tc_cfg.rel_l1_thresh = 0.001;
        tc_cfg.first_step_unconditional = false;
        tc_cfg.last_step_unconditional = false;
        tc_cfg.max_consecutive_skips = 2;
        let mut st = TeaCacheHostState::new_with_taylorseer(tc_cfg, taylor_cfg);
        let feature = |t: f32| -> Vec<f32> {
            (0..8)
                .map(|i| (i as f32 + 1.0) * (0.25 * t * t - 0.5 * t + 1.0))
                .collect()
        };
        // Steps 0..=2 build exact quadratic forecast history.
        for step in 0..=2usize {
            assert_eq!(
                st.decide(step, 8, &feature(step as f32)),
                TeaCacheDecision::Compute
            );
            st.store_residual(&[step as f32 + 1.0], &[0.0]).unwrap();
        }
        // Step 3: exact forecast match -> forecast-guided reuse despite tiny L1 threshold.
        assert_eq!(
            st.decide(3, 8, &feature(3.0)),
            TeaCacheDecision::ReuseCached
        );
        assert!(
            st.taylor_stats().forecast_guided_skips >= 1,
            "expected forecast-guided skip, got {:?}",
            st.taylor_stats()
        );
        let mut h = [0.0f32];
        st.apply_residual(&mut h).unwrap();
        assert!((h[0] - 4.0).abs() < 1e-4);

        // Step 4: divergent fingerprint forces a fresh evaluation via forecast divergence hint.
        let diverged = vec![100.0f32; 8];
        assert_eq!(st.decide(4, 8, &diverged), TeaCacheDecision::Compute);
        assert!(st.taylor_stats().forecast_forced_computes >= 1);
    }

    #[test]
    fn taylor_seer_state_auto_disables_short_distilled_trajectory() {
        let taylor_cfg = TaylorSeerConfig::new(2, 4);
        assert!(!taylor_cfg.is_enabled());
        let mut st = TeaCacheHostState::new_with_taylorseer(TeaCacheConfig::disabled(), taylor_cfg);
        for step in 0..4 {
            assert_eq!(
                st.decide(step, 4, &[step as f32]),
                TeaCacheDecision::Compute
            );
            st.store_residual(&[2.0], &[1.0]).unwrap();
        }
        let stats = st.taylor_stats();
        assert!(!stats.enabled);
        assert!(stats.auto_disabled);
        assert_eq!(stats.total_steps, 4);
        assert_eq!(stats.full_evaluations, 4);
        assert_eq!(stats.forecast_checks, 0);
        assert_eq!(st.stats().cache_hits, 0);
    }

    #[test]
    fn easy_cache_and_step_cache_policy_skip_stable_steps() {
        let pol = StepCachePolicy::EasyCache(EasyCacheConfig::balanced());
        assert!(pol.is_active());
        assert!(!StepCachePolicy::Disabled.is_active());

        let mut ctrl = EasyCacheController::new(EasyCacheConfig::balanced());
        assert_eq!(ctrl.decide(0, 8, 1.0), TeaCacheDecision::Compute);
        ctrl.observe_transformation_rate(0.1, 0.05);
        assert_eq!(ctrl.decide(1, 8, 1.01), TeaCacheDecision::Compute);
        // Tiny input drift with small learned transformation rate skips step 2.
        assert_eq!(ctrl.decide(2, 8, 1.02), TeaCacheDecision::ReuseCached);
        // Last step is unconditional.
        assert_eq!(ctrl.decide(7, 8, 1.02), TeaCacheDecision::Compute);
        assert!(ctrl.stats().cache_hits >= 1);
    }
}
