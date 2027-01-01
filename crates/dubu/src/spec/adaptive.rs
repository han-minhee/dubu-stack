//! Acceptance-EMA adaptive ngram draft horizon controller.
//!
//! Draft-model-free ngram verification pays a `1 + k` target-position verify pass
//! to emit up to `1 + accepted` tokens. Apple's T5 measurements on M4 show the
//! optimal horizon depends on acceptance rate, weight quantization (roughly
//! `k = 6..10` for 4-5-bit models, up to `16` for Q8_0), and verify cost. This
//! controller keeps that policy pure and host-testable:
//!
//! - `ema_accept` is an exponential moving average (`alpha = 0.2`) of the
//!   per-verify-step acceptance fraction `observed_accept / draft_len`.
//! - `ema_verify_cost` is an EMA of the measured verify-pass latency divided by
//!   a plain single-token decode step (`1.0` when unknown). The approximate
//!   incremental cost per extra verified position is
//!   `cost_slope = max(ema_verify_cost - 1, 0) / draft_len`.
//! - A high acceptance streak (`ema_accept >= 0.85` and
//!   `ema_accept > cost_slope + 0.10` for 2 consecutive steps) probes `k` up by
//!   one within the quant-tier ceiling.
//! - Low acceptance (`ema_accept < 0.55` or `ema_accept < cost_slope`) backs `k`
//!   down by one immediately. The gap between the probe and backoff thresholds
//!   plus the probe streak provides hysteresis.
//!
//! Default behavior stays exactly the existing fixed ngram horizon until the
//! controller is opted into via `engine.speculative.adaptive_k` or
//! `DUBU_SPEC_ADAPTIVE_K=1`.

use crate::core::DType;
use crate::models::ModelArch;

pub(crate) const ADAPTIVE_EMA_ALPHA: f32 = 0.2;
pub(crate) const ADAPTIVE_INIT_ACCEPT: f32 = 0.6;
pub(crate) const ADAPTIVE_UP_THRESHOLD: f32 = 0.85;
pub(crate) const ADAPTIVE_DOWN_THRESHOLD: f32 = 0.55;
pub(crate) const ADAPTIVE_PROBE_STREAK: u32 = 2;
pub(crate) const ADAPTIVE_COST_MARGIN: f32 = 0.10;
pub(crate) const ADAPTIVE_COST_EMA_ALPHA: f32 = 0.2;

/// 4-5-bit weight tiers stay within Apple's observed `k = 6..10` sweet spot.
pub(crate) const LOW_BIT_MIN_K: usize = 1;
pub(crate) const LOW_BIT_MAX_K: usize = 8;
/// Q8_0 supports up to `k = 16` (integration still clamps to `MAX_SPEC_VERIFY_K - 1`).
pub(crate) const Q8_MIN_K: usize = 1;
pub(crate) const Q8_MAX_K: usize = 16;

/// Largest `verify_k = 1 + draft_k` at which Gemma4 batched verify stays
/// bit-exact with batch-1 decode. Gemma4 carries Q8_0 attention/FFN-down
/// projections and a tied Q8_0 lm_head even when 4-5-bit weights dominate the
/// byte budget; at `verify_k >= 9` those weights leave the small-batch GEMV
/// path for Q8_0 GEMM, breaking bit-exactness. Draft `k` is capped at 7.
pub(crate) const GEMMA4_EXACT_VERIFY_K: usize = 8;

/// Per-architecture cap on `verify_k` for bit-exact batched verification.
/// `None` means the architecture keeps its quant-tier bounds unchanged.
pub(crate) fn model_exact_verify_k(arch: ModelArch) -> Option<usize> {
    match arch {
        ModelArch::Gemma4 => Some(GEMMA4_EXACT_VERIFY_K),
        _ => None,
    }
}

/// Clamp a draft horizon to a model's bit-exact verify width (`1 + draft_k <= cap`).
pub(crate) fn clamp_draft_k_for_model(arch: ModelArch, max_k: usize) -> usize {
    match model_exact_verify_k(arch) {
        Some(verify_k) => max_k.min(verify_k.saturating_sub(1)),
        None => max_k,
    }
}

/// Effective draft-horizon ceiling for a `(arch, quant tier)` pair: the tier
/// ceiling tightened by any model-specific bit-exact verify cap. `0` means no
/// positive draft width fits.
pub(crate) fn model_max_draft_k(arch: ModelArch, tier: QuantTier) -> usize {
    let (min_k, tier_max) = tier.bounds();
    let max_k = clamp_draft_k_for_model(arch, tier_max);
    if max_k < min_k { 0 } else { max_k }
}

/// Weight quantization class used to bound the draft horizon.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantTier {
    /// 4-5-bit (and smaller) quantized weight tiers.
    #[default]
    LowBit,
    /// 8-bit `Q8_0` weight tiers.
    Q8_0,
    /// Dense F16/F32/BF16 or unrecognized layouts.
    Other,
}

impl QuantTier {
    /// Inclusive `(min_k, max_k)` horizon bounds for this tier.
    pub const fn bounds(self) -> (usize, usize) {
        match self {
            Self::LowBit => (LOW_BIT_MIN_K, LOW_BIT_MAX_K),
            Self::Q8_0 => (Q8_MIN_K, Q8_MAX_K),
            Self::Other => (LOW_BIT_MIN_K, LOW_BIT_MAX_K),
        }
    }
}

/// Classify a weight quantization tier from byte-weighted `(DType, bytes)` entries.
///
/// Mixed recipes (for example `Q8_0` shared/head tensors plus `DQ4` experts) are
/// classified by whichever class owns more bytes, matching the bandwidth-dominant
/// weight format during decode.
pub(crate) fn quant_tier_from_dtype_bytes<I>(entries: I) -> QuantTier
where
    I: IntoIterator<Item = (DType, u64)>,
{
    let mut low_bit_bytes = 0u64;
    let mut q8_bytes = 0u64;
    for (dtype, bytes) in entries {
        match dtype {
            DType::Q8_0 | DType::DQ8 => q8_bytes = q8_bytes.saturating_add(bytes),
            DType::Q4_0
            | DType::Q4_K
            | DType::Q5_K
            | DType::Q5_0
            | DType::Q5_1
            | DType::Q6_K
            | DType::Q3_K
            | DType::Q2_K
            | DType::IQ3_XXS
            | DType::IQ3_S
            | DType::IQ4_NL
            | DType::IQ4_XS
            | DType::MXFP4
            | DType::NVFP4
            | DType::DQ2
            | DType::DQ2_64
            | DType::DQ3
            | DType::DQ3X
            | DType::DQ4
            | DType::DQ4R
            | DType::DQ5
            | DType::DQ6 => low_bit_bytes = low_bit_bytes.saturating_add(bytes),
            DType::F32 | DType::F16 | DType::BF16 | DType::F8_E4M3 => {}
        }
    }
    if low_bit_bytes > q8_bytes && low_bit_bytes > 0 {
        QuantTier::LowBit
    } else if q8_bytes > 0 {
        QuantTier::Q8_0
    } else {
        QuantTier::Other
    }
}

/// Parse an opt-in environment flag (`DUBU_SPEC_ADAPTIVE_K`).
pub(crate) fn parse_env_flag(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some(v)
            if v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("yes")
    )
}

/// Whether the adaptive controller was requested by config or env.
pub(crate) fn adaptive_k_requested(config_flag: bool) -> bool {
    config_flag || parse_env_flag(std::env::var("DUBU_SPEC_ADAPTIVE_K").ok().as_deref())
}

/// Maximum draft horizon after applying the quant-tier ceiling, verify-width cap,
/// and optional sparse-MoE gate cap. A result of `0` means no positive draft width
/// fits (speculation disabled for adaptive mode).
pub(crate) fn effective_max_k(
    tier: QuantTier,
    verify_cap: usize,
    gate_cap: Option<usize>,
) -> usize {
    let max_k = tier.bounds().1.min(verify_cap);
    match gate_cap {
        Some(cap) => max_k.min(cap),
        None => max_k,
    }
}

/// Per-request acceptance-EMA draft horizon controller.
#[derive(Debug, Clone)]
pub struct AdaptiveKController {
    tier: QuantTier,
    max_k: usize,
    k: usize,
    ema_accept: f32,
    ema_verify_cost: f32,
    high_streak: u32,
}

impl AdaptiveKController {
    /// Create a controller starting at `initial_k` clamped to the tier bounds.
    pub fn new(tier: QuantTier, initial_k: usize) -> Self {
        let (_, max_k) = tier.bounds();
        Self::with_max_k(tier, initial_k, max_k)
    }

    /// Create a controller for a model architecture, clamping the draft horizon
    /// so the verify pass (`1 + draft_k`) stays inside the architecture's
    /// bit-exact verify envelope. `draft_k` is `0` when no positive draft fits.
    pub fn for_model(arch: ModelArch, tier: QuantTier, initial_k: usize) -> Self {
        let model_max = model_max_draft_k(arch, tier);
        if model_max == tier.bounds().1 {
            Self::new(tier, initial_k)
        } else {
            Self::with_max_k(tier, initial_k, model_max)
        }
    }

    fn with_max_k(tier: QuantTier, initial_k: usize, max_k: usize) -> Self {
        let (min_k, _) = tier.bounds();
        let k = if max_k < min_k {
            0
        } else {
            initial_k.clamp(min_k, max_k)
        };
        Self {
            tier,
            max_k: if max_k < min_k { 0 } else { max_k },
            k,
            ema_accept: ADAPTIVE_INIT_ACCEPT,
            ema_verify_cost: 1.0,
            high_streak: 0,
        }
    }

    pub const fn current_k(&self) -> usize {
        self.k
    }

    pub const fn ema_accept(&self) -> f32 {
        self.ema_accept
    }

    pub const fn ema_verify_cost(&self) -> f32 {
        self.ema_verify_cost
    }

    /// Draft horizon for the next verify step, clamped to the caller's external
    /// verify-width/remaining-token cap. Callers must not invoke speculation when
    /// `max_k == 0`.
    pub fn draft_k(&self, max_k: usize) -> usize {
        if max_k == 0 || self.max_k == 0 {
            return 0;
        }
        let (min_k, _) = self.tier.bounds();
        self.k.clamp(min_k, self.max_k).min(max_k)
    }

    /// Update the acceptance/cost EMAs from one verify step and return the next
    /// controller horizon (bounded by the quant-tier ceiling).
    ///
    /// `draft_len` is the number of draft tokens actually verified (`1 + draft_len`
    /// target positions); `accepted` is clamped to `draft_len`. `draft_len == 0`
    /// steps are ignored. `verify_cost_ratio` is the measured verify-pass latency
    /// divided by a plain single-token decode step, or `None` when unmeasured.
    pub fn observe(
        &mut self,
        draft_len: usize,
        accepted: usize,
        verify_cost_ratio: Option<f32>,
    ) -> usize {
        if draft_len == 0 || self.max_k == 0 {
            return self.k;
        }
        if let Some(ratio) = verify_cost_ratio
            && ratio.is_finite()
            && ratio >= 0.0
        {
            self.ema_verify_cost = (1.0 - ADAPTIVE_COST_EMA_ALPHA) * self.ema_verify_cost
                + ADAPTIVE_COST_EMA_ALPHA * ratio;
        }
        let observed = accepted.min(draft_len) as f32 / draft_len as f32;
        self.ema_accept =
            (1.0 - ADAPTIVE_EMA_ALPHA) * self.ema_accept + ADAPTIVE_EMA_ALPHA * observed;

        let (min_k, _) = self.tier.bounds();
        let max_k = self.max_k;
        let cost_slope = (self.ema_verify_cost - 1.0).max(0.0) / draft_len.max(1) as f32;
        let probe_up = self.ema_accept >= ADAPTIVE_UP_THRESHOLD
            && self.ema_accept > cost_slope + ADAPTIVE_COST_MARGIN;
        let backoff_down =
            self.ema_accept < ADAPTIVE_DOWN_THRESHOLD || self.ema_accept < cost_slope;
        if probe_up {
            self.high_streak = self.high_streak.saturating_add(1);
            if self.high_streak >= ADAPTIVE_PROBE_STREAK {
                self.k = (self.k + 1).min(max_k);
                self.high_streak = 0;
            }
        } else if backoff_down {
            self.high_streak = 0;
            self.k = self.k.saturating_sub(1).max(min_k);
        } else {
            self.high_streak = 0;
        }
        self.k
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::ngram_draft_smart_capped;
    use crate::spec::SpeculativeRejectionSampler;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-5
    }

    #[test]
    fn ema_update_math_and_cost_ema() {
        let mut ctl = AdaptiveKController::new(QuantTier::LowBit, 4);
        assert!(approx(ctl.ema_accept(), ADAPTIVE_INIT_ACCEPT));
        assert!(approx(ctl.ema_verify_cost(), 1.0));

        // accepted=2 of draft_len=4 -> observed 0.5; ema = 0.8*0.6 + 0.2*0.5 = 0.58.
        ctl.observe(4, 2, Some(4.0));
        assert!(approx(ctl.ema_accept(), 0.8 * 0.6 + 0.2 * 0.5));
        assert!(approx(ctl.ema_verify_cost(), 0.8 * 1.0 + 0.2 * 4.0));
        assert_eq!(ctl.current_k(), 4, "0.58 is in the hold band");

        // accepted is clamped to draft_len and cost ratio EMA keeps smoothing.
        ctl.observe(4, 99, Some(1.0));
        assert!(approx(ctl.ema_accept(), 0.8 * 0.58 + 0.2 * 1.0));
        assert!(approx(ctl.ema_verify_cost(), 0.8 * 1.6 + 0.2 * 1.0));

        // Degenerate draft_len steps are ignored.
        let before_ema = ctl.ema_accept();
        let before_cost = ctl.ema_verify_cost();
        assert_eq!(ctl.observe(0, 0, Some(100.0)), ctl.current_k());
        assert!(approx(ctl.ema_accept(), before_ema));
        assert!(approx(ctl.ema_verify_cost(), before_cost));

        // Non-finite/negative cost ratios are ignored.
        ctl.observe(4, 4, Some(f32::NAN));
        ctl.observe(4, 4, Some(-1.0));
        assert!(ctl.ema_verify_cost().is_finite());
        assert!(ctl.ema_verify_cost() > 0.0);
    }

    #[test]
    fn bounds_per_quant_tier_and_effective_verify_cap() {
        let (lo_min, lo_max) = QuantTier::LowBit.bounds();
        assert_eq!(lo_min, 1);
        assert!(
            (6..=10).contains(&lo_max),
            "4-5-bit max k must be in 6..=10"
        );

        let (q8_min, q8_max) = QuantTier::Q8_0.bounds();
        assert_eq!(q8_min, 1);
        assert!((12..=16).contains(&q8_max));

        // Constructor clamps initial k to tier bounds.
        assert_eq!(
            AdaptiveKController::new(QuantTier::LowBit, 0).current_k(),
            1
        );
        assert_eq!(
            AdaptiveKController::new(QuantTier::LowBit, 99).current_k(),
            lo_max
        );
        assert_eq!(AdaptiveKController::new(QuantTier::Q8_0, 0).current_k(), 1);
        assert_eq!(
            AdaptiveKController::new(QuantTier::Q8_0, 99).current_k(),
            q8_max
        );

        // Sustained all-accept saturates at each tier ceiling, never beyond.
        for tier in [QuantTier::LowBit, QuantTier::Q8_0, QuantTier::Other] {
            let (_, tier_max) = tier.bounds();
            let mut ctl = AdaptiveKController::new(tier, 1);
            let mut max_seen = 1;
            for _ in 0..400 {
                let k = ctl.current_k();
                ctl.observe(k, k, None);
                max_seen = max_seen.max(ctl.current_k());
            }
            assert_eq!(max_seen, tier_max, "tier {tier:?} ceiling mismatch");
        }

        // Verify-width and gate caps compose with the tier ceiling.
        assert_eq!(effective_max_k(QuantTier::LowBit, 15, None), lo_max);
        assert_eq!(effective_max_k(QuantTier::Q8_0, 15, None), 15);
        assert_eq!(effective_max_k(QuantTier::Q8_0, 16, None), 16);
        assert_eq!(effective_max_k(QuantTier::Q8_0, 15, Some(3)), 3);
        assert_eq!(effective_max_k(QuantTier::LowBit, 4, None), 4);
        assert_eq!(effective_max_k(QuantTier::LowBit, 15, Some(0)), 0);
        assert_eq!(effective_max_k(QuantTier::Q8_0, 15, Some(0)), 0);

        // Controller draft_k never exceeds external max_k.
        let ctl = AdaptiveKController::new(QuantTier::Q8_0, 99);
        assert_eq!(ctl.draft_k(15), 15);
        assert_eq!(ctl.draft_k(3), 3);
        assert_eq!(ctl.draft_k(0), 0);
    }

    #[test]
    fn gemma4_adaptive_horizon_caps_verify_k_at_eight() {
        // Gemma4 carries Q8_0 projections and a tied Q8_0 lm_head regardless of its
        // byte-dominant tier: draft k is capped at 7 so verify_k = 1 + k <= 8.
        assert_eq!(model_exact_verify_k(ModelArch::Gemma4), Some(8));
        assert_eq!(clamp_draft_k_for_model(ModelArch::Gemma4, 7), 7);
        assert_eq!(clamp_draft_k_for_model(ModelArch::Gemma4, 8), 7);
        assert_eq!(clamp_draft_k_for_model(ModelArch::Gemma4, 15), 7);
        assert_eq!(clamp_draft_k_for_model(ModelArch::Gemma4, 0), 0);

        assert_eq!(model_max_draft_k(ModelArch::Gemma4, QuantTier::LowBit), 7);
        assert_eq!(model_max_draft_k(ModelArch::Gemma4, QuantTier::Q8_0), 7);
        assert_eq!(model_max_draft_k(ModelArch::Gemma4, QuantTier::Other), 7);

        // Other architectures keep their tier bounds unchanged (LowBit 8 / Q8_0 16).
        assert_eq!(clamp_draft_k_for_model(ModelArch::Llama, 8), 8);
        assert_eq!(clamp_draft_k_for_model(ModelArch::Qwen3, 15), 15);
        assert_eq!(
            model_max_draft_k(ModelArch::Llama, QuantTier::LowBit),
            LOW_BIT_MAX_K
        );
        assert_eq!(
            model_max_draft_k(ModelArch::Llama, QuantTier::Q8_0),
            Q8_MAX_K
        );
        assert_eq!(
            model_max_draft_k(ModelArch::Qwen3, QuantTier::LowBit),
            LOW_BIT_MAX_K
        );

        // k=7 is allowed; controller starting at k=8 clamps to 7 and saturates there.
        let allowed = AdaptiveKController::for_model(ModelArch::Gemma4, QuantTier::LowBit, 7);
        assert_eq!(allowed.current_k(), 7);
        assert_eq!(allowed.draft_k(15), 7);
        let mut ctl = AdaptiveKController::for_model(ModelArch::Gemma4, QuantTier::LowBit, 8);
        assert_eq!(ctl.current_k(), 7);
        assert_eq!(ctl.draft_k(15), 7);
        assert_eq!(ctl.draft_k(7), 7);
        assert_eq!(ctl.draft_k(0), 0);
        let mut max_seen = ctl.current_k();
        let mut max_draft_seen = ctl.draft_k(15);
        for _ in 0..400 {
            let k = ctl.current_k();
            ctl.observe(k, k, None);
            max_seen = max_seen.max(ctl.current_k());
            max_draft_seen = max_draft_seen.max(ctl.draft_k(15));
        }
        assert_eq!(max_seen, 7);
        assert_eq!(max_draft_seen, 7);
        assert_eq!(ctl.draft_k(15) + 1, 8);

        // Non-Gemma4 controllers retain the tier ceilings.
        let low = AdaptiveKController::for_model(ModelArch::Qwen3, QuantTier::LowBit, 8);
        assert_eq!(low.current_k(), 8);
        assert_eq!(low.draft_k(15), 8);
        let q8 = AdaptiveKController::for_model(ModelArch::Llama, QuantTier::Q8_0, 16);
        assert_eq!(q8.current_k(), 16);
        assert_eq!(q8.draft_k(15), 15);
        // Tier-only constructor is unchanged.
        assert_eq!(
            AdaptiveKController::new(QuantTier::LowBit, 8).current_k(),
            8
        );
    }

    #[test]
    fn probe_and_backoff_hysteresis() {
        let mut ctl = AdaptiveKController::new(QuantTier::LowBit, 4);
        // All-accept trace: EMA starts at 0.6 and only reaches 0.85 after several steps.
        let mut ks = Vec::new();
        for _ in 0..12 {
            let k = ctl.current_k();
            ctl.observe(k, k, None);
            ks.push(ctl.current_k());
        }
        // Step 1..=4 stay in hold (0.68, 0.744, 0.7952, 0.83616); step 5 EMA 0.868928 >= 0.85
        // arms the probe streak; step 6 EMA 0.895142 triggers the first increment.
        assert_eq!(ks[0], 4);
        assert_eq!(ks[3], 4);
        assert_eq!(ks[4], 4);
        assert_eq!(ks[5], 5);
        // Sustained high acceptance keeps probing until the LowBit ceiling (8).
        assert_eq!(*ks.last().unwrap(), 8);

        // Low acceptance backs off immediately (threshold gap provides hysteresis).
        let mut ctl = AdaptiveKController::new(QuantTier::LowBit, 4);
        ctl.observe(4, 0, None); // ema=0.48 < 0.55
        assert_eq!(ctl.current_k(), 3);
        ctl.observe(4, 0, None);
        assert_eq!(ctl.current_k(), 2);
        ctl.observe(4, 0, None);
        assert_eq!(ctl.current_k(), 1);
        ctl.observe(4, 0, None);
        assert_eq!(ctl.current_k(), 1, "never backs off below min_k");

        // Middle-band acceptance (0.6) holds the current horizon.
        let mut ctl = AdaptiveKController::new(QuantTier::LowBit, 5);
        for _ in 0..20 {
            ctl.observe(5, 3, None); // observed 0.6 -> EMA converges near 0.6 (hold band)
        }
        assert_eq!(ctl.current_k(), 5);

        // Alternating accept/reject (expected 0.5) backs off to the floor.
        let mut ctl = AdaptiveKController::new(QuantTier::LowBit, 4);
        for step in 0..30 {
            let k = ctl.current_k();
            let accepted = if step % 2 == 0 { k } else { 0 };
            ctl.observe(k, accepted, None);
        }
        assert_eq!(ctl.current_k(), 1);
    }

    #[test]
    fn deterministic_k_sequence_for_fixed_trace() {
        // A fixed trace of (accepted fraction numerator, draft_len) pairs.
        let trace: Vec<(usize, usize)> = vec![
            (4, 4),
            (4, 4),
            (3, 4),
            (0, 4),
            (2, 5),
            (5, 5),
            (4, 4),
            (1, 3),
            (3, 3),
            (0, 4),
            (0, 4),
            (0, 4),
        ];
        let run = |tier: QuantTier| -> Vec<(usize, f32)> {
            let mut ctl = AdaptiveKController::new(tier, 4);
            let mut seq = Vec::new();
            for &(accepted, draft_len) in &trace {
                let k = ctl.current_k();
                ctl.observe(draft_len, accepted, None);
                seq.push((k, ctl.ema_accept()));
            }
            seq
        };
        let a = run(QuantTier::LowBit);
        let b = run(QuantTier::LowBit);
        assert_eq!(a.len(), trace.len());
        for (lhs, rhs) in a.iter().zip(b.iter()) {
            assert_eq!(lhs.0, rhs.0);
            assert!(approx(lhs.1, rhs.1));
        }
        let q8 = run(QuantTier::Q8_0);
        // Same trace, larger tier ceiling => never lower than LowBit horizon.
        for ((lo_k, _), (hi_k, _)) in a.iter().zip(q8.iter()) {
            assert!(hi_k >= lo_k);
        }
        // Exercise a known sequence explicitly.
        let mut ctl = AdaptiveKController::new(QuantTier::LowBit, 4);
        let mut ks = Vec::new();
        for &(accepted, draft_len) in &trace {
            ctl.observe(draft_len, accepted, None);
            ks.push(ctl.current_k());
        }
        // The first steps stay in the hold band, then the zero-accept tail backs off.
        assert_eq!(&ks[..4], &[4, 4, 4, 4]);
        assert!(
            ks.windows(2).any(|w| w[1] < w[0]),
            "zero-accept tail must step k down: {ks:?}"
        );
        assert!(*ks.last().unwrap() < 4);
    }

    #[test]
    fn verify_cost_ratio_limits_probing() {
        let run = |cost_ratio: f32| -> usize {
            let mut ctl = AdaptiveKController::new(QuantTier::LowBit, 4);
            for _ in 0..80 {
                let k = ctl.current_k();
                ctl.observe(k, k, Some(cost_ratio));
            }
            ctl.current_k()
        };
        let cheap = run(1.0);
        let expensive = run(12.0);
        assert_eq!(
            cheap, LOW_BIT_MAX_K,
            "unit-cost verify probes to tier ceiling"
        );
        assert_eq!(
            expensive, 1,
            "high verify cost per position must back off to min_k"
        );
        assert!(
            cheap > expensive,
            "larger verify cost must not raise horizon"
        );
    }

    #[test]
    fn quant_tier_classification_from_dtype_bytes() {
        assert_eq!(
            quant_tier_from_dtype_bytes([(DType::Q8_0, 1_000)]),
            QuantTier::Q8_0
        );
        assert_eq!(
            quant_tier_from_dtype_bytes([(DType::Q4_K, 800), (DType::Q5_K, 400)]),
            QuantTier::LowBit
        );
        assert_eq!(
            quant_tier_from_dtype_bytes([(DType::DQ4, 5_000), (DType::Q8_0, 1_000)]),
            QuantTier::LowBit
        );
        assert_eq!(
            quant_tier_from_dtype_bytes([(DType::Q8_0, 5_000), (DType::DQ4, 1_000)]),
            QuantTier::Q8_0
        );
        assert_eq!(
            quant_tier_from_dtype_bytes([(DType::F16, 2_000), (DType::F32, 500)]),
            QuantTier::Other
        );
        assert_eq!(quant_tier_from_dtype_bytes([]), QuantTier::Other);
    }

    #[test]
    fn env_and_config_default_off_semantics() {
        assert!(!parse_env_flag(None));
        assert!(!parse_env_flag(Some("0")));
        assert!(!parse_env_flag(Some("off")));
        assert!(parse_env_flag(Some("1")));
        assert!(parse_env_flag(Some("true")));
        assert!(parse_env_flag(Some("YES")));
        // Default-off config flag does not enable adaptive behavior when env is unset.
        assert!(!crate::core::SpeculativeConfig::default().adaptive_k());
        if std::env::var_os("DUBU_SPEC_ADAPTIVE_K").is_none() {
            assert!(!adaptive_k_requested(false));
        }
        assert!(adaptive_k_requested(true));

        // Fixed horizon expression (current behavior) stays intact.
        let fixed_k = 5usize;
        let remaining_minus_one = 8usize;
        let verify_cap = 15usize;
        let fixed_max_draft = fixed_k.min(remaining_minus_one).min(verify_cap);
        assert_eq!(fixed_max_draft, 5);
        let short_remaining = 2usize;
        assert_eq!(fixed_k.min(short_remaining).min(verify_cap), 2);
    }

    #[test]
    fn rollback_preserves_greedy_output_for_any_k_sequence() {
        // Deterministic "target model": a long periodic stretch (high acceptance probes
        // k upward) followed by a new repeating pattern whose first two tokens match the
        // old continuation (exercising partial rejection + KV rollback).
        let mut truth: Vec<u32> = Vec::new();
        for i in 0..(48 + 80) {
            truth.push(10 + (i % 4) as u32);
        }
        let pattern_b = [10u32, 11, 90, 91, 92, 93];
        for i in 0..120 {
            truth.push(pattern_b[i % pattern_b.len()]);
        }
        let prompt = &truth[..48];
        let target_steps = 120usize;

        // Plain greedy baseline.
        let baseline: Vec<u32> = truth[48..48 + target_steps].to_vec();

        // Speculative simulation with adaptive-k horizons and exact KV rollback.
        let mut ctl = AdaptiveKController::new(QuantTier::LowBit, 4);
        let mut all_tokens = prompt.to_vec();
        let mut kv_len = all_tokens.len() - 1;
        let mut generated: Vec<u32> = Vec::new();
        let mut k_history = Vec::new();
        let mut saw_partial_rejection = false;
        while generated.len() < target_steps {
            let remaining = target_steps - generated.len();
            let k = if remaining >= 2 {
                ctl.draft_k(remaining - 1)
            } else {
                0
            };
            k_history.push(k);
            let draft = if k > 0 {
                ngram_draft_smart_capped(&all_tokens, k, 15).unwrap_or_default()
            } else {
                Vec::new()
            };
            let checkpoint = kv_len;
            // Verify pass writes `1 + draft.len()` positions.
            kv_len += 1 + draft.len();
            let base_pos = all_tokens.len();
            let target_slice = &truth[base_pos..(base_pos + 1 + draft.len()).min(truth.len())];
            let res = SpeculativeRejectionSampler::verify_greedy(&draft, target_slice);
            let (accepted, bonus) = (res.accepted_count, res.bonus_or_resampled);
            // Greedy rollback: keep input token + accepted draft tokens on rejection.
            if accepted < draft.len() {
                saw_partial_rejection |= accepted > 0;
                kv_len = checkpoint + accepted + 1;
            }
            let mut emitted = draft[..accepted].to_vec();
            emitted.push(bonus);
            let take = emitted.len().min(remaining);
            all_tokens.extend_from_slice(&emitted[..take]);
            generated.extend_from_slice(&emitted[..take]);
            // Invariant after every step: KV holds all tokens except the trailing input token.
            assert_eq!(kv_len, all_tokens.len() - 1, "KV rollback invariant broken");
            let _ = ctl.observe(draft.len(), accepted, None);
        }
        assert_eq!(generated, baseline, "adaptive k changed greedy tokens");
        assert!(
            saw_partial_rejection,
            "trace did not exercise partial-rejection rollback"
        );
        assert!(
            k_history.iter().any(|&k| k > 4) && k_history.windows(2).any(|w| w[1] < w[0]),
            "trace did not exercise adaptive horizon changes: {k_history:?}"
        );
    }
}
