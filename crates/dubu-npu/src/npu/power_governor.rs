//! Adaptive wait backoff and closed-loop shared-PPT PID governor for Strix Halo-class hosts.
//!
//! The governor is strictly read-only: it consumes hwmon/`amd-smi` telemetry and emits advisory
//! throttle decisions. It never writes sysfs knobs or firmware power limits. Throttle ordering is
//! an invariant: CPU boost is capped first, NPU profiles step toward [`NpuPowerProfile::Eco`]
//! second, and memory/fabric clocks stay at their bandwidth knee until both saturate under
//! extreme overload.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::Value;

use dubu_core::core::NpuPowerProfile;
use dubu_core::core::host::power::{parse_microwatts, parse_millidegrees_c};

/// Upper bound of tiny wait tier 0 (inclusive): `0..=15 us`.
pub const TIER0_MAX_WAIT: Duration = Duration::from_micros(15);
/// Upper bound of medium wait tier 1 (inclusive): `16..=200 us`.
pub const TIER1_MAX_WAIT: Duration = Duration::from_micros(200);

/// Three-tier adaptive wait classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackoffTier {
    /// `0..=15 us`: x86 `tpause` (runtime-gated on CPUID WAITPKG) or aarch64
    /// `isb`/bounded-`wfe` hint with `spin_loop` fallback.
    Tier0,
    /// `16..=200 us`: bounded `spin_loop` pause loop plus `yield_now` so a busy thread does not
    /// starve an equal-priority peer for long.
    Tier1,
    /// `> 200 us`: blocking sleep/park with a timeout so idle polling burns ~0% CPU.
    Tier2,
}

impl BackoffTier {
    /// Select the wait tier for a remaining duration. Boundaries are inclusive at the top:
    /// `0, 15 us -> Tier0`, `16, 200 us -> Tier1`, `201 us+ -> Tier2`.
    #[inline]
    pub const fn for_wait(duration: Duration) -> Self {
        let micros = duration.as_micros();
        if micros <= 15 {
            Self::Tier0
        } else if micros <= 200 {
            Self::Tier1
        } else {
            Self::Tier2
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier0 => "tier0",
            Self::Tier1 => "tier1",
            Self::Tier2 => "tier2",
        }
    }

    #[inline]
    pub const fn index(self) -> u8 {
        match self {
            Self::Tier0 => 0,
            Self::Tier1 => 1,
            Self::Tier2 => 2,
        }
    }
}

/// Runtime-detected x86_64 WAITPKG capability (`CPUID.07H.0H:ECX[bit 5]`).
///
/// Detection uses raw `__cpuid_count` rather than `is_x86_feature_detected!("waitpkg")`, which
/// has shifted stability across toolchains. On non-x86 targets this is always `false` and waits
/// use the portable `spin_loop` / sleep fallbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WaitPkgCaps {
    waitpkg: bool,
}

impl WaitPkgCaps {
    /// CPUID leaf 7, subleaf 0, ECX bit 5 (`WAITPKG`: `UMONITOR`/`UMWAIT`/`TPAUSE`).
    pub const WAITPKG_CPUID_ECX_BIT: u32 = 1 << 5;

    #[inline]
    pub const fn none() -> Self {
        Self { waitpkg: false }
    }

    #[cfg(test)]
    #[inline]
    pub const fn from_cpuid_ecx(ecx: u32) -> Self {
        Self {
            waitpkg: (ecx & Self::WAITPKG_CPUID_ECX_BIT) != 0,
        }
    }

    /// Probe the current CPU safely on any supported host.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let ecx = core::arch::x86_64::__cpuid_count(7, 0).ecx;
            Self {
                waitpkg: (ecx & Self::WAITPKG_CPUID_ECX_BIT) != 0,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::none()
        }
    }

    #[inline]
    pub const fn supports_waitpkg(self) -> bool {
        self.waitpkg
    }
}

/// Stateful adaptive backoff driver that tracks step count across a wait loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptiveBackoff {
    caps: WaitPkgCaps,
    steps: u64,
    last_tier: BackoffTier,
}

impl Default for AdaptiveBackoff {
    fn default() -> Self {
        Self::new(WaitPkgCaps::detect())
    }
}

impl AdaptiveBackoff {
    #[inline]
    pub const fn new(caps: WaitPkgCaps) -> Self {
        Self {
            caps,
            steps: 0,
            last_tier: BackoffTier::Tier0,
        }
    }

    #[inline]
    pub const fn caps(&self) -> WaitPkgCaps {
        self.caps
    }

    #[inline]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    #[inline]
    pub const fn last_tier(&self) -> BackoffTier {
        self.last_tier
    }

    #[inline]
    pub fn reset(&mut self) {
        self.steps = 0;
        self.last_tier = BackoffTier::Tier0;
    }

    /// Execute one wait step for `remaining`, update counters, and return the selected tier.
    #[inline]
    pub fn step(&mut self, remaining: Duration) -> BackoffTier {
        let tier = adaptive_wait_step(remaining, self.caps);
        self.steps = self.steps.saturating_add(1);
        self.last_tier = tier;
        tier
    }

    /// Wait until `deadline`, never sleeping past it, and return the final tier used.
    pub fn wait_until(&mut self, deadline: Instant) -> BackoffTier {
        loop {
            let now = Instant::now();
            if now >= deadline {
                return self.last_tier;
            }
            let remaining = deadline.saturating_duration_since(now);
            self.step(remaining);
        }
    }

    /// Wait for `duration` from the current instant and return the final tier used.
    pub fn wait(&mut self, duration: Duration) -> BackoffTier {
        if duration.is_zero() {
            self.last_tier = BackoffTier::for_wait(Duration::ZERO);
            return self.last_tier;
        }
        match Instant::now().checked_add(duration) {
            Some(deadline) => self.wait_until(deadline),
            None => {
                self.last_tier = BackoffTier::Tier2;
                std::thread::sleep(duration);
                self.last_tier
            }
        }
    }
}

/// Execute one adaptive wait step for `remaining` and return the selected tier.
///
/// - Tier 0 (`<= 15 us`): x86_64 `tpause` with a bounded TSC deadline when WAITPKG is present at
///   runtime; otherwise `spin_loop` (on aarch64 an `isb` + `yield` fallback, optionally a bounded
///   `wfe` hint).
/// - Tier 1 (`16..=200 us`): bounded `spin_loop` pause loop plus `yield_now`.
/// - Tier 2 (`> 200 us`): `std::thread::sleep` (futex-backed) so idle polling uses ~0% CPU.
pub fn adaptive_wait_step(remaining: Duration, caps: WaitPkgCaps) -> BackoffTier {
    let tier = BackoffTier::for_wait(remaining);
    let _ = caps;
    match tier {
        BackoffTier::Tier0 => wait_tier0(remaining, caps),
        BackoffTier::Tier1 => wait_tier1(remaining),
        BackoffTier::Tier2 => {
            if !remaining.is_zero() {
                std::thread::sleep(remaining);
            }
        }
    }
    tier
}

/// Free-function convenience wrapper matching [`AdaptiveBackoff::wait_until`].
pub fn wait_until(deadline: Instant, caps: WaitPkgCaps) -> BackoffTier {
    let mut backoff = AdaptiveBackoff::new(caps);
    backoff.wait_until(deadline)
}

fn wait_tier0(
    remaining: Duration,
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))] caps: WaitPkgCaps,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if caps.waitpkg && !remaining.is_zero() {
            // TPAUSE takes an invariant-TSC deadline. Use a conservative 100 MHz lower bound
            // (`10 ns/tick`) so the hardware deadline can only wake earlier than requested,
            // never later; `wait_until` re-enters with the updated remaining duration.
            let ticks = (remaining.as_nanos() / 10).clamp(1, u64::MAX as u128) as u64;
            // SAFETY: TSC is invariant and readable on x86_64; no memory or flags are touched.
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            let deadline_tsc = now_tsc.saturating_add(ticks);
            // SAFETY: CPUID.07H.0H:ECX[WAITPKG] was verified via `WaitPkgCaps::detect()`.
            // `TPAUSE` reads the 32-bit C-state control register operand (bit 0 = C0.1/C0.2),
            // reads the 64-bit TSC deadline implicitly from `EDX:EAX`, and updates `CF`, so
            // `preserves_flags` must NOT be set.
            let ctrl: u32 = 1;
            let lo = deadline_tsc as u32;
            let hi = (deadline_tsc >> 32) as u32;
            unsafe {
                core::arch::asm!(
                    "tpause {ctrl:e}",
                    ctrl = in(reg) ctrl,
                    in("eax") lo,
                    in("edx") hi,
                    options(nomem, nostack)
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        wait_tier0_aarch64(remaining);
        return;
    }
    let spins = tier0_spin_iters(remaining);
    for _ in 0..spins {
        core::hint::spin_loop();
    }
}

fn tier0_spin_iters(remaining: Duration) -> u64 {
    (remaining.as_nanos() / 64).clamp(1, 256) as u64
}

#[cfg(target_arch = "aarch64")]
fn aarch64_wfe_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DUBU_AARCH64_WFE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

#[cfg(target_arch = "aarch64")]
fn wait_tier0_aarch64(remaining: Duration) {
    // Invariant: WFE has no architectural deadline. Enable `DUBU_AARCH64_WFE=1` only when
    // paired with a wake-event producer (e.g. `sev` or timer/interrupt); otherwise the default
    // `isb` + `yield` fallback avoids indefinite stalls without a wake event.
    if aarch64_wfe_enabled() && remaining > Duration::from_micros(2) {
        // SAFETY: WFE is a no-operand hint instruction; capped to one hint per step and followed
        // by an unconditional software yield.
        unsafe {
            core::arch::asm!("wfe", options(nomem, nostack, preserves_flags));
            core::arch::asm!("isb", options(nomem, nostack, preserves_flags));
        }
        std::thread::yield_now();
        return;
    }
    // SAFETY: ISB is a barrier hint with no operands or side effects.
    unsafe {
        core::arch::asm!("isb", options(nomem, nostack, preserves_flags));
    }
    core::hint::spin_loop();
    std::thread::yield_now();
}

fn wait_tier1(remaining: Duration) {
    let spins = (remaining.as_nanos() / 2048).clamp(1, 96) as u64;
    for _ in 0..spins {
        core::hint::spin_loop();
    }
    if remaining > Duration::from_micros(20) {
        std::thread::yield_now();
    }
}

// ============================================================================
// Shared-PPT PID Governor
// ============================================================================

/// Minimum closed-loop sampling interval (`50 ms`).
pub const PPT_SAMPLE_INTERVAL_MIN_MS: u32 = 50;
/// Maximum closed-loop sampling interval (`100 ms`).
pub const PPT_SAMPLE_INTERVAL_MAX_MS: u32 = 100;
/// Default closed-loop sampling interval (`75 ms`, inside `50..=100 ms`).
pub const PPT_SAMPLE_INTERVAL_DEFAULT_MS: u32 = 75;

/// Configuration for the read-only shared-PPT PID governor.
#[derive(Debug, Clone, PartialEq)]
pub struct PptGovernorConfig {
    /// Sampling cadence in milliseconds; clamped to `50..=100 ms` by [`Self::clamped`].
    pub sample_interval_ms: u32,
    /// Package PPT limit in Watts.
    pub p_ppt_w: f64,
    /// Power ratio that triggers CPU boost throttling (`0.95` default).
    pub power_throttle_ratio: f64,
    /// Power ratio below which cooldown recovery is allowed (`0.88` default).
    pub power_recover_ratio: f64,
    /// Junction temperature in Celsius that triggers CPU boost throttling (`88.0` default).
    pub tj_throttle_c: f32,
    /// Junction temperature in Celsius below which cooldown recovery is allowed (`80.0` default).
    pub tj_recover_c: f32,
    /// Minimum CPU boost cap ratio (floor) before NPU gating engages (`0.55` default).
    pub min_cpu_boost_ratio: f64,
    /// Baseline NPU profile restored after recovery.
    pub base_npu_profile: NpuPowerProfile,
    /// Consecutive excess samples required before NPU gating engages (in addition to CPU floor).
    pub npu_gate_hysteresis_samples: u32,
    /// Consecutive recovered samples required before fully releasing throttle state.
    pub recovery_hysteresis_samples: u32,
    /// PID proportional gain (normalized error units).
    pub kp: f64,
    /// PID integral gain (per second).
    pub ki: f64,
    /// PID derivative gain (per second).
    pub kd: f64,
    /// Absolute clamp for the PID integral term (anti-windup bound).
    pub pid_integral_limit: f64,
    /// Extreme-overload power ratio (`p_total / p_ppt`) before the memory knee may be released.
    pub knee_release_power_ratio: f64,
    /// Extreme-overload junction temperature Celsius before the memory knee may be released.
    pub knee_release_tj_c: f32,
}

impl Default for PptGovernorConfig {
    fn default() -> Self {
        Self {
            sample_interval_ms: PPT_SAMPLE_INTERVAL_DEFAULT_MS,
            p_ppt_w: 120.0,
            power_throttle_ratio: 0.95,
            power_recover_ratio: 0.88,
            tj_throttle_c: 88.0,
            tj_recover_c: 80.0,
            min_cpu_boost_ratio: 0.55,
            base_npu_profile: NpuPowerProfile::Balanced,
            npu_gate_hysteresis_samples: 2,
            recovery_hysteresis_samples: 2,
            kp: 0.5,
            ki: 4.0,
            kd: 0.02,
            pid_integral_limit: 1.0,
            knee_release_power_ratio: 1.15,
            knee_release_tj_c: 95.0,
        }
    }
}

fn sanitize_clamp_f64(val: f64, default: f64, lo: f64, hi: f64) -> f64 {
    if val.is_finite() {
        val.clamp(lo, hi)
    } else {
        default
    }
}

fn sanitize_clamp_f32(val: f32, default: f32, lo: f32, hi: f32) -> f32 {
    if val.is_finite() {
        val.clamp(lo, hi)
    } else {
        default
    }
}

impl PptGovernorConfig {
    /// Clamp sampling cadence and sanitize gains/limits into their safe operating ranges.
    pub fn clamped(mut self) -> Self {
        let d = Self::default();
        self.sample_interval_ms = self
            .sample_interval_ms
            .clamp(PPT_SAMPLE_INTERVAL_MIN_MS, PPT_SAMPLE_INTERVAL_MAX_MS);
        if !self.p_ppt_w.is_finite() || self.p_ppt_w <= 0.0 {
            self.p_ppt_w = d.p_ppt_w;
        }
        self.power_throttle_ratio =
            sanitize_clamp_f64(self.power_throttle_ratio, d.power_throttle_ratio, 0.1, 2.0);
        self.power_recover_ratio = sanitize_clamp_f64(
            self.power_recover_ratio,
            d.power_recover_ratio
                .min((self.power_throttle_ratio - 0.01).max(0.05)),
            0.05,
            (self.power_throttle_ratio - 0.01).max(0.05),
        );
        self.tj_throttle_c = sanitize_clamp_f32(self.tj_throttle_c, d.tj_throttle_c, 30.0, 120.0);
        self.tj_recover_c = sanitize_clamp_f32(
            self.tj_recover_c,
            d.tj_recover_c.min((self.tj_throttle_c - 0.5).max(20.0)),
            20.0,
            (self.tj_throttle_c - 0.5).max(20.0),
        );
        self.min_cpu_boost_ratio =
            sanitize_clamp_f64(self.min_cpu_boost_ratio, d.min_cpu_boost_ratio, 0.2, 1.0);
        self.npu_gate_hysteresis_samples = self.npu_gate_hysteresis_samples.max(1);
        self.recovery_hysteresis_samples = self.recovery_hysteresis_samples.max(1);
        self.kp = sanitize_clamp_f64(self.kp, d.kp, 0.0, 4.0);
        self.ki = sanitize_clamp_f64(self.ki, d.ki, 0.0, 16.0);
        self.kd = sanitize_clamp_f64(self.kd, d.kd, 0.0, 4.0);
        self.pid_integral_limit =
            sanitize_clamp_f64(self.pid_integral_limit, d.pid_integral_limit, 0.0, 4.0);
        self.knee_release_power_ratio = sanitize_clamp_f64(
            self.knee_release_power_ratio,
            d.knee_release_power_ratio,
            1.0,
            2.0,
        );
        self.knee_release_tj_c =
            sanitize_clamp_f32(self.knee_release_tj_c, d.knee_release_tj_c, 60.0, 120.0);
        self
    }

    #[inline]
    pub fn sample_interval(&self) -> Duration {
        Duration::from_millis(u64::from(self.sample_interval_ms))
    }
}

/// Read-only telemetry sample consumed by the PID governor.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PptTelemetrySample {
    pub p_total_w: f64,
    pub tj_c: f32,
    pub sclk_mhz: Option<u32>,
    pub max_sclk_mhz: Option<u32>,
    pub fclk_mhz: Option<u32>,
    pub max_fclk_mhz: Option<u32>,
    pub mclk_mhz: Option<u32>,
    pub max_mclk_mhz: Option<u32>,
    pub source: String,
}

/// Advisory throttle output (never writes sysfs or hardware limits).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PptThrottleDecision {
    /// CPU boost cap ratio in `[min_cpu_boost_ratio, 1.0]`; `< 1.0` means CPU throttled first.
    pub cpu_boost_cap_ratio: f64,
    /// True once the NPU gate engages (only after CPU floor or persistent excess hysteresis).
    pub npu_gate_active: bool,
    /// Effective NPU profile stepped toward `Eco` while gated.
    pub npu_power_profile: NpuPowerProfile,
    /// Keeps `mclk`/`fclk` at their bandwidth knee unless extreme overload saturates all stages.
    pub preserve_mem_knee: bool,
    /// Clamped PID throttle effort in `[0.0, 1.0]`.
    pub pid_output: f64,
    /// Stable human-readable reason code for telemetry.
    pub reason: &'static str,
}

impl PptThrottleDecision {
    #[inline]
    pub fn is_throttled(&self) -> bool {
        self.cpu_boost_cap_ratio < 1.0 || self.npu_gate_active
    }
}

/// Mutable controller state exposed for telemetry and deterministic tests.
#[derive(Debug, Clone, PartialEq)]
pub struct PptGovernorState {
    pub integral: f64,
    pub last_error: f64,
    pub pid_output: f64,
    pub cpu_boost_cap_ratio: f64,
    pub npu_gate_active: bool,
    pub npu_power_profile: NpuPowerProfile,
    pub excess_steps: u32,
    pub recovery_steps: u32,
    pub samples: u64,
    pub last_decision: Option<PptThrottleDecision>,
}

impl PptGovernorState {
    fn initial(base_npu_profile: NpuPowerProfile) -> Self {
        Self {
            integral: 0.0,
            last_error: 0.0,
            pid_output: 0.0,
            cpu_boost_cap_ratio: 1.0,
            npu_gate_active: false,
            npu_power_profile: base_npu_profile,
            excess_steps: 0,
            recovery_steps: 0,
            samples: 0,
            last_decision: None,
        }
    }
}

/// Telemetry source abstraction for the closed-loop governor.
pub trait TelemetryReader {
    /// Read one telemetry sample; `None` means the source is unavailable.
    fn read_sample(&self) -> Option<PptTelemetrySample>;
}

/// Closed-loop shared-PPT PID governor (`50..=100 ms`, default `75 ms`).
#[derive(Debug, Clone)]
pub struct PptGovernor {
    config: PptGovernorConfig,
    state: PptGovernorState,
    last_sample_at: Option<Instant>,
}

impl PptGovernor {
    pub fn new(config: PptGovernorConfig) -> Self {
        let config = config.clamped();
        let state = PptGovernorState::initial(config.base_npu_profile);
        Self {
            config,
            state,
            last_sample_at: None,
        }
    }

    #[inline]
    pub fn config(&self) -> &PptGovernorConfig {
        &self.config
    }

    #[inline]
    pub fn state(&self) -> &PptGovernorState {
        &self.state
    }

    #[inline]
    pub fn last_decision(&self) -> Option<PptThrottleDecision> {
        self.state.last_decision
    }

    pub fn reset(&mut self) {
        self.state = PptGovernorState::initial(self.config.base_npu_profile);
        self.last_sample_at = None;
    }

    /// Sample a [`TelemetryReader`] and update the controller with the measured delta time.
    pub fn step(&mut self, reader: &dyn TelemetryReader) -> Option<PptThrottleDecision> {
        let sample = reader.read_sample()?;
        let now = Instant::now();
        let dt_s = self
            .last_sample_at
            .map(|prev| now.saturating_duration_since(prev).as_secs_f64())
            .filter(|dt| dt.is_finite() && *dt > 0.0)
            .unwrap_or_else(|| self.config.sample_interval().as_secs_f64());
        self.last_sample_at = Some(now);
        Some(self.update(&sample, dt_s))
    }

    /// Deterministic update entry point used by the sampling loop and tests.
    pub fn update(&mut self, sample: &PptTelemetrySample, dt_s: f64) -> PptThrottleDecision {
        let dt = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s.clamp(0.001, 1.0)
        } else {
            self.config.sample_interval().as_secs_f64()
        };
        let config = &self.config;
        if !sample.p_total_w.is_finite() || !sample.tj_c.is_finite() {
            let decision = PptThrottleDecision {
                cpu_boost_cap_ratio: self.state.cpu_boost_cap_ratio,
                npu_gate_active: self.state.npu_gate_active,
                npu_power_profile: self.state.npu_power_profile,
                preserve_mem_knee: self.state.last_decision.is_none_or(|d| d.preserve_mem_knee),
                pid_output: self.state.pid_output,
                reason: "telemetry_invalid_hold",
            };
            self.state.samples = self.state.samples.saturating_add(1);
            self.state.last_decision = Some(decision);
            return decision;
        }
        let p_high = config.power_throttle_ratio * config.p_ppt_w;
        let p_rec = config.power_recover_ratio * config.p_ppt_w;
        let power_excess = sample.p_total_w >= p_high;
        let thermal_excess = sample.tj_c >= config.tj_throttle_c;
        let excess = power_excess || thermal_excess;
        let recovered = sample.p_total_w < p_rec && sample.tj_c < config.tj_recover_c;

        let prev_cap = self.state.cpu_boost_cap_ratio;
        let was_nominal = !self.state.npu_gate_active
            && prev_cap >= 1.0 - 1.0e-9
            && self.state.npu_power_profile == config.base_npu_profile
            && self.state.integral <= 1.0e-9
            && self.state.pid_output <= 1.0e-9;
        let prev_gate = self.state.npu_gate_active;

        let reason: &'static str;
        if excess {
            self.state.recovery_steps = 0;
            self.state.excess_steps = self.state.excess_steps.saturating_add(1);

            // Normalized positive error: 10% of PPT above threshold or 8 C above Tj threshold
            // maps to 1.0. Ensure an exact-boundary trigger still produces nonzero effort.
            let power_e =
                ((sample.p_total_w / config.p_ppt_w) - config.power_throttle_ratio) / 0.10;
            let thermal_e = f64::from(sample.tj_c - config.tj_throttle_c) / 8.0;
            let error = power_e.max(thermal_e).max(0.01);
            let derivative = if self.state.samples == 0 {
                0.0
            } else {
                (error - self.state.last_error) / dt
            };

            let mut integral = (self.state.integral + config.ki * error * dt)
                .clamp(0.0, config.pid_integral_limit);
            let mut raw = config.kp * error + integral + config.kd * derivative;
            if raw > 1.0 {
                // Back-calculation anti-windup: cap the integral so saturation cannot wind up.
                let bounded_integral = (1.0 - config.kp * error - config.kd * derivative)
                    .clamp(0.0, config.pid_integral_limit);
                integral = integral.min(bounded_integral);
                raw = (config.kp * error + integral + config.kd * derivative).clamp(0.0, 1.0);
            }
            let pid_output = raw.clamp(0.0, 1.0);
            self.state.integral = integral;
            self.state.last_error = error;
            self.state.pid_output = pid_output;

            let target_cap = 1.0 - pid_output * (1.0 - config.min_cpu_boost_ratio);
            // Enforce a strictly visible first-sample CPU throttle even near the threshold.
            let target_cap = target_cap.min(1.0 - 1.0e-3);
            let next_cap = prev_cap.min(target_cap).max(config.min_cpu_boost_ratio);
            self.state.cpu_boost_cap_ratio = next_cap;

            let cpu_at_floor = prev_cap <= config.min_cpu_boost_ratio + 1.0e-9;
            let persistent = self.state.excess_steps >= config.npu_gate_hysteresis_samples;
            if !prev_gate && (cpu_at_floor || persistent) {
                self.state.npu_gate_active = true;
                self.state.npu_power_profile = lower_power_profile(self.state.npu_power_profile);
            } else if prev_gate {
                self.state.npu_power_profile = lower_power_profile(self.state.npu_power_profile);
            }
            reason = if self.state.npu_gate_active {
                if thermal_excess {
                    "thermal_npu_gate_throttle"
                } else {
                    "power_npu_gate_throttle"
                }
            } else if thermal_excess {
                "thermal_cpu_boost_throttle"
            } else {
                "power_cpu_boost_throttle"
            };
        } else if recovered {
            self.state.excess_steps = 0;
            if was_nominal {
                self.state.recovery_steps = 0;
                self.state.last_error = 0.0;
                reason = "nominal";
            } else {
                self.state.recovery_steps = self.state.recovery_steps.saturating_add(1);
                let power_headroom =
                    ((config.power_recover_ratio - sample.p_total_w / config.p_ppt_w) / 0.10)
                        .max(0.0);
                let thermal_headroom = f64::from(config.tj_recover_c - sample.tj_c) / 8.0;
                let headroom = power_headroom.min(thermal_headroom).clamp(0.05, 1.0);
                let error = -headroom;
                let integral = (self.state.integral + config.ki * error * dt)
                    .clamp(0.0, config.pid_integral_limit);
                let pid_output = (config.kp * error + integral).clamp(0.0, 1.0);
                let target_cap = 1.0 - pid_output * (1.0 - config.min_cpu_boost_ratio);
                let mut next_cap = prev_cap
                    .max(target_cap)
                    .clamp(config.min_cpu_boost_ratio, 1.0);
                if next_cap >= 1.0 - 1.0e-6 {
                    next_cap = 1.0;
                }
                self.state.integral = integral;
                self.state.last_error = error;
                self.state.pid_output = pid_output;
                self.state.cpu_boost_cap_ratio = next_cap;

                if self.state.npu_gate_active
                    || self.state.npu_power_profile != config.base_npu_profile
                {
                    self.state.npu_power_profile =
                        raise_power_profile(self.state.npu_power_profile, config.base_npu_profile);
                }
                let fully_recovered = next_cap >= 1.0
                    && self.state.npu_power_profile == config.base_npu_profile
                    && self.state.integral <= 1.0e-9;
                if fully_recovered
                    && self.state.recovery_steps >= config.recovery_hysteresis_samples
                {
                    self.state.npu_gate_active = false;
                }
                reason = if fully_recovered && !self.state.npu_gate_active {
                    "recovery_complete"
                } else {
                    "recovery_ramp"
                };
            }
        } else {
            // Hysteresis dead-band between recovery (`0.88 PPT` / `80 C`) and throttle
            // (`0.95 PPT` / `88 C`): hold state to avoid oscillation.
            self.state.excess_steps = 0;
            self.state.recovery_steps = 0;
            self.state.last_error = 0.0;
            reason = if was_nominal {
                "nominal"
            } else {
                "hysteresis_hold"
            };
        }

        let knee_release = self.state.npu_gate_active
            && self.state.npu_power_profile == NpuPowerProfile::Eco
            && self.state.cpu_boost_cap_ratio <= config.min_cpu_boost_ratio + 1.0e-9
            && (sample.p_total_w > config.knee_release_power_ratio * config.p_ppt_w
                || sample.tj_c >= config.knee_release_tj_c);
        let decision = PptThrottleDecision {
            cpu_boost_cap_ratio: self.state.cpu_boost_cap_ratio,
            npu_gate_active: self.state.npu_gate_active,
            npu_power_profile: self.state.npu_power_profile,
            preserve_mem_knee: !knee_release,
            pid_output: self.state.pid_output,
            reason,
        };
        self.state.samples = self.state.samples.saturating_add(1);
        self.state.last_decision = Some(decision);
        decision
    }
}

fn lower_power_profile(profile: NpuPowerProfile) -> NpuPowerProfile {
    // Step at most one notch toward Eco per call.
    match profile {
        NpuPowerProfile::MaxPerf => NpuPowerProfile::Balanced,
        NpuPowerProfile::Balanced => NpuPowerProfile::MaxEfficiency,
        NpuPowerProfile::MaxEfficiency | NpuPowerProfile::Eco => NpuPowerProfile::Eco,
    }
}

fn power_profile_rank(profile: NpuPowerProfile) -> u8 {
    match profile {
        NpuPowerProfile::MaxPerf => 0,
        NpuPowerProfile::Balanced => 1,
        NpuPowerProfile::MaxEfficiency => 2,
        NpuPowerProfile::Eco => 3,
    }
}

fn raise_power_profile(profile: NpuPowerProfile, base: NpuPowerProfile) -> NpuPowerProfile {
    if profile == base {
        return base;
    }
    let next = match profile {
        NpuPowerProfile::Eco => NpuPowerProfile::MaxEfficiency,
        NpuPowerProfile::MaxEfficiency => NpuPowerProfile::Balanced,
        NpuPowerProfile::Balanced => NpuPowerProfile::MaxPerf,
        NpuPowerProfile::MaxPerf => NpuPowerProfile::MaxPerf,
    };
    // Never raise above the configured baseline profile.
    if power_profile_rank(next) >= power_profile_rank(base) {
        next
    } else {
        base
    }
}

// ============================================================================
// Linux hwmon sysfs and `amd-smi` parsers
// ============================================================================

fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok()
}

fn parse_hwmon_freq_mhz(raw: &str) -> Option<u32> {
    let hz = raw.trim().parse::<u64>().ok()?;
    let mhz = hz / 1_000_000;
    (mhz > 0 && mhz <= 100_000).then_some(mhz as u32)
}

/// Parse an AMD `pp_dpm_*` clock table (`0: 800Mhz *`) into `(active_mhz, max_mhz)`.
pub fn parse_amd_dpm_clock_mhz(text: &str) -> Option<(u32, u32)> {
    let mut active = None;
    let mut max_mhz = 0u32;
    for line in text.lines() {
        let Some((_, rest)) = line.split_once(':') else {
            continue;
        };
        let line_active = rest.contains('*');
        let mut line_mhz = None;
        for token in rest.split_whitespace() {
            let digits: String = token.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty()
                && let Ok(mhz) = digits.parse::<u32>()
            {
                line_mhz = Some(mhz);
                break;
            }
        }
        let Some(mhz) = line_mhz else {
            continue;
        };
        max_mhz = max_mhz.max(mhz);
        if line_active {
            active = Some(mhz);
        }
    }
    let active_mhz = active?;
    (max_mhz > 0).then_some((active_mhz, max_mhz))
}

/// Read-only Linux sysfs telemetry reader for AMD amdgpu/amdxdna (`hwmon` + DPM clock tables).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinuxSysfsAmdReader {
    hwmon_dir: PathBuf,
    gpu_sysfs_dir: PathBuf,
}

impl LinuxSysfsAmdReader {
    pub fn new(hwmon_dir: impl Into<PathBuf>, gpu_sysfs_dir: impl Into<PathBuf>) -> Self {
        Self {
            hwmon_dir: hwmon_dir.into(),
            gpu_sysfs_dir: gpu_sysfs_dir.into(),
        }
    }

    #[inline]
    pub fn hwmon_dir(&self) -> &Path {
        &self.hwmon_dir
    }

    #[inline]
    pub fn gpu_sysfs_dir(&self) -> &Path {
        &self.gpu_sysfs_dir
    }

    /// Auto-detect an AMD hwmon device plus its DRM sysfs node (`/sys/class/...`).
    pub fn detect_amdgpu() -> Option<Self> {
        let mut hwmon_dir: Option<PathBuf> = None;
        if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let dir = entry.path();
                let name = read_trimmed(&dir.join("name"))
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                if matches!(name.as_str(), "amdgpu" | "amdxdna") {
                    hwmon_dir = Some(dir);
                    break;
                }
            }
        }
        let mut gpu_sysfs_dir: Option<PathBuf> = None;
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if !name.starts_with("card") || name.contains('-') {
                    continue;
                }
                let device = entry.path().join("device");
                if device.join("pp_dpm_sclk").exists() || device.join("pp_dpm_mclk").exists() {
                    gpu_sysfs_dir = Some(device);
                    break;
                }
            }
        }
        let found_hwmon = hwmon_dir?;
        let gpu_sysfs_dir =
            gpu_sysfs_dir.unwrap_or_else(|| PathBuf::from("/sys/class/drm/card0/device"));
        Some(Self::new(found_hwmon, gpu_sysfs_dir))
    }

    fn read_power_w(&self) -> Option<f64> {
        for name in ["power1_average", "power1_input"] {
            if let Some(raw) = read_trimmed(&self.hwmon_dir.join(name))
                && let Some(w) = parse_microwatts(&raw)
                && w > 0.0
            {
                return Some(w);
            }
        }
        None
    }

    fn read_junction_c(&self) -> Option<f32> {
        for name in ["temp2_input", "temp1_input"] {
            if let Some(raw) = read_trimmed(&self.hwmon_dir.join(name))
                && let Some(c) = parse_millidegrees_c(&raw)
            {
                return Some(c);
            }
        }
        None
    }

    fn read_clock_pair(&self, dpm_file: &str) -> (Option<u32>, Option<u32>) {
        let raw = read_trimmed(&self.gpu_sysfs_dir.join(dpm_file));
        if let Some((active, max)) = raw.as_deref().and_then(parse_amd_dpm_clock_mhz) {
            return (Some(active), Some(max));
        }
        (None, None)
    }

    fn read_sclk(&self) -> (Option<u32>, Option<u32>) {
        let pair = self.read_clock_pair("pp_dpm_sclk");
        if pair.0.is_some() {
            return pair;
        }
        let mhz = read_trimmed(&self.hwmon_dir.join("freq1_input"))
            .as_deref()
            .and_then(parse_hwmon_freq_mhz);
        (mhz, mhz)
    }

    /// Read one telemetry sample from the configured directories.
    pub fn sample(&self) -> Option<PptTelemetrySample> {
        let (Some(power), Some(temp)) = (self.read_power_w(), self.read_junction_c()) else {
            return None;
        };
        let (sclk, max_sclk) = self.read_sclk();
        let (fclk, max_fclk) = self.read_clock_pair("pp_dpm_fclk");
        let (mclk, max_mclk) = self.read_clock_pair("pp_dpm_mclk");
        Some(PptTelemetrySample {
            p_total_w: power,
            tj_c: temp,
            sclk_mhz: sclk,
            max_sclk_mhz: max_sclk,
            fclk_mhz: fclk,
            max_fclk_mhz: max_fclk,
            mclk_mhz: mclk,
            max_mclk_mhz: max_mclk,
            source: "linux_sysfs_amd".to_owned(),
        })
    }
}

impl TelemetryReader for LinuxSysfsAmdReader {
    fn read_sample(&self) -> Option<PptTelemetrySample> {
        self.sample()
    }
}

#[derive(Default)]
struct AmdSmiAccumulator {
    power: Option<(u8, f64)>,
    tj: Option<(u8, f32)>,
    sclk: Option<(u8, u32)>,
    max_sclk: Option<u32>,
    fclk: Option<(u8, u32)>,
    max_fclk: Option<u32>,
    mclk: Option<(u8, u32)>,
    max_mclk: Option<u32>,
}

fn clock_to_mhz(value: f64) -> u32 {
    let mhz = if value > 1_000_000.0 {
        value / 1_000_000.0
    } else {
        value
    };
    mhz.round().max(0.0) as u32
}

impl AmdSmiAccumulator {
    fn apply_power(&mut self, key: &str, raw: f64) {
        let norm = key.replace([' ', '-'], "_");
        if !raw.is_finite() || raw <= 0.0 || norm.contains("limit") {
            return;
        }
        let priority = if norm.contains("ppt") {
            4
        } else if norm.contains("socket_power") || norm.contains("package_power") {
            3
        } else if norm.contains("average") || norm.contains("total") {
            2
        } else {
            1
        };
        if self.power.is_none_or(|(p, _)| priority > p) {
            self.power = Some((priority, raw));
        }
    }

    fn apply_temp(&mut self, key: &str, raw: f64) {
        if !raw.is_finite() || raw < -40.0 || raw > 200.0 {
            return;
        }
        let priority = if key.contains("junction") || key.contains("hotspot") {
            4
        } else if key.contains("edge") {
            2
        } else {
            1
        };
        let val = raw as f32;
        if self.tj.is_none_or(|(p, _)| priority > p) {
            self.tj = Some((priority, val));
        }
    }

    fn apply_clock(&mut self, key: &str, raw: f64) {
        if !raw.is_finite() || raw <= 0.0 {
            return;
        }
        let mhz = clock_to_mhz(raw);
        if mhz == 0 {
            return;
        }
        let is_max = key.contains("max");
        if key.contains("sclk") || key.contains("gfx") {
            if is_max {
                self.max_sclk = Some(self.max_sclk.map_or(mhz, |v| v.max(mhz)));
            } else if self.sclk.is_none_or(|(p, _)| 2 > p) {
                self.sclk = Some((2, mhz));
            }
        } else if key.contains("fclk") || key.contains("fabric") {
            if is_max {
                self.max_fclk = Some(self.max_fclk.map_or(mhz, |v| v.max(mhz)));
            } else if self.fclk.is_none_or(|(p, _)| 2 > p) {
                self.fclk = Some((2, mhz));
            }
        } else if key.contains("mclk") || key.contains("mem_clk") || key.contains("memory_clock") {
            if is_max {
                self.max_mclk = Some(self.max_mclk.map_or(mhz, |v| v.max(mhz)));
            } else if self.mclk.is_none_or(|(p, _)| 2 > p) {
                self.mclk = Some((2, mhz));
            }
        }
    }

    fn apply_text_metric(&mut self, key: &str, raw: f64) {
        if key.contains("power") || key.contains("ppt") || key.contains("watt") {
            self.apply_power(key, raw);
        } else if key.contains("temp") || key.contains("junction") || key.contains("hotspot") {
            self.apply_temp(key, raw);
        } else if key.contains("clock")
            || key.contains("sclk")
            || key.contains("fclk")
            || key.contains("mclk")
            || key.contains("gfx")
        {
            self.apply_clock(key, raw);
        }
    }

    fn finish(self) -> Option<PptTelemetrySample> {
        let (Some(power), Some(tj)) = (self.power.map(|(_, v)| v), self.tj.map(|(_, v)| v)) else {
            return None;
        };
        let sclk = self.sclk.map(|(_, v)| v);
        let fclk = self.fclk.map(|(_, v)| v);
        let mclk = self.mclk.map(|(_, v)| v);
        Some(PptTelemetrySample {
            p_total_w: power,
            tj_c: tj,
            sclk_mhz: sclk,
            max_sclk_mhz: self.max_sclk.or(sclk),
            fclk_mhz: fclk,
            max_fclk_mhz: self.max_fclk.or(fclk),
            mclk_mhz: mclk,
            max_mclk_mhz: self.max_mclk.or(mclk),
            source: "amd_smi".to_owned(),
        })
    }
}

fn parse_first_number(text: &str) -> Option<f64> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_digit()
            || (c == '-' && i + 1 < bytes.len() && (bytes[i + 1] as char).is_ascii_digit())
        {
            let start = i;
            i += 1;
            while i < bytes.len()
                && ((bytes[i] as char).is_ascii_digit()
                    || matches!(bytes[i] as char, '.' | 'e' | 'E' | '+' | '-'))
            {
                i += 1;
            }
            if let Ok(v) = text[start..i].parse::<f64>() {
                return Some(v);
            }
        } else {
            i += 1;
        }
    }
    None
}

fn json_scalar(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => parse_first_number(s),
        _ => None,
    }
}

fn scan_smi_json(value: &Value, acc: &mut AmdSmiAccumulator) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let key_l = key.to_ascii_lowercase();
                if let Some(raw) = json_scalar(child) {
                    apply_smi_key(&key_l, raw, acc);
                    continue;
                }
                if let Value::Object(inner) = child {
                    let filtered_key = match key_l.as_str() {
                        // Container keys only carry structure; keep them from matching metrics.
                        "value" | "unit" => "",
                        other => other,
                    };
                    if let Some(raw) = inner.get("value").and_then(json_scalar)
                        && !filtered_key.is_empty()
                    {
                        apply_smi_key(filtered_key, raw, acc);
                    }
                    scan_smi_json(child, acc);
                } else {
                    scan_smi_json(child, acc);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                scan_smi_json(item, acc);
            }
        }
        _ => {}
    }
}

fn apply_smi_key(key: &str, raw: f64, acc: &mut AmdSmiAccumulator) {
    if key.is_empty() || key == "gpu" || key == "value" || key == "unit" {
        return;
    }
    if key.contains("power") || key.contains("ppt") || key.contains("watt") {
        acc.apply_power(key, raw);
    } else if key.contains("temp") || key.contains("junction") || key.contains("hotspot") {
        acc.apply_temp(key, raw);
    } else if key.contains("clock")
        || key.contains("sclk")
        || key.contains("fclk")
        || key.contains("mclk")
        || key.contains("gfx")
        || key.contains("fabric")
    {
        acc.apply_clock(key, raw);
    }
}

/// Parse `amd-smi metric` text or JSON output into a telemetry sample.
pub fn parse_amd_smi_metrics(raw: &str) -> Option<PptTelemetrySample> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut acc = AmdSmiAccumulator::default();
    if (trimmed.starts_with('{') || trimmed.starts_with('['))
        && let Ok(value) = serde_json::from_str::<Value>(trimmed)
    {
        scan_smi_json(&value, &mut acc);
        return acc.finish();
    }
    for line in trimmed.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let key_l = key.trim().to_ascii_lowercase();
        if key_l == "gpu" || key_l.is_empty() {
            continue;
        }
        if let Some(num) = parse_first_number(rest) {
            acc.apply_text_metric(&key_l, num);
        }
    }
    acc.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_tier_boundaries_are_exact() {
        assert_eq!(BackoffTier::for_wait(Duration::ZERO), BackoffTier::Tier0);
        assert_eq!(
            BackoffTier::for_wait(Duration::from_micros(15)),
            BackoffTier::Tier0
        );
        assert_eq!(
            BackoffTier::for_wait(Duration::from_micros(16)),
            BackoffTier::Tier1
        );
        assert_eq!(
            BackoffTier::for_wait(Duration::from_micros(200)),
            BackoffTier::Tier1
        );
        assert_eq!(
            BackoffTier::for_wait(Duration::from_micros(201)),
            BackoffTier::Tier2
        );
        assert_eq!(BackoffTier::Tier0.index(), 0);
        assert_eq!(BackoffTier::Tier1.index(), 1);
        assert_eq!(BackoffTier::Tier2.index(), 2);
    }

    #[test]
    fn waitpkg_detection_is_safe_and_cpuid_gated() {
        assert!(WaitPkgCaps::from_cpuid_ecx(1 << 5).supports_waitpkg());
        assert!(!WaitPkgCaps::from_cpuid_ecx(0).supports_waitpkg());
        assert!(!WaitPkgCaps::from_cpuid_ecx(0xFFFF_FFDF).supports_waitpkg());
        // Safe on any host; does not execute WAITPKG instructions.
        let detected = WaitPkgCaps::detect();
        assert_eq!(detected.supports_waitpkg(), detected.waitpkg);
    }

    #[test]
    fn adaptive_backoff_bounded_wait_completes() {
        for (micros, expected_tier) in [
            (0u64, BackoffTier::Tier0),
            (10, BackoffTier::Tier0),
            (100, BackoffTier::Tier1),
            (300, BackoffTier::Tier2),
        ] {
            let mut backoff = AdaptiveBackoff::new(WaitPkgCaps::none());
            let start = Instant::now();
            let tier = backoff.wait(Duration::from_micros(micros));
            let elapsed = start.elapsed();
            if micros == 0 {
                assert_eq!(tier, expected_tier);
            } else {
                assert!(matches!(
                    tier,
                    BackoffTier::Tier0 | BackoffTier::Tier1 | BackoffTier::Tier2
                ));
                assert!(
                    elapsed < Duration::from_millis(200),
                    "wait {micros}us took {elapsed:?}"
                );
            }
        }

        let deadline = Instant::now() + Duration::from_millis(1);
        let tier = wait_until(deadline, WaitPkgCaps::none());
        assert!(Instant::now() >= deadline);
        assert_eq!(tier, BackoffTier::Tier2);

        let mut backoff = AdaptiveBackoff::new(WaitPkgCaps::none());
        let deadline = Instant::now() + Duration::from_micros(50);
        let _ = backoff.wait_until(deadline);
        assert!(backoff.steps() >= 1);
        assert!(Instant::now() >= deadline);
    }

    fn sample(power_w: f64, tj_c: f32) -> PptTelemetrySample {
        PptTelemetrySample {
            p_total_w: power_w,
            tj_c,
            sclk_mhz: Some(2400),
            max_sclk_mhz: Some(2900),
            fclk_mhz: Some(1900),
            max_fclk_mhz: Some(1900),
            mclk_mhz: Some(1600),
            max_mclk_mhz: Some(1600),
            source: "test".to_owned(),
        }
    }

    #[test]
    fn config_clamps_sample_interval_to_50_100_ms() {
        let default = PptGovernorConfig::default();
        assert_eq!(default.sample_interval_ms, 75);
        assert_eq!(default.clamped().sample_interval_ms, 75);

        let low = PptGovernorConfig {
            sample_interval_ms: 10,
            ..Default::default()
        };
        assert_eq!(low.clamped().sample_interval_ms, 50);

        let high = PptGovernorConfig {
            sample_interval_ms: 400,
            ..Default::default()
        };
        assert_eq!(high.clone().clamped().sample_interval_ms, 100);
        assert_eq!(
            PptGovernor::new(high).config().sample_interval(),
            Duration::from_millis(100)
        );
    }

    #[test]
    fn nominal_steady_state_keeps_full_budget_and_memory_knee() {
        let mut gov = PptGovernor::new(PptGovernorConfig::default());
        let s = sample(85.0, 70.0);
        for _ in 0..10 {
            let d = gov.update(&s, 0.075);
            assert!(!d.is_throttled());
            assert_eq!(d.cpu_boost_cap_ratio, 1.0);
            assert!(!d.npu_gate_active);
            assert_eq!(d.npu_power_profile, NpuPowerProfile::Balanced);
            assert!(d.preserve_mem_knee);
            assert_eq!(d.reason, "nominal");
            assert_eq!(d.pid_output, 0.0);
        }
        assert_eq!(s.mclk_mhz, s.max_mclk_mhz);
        assert_eq!(s.fclk_mhz, s.max_fclk_mhz);
    }

    #[test]
    fn power_step_throttles_cpu_boost_before_npu_gate() {
        let mut gov = PptGovernor::new(PptGovernorConfig::default());
        let s = sample(116.0, 75.0); // >= 0.95 * 120 W, below Tj threshold
        let first = gov.update(&s, 0.075);
        assert!(first.cpu_boost_cap_ratio < 1.0);
        assert!(first.cpu_boost_cap_ratio >= 0.55);
        assert!(!first.npu_gate_active);
        assert_eq!(first.npu_power_profile, NpuPowerProfile::Balanced);
        assert!(first.preserve_mem_knee);
        assert_eq!(first.reason, "power_cpu_boost_throttle");

        // CPU boost must keep ramping monotonically downward while excess persists.
        let mut prev = first.cpu_boost_cap_ratio;
        let mut gated_profile = first.npu_power_profile;
        for _ in 0..40 {
            let d = gov.update(&s, 0.075);
            assert!(d.cpu_boost_cap_ratio <= prev + 1.0e-12);
            assert!(d.cpu_boost_cap_ratio < 1.0);
            prev = d.cpu_boost_cap_ratio;
            if d.npu_gate_active {
                gated_profile = d.npu_power_profile;
            }
        }
        assert!(prev <= 0.55 + 1.0e-9);
        assert!(gov.state().npu_gate_active);
        assert_ne!(gated_profile, NpuPowerProfile::MaxPerf);
    }

    #[test]
    fn sustained_overload_hits_cpu_floor_then_gates_npu_to_eco() {
        let mut gov = PptGovernor::new(PptGovernorConfig::default());
        let s = sample(118.0, 84.0);
        let first = gov.update(&s, 0.075);
        assert!(first.cpu_boost_cap_ratio < 1.0);
        assert!(!first.npu_gate_active, "NPU must not gate before CPU boost");

        let mut saw_floor = false;
        let mut saw_gate = false;
        for _ in 0..20 {
            let d = gov.update(&s, 0.075);
            if d.cpu_boost_cap_ratio <= 0.55 + 1.0e-9 {
                saw_floor = true;
            }
            if d.npu_gate_active {
                saw_gate = true;
                assert!(d.reason.contains("npu_gate"));
            }
            assert!(d.preserve_mem_knee, "moderate overload preserves knee");
        }
        assert!(saw_floor);
        assert!(saw_gate);
        assert_eq!(
            gov.state().npu_power_profile,
            NpuPowerProfile::Eco,
            "sustained overload should step down to Eco"
        );
        assert_eq!(gov.state().cpu_boost_cap_ratio, 0.55);
    }

    #[test]
    fn extreme_overload_only_releases_memory_knee_after_cpu_and_npu() {
        let mut gov = PptGovernor::new(PptGovernorConfig::default());
        let extreme = sample(145.0, 96.0); // > 1.15 * 120 W and >= 95 C
        let first = gov.update(&extreme, 0.075);
        assert!(first.cpu_boost_cap_ratio < 1.0);
        assert!(!first.npu_gate_active);
        assert!(
            first.preserve_mem_knee,
            "knee is never released before CPU boost and NPU gating"
        );
        let mut released = false;
        for _ in 0..20 {
            let d = gov.update(&extreme, 0.075);
            if !d.preserve_mem_knee {
                assert!(d.cpu_boost_cap_ratio <= 0.55 + 1.0e-9);
                assert!(d.npu_gate_active);
                released = true;
            }
        }
        assert!(released);
    }

    #[test]
    fn thermal_spike_throttles_cpu_first_then_gates_npu() {
        let mut gov = PptGovernor::new(PptGovernorConfig::default());
        let s = sample(80.0, 89.0); // Tj >= 88 C, power well below PPT
        let first = gov.update(&s, 0.075);
        assert!(first.cpu_boost_cap_ratio < 1.0);
        assert!(!first.npu_gate_active);
        assert_eq!(first.reason, "thermal_cpu_boost_throttle");
        assert!(first.preserve_mem_knee);

        let mut gated = false;
        for _ in 0..8 {
            let d = gov.update(&s, 0.075);
            if d.npu_gate_active {
                gated = true;
                assert!(d.preserve_mem_knee);
                assert!(d.reason.contains("thermal"));
            }
        }
        assert!(gated);
        assert!(gov.state().npu_power_profile != NpuPowerProfile::MaxPerf);
    }

    #[test]
    fn cooldown_recovers_smoothly_without_oscillation() {
        let mut gov = PptGovernor::new(PptGovernorConfig::default());
        let overload = sample(118.0, 86.0);
        for _ in 0..30 {
            gov.update(&overload, 0.075);
        }
        assert!(gov.state().npu_gate_active);
        assert_eq!(gov.state().cpu_boost_cap_ratio, 0.55);

        let cool = sample(75.0, 68.0);
        let mut prev_cap = gov.state().cpu_boost_cap_ratio;
        let mut recovery_step_seen = false;
        for _ in 0..12 {
            let d = gov.update(&cool, 0.075);
            assert!(
                d.cpu_boost_cap_ratio + 1.0e-12 >= prev_cap,
                "recovery ramp must be monotonic up"
            );
            prev_cap = d.cpu_boost_cap_ratio;
            if d.reason == "recovery_ramp" || d.reason == "recovery_complete" {
                recovery_step_seen = true;
            }
            assert!(d.preserve_mem_knee);
        }
        assert!(recovery_step_seen);
        assert_eq!(gov.state().cpu_boost_cap_ratio, 1.0);
        assert!(!gov.state().npu_gate_active);
        assert_eq!(gov.state().npu_power_profile, NpuPowerProfile::Balanced);
        assert!(gov.state().integral <= 1.0e-9);

        // Continued nominal samples stay at full budget without re-throttling.
        for _ in 0..8 {
            let d = gov.update(&cool, 0.075);
            assert_eq!(d.cpu_boost_cap_ratio, 1.0);
            assert!(!d.npu_gate_active);
            assert_eq!(d.reason, "nominal");
        }
    }

    #[test]
    fn hysteresis_deadband_holds_state() {
        let mut gov = PptGovernor::new(PptGovernorConfig::default());
        let overload = sample(118.0, 80.0); // power excess only
        for _ in 0..5 {
            gov.update(&overload, 0.075);
        }
        let held_cap = gov.state().cpu_boost_cap_ratio;
        let held_profile = gov.state().npu_power_profile;
        let held_gate = gov.state().npu_gate_active;

        // 0.88*120 = 105.6, 0.95*120 = 114; 108 W and 79 C is inside the deadband.
        let deadband = sample(108.0, 79.0);
        for _ in 0..5 {
            let d = gov.update(&deadband, 0.075);
            assert_eq!(d.reason, "hysteresis_hold");
            assert!(!d.is_throttled() || held_gate);
            assert!((d.cpu_boost_cap_ratio - held_cap).abs() < 1.0e-9);
            assert_eq!(d.npu_power_profile, held_profile);
            assert_eq!(d.npu_gate_active, held_gate);
        }
    }

    #[test]
    fn pid_integral_anti_windup_clamps_and_unwinds() {
        let cfg = PptGovernorConfig::default();
        let limit = cfg.pid_integral_limit;
        let mut gov = PptGovernor::new(cfg.clone());
        let extreme = sample(500.0, 115.0);
        for _ in 0..200 {
            let d = gov.update(&extreme, 0.075);
            assert!(d.pid_output <= 1.0 + 1.0e-12);
            assert!(d.cpu_boost_cap_ratio >= cfg.min_cpu_boost_ratio - 1.0e-12);
            assert!(gov.state().integral <= limit + 1.0e-12);
            assert!(gov.state().integral >= 0.0);
        }

        let cool = sample(60.0, 55.0);
        for _ in 0..40 {
            gov.update(&cool, 0.075);
        }
        assert!(gov.state().integral <= 1.0e-9);
        assert_eq!(gov.state().cpu_boost_cap_ratio, 1.0);
        assert!(!gov.state().npu_gate_active);
    }

    #[test]
    fn linux_sysfs_reader_parses_hwmon_and_dpm_clock_tables() {
        let tmp = tempfile::tempdir().unwrap();
        let hwmon = tmp.path().join("hwmon0");
        let gpu = tmp.path().join("gpu");
        std::fs::create_dir_all(&hwmon).unwrap();
        std::fs::create_dir_all(&gpu).unwrap();
        std::fs::write(hwmon.join("power1_average"), "85000000\n").unwrap();
        std::fs::write(hwmon.join("temp2_input"), "70000\n").unwrap();
        std::fs::write(
            gpu.join("pp_dpm_sclk"),
            "0: 800Mhz *\n1: 2200Mhz\n2: 2900Mhz\n",
        )
        .unwrap();
        std::fs::write(gpu.join("pp_dpm_fclk"), "0: 1200Mhz\n1: 1900Mhz *\n").unwrap();
        std::fs::write(gpu.join("pp_dpm_mclk"), "0: 800Mhz\n1: 1600Mhz *\n").unwrap();

        let reader = LinuxSysfsAmdReader::new(&hwmon, &gpu);
        let s = reader.sample().expect("sysfs sample");
        assert!((s.p_total_w - 85.0).abs() < 1.0e-6);
        assert!((s.tj_c - 70.0).abs() < 1.0e-4);
        assert_eq!(s.sclk_mhz, Some(800));
        assert_eq!(s.max_sclk_mhz, Some(2900));
        assert_eq!(s.fclk_mhz, Some(1900));
        assert_eq!(s.max_fclk_mhz, Some(1900));
        assert_eq!(s.mclk_mhz, Some(1600));
        assert_eq!(s.max_mclk_mhz, Some(1600));
        assert_eq!(s.source, "linux_sysfs_amd");

        // Dead-band metrics ~0.97 PPT should produce a throttled decision through the reader.
        let mut gov = PptGovernor::new(PptGovernorConfig::default());
        std::fs::write(hwmon.join("power1_average"), "118000000\n").unwrap();
        std::fs::write(hwmon.join("temp2_input"), "84000\n").unwrap();
        let d = gov.step(&reader).expect("governor step");
        assert!(d.cpu_boost_cap_ratio < 1.0);
    }

    #[test]
    fn linux_sysfs_reader_reads_freq1_input_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let hwmon = tmp.path();
        let gpu = tmp.path().join("missing-gpu");
        std::fs::write(hwmon.join("power1_input"), "92000000\n").unwrap();
        std::fs::write(hwmon.join("temp1_input"), "65000\n").unwrap();
        std::fs::write(hwmon.join("freq1_input"), "2400000000\n").unwrap();
        let reader = LinuxSysfsAmdReader::new(hwmon, &gpu);
        let s = reader.sample().unwrap();
        assert!((s.p_total_w - 92.0).abs() < 1.0e-6);
        assert!((s.tj_c - 65.0).abs() < 1.0e-4);
        assert_eq!(s.sclk_mhz, Some(2400));
        assert_eq!(s.max_sclk_mhz, Some(2400));
        assert_eq!(s.mclk_mhz, None);
    }

    #[test]
    fn amd_smi_text_snippet_parses_power_temp_and_clocks() {
        let snippet = r#"
GPU: 0
    Power:
        Socket Power: 118.5 W
        Average Socket Power: 110.0 W
        Power Limit: 120 W
    Temperature:
        Junction: 89.5 C
    Clock:
        SCLK: 2400 MHz
        FCLK: 1900 MHz
        MCLK: 1600 MHz
"#;
        let s = parse_amd_smi_metrics(snippet).expect("amd-smi text");
        assert!((s.p_total_w - 118.5).abs() < 1.0e-6);
        assert!((s.tj_c - 89.5).abs() < 1.0e-3);
        assert_eq!(s.sclk_mhz, Some(2400));
        assert_eq!(s.fclk_mhz, Some(1900));
        assert_eq!(s.mclk_mhz, Some(1600));
        assert_eq!(s.source, "amd_smi");
    }

    #[test]
    fn amd_smi_json_snippet_parses_nested_value_units() {
        let snippet = r##"{
            "gpu_data": [{
                "gpu": 0,
                "power": {
                    "socket_power": {"value": 117.25, "unit": "W"},
                    "power_limit": {"value": 120.0, "unit": "W"}
                },
                "temperature": {
                    "junction": {"value": 88.0, "unit": "C"}
                },
                "clock": {
                    "sclk": {"value": 2400, "unit": "MHz"},
                    "fclk": {"value": 1900, "unit": "MHz"},
                    "mclk": {"value": 1600, "unit": "MHz"}
                }
            }]
        }"##;
        let s = parse_amd_smi_metrics(snippet).expect("amd-smi json");
        assert!((s.p_total_w - 117.25).abs() < 1.0e-6);
        assert!((s.tj_c - 88.0).abs() < 1.0e-3);
        assert_eq!(s.sclk_mhz, Some(2400));
        assert_eq!(s.fclk_mhz, Some(1900));
        assert_eq!(s.mclk_mhz, Some(1600));
        assert_eq!(parse_amd_smi_metrics(""), None);
        assert_eq!(parse_amd_smi_metrics("GPU: 0\n"), None);
    }
}
