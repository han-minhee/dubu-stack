/// Square matrix dimension for the Metal 4 MPP startup GEMM attestation canary.
pub const METAL_MPP_CANARY_MATRIX: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetalMppCanaryConfig {
    /// Square matrix dimension (`1024` by default).
    pub matrix_size: usize,
    /// Maximum permitted absolute error against the deterministic CPU reference.
    pub max_abs_tol: f32,
    /// Deterministic input seed.
    pub seed: u64,
}

impl Default for MetalMppCanaryConfig {
    fn default() -> Self {
        Self {
            matrix_size: METAL_MPP_CANARY_MATRIX,
            max_abs_tol: 1.0e-2,
            seed: 0x4d45_5441_4c34_4d50,
        }
    }
}

/// Structured canary status (`Pass` or explicit `FallbackWarn`, never silent).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalMppCanaryStatus {
    /// Metal 4 MPP output matched the reference within tolerance.
    Pass,
    /// Metal 4 MPP is unavailable/unsupported or failed attestation; caller must fall back
    /// explicitly to the standard Metal path and emit telemetry.
    FallbackWarn,
}

/// Failure class that forced a [`MetalMppCanaryStatus::FallbackWarn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalMppCanaryIssue {
    /// Output was finite but exceeded `max_abs_tol`.
    NumericalMismatch,
    /// Output or reference contained NaN/Inf.
    NonFinite,
    /// OS/architecture cannot host Metal 4 MPP (requires macOS aarch64).
    UnsupportedPlatform,
    /// Supported platform, but the Metal 4 MPP runtime bridge/path is unavailable.
    BackendUnavailable,
    /// Output length did not match `matrix_size * matrix_size`.
    ShapeMismatch,
    /// Runner returned an execution error.
    BackendError,
}

impl MetalMppCanaryIssue {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NumericalMismatch => "NumericalMismatch",
            Self::NonFinite => "NonFinite",
            Self::UnsupportedPlatform => "UnsupportedPlatform",
            Self::BackendUnavailable => "BackendUnavailable",
            Self::ShapeMismatch => "ShapeMismatch",
            Self::BackendError => "BackendError",
        }
    }
}

/// Result of the Metal 4 MPP startup attestation canary.
#[derive(Debug, Clone, PartialEq)]
pub struct MetalMppCanaryResult {
    pub status: MetalMppCanaryStatus,
    pub issue: Option<MetalMppCanaryIssue>,
    pub matrix_size: usize,
    pub max_abs_err: f32,
    pub reason: String,
    /// Structured explicit warning text whenever `status == FallbackWarn`.
    pub warning: Option<String>,
}

impl MetalMppCanaryResult {
    #[inline]
    pub fn is_pass(&self) -> bool {
        self.status == MetalMppCanaryStatus::Pass
    }

    /// Emit the mandatory telemetry warning for any fallback result.
    pub fn emit_warning(&self) {
        if let Some(warning) = &self.warning {
            eprintln!("[dubu-npu][WARN] {warning}");
        }
    }
}

fn canary_fallback_result(
    config: &MetalMppCanaryConfig,
    issue: MetalMppCanaryIssue,
    max_abs_err: f32,
    detail: impl AsRef<str>,
) -> MetalMppCanaryResult {
    let status = MetalMppCanaryStatus::FallbackWarn;
    let reason = format!("{}: {}", issue.as_str(), detail.as_ref());
    let warning = format!(
        "metal4-mpp-canary status={} issue={} matrix={}x{} max_abs_err={:.6e} tol={:.6e} reason={} action=fallback_to_standard_metal_path",
        status.as_str(),
        issue.as_str(),
        config.matrix_size,
        config.matrix_size,
        max_abs_err,
        config.max_abs_tol,
        reason
    );
    let result = MetalMppCanaryResult {
        status,
        issue: Some(issue),
        matrix_size: config.matrix_size,
        max_abs_err,
        reason,
        warning: Some(warning),
    };
    result.emit_warning();
    result
}

impl MetalMppCanaryStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "Pass",
            Self::FallbackWarn => "FallbackWarn",
        }
    }
}

/// Validate a Metal 4 MPP canary output against a deterministic reference output.
///
/// Rejects NaN/Inf, shape mismatches, and errors beyond `config.max_abs_tol`. Every failure
/// produces [`MetalMppCanaryStatus::FallbackWarn`] with an explicit warning emitted via
/// `eprintln!` and stored in [`MetalMppCanaryResult::warning`].
pub fn verify_metal4_mpp_canary_output(
    config: &MetalMppCanaryConfig,
    expected: &[f32],
    actual: &[f32],
) -> MetalMppCanaryResult {
    let n = config.matrix_size;
    let expected_len = n.saturating_mul(n);
    if n == 0 || expected.len() != expected_len || actual.len() != expected_len {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::ShapeMismatch,
            0.0,
            format!(
                "expected {expected_len} elements for {n}x{n}, got expected={} actual={}",
                expected.len(),
                actual.len()
            ),
        );
    }
    let mut max_abs_err = 0.0f32;
    for (idx, (&ref_val, &out_val)) in expected.iter().zip(actual.iter()).enumerate() {
        if !ref_val.is_finite() || !out_val.is_finite() {
            return canary_fallback_result(
                config,
                MetalMppCanaryIssue::NonFinite,
                f32::INFINITY,
                format!("non-finite value at element {idx}: reference={ref_val} actual={out_val}"),
            );
        }
        let err = (out_val - ref_val).abs();
        if !err.is_finite() {
            return canary_fallback_result(
                config,
                MetalMppCanaryIssue::NonFinite,
                f32::INFINITY,
                format!("non-finite absolute error at element {idx}"),
            );
        }
        max_abs_err = max_abs_err.max(err);
    }
    if !config.max_abs_tol.is_finite() || config.max_abs_tol < 0.0 {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::NumericalMismatch,
            max_abs_err,
            format!(
                "invalid non-finite or negative tolerance {:.6e}",
                config.max_abs_tol
            ),
        );
    }
    if !max_abs_err.is_finite() || max_abs_err > config.max_abs_tol {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::NumericalMismatch,
            max_abs_err,
            format!(
                "max_abs_err {max_abs_err:.6e} exceeds tolerance {:.6e}",
                config.max_abs_tol
            ),
        );
    }
    MetalMppCanaryResult {
        status: MetalMppCanaryStatus::Pass,
        issue: None,
        matrix_size: n,
        max_abs_err,
        reason: format!(
            "Pass: max_abs_err {max_abs_err:.6e} <= tol {:.6e} for {n}x{n}",
            config.max_abs_tol
        ),
        warning: None,
    }
}

/// Deterministic small-integer synthetic inputs for the Metal 4 MPP startup canary.
pub fn metal_mpp_canary_synthetic_inputs(config: &MetalMppCanaryConfig) -> (Vec<f32>, Vec<f32>) {
    let n = config.matrix_size;
    let len = n.saturating_mul(n);
    let synth = |idx: usize, salt: u64| -> f32 {
        let mut x =
            (idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ config.seed.wrapping_add(salt);
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        ((x % 7) as i32 - 3) as f32
    };
    let a = (0..len).map(|i| synth(i, 0x1111_2222_3333_4444)).collect();
    let b = (0..len).map(|i| synth(i, 0xaaaa_bbbb_cccc_dddd)).collect();
    (a, b)
}

/// Deterministic row-major CPU reference GEMM `C = A * B` (`n x n`).
pub fn reference_metal_mpp_gemm(a: &[f32], b: &[f32], n: usize) -> Vec<f32> {
    let len = n.saturating_mul(n);
    let mut out = vec![0.0f32; len];
    if a.len() < len || b.len() < len {
        return out;
    }
    for row in 0..n {
        let a_row = &a[row * n..(row + 1) * n];
        let out_row = &mut out[row * n..(row + 1) * n];
        for (k, &aik) in a_row.iter().enumerate() {
            let b_row = &b[k * n..(k + 1) * n];
            for (dst, &bkj) in out_row.iter_mut().zip(b_row.iter()) {
                *dst += aik * bkj;
            }
        }
    }
    out
}

/// Run the startup canary for an explicit platform-support flag.
///
/// When the platform is unsupported or no Metal 4 MPP runtime runner is linked, this returns
/// [`MetalMppCanaryStatus::FallbackWarn`] and always emits an explicit telemetry warning.
pub fn run_metal4_mpp_startup_canary_for_platform(
    config: &MetalMppCanaryConfig,
    platform_supported: bool,
) -> MetalMppCanaryResult {
    if !platform_supported {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::UnsupportedPlatform,
            0.0,
            format!(
                "Metal 4 MPP requires macOS aarch64; current platform os={} arch={}",
                std::env::consts::OS,
                std::env::consts::ARCH
            ),
        );
    }
    canary_fallback_result(
        config,
        MetalMppCanaryIssue::BackendUnavailable,
        0.0,
        "Metal 4 MPP runtime bridge is unavailable in this build; standard Metal cmma8 path retained",
    )
}

/// Run the Metal 4 MPP startup attestation canary scaffold on the current host.
///
/// Unsupported platforms and builds without a linked native Metal 4 MPP runtime bridge return
/// `FallbackWarn` with an explicit warning (never silent fallback).
pub fn run_metal4_mpp_startup_canary(config: &MetalMppCanaryConfig) -> MetalMppCanaryResult {
    let platform_supported = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    run_metal4_mpp_startup_canary_for_platform(config, platform_supported)
}

/// Execute the `1024x1024` synthetic GEMM canary through `runner` and validate its output.
///
/// `runner` receives `(a, b, matrix_size)` and must return the row-major MPP GEMM output.
/// Unsupported platforms or runner errors produce explicit `FallbackWarn` results.
pub fn run_metal4_mpp_canary_with_runner<F>(
    config: &MetalMppCanaryConfig,
    platform_supported: bool,
    runner: F,
) -> MetalMppCanaryResult
where
    F: FnOnce(&[f32], &[f32], usize) -> Result<Vec<f32>, String>,
{
    if !platform_supported {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::UnsupportedPlatform,
            0.0,
            format!(
                "Metal 4 MPP requires macOS aarch64; current platform os={} arch={}",
                std::env::consts::OS,
                std::env::consts::ARCH
            ),
        );
    }
    if config.matrix_size == 0 {
        return canary_fallback_result(
            config,
            MetalMppCanaryIssue::ShapeMismatch,
            0.0,
            "matrix_size must be greater than zero",
        );
    }
    let (a, b) = metal_mpp_canary_synthetic_inputs(config);
    let expected = reference_metal_mpp_gemm(&a, &b, config.matrix_size);
    match runner(&a, &b, config.matrix_size) {
        Ok(actual) => verify_metal4_mpp_canary_output(config, &expected, &actual),
        Err(detail) => canary_fallback_result(
            config,
            MetalMppCanaryIssue::BackendError,
            0.0,
            format!("Metal 4 MPP runner error: {detail}"),
        ),
    }
}
