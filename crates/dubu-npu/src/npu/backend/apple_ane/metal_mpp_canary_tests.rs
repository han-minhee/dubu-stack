use super::*;

fn small_config() -> MetalMppCanaryConfig {
    MetalMppCanaryConfig {
        matrix_size: 16,
        max_abs_tol: 1.0e-2,
        seed: 7,
    }
}

#[test]
fn default_config_is_1024_with_tolerance() {
    let cfg = MetalMppCanaryConfig::default();
    assert_eq!(cfg.matrix_size, 1024);
    assert!(cfg.max_abs_tol > 0.0);
    assert_eq!(METAL_MPP_CANARY_MATRIX, 1024);
}

#[test]
fn canary_pass_matches_reference_within_tolerance() {
    let cfg = small_config();
    let (a, b) = metal_mpp_canary_synthetic_inputs(&cfg);
    let expected = reference_metal_mpp_gemm(&a, &b, cfg.matrix_size);
    let result = verify_metal4_mpp_canary_output(&cfg, &expected, &expected);
    assert_eq!(result.status, MetalMppCanaryStatus::Pass);
    assert!(result.is_pass());
    assert_eq!(result.issue, None);
    assert!(result.warning.is_none());
    assert!(result.max_abs_err <= cfg.max_abs_tol);
}

#[test]
fn canary_runner_pass_path() {
    let cfg = small_config();
    let result = run_metal4_mpp_canary_with_runner(&cfg, true, |a, b, n| {
        Ok(reference_metal_mpp_gemm(a, b, n))
    });
    assert_eq!(result.status, MetalMppCanaryStatus::Pass);
    assert!(result.warning.is_none());
}

#[test]
fn canary_numerical_mismatch_warns_and_falls_back() {
    let cfg = small_config();
    let (a, b) = metal_mpp_canary_synthetic_inputs(&cfg);
    let expected = reference_metal_mpp_gemm(&a, &b, cfg.matrix_size);
    let mut actual = expected.clone();
    actual[0] += 1.0;
    let result = verify_metal4_mpp_canary_output(&cfg, &expected, &actual);
    assert_eq!(result.status, MetalMppCanaryStatus::FallbackWarn);
    assert!(!result.is_pass());
    assert_eq!(result.issue, Some(MetalMppCanaryIssue::NumericalMismatch));
    assert!(result.max_abs_err > cfg.max_abs_tol);
    let warning = result.warning.as_deref().expect("explicit warning");
    assert!(warning.contains("FallbackWarn"));
    assert!(warning.contains("NumericalMismatch"));
    assert!(warning.contains("fallback"));
    assert!(result.reason.contains("NumericalMismatch"));
}

#[test]
fn canary_non_finite_rejects_nan_and_inf() {
    let cfg = small_config();
    let (a, b) = metal_mpp_canary_synthetic_inputs(&cfg);
    let expected = reference_metal_mpp_gemm(&a, &b, cfg.matrix_size);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut actual = expected.clone();
        actual[3] = bad;
        let result = verify_metal4_mpp_canary_output(&cfg, &expected, &actual);
        assert_eq!(result.status, MetalMppCanaryStatus::FallbackWarn);
        assert_eq!(result.issue, Some(MetalMppCanaryIssue::NonFinite));
        let warning = result.warning.as_deref().expect("explicit warning");
        assert!(warning.contains("FallbackWarn"));
        assert!(warning.contains("NonFinite"));
    }
}

#[test]
fn canary_unsupported_platform_warns_without_silent_fallback() {
    let cfg = small_config();
    let result = run_metal4_mpp_startup_canary_for_platform(&cfg, false);
    assert_eq!(result.status, MetalMppCanaryStatus::FallbackWarn);
    assert_eq!(result.issue, Some(MetalMppCanaryIssue::UnsupportedPlatform));
    let warning = result.warning.as_deref().expect("explicit warning");
    assert!(warning.contains("FallbackWarn"));
    assert!(warning.contains("UnsupportedPlatform"));
    assert!(warning.contains("macOS aarch64"));
    assert!(result.reason.contains("UnsupportedPlatform"));

    let called = std::cell::Cell::new(false);
    let runner_result = run_metal4_mpp_canary_with_runner(&cfg, false, |_, _, _| {
        called.set(true);
        Ok(Vec::new())
    });
    assert!(!called.get());
    assert_eq!(
        runner_result.issue,
        Some(MetalMppCanaryIssue::UnsupportedPlatform)
    );
}

#[test]
fn canary_shape_mismatch_and_backend_error_warn() {
    let cfg = small_config();
    let short = vec![0.0f32; 3];
    let result = verify_metal4_mpp_canary_output(&cfg, &short, &short);
    assert_eq!(result.status, MetalMppCanaryStatus::FallbackWarn);
    assert_eq!(result.issue, Some(MetalMppCanaryIssue::ShapeMismatch));
    assert!(result.warning.is_some());

    let err_result = run_metal4_mpp_canary_with_runner(&cfg, true, |_, _, _| {
        Err("mpp command buffer failed".to_owned())
    });
    assert_eq!(err_result.status, MetalMppCanaryStatus::FallbackWarn);
    assert_eq!(err_result.issue, Some(MetalMppCanaryIssue::BackendError));
    assert!(
        err_result
            .warning
            .as_deref()
            .is_some_and(|w| w.contains("BackendError"))
    );
}
