use std::fs;
use std::process::Command;

use super::artifacts::extract_subset;
use super::fix::record_auto_dep_attempt;
use super::*;

#[test]
fn check_npu_dependencies_never_panics_and_roundtrips_json() {
    let report = check_npu_dependencies();
    assert!(!report.os.is_empty());
    assert!(!report.arch.is_empty());
    assert!(!report.checks.is_empty());

    let json = serde_json::to_string(&report).expect("serialize DependencyReport");
    let parsed: DependencyReport =
        serde_json::from_str(&json).expect("deserialize DependencyReport");
    assert_eq!(parsed, report);
}

#[test]
fn dep_status_labels_are_stable() {
    assert_eq!(DepStatus::Ok.as_str(), "ok");
    assert_eq!(DepStatus::Warn.as_str(), "warn");
    assert_eq!(DepStatus::Missing.as_str(), "missing");
}

#[test]
fn managed_runtime_root_and_search_order_honor_env_override() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let prev = std::env::var_os("DUBU_NPU_RUNTIME_DIR");
    // SAFETY: isolated unit test restoring previous env value before returning.
    unsafe { std::env::set_var("DUBU_NPU_RUNTIME_DIR", tmp.path()) };
    let root = managed_npu_runtime_root();
    let dirs = npu_runtime_search_dirs(NpuVendor::IntelNpu);
    match prev {
        Some(v) => unsafe { std::env::set_var("DUBU_NPU_RUNTIME_DIR", v) },
        None => unsafe { std::env::remove_var("DUBU_NPU_RUNTIME_DIR") },
    }
    assert_eq!(root, tmp.path());
    assert_eq!(dirs[0], tmp.path().join("intel"));
    assert_eq!(dirs[1], tmp.path());
}

#[test]
fn validate_archive_member_path_rejects_traversal_and_absolute() {
    assert!(validate_archive_member_path("openvino/libs/openvino_c.dll").is_ok());
    assert!(validate_archive_member_path("../evil.dll").is_err());
    assert!(validate_archive_member_path("a/../../evil.so").is_err());
    assert!(validate_archive_member_path("/etc/passwd").is_err());
    assert!(validate_archive_member_path("foo\\bar.dll").is_err());
    assert!(validate_archive_member_path("").is_err());
}

#[test]
fn verify_sha256_file_accepts_match_and_rejects_mismatch() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let p = tmp.path().join("sample.bin");
    fs::write(&p, b"dubu-npu-verify").expect("write sample");
    let digest = sha256_file_hex(&p).expect("sha256");
    assert!(verify_sha256_file(&p, &digest).is_ok());
    assert!(verify_sha256_file(&p, &"0".repeat(64)).is_err());
}

#[test]
fn pinned_artifacts_have_valid_sha256_and_plan_roundtrips_json() {
    let arts = pinned_npu_artifacts();
    assert!(arts.len() >= 4);
    for art in arts {
        assert_eq!(art.sha256.len(), 64);
        assert!(art.sha256.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(art.url.starts_with("https://"));
        assert!(!art.extract_members.is_empty());
    }
    let plan = plan_npu_fixes(&NpuFixOptions {
        dry_run: true,
        ..Default::default()
    });
    assert!(plan.dry_run);
    let json = serde_json::to_string(&plan).expect("serialize NpuFixReport");
    let roundtrip: NpuFixReport = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(roundtrip, plan);
}

#[cfg(target_os = "linux")]
#[test]
fn memlock_limit_query_succeeds() {
    assert!(current_memlock_limit_bytes().is_some());
}

#[cfg(unix)]
#[test]
fn extract_subset_handles_tar_gz_and_rejects_missing_member() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let src = tmp.path().join("src");
    fs::create_dir_all(src.join("nested")).expect("mkdir");
    fs::write(src.join("nested/audio_gemm.xclbin"), b"fake-xclbin").expect("write");
    let tgz = tmp.path().join("test.tar.gz");
    let ok = Command::new("tar")
        .arg("-czf")
        .arg(&tgz)
        .arg("-C")
        .arg(&src)
        .arg("nested/audio_gemm.xclbin")
        .status()
        .expect("tar -czf");
    assert!(ok.success());

    let dst = tmp.path().join("dst");
    fs::create_dir_all(&dst).expect("mkdir dst");
    let n =
        extract_subset(&tgz, "tar.gz", &dst, &["nested/audio_gemm.xclbin"], true).expect("extract");
    assert_eq!(n, 1);
    assert_eq!(
        fs::read(dst.join("audio_gemm.xclbin")).expect("read extracted"),
        b"fake-xclbin"
    );
    assert!(extract_subset(&tgz, "tar.gz", &dst, &["nonexistent.bin"], true).is_err());
}

#[test]
fn detect_missing_npu_vendors_only_targets_present_hardware_without_marker() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let report_amd = DependencyReport {
        os: "linux".to_owned(),
        arch: "x86_64".to_owned(),
        ready: false,
        detected_npus: 0,
        checks: vec![DepCheck {
            vendor: "amd".to_owned(),
            name: "AMD XDNA 2".to_owned(),
            status: DepStatus::Warn,
            detail: "xclbin missing".to_owned(),
            hint: None,
        }],
    };
    let missing = detect_missing_npu_vendors_from("linux", "x86_64", &[], &report_amd, tmp.path());
    assert_eq!(missing, vec![NpuVendor::AmdXdna]);

    // Once the marker file exists, the vendor is no longer reported as missing.
    let amd_dir = tmp.path().join("amd");
    fs::create_dir_all(&amd_dir).expect("mkdir amd");
    fs::write(amd_dir.join("audio_gemm.xclbin"), b"ok").expect("write marker");
    assert!(
        detect_missing_npu_vendors_from("linux", "x86_64", &[], &report_amd, tmp.path()).is_empty()
    );
}

#[test]
fn auto_deps_state_persists_and_honors_failure_cooldown() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let mut state = AutoDepsState::default();
    record_auto_dep_attempt(
        &mut state,
        AutoDepAttempt {
            artifact: "openvino-2026.5.1-win-x64".to_owned(),
            vendor: "intel".to_owned(),
            sha256: "deadbeef".to_owned(),
            status: "failed".to_owned(),
            attempted_at_unix: 1000,
            detail: "offline".to_owned(),
        },
    );
    save_auto_deps_state(tmp.path(), &state).expect("save state");
    let loaded = load_auto_deps_state(tmp.path()).expect("load state");
    assert!(is_in_failure_cooldown(
        &loaded,
        "openvino-2026.5.1-win-x64",
        1000 + 60
    ));
    assert!(!is_in_failure_cooldown(
        &loaded,
        "openvino-2026.5.1-win-x64",
        1000 + AUTO_DEP_FAILURE_COOLDOWN_SECS + 1
    ));
    clear_failure_cooldown(tmp.path());
    let cleared = load_auto_deps_state(tmp.path()).expect("load cleared");
    assert!(cleared.attempts.is_empty());
}

#[test]
fn auto_deps_allowed_is_false_under_unit_tests_and_memlock_runs() {
    assert!(!auto_deps_allowed());
    let _ = ensure_memlock_limit();
    let report = check_stack_dependencies(true);
    let json = serde_json::to_string(&report).expect("serialize StackDependencyReport");
    let parsed: StackDependencyReport = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(parsed, report);
    assert_eq!(parsed.media_checks.len(), 1);
}
