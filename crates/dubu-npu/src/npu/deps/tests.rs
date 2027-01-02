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

#[test]
fn pinned_stack_artifacts_cover_npu_dxc_and_rdma_with_valid_digests() {
    let arts = pinned_stack_artifacts();
    assert_eq!(arts.len(), 8);
    for art in &arts {
        validate_manifest_artifact(art).expect("builtin artifact must validate");
    }
    let dxc_x64 = arts
        .iter()
        .find(|a| a.name == "dxc-1.10.2611-win-x64")
        .expect("dxc x64");
    assert_eq!(dxc_x64.kind, DependencyKind::Dxc);
    assert_eq!(
        dxc_x64.sha256,
        "c3a3a2ae487b80907671eb2b141749a875fe316f50de228d1bf20eb96374f113"
    );
    let rdma_x64 = arts
        .iter()
        .find(|a| a.name == "windows-usb4-rdma-0.1.1-win-x64")
        .expect("rdma x64");
    assert_eq!(rdma_x64.kind, DependencyKind::Rdma);
    assert_eq!(
        rdma_x64.sha256,
        "894d295c458fa207d0685ef25f4ad5c94c4bc2a4695e29661153628b03610aa5"
    );
    let rdma_arm = arts
        .iter()
        .find(|a| a.name == "windows-usb4-rdma-0.1.1-win-arm64")
        .expect("rdma arm64");
    assert_eq!(
        rdma_arm.sha256,
        "d1bbd10d2deb64af9cf9027e9a549f3f6f1883a24ba2ee66a9f4ad27b84c3643"
    );
}

#[test]
fn manifest_validation_accepts_valid_and_rejects_bad_sha_and_traversal() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let valid_path = tmp.path().join("valid.json");
    let valid_manifest = StackDepsManifest {
        artifacts: vec![StackRuntimeArtifact {
            name: "future-accel-1.0-linux-x64".to_owned(),
            kind: DependencyKind::Npu,
            subdir: "future".to_owned(),
            vendor: NpuVendor::None,
            os: "linux".to_owned(),
            arch: "x86_64".to_owned(),
            archive_kind: "tar.gz".to_owned(),
            url: "https://example.invalid/future-accel.tar.gz".to_owned(),
            sha256: "a".repeat(64),
            min_bytes: 1024,
            license: "Apache-2.0".to_owned(),
            extract_members: vec!["lib/libfuture.so".to_owned()],
            flatten: true,
            marker_file: "libfuture.so".to_owned(),
        }],
    };
    fs::write(
        &valid_path,
        serde_json::to_string_pretty(&valid_manifest).expect("serialize manifest"),
    )
    .expect("write manifest");
    let loaded = load_stack_artifacts(Some(&valid_path)).expect("load valid manifest");
    assert!(
        loaded
            .iter()
            .any(|a| a.name == "future-accel-1.0-linux-x64")
    );

    let mut bad = valid_manifest.artifacts[0].clone();
    bad.sha256 = "short".to_owned();
    assert!(validate_manifest_artifact(&bad).is_err());

    let mut trav = valid_manifest.artifacts[0].clone();
    trav.extract_members = vec!["../escape.so".to_owned()];
    assert!(validate_manifest_artifact(&trav).is_err());

    let mut bad_subdir = valid_manifest.artifacts[0].clone();
    bad_subdir.subdir = "../escape".to_owned();
    assert!(validate_manifest_artifact(&bad_subdir).is_err());

    assert_eq!(
        normalize_zip_entry_path(r"bin\x64\dxcompiler.dll"),
        "bin/x64/dxcompiler.dll"
    );
    assert!(validate_archive_member_path("C:/Windows/System32/evil.dll").is_err());
    assert!(validate_archive_member_path("bin/x64/dxcompiler.dll").is_ok());
}

#[test]
fn dependency_kind_filter_and_ttm_gtt_mismatch_helper() {
    assert_eq!(DependencyKind::parse_filter("all").unwrap(), None);
    assert_eq!(
        DependencyKind::parse_filter("dxc").unwrap(),
        Some(DependencyKind::Dxc)
    );
    assert_eq!(
        DependencyKind::parse_filter("rdma").unwrap(),
        Some(DependencyKind::Rdma)
    );
    assert_eq!(
        DependencyKind::parse_filter("npu").unwrap(),
        Some(DependencyKind::Npu)
    );
    assert!(DependencyKind::parse_filter("bogus").is_err());

    // 28,835,840 pages (112,640 MiB) vs 61.34 GiB active GTT window.
    let warn = evaluate_ttm_gtt_mismatch(28_835_840, 65_863_245_824).expect("should warn");
    assert!(warn.contains("amdgpu.gttsize=112640"));
    assert!(warn.contains("ttm.pages_limit=28835840"));
    assert!(evaluate_ttm_gtt_mismatch(16_777_216, 68_719_476_736).is_none());
}

#[test]
fn managed_runtime_env_activation_never_overrides_explicit_vars() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dxc = tmp.path().join("dxc");
    let rdma = tmp.path().join("rdma");
    fs::create_dir_all(&dxc).expect("mkdir dxc");
    fs::create_dir_all(&rdma).expect("mkdir rdma");
    fs::write(dxc.join("dxcompiler.dll"), b"dll").expect("write dxc");
    fs::write(dxc.join("dxil.dll"), b"dll").expect("write dxil");
    fs::write(rdma.join("ndprov.dll"), b"dll").expect("write ndprov");

    let (path_update, kvs) =
        super::stack::compute_managed_runtime_env_updates(tmp.path(), None, false, false);
    assert!(path_update.is_some());
    assert!(
        kvs.iter()
            .any(|(k, v)| *k == "WGPU_DX12_COMPILER" && v == "dxc")
    );
    assert!(kvs.iter().any(|(k, _)| *k == "DUBU_NDPROV_PATH"));

    let (_, kvs_override) =
        super::stack::compute_managed_runtime_env_updates(tmp.path(), None, true, true);
    assert!(kvs_override.is_empty());
}

#[test]
fn plan_verify_and_clean_stack_deps_respect_dry_run_and_filters() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let prev = std::env::var_os("DUBU_NPU_RUNTIME_DIR");
    // SAFETY: isolated unit test restoring previous env value before returning.
    unsafe { std::env::set_var("DUBU_NPU_RUNTIME_DIR", tmp.path()) };

    let plan_all = plan_stack_deps(&StackDepsOptions {
        dry_run: true,
        ..Default::default()
    })
    .expect("plan all");
    assert!(plan_all.dry_run);
    let plan_dxc = plan_stack_deps(&StackDepsOptions {
        filter: Some(DependencyKind::Dxc),
        dry_run: true,
        ..Default::default()
    })
    .expect("plan dxc");
    assert!(
        plan_dxc
            .actions
            .iter()
            .all(|a| a.kind == DependencyKind::Dxc)
    );

    let verify = verify_stack_deps(None).expect("verify");
    assert_eq!(verify.runtime_root, tmp.path());

    let part_file = tmp.path().join("amd").join("stale.part");
    fs::create_dir_all(part_file.parent().unwrap()).expect("mkdir amd");
    fs::write(&part_file, b"partial-bytes").expect("write part");
    let dry_clean = clean_stack_deps(true).expect("dry clean");
    assert_eq!(dry_clean.removed.len(), 1);
    assert_eq!(dry_clean.reclaimed_bytes, 13);
    assert!(part_file.is_file());

    let real_clean = clean_stack_deps(false).expect("real clean");
    assert_eq!(real_clean.removed.len(), 1);
    assert!(!part_file.exists());

    match prev {
        Some(v) => unsafe { std::env::set_var("DUBU_NPU_RUNTIME_DIR", v) },
        None => unsafe { std::env::remove_var("DUBU_NPU_RUNTIME_DIR") },
    }
}
