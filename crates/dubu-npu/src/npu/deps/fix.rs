use std::fs;
use std::path::{Path, PathBuf};
#[cfg(target_os = "windows")]
use std::process::Command;

use crate::npu::error::{NpuError, Result};
use dubu_core::core::NpuVendor;

use super::artifacts::{
    artifact_download_url, download_verified_archive, extract_subset, managed_npu_runtime_root,
    managed_vendor_runtime_dir, pinned_npu_artifacts, vendor_slug,
};
#[cfg(target_os = "linux")]
use super::checks::current_memlock_limit_bytes;
use super::checks::{check_npu_dependencies, check_stack_dependencies};
use super::{
    AUTO_DEP_FAILURE_COOLDOWN_SECS, AUTO_DEPS_RAN_ONCE, AUTO_DEPS_STATE_FILE, AutoDepAttempt,
    AutoDepsOutcome, AutoDepsState, DepStatus, DependencyReport, MemlockAdjustResult, NpuFixAction,
    NpuFixOptions, NpuFixReport, StackFixReport, XDNA_MIN_MEMLOCK_BYTES, auto_deps_allowed,
    now_unix_secs,
};

/// Plan `dubu doctor --fix npu` actions for the current OS/arch without mutating disk or network.
pub fn plan_npu_fixes(opts: &NpuFixOptions) -> NpuFixReport {
    let root = managed_npu_runtime_root();
    let cur_os = std::env::consts::OS;
    let cur_arch = std::env::consts::ARCH;
    let mut actions = Vec::new();
    #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
    let mut warnings = Vec::new();

    if cur_os == "macos" && opts.vendor.is_none_or(|v| v == NpuVendor::AppleAne) {
        actions.push(NpuFixAction {
            vendor: "apple".to_owned(),
            artifact: "CoreML.framework".to_owned(),
            target_dir: PathBuf::from("/System/Library/Frameworks/CoreML.framework"),
            status: "ok".to_owned(),
            detail: "zero-install native Apple Neural Engine runtime".to_owned(),
        });
    }

    for art in pinned_npu_artifacts() {
        if art.os != cur_os || art.arch != cur_arch {
            continue;
        }
        if opts.vendor.is_some_and(|v| v != art.vendor) {
            continue;
        }
        let target = managed_vendor_runtime_dir(art.vendor);
        let present = target.join(art.marker_file).is_file();
        let status = if present && !opts.force {
            "already_installed"
        } else {
            "install"
        };
        let url = artifact_download_url(art, opts.mirror_base_url.as_deref());
        actions.push(NpuFixAction {
            vendor: vendor_slug(art.vendor).to_owned(),
            artifact: art.name.to_owned(),
            target_dir: target,
            status: status.to_owned(),
            detail: format!("{} ({}, sha256={}..)", url, art.license, &art.sha256[..12]),
        });
    }

    #[cfg(target_os = "linux")]
    if let Some(lim) = current_memlock_limit_bytes()
        && lim < XDNA_MIN_MEMLOCK_BYTES
    {
        warnings.push(format!(
            "RLIMIT_MEMLOCK is {} MiB (< 64 MiB); run 'ulimit -l unlimited' or configure /etc/security/limits.d/99-dubu-xdna.conf for AMD XDNA 2",
            lim / (1024 * 1024)
        ));
    }

    let ready_after = !check_npu_dependencies().checks.is_empty()
        && crate::npu::probe_all_npus().iter().any(|n| n.available);
    NpuFixReport {
        runtime_root: root,
        dry_run: true,
        ready_after,
        actions,
        warnings,
    }
}

/// Download, SHA-256-verify, and extract pinned minimal NPU runtimes into the managed private dir.
pub fn apply_npu_fixes(opts: &NpuFixOptions) -> Result<NpuFixReport> {
    if opts.dry_run {
        return Ok(plan_npu_fixes(opts));
    }
    let root = managed_npu_runtime_root();
    fs::create_dir_all(&root).map_err(|e| {
        NpuError::RuntimeLoad(format!("create runtime root {}: {e}", root.display()))
    })?;
    let cur_os = std::env::consts::OS;
    let cur_arch = std::env::consts::ARCH;
    let mut actions = Vec::new();
    let mut warnings = Vec::new();

    if cur_os == "macos" && opts.vendor.is_none_or(|v| v == NpuVendor::AppleAne) {
        actions.push(NpuFixAction {
            vendor: "apple".to_owned(),
            artifact: "CoreML.framework".to_owned(),
            target_dir: PathBuf::from("/System/Library/Frameworks/CoreML.framework"),
            status: "ok".to_owned(),
            detail: "native CoreML + IOSurface active (no download needed)".to_owned(),
        });
    }

    for art in pinned_npu_artifacts() {
        if art.os != cur_os || art.arch != cur_arch {
            continue;
        }
        if opts.vendor.is_some_and(|v| v != art.vendor) {
            continue;
        }
        let target = managed_vendor_runtime_dir(art.vendor);
        fs::create_dir_all(&target).map_err(|e| {
            NpuError::RuntimeLoad(format!("create vendor dir {}: {e}", target.display()))
        })?;
        if target.join(art.marker_file).is_file() && !opts.force {
            actions.push(NpuFixAction {
                vendor: vendor_slug(art.vendor).to_owned(),
                artifact: art.name.to_owned(),
                target_dir: target,
                status: "skipped".to_owned(),
                detail: format!("{} already present", art.marker_file),
            });
            continue;
        }

        let url = artifact_download_url(art, opts.mirror_base_url.as_deref());
        let part_path = target.join(format!("{}.{}.part", art.name, art.archive_kind));
        match download_verified_archive(&url, art.sha256, &part_path).and_then(|()| {
            let count = extract_subset(
                &part_path,
                art.archive_kind,
                &target,
                art.extract_members,
                art.flatten,
            )?;
            let _ = fs::remove_file(&part_path);
            Ok(count)
        }) {
            Ok(count) => {
                actions.push(NpuFixAction {
                    vendor: vendor_slug(art.vendor).to_owned(),
                    artifact: art.name.to_owned(),
                    target_dir: target,
                    status: "installed".to_owned(),
                    detail: format!("verified SHA-256 and extracted {count} runtime file(s)"),
                });
            }
            Err(err) => {
                let _ = fs::remove_file(&part_path);
                warnings.push(format!("{}: {err}", art.name));
                actions.push(NpuFixAction {
                    vendor: vendor_slug(art.vendor).to_owned(),
                    artifact: art.name.to_owned(),
                    target_dir: target,
                    status: "failed".to_owned(),
                    detail: err.to_string(),
                });
            }
        }
    }

    #[cfg(target_os = "linux")]
    if let Some(lim) = current_memlock_limit_bytes()
        && lim < XDNA_MIN_MEMLOCK_BYTES
    {
        warnings.push(format!(
            "RLIMIT_MEMLOCK is {} MiB (< 64 MiB); run 'ulimit -l unlimited' or add '* - memlock unlimited' to /etc/security/limits.d/99-dubu-xdna.conf",
            lim / (1024 * 1024)
        ));
    }

    #[cfg(target_os = "windows")]
    if opts.vendor.is_none_or(|v| v == NpuVendor::IntelNpu) {
        if let Some(msg) = try_windows_pnputil_hint() {
            warnings.push(msg);
        }
    }

    let ready_after = crate::npu::probe_all_npus().iter().any(|n| n.available);
    Ok(NpuFixReport {
        runtime_root: root,
        dry_run: false,
        ready_after,
        actions,
        warnings,
    })
}

/// On Windows, check whether an Intel NPU INF is available in DriverStore/managed dir for Code-28
/// remediation via `pnputil /add-driver <inf> /install`. Returns an informational/action hint.
#[cfg(target_os = "windows")]
pub fn install_windows_npu_driver_inf(inf_path: &Path) -> Result<String> {
    if !inf_path.is_file() {
        return Err(NpuError::RuntimeLoad(format!(
            "driver INF not found: {}",
            inf_path.display()
        )));
    }
    let out = Command::new("pnputil")
        .args(["/add-driver"])
        .arg(inf_path)
        .arg("/install")
        .output()
        .map_err(|e| NpuError::RuntimeLoad(format!("failed to invoke pnputil: {e}")))?;
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if !out.status.success() {
        return Err(NpuError::RuntimeLoad(format!(
            "pnputil failed (run from elevated Administrator terminal): {}",
            combined.trim()
        )));
    }
    Ok(combined.trim().to_owned())
}

#[cfg(target_os = "windows")]
fn try_windows_pnputil_hint() -> Option<String> {
    let out = Command::new("pnputil")
        .args(["/enum-devices", "/problem", "28"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let lower = text.to_ascii_lowercase();
    if lower.contains("npu")
        || lower.contains("b03e")
        || lower.contains("643e")
        || lower.contains("7d1d")
    {
        Some(
            "Detected Windows Code-28 missing NPU driver; install Intel NPU WHQL driver via elevated 'pnputil /add-driver <npu.inf> /install'"
                .to_owned(),
        )
    } else {
        None
    }
}

/// Raise the soft `RLIMIT_MEMLOCK` to the process hard limit when below 64 MiB (Linux only, no sudo).
pub fn ensure_memlock_limit() -> MemlockAdjustResult {
    #[cfg(target_os = "linux")]
    {
        let mut rl = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: valid writable `rlimit` pointer.
        if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut rl) } != 0 {
            return MemlockAdjustResult::Unsupported;
        }
        let to_bytes = |v: libc::rlim_t| {
            if v == libc::RLIM_INFINITY {
                u64::MAX
            } else {
                v
            }
        };
        let cur = to_bytes(rl.rlim_cur);
        let max = to_bytes(rl.rlim_max);
        if cur >= XDNA_MIN_MEMLOCK_BYTES {
            return MemlockAdjustResult::AlreadySufficient { bytes: cur };
        }
        if max > cur {
            let new_rl = libc::rlimit {
                rlim_cur: rl.rlim_max,
                rlim_max: rl.rlim_max,
            };
            // SAFETY: valid `rlimit` pointer raising soft limit up to existing hard limit.
            if unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &raw const new_rl) } == 0 {
                return MemlockAdjustResult::Raised {
                    from_bytes: cur,
                    to_bytes: max,
                };
            }
        }
        MemlockAdjustResult::HardLimitTooLow {
            soft_bytes: cur,
            hard_bytes: max,
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        MemlockAdjustResult::Unsupported
    }
}

/// Load persisted automatic dependency attempt state from `<managed_root>/.auto-deps-state.json`.
pub fn load_auto_deps_state(root: &Path) -> Option<AutoDepsState> {
    let path = root.join(AUTO_DEPS_STATE_FILE);
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Save persisted automatic dependency attempt state atomically.
pub fn save_auto_deps_state(root: &Path, state: &AutoDepsState) -> Result<()> {
    fs::create_dir_all(root).map_err(|e| {
        NpuError::RuntimeLoad(format!("create runtime root {}: {e}", root.display()))
    })?;
    let path = root.join(AUTO_DEPS_STATE_FILE);
    let tmp = root.join(format!("{AUTO_DEPS_STATE_FILE}.tmp"));
    let json = serde_json::to_string_pretty(state)
        .map_err(|e| NpuError::RuntimeLoad(format!("serialize auto-deps state: {e}")))?;
    fs::write(&tmp, json)
        .map_err(|e| NpuError::RuntimeLoad(format!("write {}: {e}", tmp.display())))?;
    fs::rename(&tmp, &path).map_err(|e| {
        NpuError::RuntimeLoad(format!(
            "rename {} -> {}: {e}",
            tmp.display(),
            path.display()
        ))
    })?;
    Ok(())
}

/// Return true if `artifact` recorded a failed attempt within the 24h cooldown window.
pub fn is_in_failure_cooldown(state: &AutoDepsState, artifact: &str, now_unix: u64) -> bool {
    state.attempts.iter().any(|a| {
        a.artifact == artifact
            && a.status == "failed"
            && now_unix.saturating_sub(a.attempted_at_unix) < AUTO_DEP_FAILURE_COOLDOWN_SECS
    })
}

/// Clear all failed cooldown entries while retaining successful installs.
pub fn clear_failure_cooldown(root: &Path) {
    let Some(mut state) = load_auto_deps_state(root) else {
        return;
    };
    let before = state.attempts.len();
    state.attempts.retain(|a| a.status != "failed");
    if state.attempts.len() != before {
        let _ = save_auto_deps_state(root, &state);
    }
}

pub(super) fn record_auto_dep_attempt(state: &mut AutoDepsState, attempt: AutoDepAttempt) {
    state.attempts.retain(|a| a.artifact != attempt.artifact);
    state.attempts.push(attempt);
}

/// Pure helper detecting NPU vendors whose hardware is present on this host yet lacks a raw-GEMM
/// runtime and has no managed marker file installed yet.
pub fn detect_missing_npu_vendors_from(
    os: &str,
    arch: &str,
    probed: &[dubu_core::core::NpuCapability],
    report: &DependencyReport,
    managed_root: &Path,
) -> Vec<NpuVendor> {
    let mut missing = Vec::new();
    for art in pinned_npu_artifacts() {
        if art.os != os || art.arch != arch {
            continue;
        }
        let vendor = art.vendor;
        if missing.contains(&vendor) {
            continue;
        }
        let has_raw_gemm = probed
            .iter()
            .any(|c| c.vendor == vendor && c.available && c.supports_raw_gemm);
        if has_raw_gemm {
            continue;
        }
        let slug = vendor_slug(vendor);
        let hardware_present = probed.iter().any(|c| c.vendor == vendor && c.available)
            || report.checks.iter().any(|c| {
                c.vendor == slug && matches!(c.status, DepStatus::Missing | DepStatus::Warn)
            });
        if !hardware_present {
            continue;
        }
        let marker = managed_root.join(slug).join(art.marker_file);
        if marker.is_file() {
            continue;
        }
        missing.push(vendor);
    }
    missing
}

/// Detect hardware-present NPU vendors missing pinned managed runtimes on the current host.
pub fn detect_missing_npu_vendors() -> Vec<NpuVendor> {
    let probed = crate::npu::probe_all_npus();
    let report = check_npu_dependencies();
    detect_missing_npu_vendors_from(
        std::env::consts::OS,
        std::env::consts::ARCH,
        &probed,
        &report,
        &managed_npu_runtime_root(),
    )
}

/// Automatically raise host soft limits and provision missing pinned runtimes for detected NPUs.
/// Runs the download check at most once per process; never panics or returns an error.
pub fn ensure_stack_runtime_deps_auto(preferred_vendor: Option<NpuVendor>) -> AutoDepsOutcome {
    let memlock = ensure_memlock_limit();
    if let MemlockAdjustResult::Raised {
        from_bytes,
        to_bytes,
    } = memlock
    {
        tracing::info!(
            from_mib = from_bytes / (1024 * 1024),
            to_mib = if to_bytes == u64::MAX {
                u64::MAX
            } else {
                to_bytes / (1024 * 1024)
            },
            "raised soft RLIMIT_MEMLOCK for NPU/DMA-buf access"
        );
    }
    if !auto_deps_allowed() {
        return AutoDepsOutcome {
            enabled: false,
            memlock,
            installed: Vec::new(),
            skipped_cooldown: Vec::new(),
            warnings: Vec::new(),
        };
    }

    {
        let mut ran = AUTO_DEPS_RAN_ONCE.lock().unwrap_or_else(|e| e.into_inner());
        if *ran {
            return AutoDepsOutcome {
                enabled: true,
                memlock,
                installed: Vec::new(),
                skipped_cooldown: Vec::new(),
                warnings: Vec::new(),
            };
        }
        *ran = true;
    }

    let root = managed_npu_runtime_root();
    let mut state = load_auto_deps_state(&root).unwrap_or_default();
    let now = now_unix_secs();
    let mut installed = Vec::new();
    let mut skipped_cooldown = Vec::new();
    let mut warnings = Vec::new();

    let missing: Vec<NpuVendor> = detect_missing_npu_vendors()
        .into_iter()
        .filter(|v| preferred_vendor.is_none_or(|p| p == *v))
        .collect();
    if missing.is_empty() {
        return AutoDepsOutcome {
            enabled: true,
            memlock,
            installed,
            skipped_cooldown,
            warnings,
        };
    }

    let cur_os = std::env::consts::OS;
    let cur_arch = std::env::consts::ARCH;
    let mut state_dirty = false;
    for vendor in missing {
        let art = pinned_npu_artifacts()
            .iter()
            .find(|a| a.vendor == vendor && a.os == cur_os && a.arch == cur_arch);
        if let Some(art) = art
            && is_in_failure_cooldown(&state, art.name, now)
        {
            skipped_cooldown.push(art.name.to_owned());
            continue;
        }
        tracing::info!(
            vendor = vendor_slug(vendor),
            "installing missing pinned NPU runtime automatically"
        );
        match apply_npu_fixes(&NpuFixOptions {
            vendor: Some(vendor),
            force: false,
            dry_run: false,
            mirror_base_url: None,
        }) {
            Ok(rep) => {
                warnings.extend(rep.warnings);
                for act in rep.actions {
                    let sha = pinned_npu_artifacts()
                        .iter()
                        .find(|a| a.name == act.artifact)
                        .map_or("", |a| a.sha256)
                        .to_owned();
                    record_auto_dep_attempt(
                        &mut state,
                        AutoDepAttempt {
                            artifact: act.artifact.clone(),
                            vendor: act.vendor.clone(),
                            sha256: sha,
                            status: act.status.clone(),
                            attempted_at_unix: now,
                            detail: act.detail.clone(),
                        },
                    );
                    state_dirty = true;
                    if act.status == "installed" {
                        installed.push(act);
                    }
                }
            }
            Err(err) => {
                let msg = format!("{}: {err}", vendor_slug(vendor));
                warnings.push(msg.clone());
                if let Some(art) = art {
                    record_auto_dep_attempt(
                        &mut state,
                        AutoDepAttempt {
                            artifact: art.name.to_owned(),
                            vendor: vendor_slug(vendor).to_owned(),
                            sha256: art.sha256.to_owned(),
                            status: "failed".to_owned(),
                            attempted_at_unix: now,
                            detail: err.to_string(),
                        },
                    );
                    state_dirty = true;
                }
            }
        }
    }
    if state_dirty {
        let _ = save_auto_deps_state(&root, &state);
    }
    AutoDepsOutcome {
        enabled: true,
        memlock,
        installed,
        skipped_cooldown,
        warnings,
    }
}

/// Apply host soft-limit adjustments and install verified runtimes for detected missing NPU vendors
/// (or all platform-matching pinned NPU artifacts when `force_all_platform_npus` is true).
pub fn apply_stack_dep_fixes(force_all_platform_npus: bool) -> Result<StackFixReport> {
    let memlock = ensure_memlock_limit();
    let root = managed_npu_runtime_root();
    clear_failure_cooldown(&root);
    let mut state = load_auto_deps_state(&root).unwrap_or_default();
    let now = now_unix_secs();
    let mut npu_fixes = Vec::new();
    let mut state_dirty = false;

    let targets: Vec<Option<NpuVendor>> = if force_all_platform_npus {
        vec![None]
    } else {
        detect_missing_npu_vendors().into_iter().map(Some).collect()
    };
    for vendor in targets {
        let rep = apply_npu_fixes(&NpuFixOptions {
            vendor,
            force: false,
            dry_run: false,
            mirror_base_url: None,
        })?;
        for act in &rep.actions {
            let sha = pinned_npu_artifacts()
                .iter()
                .find(|a| a.name == act.artifact)
                .map_or("", |a| a.sha256)
                .to_owned();
            record_auto_dep_attempt(
                &mut state,
                AutoDepAttempt {
                    artifact: act.artifact.clone(),
                    vendor: act.vendor.clone(),
                    sha256: sha,
                    status: act.status.clone(),
                    attempted_at_unix: now,
                    detail: act.detail.clone(),
                },
            );
            state_dirty = true;
        }
        npu_fixes.push(rep);
    }
    if state_dirty {
        let _ = save_auto_deps_state(&root, &state);
    }
    Ok(StackFixReport {
        memlock,
        npu_fixes,
        after: check_stack_dependencies(false),
    })
}
