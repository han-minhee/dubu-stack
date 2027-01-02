use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(target_os = "windows")]
use std::process::Command;

use crate::npu::error::{NpuError, Result};
use dubu_core::core::NpuVendor;

use super::artifacts::{
    artifact_url_with_mirror, download_verified_archive, extract_subset, managed_npu_runtime_root,
    pinned_npu_artifacts, validate_archive_member_path, validate_subdir_name, vendor_slug,
};
use super::fix::{load_auto_deps_state, record_auto_dep_attempt, save_auto_deps_state};
use super::{
    AutoDepAttempt, DepStatus, DependencyKind, StackDepAction, StackDepCleanReport,
    StackDepPlanReport, StackDepVerifyEntry, StackDepVerifyReport, StackDepsManifest,
    StackDepsOptions, StackRuntimeArtifact, now_unix_secs,
};

const DEFAULT_MANIFEST_FILE: &str = "deps-manifest.json";

/// Verified, pinned runtime artifacts spanning NPU, DXC (SM 6.x), and Windows USB4 RDMA (NDv2).
pub fn pinned_stack_artifacts() -> Vec<StackRuntimeArtifact> {
    let mut list: Vec<StackRuntimeArtifact> = pinned_npu_artifacts()
        .iter()
        .map(|a| StackRuntimeArtifact {
            name: a.name.to_owned(),
            kind: DependencyKind::Npu,
            subdir: vendor_slug(a.vendor).to_owned(),
            vendor: a.vendor,
            os: a.os.to_owned(),
            arch: a.arch.to_owned(),
            archive_kind: a.archive_kind.to_owned(),
            url: a.url.to_owned(),
            sha256: a.sha256.to_owned(),
            min_bytes: a.min_bytes,
            license: a.license.to_owned(),
            extract_members: a.extract_members.iter().map(|s| (*s).to_owned()).collect(),
            flatten: a.flatten,
            marker_file: a.marker_file.to_owned(),
        })
        .collect();

    list.push(StackRuntimeArtifact {
        name: "dxc-1.10.2611-win-x64".to_owned(),
        kind: DependencyKind::Dxc,
        subdir: "dxc".to_owned(),
        vendor: NpuVendor::None,
        os: "windows".to_owned(),
        arch: "x86_64".to_owned(),
        archive_kind: "zip".to_owned(),
        url: "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.10.2611/dxc_2026_11_26.zip".to_owned(),
        sha256: "c3a3a2ae487b80907671eb2b141749a875fe316f50de228d1bf20eb96374f113".to_owned(),
        min_bytes: 32_522_444,
        license: "NCSA/Apache-2.0".to_owned(),
        extract_members: vec![
            "bin/x64/dxcompiler.dll".to_owned(),
            "bin/x64/dxil.dll".to_owned(),
        ],
        flatten: true,
        marker_file: "dxcompiler.dll".to_owned(),
    });
    list.push(StackRuntimeArtifact {
        name: "dxc-1.10.2611-win-arm64".to_owned(),
        kind: DependencyKind::Dxc,
        subdir: "dxc".to_owned(),
        vendor: NpuVendor::None,
        os: "windows".to_owned(),
        arch: "aarch64".to_owned(),
        archive_kind: "zip".to_owned(),
        url: "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.10.2611/dxc_2026_11_26.zip".to_owned(),
        sha256: "c3a3a2ae487b80907671eb2b141749a875fe316f50de228d1bf20eb96374f113".to_owned(),
        min_bytes: 32_522_444,
        license: "NCSA/Apache-2.0".to_owned(),
        extract_members: vec![
            "bin/arm64/dxcompiler.dll".to_owned(),
            "bin/arm64/dxil.dll".to_owned(),
        ],
        flatten: true,
        marker_file: "dxcompiler.dll".to_owned(),
    });
    list.push(StackRuntimeArtifact {
        name: "windows-usb4-rdma-0.1.1-win-x64".to_owned(),
        kind: DependencyKind::Rdma,
        subdir: "rdma".to_owned(),
        vendor: NpuVendor::None,
        os: "windows".to_owned(),
        arch: "x86_64".to_owned(),
        archive_kind: "zip".to_owned(),
        url: "https://github.com/microsoft/windows-usb4-rdma/releases/download/v0.1.1/windows-usb4-rdma-0.1.1-x64.zip".to_owned(),
        sha256: "894d295c458fa207d0685ef25f4ad5c94c4bc2a4695e29661153628b03610aa5".to_owned(),
        min_bytes: 1_200_000,
        license: "MIT".to_owned(),
        extract_members: vec![
            "windows-usb4-rdma-0.1.1-x64/ndprov.dll".to_owned(),
            "windows-usb4-rdma-0.1.1-x64/ndprov_install.exe".to_owned(),
            "windows-usb4-rdma-0.1.1-x64/tools/ndadapterinfo.exe".to_owned(),
            "windows-usb4-rdma-0.1.1-x64/tools/ndping.exe".to_owned(),
            "windows-usb4-rdma-0.1.1-x64/tools/ndlat.exe".to_owned(),
            "windows-usb4-rdma-0.1.1-x64/tools/ndtput.exe".to_owned(),
        ],
        flatten: true,
        marker_file: "ndprov.dll".to_owned(),
    });
    list.push(StackRuntimeArtifact {
        name: "windows-usb4-rdma-0.1.1-win-arm64".to_owned(),
        kind: DependencyKind::Rdma,
        subdir: "rdma".to_owned(),
        vendor: NpuVendor::None,
        os: "windows".to_owned(),
        arch: "aarch64".to_owned(),
        archive_kind: "zip".to_owned(),
        url: "https://github.com/microsoft/windows-usb4-rdma/releases/download/v0.1.1/windows-usb4-rdma-0.1.1-ARM64.zip".to_owned(),
        sha256: "d1bbd10d2deb64af9cf9027e9a549f3f6f1883a24ba2ee66a9f4ad27b84c3643".to_owned(),
        min_bytes: 1_000_000,
        license: "MIT".to_owned(),
        extract_members: vec![
            "windows-usb4-rdma-0.1.1-ARM64/ndprov.dll".to_owned(),
            "windows-usb4-rdma-0.1.1-ARM64/ndprov_install.exe".to_owned(),
            "windows-usb4-rdma-0.1.1-ARM64/tools/ndadapterinfo.exe".to_owned(),
            "windows-usb4-rdma-0.1.1-ARM64/tools/ndping.exe".to_owned(),
            "windows-usb4-rdma-0.1.1-ARM64/tools/ndlat.exe".to_owned(),
            "windows-usb4-rdma-0.1.1-ARM64/tools/ndtput.exe".to_owned(),
        ],
        flatten: true,
        marker_file: "ndprov.dll".to_owned(),
    });
    list
}

/// Validate a manifest-supplied runtime artifact (mandatory 64-hex SHA-256, safe paths, HTTPS URL).
pub fn validate_manifest_artifact(art: &StackRuntimeArtifact) -> Result<()> {
    if art.name.trim().is_empty() {
        return Err(NpuError::RuntimeLoad(
            "manifest artifact name must not be empty".into(),
        ));
    }
    validate_subdir_name(&art.subdir)?;
    let sha = art.sha256.trim();
    if sha.len() != 64 || !sha.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(NpuError::RuntimeLoad(format!(
            "manifest artifact '{}' requires a 64-hex SHA-256 digest",
            art.name
        )));
    }
    if !art.url.starts_with("https://") {
        return Err(NpuError::RuntimeLoad(format!(
            "manifest artifact '{}' URL must use https://",
            art.name
        )));
    }
    if !matches!(art.archive_kind.as_str(), "zip" | "tar.gz" | "tgz") {
        return Err(NpuError::RuntimeLoad(format!(
            "manifest artifact '{}' has unsupported archive_kind '{}'",
            art.name, art.archive_kind
        )));
    }
    validate_archive_member_path(&art.marker_file)?;
    if art.extract_members.is_empty() {
        return Err(NpuError::RuntimeLoad(format!(
            "manifest artifact '{}' extract_members must not be empty",
            art.name
        )));
    }
    for m in &art.extract_members {
        validate_archive_member_path(m)?;
    }
    Ok(())
}

fn default_manifest_path() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("DUBU_DEPS_MANIFEST")
        && !custom.trim().is_empty()
    {
        return Some(PathBuf::from(custom.trim()));
    }
    #[cfg(target_os = "windows")]
    if let Ok(appdata) = std::env::var("APPDATA")
        && !appdata.trim().is_empty()
    {
        let p = PathBuf::from(appdata.trim())
            .join("dubu")
            .join(DEFAULT_MANIFEST_FILE);
        return p.is_file().then_some(p);
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
        && !xdg.trim().is_empty()
    {
        let p = PathBuf::from(xdg.trim())
            .join("dubu")
            .join(DEFAULT_MANIFEST_FILE);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        let p = PathBuf::from(home.trim())
            .join(".config")
            .join("dubu")
            .join(DEFAULT_MANIFEST_FILE);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Load pinned stack artifacts merged with an optional JSON manifest (explicit path,
/// `DUBU_DEPS_MANIFEST`, or config default). Every manifest entry is strictly validated.
pub fn load_stack_artifacts(manifest_path: Option<&Path>) -> Result<Vec<StackRuntimeArtifact>> {
    let mut artifacts = pinned_stack_artifacts();
    let resolved = manifest_path
        .map(PathBuf::from)
        .or_else(default_manifest_path);
    let Some(path) = resolved else {
        return Ok(artifacts);
    };
    let raw = fs::read_to_string(&path).map_err(|e| {
        NpuError::RuntimeLoad(format!("read deps manifest {}: {e}", path.display()))
    })?;
    let manifest: StackDepsManifest = serde_json::from_str(&raw).map_err(|e| {
        NpuError::RuntimeLoad(format!("parse deps manifest {}: {e}", path.display()))
    })?;
    for art in manifest.artifacts {
        validate_manifest_artifact(&art)?;
        if let Some(existing) = artifacts.iter_mut().find(|a| a.name == art.name) {
            *existing = art;
        } else {
            artifacts.push(art);
        }
    }
    Ok(artifacts)
}

/// Pure planner computing env updates for managed `dxc/` and `rdma/` runtime directories
/// without overriding any explicit user-supplied environment variable.
pub(super) fn compute_managed_runtime_env_updates(
    root: &Path,
    existing_path: Option<&OsStr>,
    has_wgpu_dx12_compiler: bool,
    has_ndprov_path: bool,
) -> (Option<OsString>, Vec<(&'static str, OsString)>) {
    let mut prepend = Vec::new();
    let mut kv_updates = Vec::new();

    let dxc_dir = root.join("dxc");
    if dxc_dir.join("dxcompiler.dll").is_file() && dxc_dir.join("dxil.dll").is_file() {
        prepend.push(dxc_dir);
        if !has_wgpu_dx12_compiler {
            kv_updates.push(("WGPU_DX12_COMPILER", OsString::from("dxc")));
        }
    }

    let rdma_dir = root.join("rdma");
    let ndprov = rdma_dir.join("ndprov.dll");
    if ndprov.is_file() {
        prepend.push(rdma_dir);
        if !has_ndprov_path {
            kv_updates.push(("DUBU_NDPROV_PATH", ndprov.into_os_string()));
        }
    }

    if prepend.is_empty() {
        return (None, kv_updates);
    }
    let mut entries: Vec<PathBuf> = existing_path
        .map(std::env::split_paths)
        .map(|it| it.collect())
        .unwrap_or_default();
    let mut changed = false;
    for dir in prepend.into_iter().rev() {
        if !entries.iter().any(|e| e == &dir) {
            entries.insert(0, dir);
            changed = true;
        }
    }
    let joined = if changed {
        std::env::join_paths(entries).ok()
    } else {
        None
    };
    (joined, kv_updates)
}

/// Idempotently expose managed `dxc/` and `rdma/` directories in the current process environment.
/// Never overrides explicit user-set `WGPU_DX12_COMPILER` or `DUBU_NDPROV_PATH`.
pub fn activate_managed_runtime_env() {
    let root = managed_npu_runtime_root();
    let (new_path, kv_updates) = compute_managed_runtime_env_updates(
        &root,
        std::env::var_os("PATH").as_deref(),
        std::env::var_os("WGPU_DX12_COMPILER").is_some_and(|v| !v.is_empty()),
        std::env::var_os("DUBU_NDPROV_PATH").is_some_and(|v| !v.is_empty()),
    );
    // SAFETY: called once early in CLI startup before spawning worker threads.
    if let Some(p) = new_path {
        unsafe { std::env::set_var("PATH", p) };
    }
    for (k, v) in kv_updates {
        unsafe { std::env::set_var(k, v) };
    }
}

fn artifact_matches(art: &StackRuntimeArtifact, opts: &StackDepsOptions) -> bool {
    if art.os != std::env::consts::OS || art.arch != std::env::consts::ARCH {
        return false;
    }
    if opts.filter.is_some_and(|k| k != art.kind) {
        return false;
    }
    if opts.vendor.is_some_and(|v| art.vendor != v) {
        return false;
    }
    true
}

/// Plan `dubu deps install` actions for the current OS/arch without mutating disk or network.
pub fn plan_stack_deps(opts: &StackDepsOptions) -> Result<StackDepPlanReport> {
    let root = managed_npu_runtime_root();
    let arts = load_stack_artifacts(opts.manifest_path.as_deref())?;
    let mut actions = Vec::new();
    for art in &arts {
        if !artifact_matches(art, opts) {
            continue;
        }
        let target = root.join(&art.subdir);
        let present = target.join(&art.marker_file).is_file();
        let status = if present && !opts.force {
            "already_installed"
        } else {
            "install"
        };
        let url = artifact_url_with_mirror(&art.url, &art.name, opts.mirror_base_url.as_deref());
        actions.push(StackDepAction {
            kind: art.kind,
            vendor: vendor_slug(art.vendor).to_owned(),
            artifact: art.name.clone(),
            target_dir: target,
            status: status.to_owned(),
            detail: format!("{} ({}, sha256={}..)", url, art.license, &art.sha256[..12]),
        });
    }
    Ok(StackDepPlanReport {
        runtime_root: root,
        dry_run: true,
        actions,
        warnings: Vec::new(),
    })
}

#[cfg(target_os = "windows")]
fn try_register_ndprov(target_dir: &Path) -> Option<String> {
    let installer = target_dir.join("ndprov_install.exe");
    let dll = target_dir.join("ndprov.dll");
    if !installer.is_file() || !dll.is_file() {
        return None;
    }
    let out = Command::new(&installer)
        .arg("install")
        .arg(&dll)
        .output()
        .ok()?;
    if out.status.success() {
        None
    } else {
        Some(format!(
            "ndprov_install.exe requires elevation; run in Administrator terminal: \"{}\" install \"{}\"",
            installer.display(),
            dll.display()
        ))
    }
}

/// Download, SHA-256-verify, and extract matching stack runtime artifacts into `<managed_root>`.
pub fn install_stack_deps(opts: &StackDepsOptions) -> Result<StackDepPlanReport> {
    if opts.dry_run {
        return plan_stack_deps(opts);
    }
    let root = managed_npu_runtime_root();
    fs::create_dir_all(&root).map_err(|e| {
        NpuError::RuntimeLoad(format!("create runtime root {}: {e}", root.display()))
    })?;
    let arts = load_stack_artifacts(opts.manifest_path.as_deref())?;
    let mut state = load_auto_deps_state(&root).unwrap_or_default();
    let now = now_unix_secs();
    let mut actions = Vec::new();
    let mut warnings = Vec::new();
    let mut state_dirty = false;

    for art in &arts {
        if !artifact_matches(art, opts) {
            continue;
        }
        let target = root.join(&art.subdir);
        fs::create_dir_all(&target).map_err(|e| {
            NpuError::RuntimeLoad(format!("create dep dir {}: {e}", target.display()))
        })?;
        if target.join(&art.marker_file).is_file() && !opts.force {
            actions.push(StackDepAction {
                kind: art.kind,
                vendor: vendor_slug(art.vendor).to_owned(),
                artifact: art.name.clone(),
                target_dir: target,
                status: "skipped".to_owned(),
                detail: format!("{} already present", art.marker_file),
            });
            continue;
        }
        let url = artifact_url_with_mirror(&art.url, &art.name, opts.mirror_base_url.as_deref());
        let part_path = target.join(format!("{}.{}.part", art.name, art.archive_kind));
        let members: Vec<&str> = art.extract_members.iter().map(String::as_str).collect();
        match download_verified_archive(&url, &art.sha256, &part_path).and_then(|()| {
            let count = extract_subset(
                &part_path,
                &art.archive_kind,
                &target,
                &members,
                art.flatten,
            )?;
            let _ = fs::remove_file(&part_path);
            Ok(count)
        }) {
            Ok(count) => {
                let detail = format!("verified SHA-256 and extracted {count} runtime file(s)");
                record_auto_dep_attempt(
                    &mut state,
                    AutoDepAttempt {
                        artifact: art.name.clone(),
                        vendor: vendor_slug(art.vendor).to_owned(),
                        sha256: art.sha256.clone(),
                        status: "installed".to_owned(),
                        attempted_at_unix: now,
                        detail: detail.clone(),
                    },
                );
                state_dirty = true;
                #[cfg(target_os = "windows")]
                if art.kind == DependencyKind::Rdma
                    && let Some(warn) = try_register_ndprov(&target)
                {
                    warnings.push(warn);
                }
                actions.push(StackDepAction {
                    kind: art.kind,
                    vendor: vendor_slug(art.vendor).to_owned(),
                    artifact: art.name.clone(),
                    target_dir: target,
                    status: "installed".to_owned(),
                    detail,
                });
            }
            Err(err) => {
                let _ = fs::remove_file(&part_path);
                let msg = format!("{}: {err}", art.name);
                warnings.push(msg);
                record_auto_dep_attempt(
                    &mut state,
                    AutoDepAttempt {
                        artifact: art.name.clone(),
                        vendor: vendor_slug(art.vendor).to_owned(),
                        sha256: art.sha256.clone(),
                        status: "failed".to_owned(),
                        attempted_at_unix: now,
                        detail: err.to_string(),
                    },
                );
                state_dirty = true;
                actions.push(StackDepAction {
                    kind: art.kind,
                    vendor: vendor_slug(art.vendor).to_owned(),
                    artifact: art.name.clone(),
                    target_dir: target,
                    status: "failed".to_owned(),
                    detail: err.to_string(),
                });
            }
        }
    }
    if state_dirty {
        let _ = save_auto_deps_state(&root, &state);
    }
    activate_managed_runtime_env();
    Ok(StackDepPlanReport {
        runtime_root: root,
        dry_run: false,
        actions,
        warnings,
    })
}

/// Verify installed platform-matching artifacts against expected marker files and recorded SHA-256.
pub fn verify_stack_deps(manifest_path: Option<&Path>) -> Result<StackDepVerifyReport> {
    let root = managed_npu_runtime_root();
    let arts = load_stack_artifacts(manifest_path)?;
    let state = load_auto_deps_state(&root);
    let mut entries = Vec::new();
    let mut all_ok = true;
    for art in &arts {
        if art.os != std::env::consts::OS || art.arch != std::env::consts::ARCH {
            continue;
        }
        let target = root.join(&art.subdir);
        let marker_ok = target.join(&art.marker_file).is_file();
        let sha_match = state.as_ref().and_then(|s| {
            s.attempts
                .iter()
                .find(|a| a.artifact == art.name && a.status == "installed")
                .map(|a| a.sha256.eq_ignore_ascii_case(&art.sha256))
        });
        let (status, detail) = match (marker_ok, sha_match) {
            (true, Some(true)) => (
                DepStatus::Ok,
                format!("{} present, SHA-256 record verified", art.marker_file),
            ),
            (true, Some(false)) => {
                all_ok = false;
                (
                    DepStatus::Warn,
                    format!(
                        "{} present, recorded SHA-256 differs from pinned manifest",
                        art.marker_file
                    ),
                )
            }
            (true, None) => (
                DepStatus::Ok,
                format!("{} present (unrecorded manual install)", art.marker_file),
            ),
            (false, _) => (
                DepStatus::Missing,
                format!("{} not installed", art.marker_file),
            ),
        };
        entries.push(StackDepVerifyEntry {
            kind: art.kind,
            artifact: art.name.clone(),
            target_dir: target,
            marker_file: art.marker_file.clone(),
            status,
            detail,
        });
    }
    Ok(StackDepVerifyReport {
        runtime_root: root,
        ok: all_ok,
        entries,
    })
}

fn dir_size_bytes(path: &Path) -> u64 {
    if path.is_file() {
        return fs::metadata(path).map_or(0, |m| m.len());
    }
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for e in entries.filter_map(|e| e.ok()) {
            total = total.saturating_add(dir_size_bytes(&e.path()));
        }
    }
    total
}

fn collect_temp_artifacts(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for e in entries.filter_map(|e| e.ok()) {
        let p = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(".part") || name.ends_with(".tmp") || name == ".extract-tmp" {
            out.push(p);
        } else if p.is_dir() {
            collect_temp_artifacts(&p, out);
        }
    }
}

/// Remove leftover temporary downloads (`*.part`, `*.tmp`, `.extract-tmp`) inside the managed root.
pub fn clean_stack_deps(dry_run: bool) -> Result<StackDepCleanReport> {
    let root = managed_npu_runtime_root();
    let managed_bytes = if root.exists() {
        dir_size_bytes(&root)
    } else {
        0
    };
    let mut temps = Vec::new();
    if root.exists() {
        collect_temp_artifacts(&root, &mut temps);
    }
    let mut reclaimed = 0u64;
    for p in &temps {
        reclaimed = reclaimed.saturating_add(dir_size_bytes(p));
        if !dry_run {
            let _ = if p.is_dir() {
                fs::remove_dir_all(p)
            } else {
                fs::remove_file(p)
            };
        }
    }
    Ok(StackDepCleanReport {
        runtime_root: root,
        dry_run,
        removed: temps,
        reclaimed_bytes: reclaimed,
        managed_bytes,
    })
}
