use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use crate::core::NpuVendor;
use crate::npu::error::{NpuError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Minimum recommended `RLIMIT_MEMLOCK` bytes for AMD XDNA 2 XRT 64 MiB ring `mmap`.
pub const XDNA_MIN_MEMLOCK_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepStatus {
    Ok,
    Warn,
    Missing,
}

impl DepStatus {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Missing => "missing",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DepCheck {
    pub vendor: String,
    pub name: String,
    pub status: DepStatus,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyReport {
    pub os: String,
    pub arch: String,
    pub ready: bool,
    pub detected_npus: usize,
    pub checks: Vec<DepCheck>,
}

/// Pinned, SHA-256-verified minimal runtime artifact descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NpuRuntimeArtifact {
    pub name: &'static str,
    pub vendor: NpuVendor,
    pub os: &'static str,
    pub arch: &'static str,
    pub archive_kind: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub min_bytes: u64,
    pub license: &'static str,
    pub extract_members: &'static [&'static str],
    pub flatten: bool,
    pub marker_file: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct NpuFixOptions {
    pub vendor: Option<NpuVendor>,
    pub force: bool,
    pub dry_run: bool,
    pub mirror_base_url: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuFixAction {
    pub vendor: String,
    pub artifact: String,
    pub target_dir: PathBuf,
    pub status: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuFixReport {
    pub runtime_root: PathBuf,
    pub dry_run: bool,
    pub ready_after: bool,
    pub actions: Vec<NpuFixAction>,
    pub warnings: Vec<String>,
}

fn vendor_slug(vendor: NpuVendor) -> &'static str {
    match vendor {
        NpuVendor::IntelNpu => "intel",
        NpuVendor::QualcommHexagon => "qualcomm",
        NpuVendor::AmdXdna => "amd",
        NpuVendor::AppleAne => "apple",
        NpuVendor::None => "generic",
    }
}

/// Return the managed private NPU runtime root directory.
/// Precedence: `DUBU_NPU_RUNTIME_DIR` -> `%LOCALAPPDATA%\dubu\npu-runtime` (Windows) ->
/// `$XDG_DATA_HOME/dubu/npu-runtime` -> `$HOME/.local/share/dubu/npu-runtime`.
pub fn managed_npu_runtime_root() -> PathBuf {
    if let Ok(custom) = std::env::var("DUBU_NPU_RUNTIME_DIR")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom.trim());
    }
    #[cfg(target_os = "windows")]
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.trim().is_empty()
    {
        return PathBuf::from(local).join("dubu").join("npu-runtime");
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("dubu").join("npu-runtime");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("dubu")
            .join("npu-runtime");
    }
    std::env::temp_dir().join("dubu-npu-runtime")
}

/// Managed private directory for a specific NPU vendor (`<root>/<vendor>`).
pub fn managed_vendor_runtime_dir(vendor: NpuVendor) -> PathBuf {
    managed_npu_runtime_root().join(vendor_slug(vendor))
}

/// Unified lookup search directories for a vendor's NPU runtime.
/// Precedence: `DUBU_NPU_RUNTIME_DIR` (+ vendor subdir) -> managed private dir ->
/// executable directory -> vendor env vars.
pub fn npu_runtime_search_dirs(vendor: NpuVendor) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let slug = vendor_slug(vendor);
    if let Ok(custom) = std::env::var("DUBU_NPU_RUNTIME_DIR")
        && !custom.trim().is_empty()
    {
        let root = PathBuf::from(custom.trim());
        dirs.push(root.join(slug));
        dirs.push(root);
    }
    dirs.push(managed_vendor_runtime_dir(vendor));
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        dirs.push(parent.to_path_buf());
    }
    match vendor {
        NpuVendor::IntelNpu => {
            if let Ok(v) = std::env::var("OPENVINO_DIR")
                && !v.trim().is_empty()
            {
                let p = PathBuf::from(v.trim());
                dirs.push(p.join("runtime/bin/intel64/Release"));
                dirs.push(p.join("runtime/lib/intel64"));
                dirs.push(p);
            }
        }
        NpuVendor::QualcommHexagon => {
            if let Ok(v) = std::env::var("QNN_SDK_ROOT")
                && !v.trim().is_empty()
            {
                let p = PathBuf::from(v.trim());
                dirs.push(p.join("lib/aarch64-windows-msvc"));
                dirs.push(p.join("lib/arm64x-windows-msvc"));
                dirs.push(p.join("lib/aarch64-android"));
                dirs.push(p);
            }
        }
        NpuVendor::AmdXdna => {
            for key in [
                "DUBU_XDNA_XCLBIN_DIR",
                "XILINX_XRT",
                "RYZEN_AI_INSTALLATION_PATH",
            ] {
                if let Ok(v) = std::env::var(key)
                    && !v.trim().is_empty()
                {
                    dirs.push(PathBuf::from(v.trim()));
                }
            }
        }
        NpuVendor::AppleAne | NpuVendor::None => {}
    }
    dirs
}

/// Verified, pinned minimal runtime artifacts for all supported platforms (Snapdragon only for Qualcomm).
pub fn pinned_npu_artifacts() -> &'static [NpuRuntimeArtifact] {
    &[
        NpuRuntimeArtifact {
            name: "openvino-2026.5.1-win-x64",
            vendor: NpuVendor::IntelNpu,
            os: "windows",
            arch: "x86_64",
            archive_kind: "zip",
            url: "https://files.pythonhosted.org/packages/ae/4f/8f8da7581d2e96dff8f372cc5fc452799a407789e7a0922abf4e702a2896/openvino-2026.5.1-23908-cp312-cp312-win_amd64.whl",
            sha256: "4820625a8b4e1070738ada559b0007200e6942fd73694102cef897397a1aa969",
            min_bytes: 80_000_000,
            license: "Apache-2.0",
            extract_members: &[
                "openvino/libs/openvino_c.dll",
                "openvino/libs/openvino.dll",
                "openvino/libs/openvino_intel_npu_plugin.dll",
                "openvino/libs/openvino_intel_npu_compiler.dll",
                "openvino/libs/openvino_onnx_frontend.dll",
                "openvino/libs/tbb12.dll",
                "openvino/libs/plugins.xml",
            ],
            flatten: true,
            marker_file: "openvino_c.dll",
        },
        NpuRuntimeArtifact {
            name: "openvino-2026.5.1-linux-x64",
            vendor: NpuVendor::IntelNpu,
            os: "linux",
            arch: "x86_64",
            archive_kind: "zip",
            url: "https://files.pythonhosted.org/packages/f3/ff/3a5d14755dd0ff549544f1119981d47d4bf1f26a7dac54f79be0b1c4a283/openvino-2026.5.1-23908-cp312-cp312-manylinux_2_28_x86_64.whl",
            sha256: "e5861b1d6cc8ad199fe47700a5fe30b181d33363c8ad01663ee76f414b558d00",
            min_bytes: 55_000_000,
            license: "Apache-2.0",
            extract_members: &[
                "openvino/libs/libopenvino_c.so",
                "openvino/libs/libopenvino.so",
                "openvino/libs/libopenvino_intel_npu_plugin.so",
                "openvino/libs/libopenvino_intel_npu_compiler.so",
                "openvino/libs/libopenvino_onnx_frontend.so",
                "openvino/libs/libtbb.so.12",
                "openvino/libs/plugins.xml",
            ],
            flatten: true,
            marker_file: "libopenvino_c.so",
        },
        NpuRuntimeArtifact {
            name: "ort-qnn-1.24.4-win-arm64",
            vendor: NpuVendor::QualcommHexagon,
            os: "windows",
            arch: "aarch64",
            archive_kind: "zip",
            url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.qnn/1.24.4/microsoft.ml.onnxruntime.qnn.1.24.4.nupkg",
            sha256: "e4d6eabb9e503d4f3c78494fc9400f02509b2ee315d9f707644a174ece8da17f",
            min_bytes: 90_000_000,
            license: "MIT",
            extract_members: &[
                "runtimes/win-arm64/native/onnxruntime.dll",
                "runtimes/win-arm64/native/onnxruntime_providers_shared.dll",
                "runtimes/win-arm64/native/QnnHtp.dll",
                "runtimes/win-arm64/native/QnnHtpPrepare.dll",
                "runtimes/win-arm64/native/QnnSystem.dll",
                "runtimes/win-arm64/native/QnnHtpV73Stub.dll",
                "runtimes/win-arm64/native/QnnHtpV81Stub.dll",
                "runtimes/win-arm64/native/libQnnHtpV73Skel.so",
                "runtimes/win-arm64/native/libQnnHtpV81Skel.so",
            ],
            flatten: true,
            marker_file: "QnnHtp.dll",
        },
        NpuRuntimeArtifact {
            name: "amd-xdna2-audio-gemm-xclbin-1.0.17",
            vendor: NpuVendor::AmdXdna,
            os: "linux",
            arch: "x86_64",
            archive_kind: "tar.gz",
            url: "https://github.com/ROCm/FastFlowLM/releases/download/v1.0.17/fastflowlm_1.0.17_linux.tar.gz",
            sha256: "476fb9b4c6ad3c24f318424fb8769ba1fac0da155e4239d31928c1c013b27045",
            min_bytes: 70_000_000,
            license: "MIT",
            extract_members: &["xclbins/Cohere-Transcribe-2.0-Nano-NPU2/audio_gemm.xclbin"],
            flatten: true,
            marker_file: "audio_gemm.xclbin",
        },
    ]
}

fn artifact_download_url(art: &NpuRuntimeArtifact, mirror: Option<&str>) -> String {
    let mirror = mirror
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            std::env::var("DUBU_NPU_MIRROR_URL")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        });
    if let Some(base) = mirror {
        let fname = art.url.rsplit('/').next().unwrap_or(art.name);
        return format!("{}/{}", base.trim_end_matches('/'), fname);
    }
    art.url.to_owned()
}

/// Validate that an archive member path contains no traversal (`..`), root prefix, or backslash tricks.
pub fn validate_archive_member_path(member: &str) -> Result<()> {
    if member.is_empty() || member.contains('\\') || member.contains('\0') {
        return Err(NpuError::RuntimeLoad(format!(
            "unsafe archive member path: '{member}'"
        )));
    }
    let p = Path::new(member);
    if p.is_absolute() {
        return Err(NpuError::RuntimeLoad(format!(
            "absolute archive member path rejected: '{member}'"
        )));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            _ => {
                return Err(NpuError::RuntimeLoad(format!(
                    "path traversal in archive member rejected: '{member}'"
                )));
            }
        }
    }
    Ok(())
}

/// Compute lowercase hex SHA-256 of a local file.
pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut f = File::open(path)
        .map_err(|e| NpuError::RuntimeLoad(format!("open {} for sha256: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| NpuError::RuntimeLoad(format!("read {}: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Verify a file's SHA-256 digest against an expected lowercase hex string.
pub fn verify_sha256_file(path: &Path, expected_hex: &str) -> Result<()> {
    let actual = sha256_file_hex(path)?;
    if !actual.eq_ignore_ascii_case(expected_hex.trim()) {
        return Err(NpuError::RuntimeLoad(format!(
            "SHA-256 mismatch for {}: expected {}, got {actual}",
            path.display(),
            expected_hex.trim()
        )));
    }
    Ok(())
}

fn download_verified_archive(url: &str, expected_sha256: &str, dest_part: &Path) -> Result<()> {
    if let Some(parent) = dest_part.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| NpuError::RuntimeLoad(format!("create dir {}: {e}", parent.display())))?;
    }
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()
        .map_err(|e| NpuError::RuntimeLoad(format!("build HTTP client: {e}")))?;
    let mut resp = client
        .get(url)
        .send()
        .map_err(|e| NpuError::RuntimeLoad(format!("download {url}: {e}")))?;
    if !resp.status().is_success() {
        return Err(NpuError::RuntimeLoad(format!(
            "download {url} returned HTTP {}",
            resp.status()
        )));
    }
    let mut out = File::create(dest_part)
        .map_err(|e| NpuError::RuntimeLoad(format!("create {}: {e}", dest_part.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = resp
            .read(&mut buf)
            .map_err(|e| NpuError::RuntimeLoad(format!("read stream {url}: {e}")))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])
            .map_err(|e| NpuError::RuntimeLoad(format!("write {}: {e}", dest_part.display())))?;
    }
    out.flush()
        .map_err(|e| NpuError::RuntimeLoad(format!("flush {}: {e}", dest_part.display())))?;
    drop(out);

    let actual = hex::encode(hasher.finalize());
    if !actual.eq_ignore_ascii_case(expected_sha256.trim()) {
        let _ = fs::remove_file(dest_part);
        return Err(NpuError::RuntimeLoad(format!(
            "SHA-256 mismatch downloading {url}: expected {}, got {actual}",
            expected_sha256.trim()
        )));
    }
    Ok(())
}

fn extract_subset(
    archive: &Path,
    archive_kind: &str,
    dest_dir: &Path,
    members: &[&str],
    flatten: bool,
) -> Result<usize> {
    if archive_kind == "zip" && cfg!(target_os = "linux") {
        // GNU `tar` on Linux does not read `.zip`/`.whl`/`.nupkg`; prefer `bsdtar`, then `unzip`.
        if let Ok(ok) = try_extract_subset_with_tool("bsdtar", archive, dest_dir, members, flatten)
        {
            return Ok(ok);
        }
        return extract_subset_with_unzip(archive, dest_dir, members, flatten);
    }
    try_extract_subset_with_tool("tar", archive, dest_dir, members, flatten)
}

fn extract_subset_with_unzip(
    archive: &Path,
    dest_dir: &Path,
    members: &[&str],
    flatten: bool,
) -> Result<usize> {
    for m in members {
        validate_archive_member_path(m)?;
    }
    let list_out = Command::new("unzip")
        .arg("-Z1")
        .arg(archive)
        .output()
        .map_err(|e| NpuError::RuntimeLoad(format!("failed to invoke unzip: {e}")))?;
    if !list_out.status.success() {
        return Err(NpuError::RuntimeLoad(format!(
            "unzip -Z1 {} failed: {}",
            archive.display(),
            String::from_utf8_lossy(&list_out.stderr).trim()
        )));
    }
    let listing = String::from_utf8_lossy(&list_out.stdout);
    let mut matched = Vec::new();
    for line in listing.lines() {
        let entry = line.trim().trim_start_matches("./");
        if entry.is_empty() {
            continue;
        }
        if validate_archive_member_path(entry).is_err() {
            return Err(NpuError::RuntimeLoad(format!(
                "refusing zip archive containing unsafe entry '{entry}'"
            )));
        }
        if members.iter().any(|want| {
            entry == *want
                || entry.ends_with(&format!("/{want}"))
                || (flatten
                    && Path::new(entry).file_name() == Path::new(want).file_name()
                    && entry.contains('/'))
        }) {
            matched.push(line.trim().to_owned());
        }
    }
    if matched.is_empty() {
        return Err(NpuError::RuntimeLoad(format!(
            "none of expected runtime members found in {}",
            archive.display()
        )));
    }
    let staging = dest_dir.join(".extract-tmp");
    if staging.exists() {
        let _ = fs::remove_dir_all(&staging);
    }
    fs::create_dir_all(&staging)
        .map_err(|e| NpuError::RuntimeLoad(format!("create staging dir: {e}")))?;
    let mut cmd = Command::new("unzip");
    cmd.arg("-o");
    if flatten {
        cmd.arg("-j");
    }
    cmd.arg(archive).arg("-d").arg(&staging);
    for m in &matched {
        cmd.arg(m);
    }
    let status = cmd
        .status()
        .map_err(|e| NpuError::RuntimeLoad(format!("unzip extract failed: {e}")))?;
    if !status.success() {
        let _ = fs::remove_dir_all(&staging);
        return Err(NpuError::RuntimeLoad(format!(
            "unzip extraction failed with status {status}"
        )));
    }
    let mut moved = 0usize;
    for entry_rel in &matched {
        let src = if flatten {
            match Path::new(entry_rel).file_name() {
                Some(n) => staging.join(n),
                None => continue,
            }
        } else {
            staging.join(entry_rel)
        };
        if !src.is_file() {
            continue;
        }
        let dst = if flatten {
            match src.file_name() {
                Some(name) => dest_dir.join(name),
                None => continue,
            }
        } else {
            dest_dir.join(entry_rel)
        };
        if let Some(parent) = dst.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if fs::rename(&src, &dst).is_err() {
            fs::copy(&src, &dst)
                .map_err(|e| NpuError::RuntimeLoad(format!("copy {}: {e}", dst.display())))?;
        }
        moved += 1;
    }
    let _ = fs::remove_dir_all(&staging);
    Ok(moved)
}

fn try_extract_subset_with_tool(
    tool: &str,
    archive: &Path,
    dest_dir: &Path,
    members: &[&str],
    flatten: bool,
) -> Result<usize> {
    for m in members {
        validate_archive_member_path(m)?;
    }
    let staging = dest_dir.join(".extract-tmp");
    if staging.exists() {
        let _ = fs::remove_dir_all(&staging);
    }
    fs::create_dir_all(&staging)
        .map_err(|e| NpuError::RuntimeLoad(format!("create staging dir: {e}")))?;

    // Check archive listing for unsafe paths before extracting anything.
    let list_out = Command::new(tool)
        .arg("-tf")
        .arg(archive)
        .output()
        .map_err(|e| NpuError::RuntimeLoad(format!("failed to invoke {tool}: {e}")))?;
    if !list_out.status.success() {
        let _ = fs::remove_dir_all(&staging);
        return Err(NpuError::RuntimeLoad(format!(
            "{tool} -tf {} failed: {}",
            archive.display(),
            String::from_utf8_lossy(&list_out.stderr).trim()
        )));
    }
    let listing = String::from_utf8_lossy(&list_out.stdout);
    let mut matched = Vec::new();
    for line in listing.lines() {
        let entry = line.trim().trim_start_matches("./");
        if entry.is_empty() {
            continue;
        }
        if validate_archive_member_path(entry).is_err() {
            let _ = fs::remove_dir_all(&staging);
            return Err(NpuError::RuntimeLoad(format!(
                "refusing archive containing unsafe entry '{entry}'"
            )));
        }
        if members.iter().any(|want| {
            entry == *want
                || entry.ends_with(&format!("/{want}"))
                || (flatten
                    && Path::new(entry).file_name() == Path::new(want).file_name()
                    && entry.contains('/'))
        }) {
            matched.push(line.trim().to_owned());
        }
    }
    if matched.is_empty() {
        let _ = fs::remove_dir_all(&staging);
        return Err(NpuError::RuntimeLoad(format!(
            "none of expected runtime members found in {}",
            archive.display()
        )));
    }

    let mut cmd = Command::new(tool);
    cmd.arg("-xf").arg(archive).arg("-C").arg(&staging);
    for m in &matched {
        cmd.arg(m);
    }
    let status = cmd
        .status()
        .map_err(|e| NpuError::RuntimeLoad(format!("{tool} extract failed: {e}")))?;
    if !status.success() {
        let _ = fs::remove_dir_all(&staging);
        return Err(NpuError::RuntimeLoad(format!(
            "tar extraction failed with status {status}"
        )));
    }

    let mut moved = 0usize;
    for entry_rel in &matched {
        let src = staging.join(entry_rel);
        if !src.is_file() {
            continue;
        }
        let dst = if flatten {
            match src.file_name() {
                Some(name) => dest_dir.join(name),
                None => continue,
            }
        } else {
            dest_dir.join(entry_rel)
        };
        if let Some(parent) = dst.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if fs::rename(&src, &dst).is_err() {
            fs::copy(&src, &dst)
                .map_err(|e| NpuError::RuntimeLoad(format!("copy {}: {e}", dst.display())))?;
        }
        moved += 1;
    }
    let _ = fs::remove_dir_all(&staging);
    Ok(moved)
}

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

/// Current soft `RLIMIT_MEMLOCK` in bytes on Linux (`u64::MAX` when unlimited).
#[cfg(target_os = "linux")]
pub fn current_memlock_limit_bytes() -> Option<u64> {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: valid writable `rlimit` pointer.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut rl) };
    if rc != 0 {
        return None;
    }
    if rl.rlim_cur == libc::RLIM_INFINITY {
        Some(u64::MAX)
    } else {
        Some(rl.rlim_cur)
    }
}

/// Inspect OS drivers, device permissions, and vendor NPU runtimes used by `dubu-npu`.
pub fn check_npu_dependencies() -> DependencyReport {
    let npus = crate::npu::probe_all_npus();
    let ready = !npus.is_empty();
    let mut checks = Vec::new();

    #[cfg(target_os = "linux")]
    collect_linux_checks(&npus, &mut checks);

    #[cfg(target_os = "windows")]
    collect_windows_checks(&npus, &mut checks);

    #[cfg(target_os = "macos")]
    collect_macos_checks(&npus, &mut checks);

    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    checks.push(DepCheck {
        vendor: "platform".to_owned(),
        name: "NPU runtime".to_owned(),
        status: DepStatus::Warn,
        detail: "NPU offload is not supported on this OS; GPU inference remains available"
            .to_owned(),
        hint: None,
    });

    DependencyReport {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        ready,
        detected_npus: npus.len(),
        checks,
    }
}

#[cfg(target_os = "linux")]
fn linux_dlopen_any(candidates: &[&str]) -> Option<String> {
    use std::ffi::CString;

    for candidate in candidates {
        let Ok(cstr) = CString::new(*candidate) else {
            continue;
        };
        // SAFETY: `cstr` is a valid NUL-terminated path or soname.
        let handle = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if !handle.is_null() {
            unsafe {
                libc::dlclose(handle);
            }
            return Some((*candidate).to_owned());
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn collect_linux_checks(npus: &[crate::core::NpuCapability], checks: &mut Vec<DepCheck>) {
    use std::os::unix::fs::OpenOptionsExt;

    let accel_dir = PathBuf::from("/sys/class/accel");
    if !accel_dir.is_dir() {
        checks.push(DepCheck {
            vendor: "linux".to_owned(),
            name: "Kernel accel subsystem".to_owned(),
            status: DepStatus::Warn,
            detail: "/sys/class/accel not present".to_owned(),
            hint: Some(
                "Load amdxdna (Linux 6.14+) or intel_vpu (Linux 6.10+) kernel driver for NPU offload"
                    .to_owned(),
            ),
        });
        return;
    }

    let mut matched_devices = 0usize;
    if let Ok(entries) = fs::read_dir(&accel_dir) {
        let mut nodes: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        nodes.sort();

        for sys_node in nodes {
            let Some(node_name) = sys_node.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let vendor = fs::read_to_string(sys_node.join("device/vendor")).unwrap_or_default();
            let device = fs::read_to_string(sys_node.join("device/device")).unwrap_or_default();
            let dev_path = PathBuf::from("/dev/accel").join(node_name);

            if let Some((dev_name, _, _)) = crate::npu::classify_amd_xdna_pci_id(&vendor, &device) {
                matched_devices += 1;
                let rw_ok = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&dev_path)
                    .is_ok();
                if !rw_ok {
                    checks.push(DepCheck {
                        vendor: "amd".to_owned(),
                        name: format!("{dev_name} device node"),
                        status: DepStatus::Missing,
                        detail: format!("cannot open {} read/write", dev_path.display()),
                        hint: Some(
                            "Add user to the render group: sudo usermod -aG render \"$USER\" && newgrp render"
                                .to_owned(),
                        ),
                    });
                    continue;
                }

                if let Some(memlock) = current_memlock_limit_bytes()
                    && memlock < XDNA_MIN_MEMLOCK_BYTES
                {
                    checks.push(DepCheck {
                        vendor: "amd".to_owned(),
                        name: format!("{dev_name} memlock limit"),
                        status: DepStatus::Warn,
                        detail: format!(
                            "RLIMIT_MEMLOCK is {} MiB (< 64 MiB required for XRT ring mmap)",
                            memlock / (1024 * 1024)
                        ),
                        hint: Some(
                            "Run 'ulimit -l unlimited' or add '* - memlock unlimited' to /etc/security/limits.d/99-dubu-xdna.conf"
                                .to_owned(),
                        ),
                    });
                }

                if let Some(xrt) = linux_dlopen_any(&[
                    "/opt/xilinx/xrt/lib/libxrt_coreutil.so.2",
                    "/opt/xilinx/xrt/lib/libxrt_coreutil.so",
                    "/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so.2",
                    "/usr/lib/libxrt_coreutil.so",
                    "libxrt_coreutil.so.2",
                    "libxrt_coreutil.so",
                ]) {
                    let has_xclbin = crate::npu::backend::amd_xdna::find_xdna_xclbin_dir()
                        .as_deref()
                        .is_some_and(|d| {
                            crate::npu::backend::amd_xdna::find_xdna_gemm_xclbin(d).is_some()
                        });
                    let has_bridge =
                        crate::npu::backend::amd_xdna::find_xrt_bridge_lib(None).is_some();
                    if has_xclbin && has_bridge {
                        checks.push(DepCheck {
                            vendor: "amd".to_owned(),
                            name: format!("{dev_name} (XRT)"),
                            status: DepStatus::Ok,
                            detail: format!(
                                "{} accessible, runtime {xrt}, audio_gemm.xclbin + bridge ready",
                                dev_path.display()
                            ),
                            hint: None,
                        });
                    } else {
                        checks.push(DepCheck {
                            vendor: "amd".to_owned(),
                            name: format!("{dev_name} (XRT artifacts)"),
                            status: DepStatus::Warn,
                            detail: format!(
                                "{} accessible ({xrt}); xclbin={has_xclbin}, bridge={has_bridge}",
                                dev_path.display()
                            ),
                            hint: Some(
                                "Run 'dubu doctor --fix npu' to download verified audio_gemm.xclbin"
                                    .to_owned(),
                            ),
                        });
                    }
                } else {
                    checks.push(DepCheck {
                        vendor: "amd".to_owned(),
                        name: format!("{dev_name} (ioctl fallback)"),
                        status: DepStatus::Warn,
                        detail: format!(
                            "{} accessible; libxrt_coreutil.so not found (using direct amdxdna ioctl fallback)",
                            dev_path.display()
                        ),
                        hint: Some(
                            "Install AMD XRT or set XILINX_XRT, then run 'dubu doctor --fix npu'"
                                .to_owned(),
                        ),
                    });
                }
            } else if let Some((dev_name, _, _)) =
                crate::npu::classify_intel_npu_pci_id(&vendor, &device)
            {
                matched_devices += 1;
                let rw_ok = fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&dev_path)
                    .is_ok();
                if !rw_ok {
                    checks.push(DepCheck {
                        vendor: "intel".to_owned(),
                        name: format!("{dev_name} device node"),
                        status: DepStatus::Missing,
                        detail: format!("cannot open {} read/write", dev_path.display()),
                        hint: Some(
                            "Add user to the render group: sudo usermod -aG render \"$USER\" && newgrp render"
                                .to_owned(),
                        ),
                    });
                    continue;
                }

                let l0 = linux_dlopen_any(&[
                    "libze_intel_vpu.so.1",
                    "libze_intel_vpu.so",
                    "/usr/lib/x86_64-linux-gnu/libze_intel_vpu.so.1",
                    "libze_loader.so.1",
                    "libze_loader.so",
                ]);
                let ov = if l0.is_none() {
                    crate::npu::backend::intel_npu::discover_openvino_c_lib()
                        .map(|p| p.display().to_string())
                } else {
                    None
                };

                if let Some(rt) = l0.or(ov) {
                    checks.push(DepCheck {
                        vendor: "intel".to_owned(),
                        name: dev_name.to_owned(),
                        status: DepStatus::Ok,
                        detail: format!("{} accessible, runtime {rt}", dev_path.display()),
                        hint: None,
                    });
                } else {
                    checks.push(DepCheck {
                        vendor: "intel".to_owned(),
                        name: format!("{dev_name} runtime"),
                        status: DepStatus::Warn,
                        detail: format!(
                            "{} accessible, but Level Zero / OpenVINO library was not loaded",
                            dev_path.display()
                        ),
                        hint: Some(
                            "Run 'dubu doctor --fix npu' to install minimal OpenVINO runtime"
                                .to_owned(),
                        ),
                    });
                }
            }
        }
    }

    if matched_devices == 0 && npus.is_empty() {
        checks.push(DepCheck {
            vendor: "linux".to_owned(),
            name: "NPU hardware".to_owned(),
            status: DepStatus::Warn,
            detail: "no AMD XDNA or Intel NPU device detected; GPU inference will run without NPU offload"
                .to_owned(),
            hint: None,
        });
    }
}

#[cfg(target_os = "windows")]
fn collect_windows_checks(npus: &[crate::core::NpuCapability], checks: &mut Vec<DepCheck>) {
    let mut qnn_hint_seen = std::env::var_os("QNN_SDK_ROOT").is_some();
    let mut intel_hint_seen = std::env::var_os("OPENVINO_DIR").is_some();
    let mut amd_hint_seen = std::env::var_os("XILINX_XRT").is_some()
        || std::env::var_os("RYZEN_AI_INSTALLATION_PATH").is_some();

    for sys in [
        r"C:\Windows\System32\QnnHtp.dll",
        r"C:\Windows\System32\ze_intel_vpu.dll",
        r"C:\Windows\System32\ze_loader.dll",
        r"C:\Windows\System32\AMD\xrt_coreutil.dll",
    ] {
        let p = PathBuf::from(sys);
        if p.is_file() {
            if sys.contains("QnnHtp") {
                qnn_hint_seen = true;
            } else if sys.contains("ze_") {
                intel_hint_seen = true;
            } else {
                amd_hint_seen = true;
            }
        }
    }

    if let Ok(entries) = fs::read_dir(r"C:\Windows\System32\DriverStore\FileRepository") {
        for entry in entries.filter_map(|e| e.ok()) {
            let Some(name) = entry.file_name().to_str().map(str::to_ascii_lowercase) else {
                continue;
            };
            if name.starts_with("qcnspmcdm")
                || name.starts_with("microsofteffectpack")
                || name.starts_with("voiceassistantdriver")
            {
                qnn_hint_seen = true;
            } else if name.starts_with("npu")
                || name.starts_with("ivpu")
                || name.starts_with("intel_vpu")
                || name.starts_with("mup")
            {
                intel_hint_seen = true;
            } else if name.starts_with("amdipu") || name.starts_with("amdxdna") {
                amd_hint_seen = true;
            }
        }
    }

    let has_qnn = npus
        .iter()
        .any(|n| n.vendor == NpuVendor::QualcommHexagon && n.available);
    let has_intel = npus
        .iter()
        .any(|n| n.vendor == NpuVendor::IntelNpu && n.available);
    let has_amd = npus
        .iter()
        .any(|n| n.vendor == NpuVendor::AmdXdna && n.available);

    for cap in npus.iter().filter(|n| n.available) {
        let vendor = match cap.vendor {
            NpuVendor::QualcommHexagon => "qualcomm",
            NpuVendor::IntelNpu => "intel",
            NpuVendor::AmdXdna => "amd",
            NpuVendor::AppleAne => "apple",
            NpuVendor::None => "none",
        };
        let rt = cap
            .runtime_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "loaded".to_owned());
        checks.push(DepCheck {
            vendor: vendor.to_owned(),
            name: cap.device_name.clone(),
            status: DepStatus::Ok,
            detail: format!("runtime {rt}"),
            hint: None,
        });
    }

    if !has_qnn && (qnn_hint_seen || std::env::consts::ARCH == "aarch64") {
        checks.push(DepCheck {
            vendor: "qualcomm".to_owned(),
            name: "Qualcomm Hexagon HTP runtime".to_owned(),
            status: if qnn_hint_seen {
                DepStatus::Missing
            } else {
                DepStatus::Warn
            },
            detail: "QnnHtp.dll not loaded".to_owned(),
            hint: Some(
                "Run 'dubu doctor --fix npu' to install verified ORT QNN HTP runtime, or set QNN_SDK_ROOT"
                    .to_owned(),
            ),
        });
    }

    if !has_intel && intel_hint_seen {
        checks.push(DepCheck {
            vendor: "intel".to_owned(),
            name: "Intel NPU runtime".to_owned(),
            status: DepStatus::Missing,
            detail: "ze_intel_vpu.dll / openvino_c.dll did not initialize an active VPU device"
                .to_owned(),
            hint: Some(
                "Run 'dubu doctor --fix npu' to install minimal OpenVINO runtime or install Intel NPU WHQL driver"
                    .to_owned(),
            ),
        });
    }

    if !has_amd && amd_hint_seen {
        checks.push(DepCheck {
            vendor: "amd".to_owned(),
            name: "AMD XDNA XRT runtime".to_owned(),
            status: DepStatus::Missing,
            detail: "xrt_coreutil.dll not loaded".to_owned(),
            hint: Some(
                "Install AMD Ryzen AI / XDNA NPU driver or set RYZEN_AI_INSTALLATION_PATH / XILINX_XRT (xrt_coreutil.dll)"
                    .to_owned(),
            ),
        });
    }

    if checks.is_empty() {
        checks.push(DepCheck {
            vendor: "windows".to_owned(),
            name: "NPU hardware".to_owned(),
            status: DepStatus::Warn,
            detail: "no Windows NPU hardware or runtime detected; GPU inference will run without NPU offload"
                .to_owned(),
            hint: None,
        });
    }
}

#[cfg(target_os = "macos")]
fn collect_macos_checks(npus: &[crate::core::NpuCapability], checks: &mut Vec<DepCheck>) {
    if let Some(cap) = npus
        .iter()
        .find(|n| n.vendor == NpuVendor::AppleAne && n.available)
    {
        checks.push(DepCheck {
            vendor: "apple".to_owned(),
            name: cap.device_name.clone(),
            status: DepStatus::Ok,
            detail: "/System/Library/Frameworks/CoreML.framework/CoreML loaded".to_owned(),
            hint: None,
        });
    } else {
        checks.push(DepCheck {
            vendor: "apple".to_owned(),
            name: "Apple Neural Engine".to_owned(),
            status: DepStatus::Warn,
            detail: "Apple Neural Engine requires Apple Silicon with CoreML.framework".to_owned(),
            hint: Some("Verify CoreML.framework is available on an Apple Silicon Mac".to_owned()),
        });
    }
}

#[cfg(test)]
mod tests {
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
        let n = extract_subset(&tgz, "tar.gz", &dst, &["nested/audio_gemm.xclbin"], true)
            .expect("extract");
        assert_eq!(n, 1);
        assert_eq!(
            fs::read(dst.join("audio_gemm.xclbin")).expect("read extracted"),
            b"fake-xclbin"
        );
        assert!(extract_subset(&tgz, "tar.gz", &dst, &["nonexistent.bin"], true).is_err());
    }
}
