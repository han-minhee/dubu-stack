use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use crate::npu::error::{NpuError, Result};
use dubu_core::core::NpuVendor;
use sha2::{Digest, Sha256};

use super::NpuRuntimeArtifact;

pub(super) fn vendor_slug(vendor: NpuVendor) -> &'static str {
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

/// Managed private directory for a named dependency subdir (`<root>/<subdir>`).
/// Rejects path traversal or multi-segment names.
pub fn managed_subdir_dir(subdir: &str) -> Result<PathBuf> {
    validate_subdir_name(subdir)?;
    Ok(managed_npu_runtime_root().join(subdir))
}

pub(super) fn validate_subdir_name(subdir: &str) -> Result<()> {
    if subdir.is_empty()
        || subdir.contains('/')
        || subdir.contains('\\')
        || subdir.contains('\0')
        || subdir.contains(':')
        || subdir == "."
        || subdir == ".."
    {
        return Err(NpuError::RuntimeLoad(format!(
            "unsafe managed runtime subdir name: '{subdir}'"
        )));
    }
    Ok(())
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
            if let Ok(v) = std::env::var("LEVEL_ZERO_V1_SDK_PATH")
                && !v.trim().is_empty()
            {
                let p = PathBuf::from(v.trim());
                dirs.push(p.join("bin"));
                dirs.push(p.join("lib"));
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
                    let p = PathBuf::from(v.trim());
                    dirs.push(p.join("lib"));
                    dirs.push(p);
                }
            }
            #[cfg(target_os = "linux")]
            if let Ok(home) = std::env::var("HOME")
                && !home.trim().is_empty()
            {
                let xrt_tree =
                    PathBuf::from(home.trim()).join(".local/opt/xrt19/tree/opt/xilinx/xrt");
                if xrt_tree.is_dir() {
                    dirs.push(xrt_tree.join("lib"));
                    dirs.push(xrt_tree);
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

pub(super) fn resolve_mirror_base(mirror: Option<&str>) -> Option<String> {
    mirror
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            std::env::var("DUBU_DEPS_MIRROR_URL")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            std::env::var("DUBU_NPU_MIRROR_URL")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
}

pub(super) fn artifact_url_with_mirror(url: &str, name: &str, mirror: Option<&str>) -> String {
    if let Some(base) = resolve_mirror_base(mirror) {
        let fname = url.rsplit('/').next().unwrap_or(name);
        return format!("{}/{}", base.trim_end_matches('/'), fname);
    }
    url.to_owned()
}

pub(super) fn artifact_download_url(art: &NpuRuntimeArtifact, mirror: Option<&str>) -> String {
    artifact_url_with_mirror(art.url, art.name, mirror)
}

/// Normalize Windows-style backslash separators inside zip archive listings (`bin\x64\dxil.dll`
/// -> `bin/x64/dxil.dll`). Callers must still pass the normalized string to
/// [`validate_archive_member_path`] before matching or extracting.
pub fn normalize_zip_entry_path(entry: &str) -> String {
    entry.replace('\\', "/")
}

/// Validate that an archive member path contains no traversal (`..`), root prefix, or backslash tricks.
pub fn validate_archive_member_path(member: &str) -> Result<()> {
    if member.is_empty() || member.contains('\\') || member.contains('\0') {
        return Err(NpuError::RuntimeLoad(format!(
            "unsafe archive member path: '{member}'"
        )));
    }
    let bytes = member.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(NpuError::RuntimeLoad(format!(
            "drive-prefixed archive member path rejected: '{member}'"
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

pub(super) fn download_verified_archive(
    url: &str,
    expected_sha256: &str,
    dest_part: &Path,
) -> Result<()> {
    if let Some(parent) = dest_part.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| NpuError::RuntimeLoad(format!("create dir {}: {e}", parent.display())))?;
    }
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(10))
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

pub(super) fn extract_subset(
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
        let raw_entry = line.trim();
        if raw_entry.is_empty() {
            continue;
        }
        let norm = normalize_zip_entry_path(raw_entry);
        let entry = norm.trim_start_matches("./");
        if entry.is_empty() {
            continue;
        }
        if validate_archive_member_path(entry).is_err() {
            return Err(NpuError::RuntimeLoad(format!(
                "refusing zip archive containing unsafe entry '{raw_entry}'"
            )));
        }
        let entry_fname = entry.rsplit('/').next();
        if members.iter().any(|want| {
            let want_fname = want.rsplit('/').next();
            entry == *want
                || entry.ends_with(&format!("/{want}"))
                || (flatten && entry_fname == want_fname && entry.contains('/'))
        }) {
            matched.push(raw_entry.to_owned());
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
        // Info-ZIP treats single `\` as an escape char when matching member patterns.
        cmd.arg(m.replace('\\', "\\\\"));
    }
    let status = cmd
        .status()
        .map_err(|e| NpuError::RuntimeLoad(format!("unzip extract failed: {e}")))?;
    // Info-ZIP returns exit code 1 for benign warnings (e.g. Windows backslash separators).
    if !status.success() && status.code() != Some(1) {
        let _ = fs::remove_dir_all(&staging);
        return Err(NpuError::RuntimeLoad(format!(
            "unzip extraction failed with status {status}"
        )));
    }
    let mut moved = 0usize;
    for entry_rel in &matched {
        let norm_rel = normalize_zip_entry_path(entry_rel);
        let src = if flatten {
            match norm_rel.rsplit('/').next() {
                Some(n) if !n.is_empty() => staging.join(n),
                _ => continue,
            }
        } else {
            staging.join(&norm_rel)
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
            dest_dir.join(&norm_rel)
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
    if moved == 0 {
        return Err(NpuError::RuntimeLoad(format!(
            "unzip extracted 0 expected runtime files from {}",
            archive.display()
        )));
    }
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
        let raw_entry = line.trim();
        if raw_entry.is_empty() {
            continue;
        }
        let norm = normalize_zip_entry_path(raw_entry);
        let entry = norm.trim_start_matches("./");
        if entry.is_empty() {
            continue;
        }
        if validate_archive_member_path(entry).is_err() {
            let _ = fs::remove_dir_all(&staging);
            return Err(NpuError::RuntimeLoad(format!(
                "refusing archive containing unsafe entry '{raw_entry}'"
            )));
        }
        let entry_fname = entry.rsplit('/').next();
        if members.iter().any(|want| {
            let want_fname = want.rsplit('/').next();
            entry == *want
                || entry.ends_with(&format!("/{want}"))
                || (flatten && entry_fname == want_fname && entry.contains('/'))
        }) {
            matched.push(raw_entry.to_owned());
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
        let norm_rel = normalize_zip_entry_path(entry_rel);
        let src = staging.join(&norm_rel);
        if !src.is_file() {
            continue;
        }
        let dst = if flatten {
            match norm_rel.rsplit('/').next() {
                Some(name) if !name.is_empty() => dest_dir.join(name),
                _ => continue,
            }
        } else {
            dest_dir.join(&norm_rel)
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
