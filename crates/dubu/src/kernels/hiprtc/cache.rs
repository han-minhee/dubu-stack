use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use super::ffi::{HIP_SUCCESS, HipApi, HipModule};

const HSACO_CACHE_MAX_BYTES: u64 = 64 * 1024 * 1024;
const HSACO_MIN_ELF_BYTES: usize = 1024;

fn hsaco_cache_dir() -> Option<PathBuf> {
    if std::env::var_os("DUBU_NO_HIPRTC_CACHE").is_some_and(|v| v != "0" && !v.is_empty()) {
        return None;
    }
    if let Some(dir) = std::env::var_os("DUBU_HIPRTC_CACHE_DIR").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(xdg).join("dubu").join("hiprtc"));
    }
    std::env::var_os("HOME")
        .filter(|s| !s.is_empty())
        .map(|h| PathBuf::from(h).join(".cache").join("dubu").join("hiprtc"))
}

pub(super) fn hsaco_cache_key(
    arch: &str,
    rocm_ver: &str,
    strict: bool,
    flags: &str,
    src: &str,
) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    let header = format!(
        "dubu-hsaco-v1|arch={arch}|rocm={rocm_ver}|strict={strict}|flags={flags}|src_len={}\n",
        src.len()
    );
    hasher.update(header.as_bytes());
    hasher.update(src.as_bytes());
    hex::encode(hasher.finalize())
}

pub(super) fn hsaco_cache_path(root: &Path, key: &str) -> PathBuf {
    let prefix = &key[..key.len().min(16)];
    root.join(prefix).join(format!("{key}.hsaco"))
}

fn is_valid_hsaco_elf(bytes: &[u8]) -> bool {
    bytes.len() >= HSACO_MIN_ELF_BYTES && bytes.starts_with(b"\x7fELF")
}

pub(super) fn read_hsaco_cache(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    if !is_valid_hsaco_elf(&bytes) {
        let _ = std::fs::remove_file(path);
        return None;
    }
    Some(bytes)
}

pub(super) fn write_hsaco_cache(root: &Path, path: &Path, bytes: &[u8]) {
    if !is_valid_hsaco_elf(bytes) {
        return;
    }
    let Some(parent) = path.parent() else {
        return;
    };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("hsaco.tmp.{}.{seq}", std::process::id()));
    if std::fs::write(&tmp, bytes).is_ok() {
        if std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        } else {
            evict_hsaco_cache_lru(root, HSACO_CACHE_MAX_BYTES);
        }
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
}

pub(super) fn evict_hsaco_cache_lru(root: &Path, max_bytes: u64) {
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total: u64 = 0;
    let Ok(subdirs) = std::fs::read_dir(root) else {
        return;
    };
    for sub in subdirs.flatten() {
        let sub_path = sub.path();
        if !sub_path.is_dir() {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&sub_path) else {
            continue;
        };
        for ent in entries.flatten() {
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("hsaco") {
                continue;
            }
            if let Ok(meta) = ent.metadata()
                && meta.is_file()
            {
                let sz = meta.len();
                let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                total = total.saturating_add(sz);
                files.push((mtime, sz, p));
            }
        }
    }
    if total <= max_bytes {
        return;
    }
    files.sort_by_key(|(mtime, _, _)| *mtime);
    for (_, sz, p) in files {
        if total <= max_bytes {
            break;
        }
        if std::fs::remove_file(&p).is_ok() {
            total = total.saturating_sub(sz);
            if let Some(parent) = p.parent() {
                let _ = std::fs::remove_dir(parent);
            }
        }
    }
}

pub(super) fn load_or_compile_hsaco(
    api: &HipApi,
    arch: &str,
    strict: bool,
    src: &str,
) -> Result<(HipModule, bool), String> {
    let rocm_ver = api.rocm_version();
    let flags = if strict {
        "-std=c++17 -O3"
    } else {
        "-std=c++17 -O3 -ffast-math"
    };
    let name = if strict {
        "dubu_hiprtc_strict.cpp"
    } else {
        "dubu_hiprtc.cpp"
    };
    let cache_root = hsaco_cache_dir();
    let cache_path = cache_root.as_deref().map(|root| {
        let key = hsaco_cache_key(arch, &rocm_ver, strict, flags, src);
        hsaco_cache_path(root, &key)
    });

    if let Some(path) = cache_path.as_deref()
        && let Some(cached) = read_hsaco_cache(path)
    {
        let mut module: HipModule = std::ptr::null_mut();
        let rc =
            unsafe { (api.hip_module_load_data)(&mut module, cached.as_ptr().cast::<c_void>()) };
        if rc == HIP_SUCCESS && !module.is_null() {
            if let Ok(f) = std::fs::File::options().write(true).open(path) {
                let _ = f.set_modified(SystemTime::now());
            }
            tracing::info!(
                "hiprtc cache hit arch={arch} strict={strict} bytes={}",
                cached.len()
            );
            return Ok((module, true));
        }
        tracing::warn!(
            "hiprtc cached hsaco load failed ({rc}); removing {} and recompiling",
            path.display()
        );
        let _ = std::fs::remove_file(path);
    }

    let hsaco = if strict {
        api.compile_hsaco_strict(src, name, arch)?
    } else {
        api.compile_hsaco(src, name, arch)?
    };
    let mut module: HipModule = std::ptr::null_mut();
    let rc = unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast::<c_void>()) };
    if rc != HIP_SUCCESS || module.is_null() {
        return Err(format!("hipModuleLoadData failed ({rc})"));
    }
    if let (Some(root), Some(path)) = (cache_root.as_deref(), cache_path.as_deref()) {
        write_hsaco_cache(root, path, &hsaco);
    }
    tracing::info!(
        "hiprtc cache miss arch={arch} strict={strict} bytes={}",
        hsaco.len()
    );
    Ok((module, false))
}
