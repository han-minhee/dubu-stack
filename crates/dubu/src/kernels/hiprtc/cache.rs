//! Content-addressed HIPRTC `.hsaco` binary cache.
//!
//! All content and key digests use SHA-256 (`sha2::Sha256`): `sha2` and `hex` are already
//! workspace dependencies of `dubu`, and SHA-256 provides collision-resistant content
//! addressing without introducing a new `blake3` dependency or changing `Cargo.lock`
//! (`blake3` is not listed in `Cargo.toml`).
//!
//! Cached files are prefixed with a versioned ABI header:
//! `magic[8] + version[4] + header_len[4] + payload_len[8] + payload_sha256[32] + key_sha256[32]`,
//! all integers little-endian, followed by the ELF payload. The payload must be an AMDGPU
//! ELF64 little-endian image (`EI_CLASS = ELFCLASS64`, `EI_DATA = ELFDATA2LSB`,
//! `e_machine = EM_AMDGPU = 0x00E0`).

use std::ffi::{OsStr, c_void};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime};

#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

use super::ffi::{HIP_SUCCESS, HipApi, HipModule};

const HSACO_CACHE_MAX_BYTES: u64 = 64 * 1024 * 1024;
const HSACO_MIN_ELF_BYTES: usize = 1024;
const ELF_CLASS64: u8 = 2;
const ELF_DATA2LSB: u8 = 1;
/// `EM_AMDGPU = 224 = 0x00E0` from the ELF machine registry.
const EM_AMDGPU: u16 = 0x00E0;

const HSACO_CACHE_ABI_MAGIC: [u8; 8] = *b"DUBUHSCO";
const HSACO_CACHE_ABI_VERSION: u32 = 1;
const HSACO_CACHE_HEADER_LEN: usize = 8 + 4 + 4 + 8 + 32 + 32;
const HSACO_PAYLOAD_DIGEST_OFFSET: usize = 8 + 4 + 4 + 8;
const HSACO_KEY_DIGEST_OFFSET: usize = HSACO_PAYLOAD_DIGEST_OFFSET + 32;

/// `hipErrorInvalidImage` (200) in the HIP runtime API. The cache module keeps its own
/// constant so the ABI header/fallback logic stays isolated from `ffi.rs`.
const HIP_ERROR_INVALID_IMAGE: i32 = 200;

/// Structured telemetry for one cache load or JIT compile attempt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct CacheLoadStats {
    pub cache_hit: bool,
    pub fallback_jit: bool,
    pub load_elapsed_us: u64,
    pub jit_elapsed_us: u64,
    pub elf_bytes: usize,
}

impl CacheLoadStats {
    pub(super) fn identity() -> Self {
        Self::default()
    }
}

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

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn sha256_hex(data: &[u8]) -> String {
    hex::encode(sha256_bytes(data))
}

/// SHA-256 of the kernel IR/source, hex encoded.
pub(super) fn kernel_ir_sha256(kernel_ir: &str) -> String {
    sha256_hex(kernel_ir.as_bytes())
}

/// Extract the numeric major version from strings like `"7.2"`, `"rocm-10.2.1"`, or
/// `"/opt/rocm"` version files. Non-numeric prefixes are skipped; unknown input is `"unknown"`.
///
/// Driver-version gap: unowned `ffi.rs` exposes `HipApi::rocm_version()` (`hiprtcVersion` plus
/// `/opt/rocm/.info/version`) but not `hipDriverGetVersion`; production keys therefore use the
/// ROCm/HIPRTC version as the closest available driver major until `ffi.rs` exposes the driver
/// API. The key intentionally only uses the major component so patch/minor updates share entries.
pub(super) fn driver_version_major(version: &str) -> String {
    let trimmed = version.trim();
    let Some(start) = trimmed.find(|c: char| c.is_ascii_digit()) else {
        return "unknown".to_owned();
    };
    let digits: String = trimmed[start..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    match digits.parse::<u32>() {
        Ok(major) => major.to_string(),
        Err(_) if digits.is_empty() => "unknown".to_owned(),
        Err(_) => digits,
    }
}

/// Snap an M tile size into the canonical compiled module buckets `{16, 32, 64}`
/// so adjacent M values share a compiled module.
pub(super) fn bucket_m_tile(m_tile: u32) -> u32 {
    if m_tile <= 16 {
        16
    } else if m_tile <= 32 {
        32
    } else {
        64
    }
}

/// Canonical template-parameter string used as a cache key component. `None` denotes the
/// whole-module compilation without template specialization.
pub(super) fn canonical_template_params(m_tile: Option<u32>) -> String {
    match m_tile {
        Some(m_tile) => format!("m_tile={}", bucket_m_tile(m_tile)),
        None => "none".to_owned(),
    }
}

pub(super) fn hsaco_cache_key(
    isa_target: &str,
    driver_version: &str,
    compile_flags: &str,
    kernel_ir: &str,
    template_params: &str,
) -> String {
    use sha2::{Digest, Sha256};
    let driver_major = driver_version_major(driver_version);
    let ir_sha256 = kernel_ir_sha256(kernel_ir);
    let fields = [
        isa_target,
        driver_major.as_str(),
        ir_sha256.as_str(),
        compile_flags,
        template_params,
    ];
    let mut hasher = Sha256::new();
    hasher.update(b"dubu-hsaco-key-v2");
    for field in fields {
        hasher.update((field.len() as u64).to_le_bytes());
        hasher.update(field.as_bytes());
    }
    hex::encode(hasher.finalize())
}

pub(super) fn hsaco_cache_path(root: &Path, key: &str) -> PathBuf {
    let prefix = &key[..key.len().min(16)];
    root.join(prefix).join(format!("{key}.hsaco"))
}

fn is_valid_hsaco_elf(bytes: &[u8]) -> bool {
    bytes.len() >= HSACO_MIN_ELF_BYTES
        && bytes.starts_with(b"\x7fELF")
        && bytes[4] == ELF_CLASS64
        && bytes[5] == ELF_DATA2LSB
        && u16::from_le_bytes([bytes[18], bytes[19]]) == EM_AMDGPU
}

pub(super) fn encode_hsaco_cache_entry(key: &str, payload: &[u8]) -> Option<Vec<u8>> {
    if !is_valid_hsaco_elf(payload) {
        return None;
    }
    let payload_digest = sha256_bytes(payload);
    let key_digest = sha256_bytes(key.as_bytes());
    let mut entry = Vec::with_capacity(HSACO_CACHE_HEADER_LEN + payload.len());
    entry.extend_from_slice(&HSACO_CACHE_ABI_MAGIC);
    entry.extend_from_slice(&HSACO_CACHE_ABI_VERSION.to_le_bytes());
    entry.extend_from_slice(&(HSACO_CACHE_HEADER_LEN as u32).to_le_bytes());
    entry.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    entry.extend_from_slice(&payload_digest);
    entry.extend_from_slice(&key_digest);
    entry.extend_from_slice(payload);
    Some(entry)
}

pub(super) fn decode_hsaco_cache_entry(expected_key: &str, entry: &[u8]) -> Option<Vec<u8>> {
    if entry.len() < HSACO_CACHE_HEADER_LEN {
        return None;
    }
    if entry[..HSACO_CACHE_ABI_MAGIC.len()] != HSACO_CACHE_ABI_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(entry[8..12].try_into().ok()?);
    if version != HSACO_CACHE_ABI_VERSION {
        return None;
    }
    let header_len = u32::from_le_bytes(entry[12..16].try_into().ok()?) as usize;
    if header_len != HSACO_CACHE_HEADER_LEN {
        return None;
    }
    let payload_len = u64::from_le_bytes(entry[16..24].try_into().ok()?);
    let payload_len = usize::try_from(payload_len).ok()?;
    if entry.len() != HSACO_CACHE_HEADER_LEN.checked_add(payload_len)? {
        return None;
    }
    let expected_key_digest = sha256_bytes(expected_key.as_bytes());
    if entry[HSACO_KEY_DIGEST_OFFSET..HSACO_KEY_DIGEST_OFFSET + 32] != expected_key_digest {
        return None;
    }
    let payload = &entry[HSACO_CACHE_HEADER_LEN..];
    if !is_valid_hsaco_elf(payload) {
        return None;
    }
    let expected_payload_digest = sha256_bytes(payload);
    if entry[HSACO_PAYLOAD_DIGEST_OFFSET..HSACO_PAYLOAD_DIGEST_OFFSET + 32]
        != expected_payload_digest
    {
        return None;
    }
    Some(payload.to_vec())
}

fn symlink_at(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

/// Resolve the cache root, rejecting a symlinked/non-directory root. When `create` is true an
/// absent root is created and then re-checked so a symlink race cannot be adopted.
fn canonical_cache_root(root: &Path, create: bool) -> Option<PathBuf> {
    match std::fs::symlink_metadata(root) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return None;
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound && create => {
            std::fs::create_dir_all(root).ok()?;
            let meta = std::fs::symlink_metadata(root).ok()?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return None;
            }
        }
        Err(_) => return None,
    }
    std::fs::canonicalize(root).ok()
}

/// Split `root/<prefix>/<file>.hsaco` into exactly one normal directory component and one
/// normal filename component. Rejects traversal, absolute, and non-normal components.
fn split_cache_relative<'a>(root: &Path, path: &'a Path) -> Option<(&'a OsStr, &'a OsStr)> {
    let rel = path.strip_prefix(root).ok()?;
    let mut comps = rel.components();
    let dir = match comps.next()? {
        Component::Normal(s) => s,
        _ => return None,
    };
    let file = match comps.next()? {
        Component::Normal(s) => s,
        _ => return None,
    };
    if comps.next().is_some() {
        return None;
    }
    Some((dir, file))
}

/// Validate a cache entry path against `root` without following symlinks, optionally creating
/// the one-level prefix directory. Returns `(parent_canon, file_name)` only when the parent is
/// a non-symlink directory whose canonical path stays under the canonical root.
fn ensure_safe_parent(
    root: &Path,
    root_canon: &Path,
    path: &Path,
    create: bool,
) -> Option<(PathBuf, PathBuf)> {
    let (dir, file) = split_cache_relative(root, path)?;
    let parent = root_canon.join(dir);
    match std::fs::symlink_metadata(&parent) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return None;
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound && create => {
            match std::fs::create_dir(&parent) {
                Ok(()) => {}
                Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
                Err(_) => return None,
            }
            let meta = std::fs::symlink_metadata(&parent).ok()?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return None;
            }
        }
        Err(_) => return None,
    }
    let parent_canon = std::fs::canonicalize(&parent).ok()?;
    if !parent_canon.starts_with(root_canon) {
        return None;
    }
    Some((parent_canon, PathBuf::from(file)))
}

fn safe_cache_target(root: &Path, path: &Path, create_parent: bool) -> Option<PathBuf> {
    let root_canon = canonical_cache_root(root, create_parent)?;
    let (parent_canon, file) = ensure_safe_parent(root, &root_canon, path, create_parent)?;
    Some(parent_canon.join(file))
}

fn read_nofollow(path: &Path) -> std::io::Result<Vec<u8>> {
    let pre = std::fs::symlink_metadata(path)?;
    if pre.file_type().is_symlink() || !pre.is_file() {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "cache path is not a regular file",
        ));
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NOFOLLOW);
    let mut file = opts.open(path)?;
    let post = file.metadata()?;
    if !post.is_file() {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "cache path is not a regular file",
        ));
    }
    #[cfg(unix)]
    if post.dev() != pre.dev() || post.ino() != pre.ino() {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "cache file changed while opening",
        ));
    }
    #[cfg(not(unix))]
    let _ = &pre;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Remove a cache file only when the target is a regular non-symlink file, its parent is a
/// non-symlink directory, and the canonicalized parent stays under `root`.
pub(super) fn remove_cache_file_in_root(root: &Path, target: &Path) -> bool {
    let Ok(root_canon) = std::fs::canonicalize(root) else {
        return false;
    };
    let Ok(root_meta) = std::fs::symlink_metadata(root) else {
        return false;
    };
    if root_meta.file_type().is_symlink() || !root_meta.is_dir() {
        return false;
    }
    let Some(parent) = target.parent() else {
        return false;
    };
    let Ok(parent_meta) = std::fs::symlink_metadata(parent) else {
        return false;
    };
    if parent_meta.file_type().is_symlink() || !parent_meta.is_dir() {
        return false;
    }
    let Ok(parent_canon) = std::fs::canonicalize(parent) else {
        return false;
    };
    if !parent_canon.starts_with(&root_canon) {
        return false;
    }
    let Ok(meta) = std::fs::symlink_metadata(target) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return false;
    }
    // Ensure the target sits directly under the canonical parent we validated.
    if target.parent() != Some(parent) || parent_canon.file_name() != parent.file_name() {
        return false;
    }
    std::fs::remove_file(target).is_ok()
}

fn read_hsaco_cache_in_root(root: &Path, path: &Path, key: &str) -> Option<Vec<u8>> {
    let target = safe_cache_target(root, path, false)?;
    let bytes = read_nofollow(&target).ok()?;
    match decode_hsaco_cache_entry(key, &bytes) {
        Some(payload) => Some(payload),
        None => {
            let _ = remove_cache_file_in_root(root, &target);
            None
        }
    }
}

pub(super) fn read_hsaco_cache(path: &Path, key: &str) -> Option<Vec<u8>> {
    let root = path.parent()?.parent()?;
    read_hsaco_cache_in_root(root, path, key)
}

fn temp_cache_candidate(parent: &Path, file_name: &OsStr, key: &str) -> PathBuf {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let key_prefix = &key[..key.len().min(16)];
    let name = file_name.to_string_lossy();
    parent.join(format!(
        "{name}.tmp.{}.{}.{}.{}",
        std::process::id(),
        seq,
        nanos,
        key_prefix
    ))
}

fn create_temp_cache_file(parent: &Path, file_name: &OsStr, key: &str) -> Option<(File, PathBuf)> {
    for _ in 0..16 {
        let tmp = temp_cache_candidate(parent, file_name, key);
        if symlink_at(&tmp) {
            continue;
        }
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        opts.custom_flags(libc::O_NOFOLLOW);
        match opts.open(&tmp) {
            Ok(file) => return Some((file, tmp)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(_) => return None,
        }
    }
    None
}

pub(super) fn write_hsaco_cache(root: &Path, path: &Path, key: &str, bytes: &[u8]) {
    let Some(entry) = encode_hsaco_cache_entry(key, bytes) else {
        return;
    };
    let Some(target) = safe_cache_target(root, path, true) else {
        return;
    };
    // Never replace or follow a symlink target.
    if let Ok(meta) = std::fs::symlink_metadata(&target)
        && (meta.file_type().is_symlink() || !meta.is_file())
    {
        return;
    }
    let Some(parent) = target.parent() else {
        return;
    };
    let Some(file_name) = target.file_name() else {
        return;
    };
    let Some((mut file, tmp)) = create_temp_cache_file(parent, file_name, key) else {
        return;
    };
    let write_ok = file.write_all(&entry).and_then(|()| file.flush()).is_ok();
    drop(file);
    if !write_ok || symlink_at(&target) {
        let _ = std::fs::remove_file(&tmp);
        return;
    }
    if std::fs::rename(&tmp, &target).is_err() {
        let _ = std::fs::remove_file(&tmp);
    } else {
        evict_hsaco_cache_lru(root, HSACO_CACHE_MAX_BYTES);
    }
}

pub(super) fn evict_hsaco_cache_lru(root: &Path, max_bytes: u64) {
    let Some(root_canon) = canonical_cache_root(root, false) else {
        return;
    };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    let mut total: u64 = 0;
    let Ok(subdirs) = std::fs::read_dir(&root_canon) else {
        return;
    };
    for sub in subdirs.flatten() {
        let Ok(ft) = sub.file_type() else {
            continue;
        };
        if ft.is_symlink() || !ft.is_dir() {
            continue;
        }
        let sub_path = sub.path();
        let Ok(sub_meta) = std::fs::symlink_metadata(&sub_path) else {
            continue;
        };
        if sub_meta.file_type().is_symlink() || !sub_meta.is_dir() {
            continue;
        }
        let Ok(sub_canon) = std::fs::canonicalize(&sub_path) else {
            continue;
        };
        if !sub_canon.starts_with(&root_canon) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&sub_canon) else {
            continue;
        };
        for ent in entries.flatten() {
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if ft.is_symlink() || !ft.is_file() {
                continue;
            }
            let p = ent.path();
            if p.extension().and_then(|s| s.to_str()) != Some("hsaco") {
                continue;
            }
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_file() {
                continue;
            }
            let sz = meta.len();
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            total = total.saturating_add(sz);
            files.push((mtime, sz, p));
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
        let Some(parent) = p.parent() else {
            continue;
        };
        let Ok(parent_meta) = std::fs::symlink_metadata(parent) else {
            continue;
        };
        if parent_meta.file_type().is_symlink() || !parent_meta.is_dir() {
            continue;
        }
        let Ok(parent_canon) = std::fs::canonicalize(parent) else {
            continue;
        };
        if !parent_canon.starts_with(&root_canon) {
            continue;
        }
        if remove_cache_file_in_root(&root_canon, &p) {
            total = total.saturating_sub(sz);
            if parent_canon != root_canon {
                let _ = std::fs::remove_dir(&parent_canon);
            }
        }
    }
}

fn elapsed_us(t0: Instant) -> u64 {
    u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn touch_cache_file_in_root(root: &Path, path: &Path) {
    let Some(target) = safe_cache_target(root, path, false) else {
        return;
    };
    let Ok(meta) = std::fs::symlink_metadata(&target) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return;
    }
    let mut opts = OpenOptions::new();
    opts.write(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NOFOLLOW);
    let Ok(file) = opts.open(&target) else {
        return;
    };
    if let Ok(meta) = file.metadata()
        && meta.is_file()
    {
        let _ = file.set_modified(SystemTime::now());
    }
}

/// Load a cached `.hsaco` and, on miss or cached-image failure (including
/// `HIP_ERROR_INVALID_IMAGE`), remove the corrupt entry and fall back to JIT compilation.
///
/// `load_module` and `compile_hsaco` are injected so the fallback path is testable on host.
pub(super) fn load_or_compile_hsaco_with<M, Load, Compile>(
    cache_root: Option<&Path>,
    cache_key: &str,
    mut load_module: Load,
    compile_hsaco: Compile,
) -> Result<(M, CacheLoadStats), String>
where
    Load: FnMut(&[u8]) -> Result<M, i32>,
    Compile: FnOnce() -> Result<Vec<u8>, String>,
{
    let mut stats = CacheLoadStats::identity();
    let mut attempted_cache_load = false;
    let cache_path = cache_root.map(|root| hsaco_cache_path(root, cache_key));

    if let (Some(root), Some(path)) = (cache_root, cache_path.as_deref()) {
        let t0 = Instant::now();
        if let Some(cached) = read_hsaco_cache(path, cache_key) {
            attempted_cache_load = true;
            match load_module(&cached) {
                Ok(module) => {
                    stats.cache_hit = true;
                    stats.load_elapsed_us = elapsed_us(t0);
                    stats.elf_bytes = cached.len();
                    touch_cache_file_in_root(root, path);
                    return Ok((module, stats));
                }
                Err(rc) => {
                    stats.load_elapsed_us = elapsed_us(t0);
                    if rc == HIP_ERROR_INVALID_IMAGE {
                        tracing::warn!(
                            "hiprtc cached hsaco load returned HIP_ERROR_INVALID_IMAGE ({rc}); evicting {} and recompiling JIT",
                            path.display()
                        );
                    } else {
                        tracing::warn!(
                            "hiprtc cached hsaco load failed ({rc}); evicting {} and recompiling JIT",
                            path.display()
                        );
                    }
                    let _ = remove_cache_file_in_root(root, path);
                }
            }
        } else {
            stats.load_elapsed_us = elapsed_us(t0);
        }
    }

    let t_jit = Instant::now();
    let hsaco = compile_hsaco()?;
    let jit_compile_us = elapsed_us(t_jit);
    if !is_valid_hsaco_elf(&hsaco) {
        return Err("hiprtc compiled an invalid hsaco ELF image".to_owned());
    }
    let t_load_fresh = Instant::now();
    let module = load_module(&hsaco).map_err(|rc| format!("hipModuleLoadData failed ({rc})"))?;
    stats.jit_elapsed_us = jit_compile_us.saturating_add(elapsed_us(t_load_fresh));
    stats.cache_hit = false;
    stats.fallback_jit = attempted_cache_load;
    stats.elf_bytes = hsaco.len();

    if let (Some(root), Some(path)) = (cache_root, cache_path.as_deref()) {
        write_hsaco_cache(root, path, cache_key, &hsaco);
    }
    Ok((module, stats))
}

fn compile_flags(strict: bool) -> &'static str {
    if strict {
        "-std=c++17 -O3"
    } else {
        "-std=c++17 -O3 -ffast-math"
    }
}

/// Build the live cache key with canonical M-tile template bucketing. `m_tile = None` is the
/// unparameterized whole-module compilation (`template_params = "none"`).
pub(super) fn hsaco_cache_key_for_tile(
    arch: &str,
    driver_version: &str,
    strict: bool,
    src: &str,
    m_tile: Option<usize>,
) -> String {
    let m_tile = m_tile.map(|m| u32::try_from(m).unwrap_or(u32::MAX));
    hsaco_cache_key(
        arch,
        driver_version,
        compile_flags(strict),
        src,
        &canonical_template_params(m_tile),
    )
}

pub(super) fn load_or_compile_hsaco(
    api: &HipApi,
    arch: &str,
    strict: bool,
    src: &str,
) -> Result<(HipModule, CacheLoadStats), String> {
    load_or_compile_hsaco_for_tile(api, arch, strict, src, None)
}

/// Tile-aware HIPRTC loader: `m_tile` is snapped to the canonical `{16, 32, 64}` template
/// bucket so adjacent tiles share a cached module. Callers with unparameterized modules pass
/// `None` (same behavior as [`load_or_compile_hsaco`]).
pub(super) fn load_or_compile_hsaco_for_tile(
    api: &HipApi,
    arch: &str,
    strict: bool,
    src: &str,
    m_tile: Option<usize>,
) -> Result<(HipModule, CacheLoadStats), String> {
    let rocm_ver = api.rocm_version();
    let name = if strict {
        "dubu_hiprtc_strict.cpp"
    } else {
        "dubu_hiprtc.cpp"
    };
    let cache_root = hsaco_cache_dir();
    let key = hsaco_cache_key_for_tile(arch, &rocm_ver, strict, src, m_tile);
    let result = load_or_compile_hsaco_with(
        cache_root.as_deref(),
        &key,
        |bytes| {
            let mut module: HipModule = std::ptr::null_mut();
            let rc =
                unsafe { (api.hip_module_load_data)(&mut module, bytes.as_ptr().cast::<c_void>()) };
            if rc == HIP_SUCCESS && !module.is_null() {
                Ok(module)
            } else {
                Err(rc)
            }
        },
        || {
            if strict {
                api.compile_hsaco_strict(src, name, arch)
            } else {
                api.compile_hsaco(src, name, arch)
            }
        },
    )?;
    emit_cache_load_telemetry(arch, strict, &result.1);
    Ok(result)
}

/// `DUBU_HIPRTC_CACHE_TIMING=1` emits per-load timing telemetry only (no compilation change).
pub(super) fn cache_timing_requested() -> bool {
    std::env::var_os("DUBU_HIPRTC_CACHE_TIMING").is_some_and(|v| v == "1")
}

/// `DUBU_HIPRTC_PREWARM=1` labels a cache-miss compile/persist as a prewarm. The normal miss
/// path in [`load_or_compile_hsaco_with`] already calls `compile_hsaco`, validates the ELF image,
/// and persists it via [`write_hsaco_cache`] before this telemetry is emitted, so prewarm is
/// honest work plus timing rather than a flag-only no-op.
pub(super) fn cache_prewarm_requested() -> bool {
    std::env::var_os("DUBU_HIPRTC_PREWARM").is_some_and(|v| v == "1")
}

pub(super) fn format_cache_load_telemetry(
    arch: &str,
    strict: bool,
    stats: &CacheLoadStats,
) -> String {
    format!(
        "hiprtc cache arch={arch} strict={strict} cache_hit={} fallback_jit={} load_elapsed_us={} jit_elapsed_us={} elf_bytes={}",
        stats.cache_hit,
        stats.fallback_jit,
        stats.load_elapsed_us,
        stats.jit_elapsed_us,
        stats.elf_bytes
    )
}

pub(super) fn emit_cache_load_telemetry(arch: &str, strict: bool, stats: &CacheLoadStats) {
    if stats.cache_hit {
        tracing::info!(
            "hiprtc cache hit arch={arch} strict={strict} bytes={}",
            stats.elf_bytes
        );
    } else {
        tracing::info!(
            "hiprtc cache miss arch={arch} strict={strict} fallback_jit={} bytes={}",
            stats.fallback_jit,
            stats.elf_bytes
        );
    }
    if cache_timing_requested() {
        let line = format_cache_load_telemetry(arch, strict, stats);
        tracing::info!("{line}");
        eprintln!("dubu: {line}");
    }
    if cache_prewarm_requested() && !stats.cache_hit {
        tracing::info!(
            "hiprtc prewarm compiled-and-persisted validated hsaco arch={arch} strict={strict} jit_elapsed_us={} bytes={}",
            stats.jit_elapsed_us,
            stats.elf_bytes
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::time::Duration;

    fn fake_elf(seed: u8, len: usize) -> Vec<u8> {
        let mut bytes = vec![seed; len];
        bytes[..4].copy_from_slice(b"\x7fELF");
        bytes[4] = ELF_CLASS64;
        bytes[5] = ELF_DATA2LSB;
        bytes[18..20].copy_from_slice(&EM_AMDGPU.to_le_bytes());
        bytes
    }

    #[test]
    fn cache_key_sensitive_to_every_component() {
        let base = hsaco_cache_key(
            "gfx1151",
            "7.2",
            "-std=c++17 -O3 -ffast-math",
            "int x;",
            &canonical_template_params(None),
        );
        assert_eq!(base.len(), 64);
        assert_eq!(
            base,
            hsaco_cache_key(
                "gfx1151",
                "7.2",
                "-std=c++17 -O3 -ffast-math",
                "int x;",
                "none",
            )
        );
        assert_ne!(
            base,
            hsaco_cache_key(
                "gfx1150",
                "7.2",
                "-std=c++17 -O3 -ffast-math",
                "int x;",
                "none",
            )
        );
        assert_ne!(
            base,
            hsaco_cache_key(
                "gfx1151",
                "8.0",
                "-std=c++17 -O3 -ffast-math",
                "int x;",
                "none",
            )
        );
        assert_ne!(
            base,
            hsaco_cache_key(
                "gfx1151",
                "7.2",
                "-std=c++17 -O3 -ffast-math",
                "int y;",
                "none",
            )
        );
        assert_ne!(
            base,
            hsaco_cache_key("gfx1151", "7.2", "-std=c++17 -O3", "int x;", "none",)
        );
        assert_ne!(
            base,
            hsaco_cache_key(
                "gfx1151",
                "7.2",
                "-std=c++17 -O3 -ffast-math",
                "int x;",
                &canonical_template_params(Some(16)),
            )
        );
        // Known SHA-256 vector confirms the key uses SHA-256 for kernel IR hashing.
        assert_eq!(
            kernel_ir_sha256("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn driver_major_version_invariance_and_parser() {
        assert_eq!(driver_version_major("7.2"), "7");
        assert_eq!(driver_version_major("7.1"), "7");
        assert_eq!(driver_version_major("rocm-10.2.1"), "10");
        assert_eq!(driver_version_major("ROCm-10.9.0"), "10");
        assert_eq!(driver_version_major("unknown"), "unknown");

        let a = hsaco_cache_key("gfx1151", "7.1", "flags", "ir", "none");
        let b = hsaco_cache_key("gfx1151", "7.2", "flags", "ir", "none");
        let c = hsaco_cache_key("gfx1151", "8.0", "flags", "ir", "none");
        assert_eq!(a, b);
        assert_ne!(a, c);

        let d = hsaco_cache_key("gfx1151", "rocm-10.2.1", "flags", "ir", "none");
        let e = hsaco_cache_key("gfx1151", "10.9.9", "flags", "ir", "none");
        assert_eq!(d, e);
        assert_ne!(d, a);
    }

    #[test]
    fn m_tile_bucketing_is_canonical() {
        assert_eq!(bucket_m_tile(1), 16);
        assert_eq!(bucket_m_tile(16), 16);
        assert_eq!(bucket_m_tile(17), 32);
        assert_eq!(bucket_m_tile(32), 32);
        assert_eq!(bucket_m_tile(33), 64);
        assert_eq!(bucket_m_tile(64), 64);
        assert_eq!(bucket_m_tile(256), 64);

        assert_eq!(
            canonical_template_params(Some(15)),
            canonical_template_params(Some(16))
        );
        assert_eq!(
            canonical_template_params(Some(17)),
            canonical_template_params(Some(32))
        );
        assert_eq!(
            canonical_template_params(Some(48)),
            canonical_template_params(Some(64))
        );
        assert_ne!(
            canonical_template_params(Some(16)),
            canonical_template_params(Some(32))
        );

        let k16 = hsaco_cache_key(
            "gfx1151",
            "7.2",
            "flags",
            "ir",
            &canonical_template_params(Some(9)),
        );
        let k16b = hsaco_cache_key(
            "gfx1151",
            "7.2",
            "flags",
            "ir",
            &canonical_template_params(Some(16)),
        );
        let k32 = hsaco_cache_key(
            "gfx1151",
            "7.2",
            "flags",
            "ir",
            &canonical_template_params(Some(24)),
        );
        let k64 = hsaco_cache_key(
            "gfx1151",
            "7.2",
            "flags",
            "ir",
            &canonical_template_params(Some(64)),
        );
        assert_eq!(k16, k16b);
        assert_ne!(k16, k32);
        assert_ne!(k32, k64);
    }

    #[test]
    fn abi_header_roundtrip_and_corruption_rejection() {
        let key = hsaco_cache_key("gfx1151", "7.2", "flags", "ir", "none");
        let payload = fake_elf(0x11, 2048);
        let entry = encode_hsaco_cache_entry(&key, &payload).unwrap();
        assert_eq!(&entry[..8], &HSACO_CACHE_ABI_MAGIC[..]);
        assert_eq!(
            decode_hsaco_cache_entry(&key, &entry).as_deref(),
            Some(payload.as_slice())
        );
        assert!(decode_hsaco_cache_entry("wrong-key", &entry).is_none());

        let mut bad_magic = entry.clone();
        bad_magic[0] ^= 0x80;
        assert!(decode_hsaco_cache_entry(&key, &bad_magic).is_none());

        let mut bad_version = entry.clone();
        bad_version[8] ^= 0x01;
        assert!(decode_hsaco_cache_entry(&key, &bad_version).is_none());

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let path = hsaco_cache_path(root, &key);
        write_hsaco_cache(root, &path, &key, &payload);
        assert_eq!(
            read_hsaco_cache(&path, &key).as_deref(),
            Some(payload.as_slice())
        );

        // Key mismatch rejects and removes the file.
        assert!(read_hsaco_cache(&path, "different-key").is_none());
        assert!(!path.exists());

        // Payload SHA-256 bit-flip rejects and removes the file.
        write_hsaco_cache(root, &path, &key, &payload);
        let mut corrupted = std::fs::read(&path).unwrap();
        let flip_at = HSACO_CACHE_HEADER_LEN + 128;
        corrupted[flip_at] ^= 0x80;
        std::fs::write(&path, &corrupted).unwrap();
        assert!(read_hsaco_cache(&path, &key).is_none());
        assert!(!path.exists());

        // Truncated file rejects and removes the file.
        write_hsaco_cache(root, &path, &key, &payload);
        let mut truncated = std::fs::read(&path).unwrap();
        truncated.truncate(HSACO_CACHE_HEADER_LEN + 512);
        std::fs::write(&path, &truncated).unwrap();
        assert!(read_hsaco_cache(&path, &key).is_none());
        assert!(!path.exists());

        // Header magic corruption rejects and removes the file.
        write_hsaco_cache(root, &path, &key, &payload);
        let mut bad_header = std::fs::read(&path).unwrap();
        bad_header[0] ^= 0x01;
        std::fs::write(&path, &bad_header).unwrap();
        assert!(read_hsaco_cache(&path, &key).is_none());
        assert!(!path.exists());
    }

    #[test]
    fn invalid_image_falls_back_to_jit_and_persists_fresh_elf() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let key = "fallback-key";
        let path = hsaco_cache_path(root, key);
        let stale = fake_elf(0x22, 2048);
        let fresh = fake_elf(0x33, 3072);
        write_hsaco_cache(root, &path, key, &stale);

        let load_calls = Cell::new(0);
        let compile_calls = Cell::new(0);
        let (module, stats) = load_or_compile_hsaco_with(
            Some(root),
            key,
            |bytes| {
                load_calls.set(load_calls.get() + 1);
                if bytes == stale.as_slice() {
                    Err(HIP_ERROR_INVALID_IMAGE)
                } else if bytes == fresh.as_slice() {
                    Ok(7u32)
                } else {
                    Err(1)
                }
            },
            || {
                compile_calls.set(compile_calls.get() + 1);
                Ok(fresh.clone())
            },
        )
        .unwrap();

        assert_eq!(module, 7);
        assert_eq!(load_calls.get(), 2);
        assert_eq!(compile_calls.get(), 1);
        assert!(!stats.cache_hit);
        assert!(stats.fallback_jit);
        assert_eq!(stats.elf_bytes, fresh.len());
        assert_eq!(
            read_hsaco_cache(&path, key).as_deref(),
            Some(fresh.as_slice())
        );

        // A non-InvalidImage cached load failure also evicts and falls back.
        write_hsaco_cache(root, &path, key, &stale);
        let (module2, stats2) = load_or_compile_hsaco_with(
            Some(root),
            key,
            |bytes| {
                if bytes == stale.as_slice() {
                    Err(11)
                } else {
                    Ok(9u32)
                }
            },
            || Ok(fresh.clone()),
        )
        .unwrap();
        assert_eq!(module2, 9);
        assert!(!stats2.cache_hit);
        assert!(stats2.fallback_jit);
        assert_eq!(
            read_hsaco_cache(&path, key).as_deref(),
            Some(fresh.as_slice())
        );
    }

    #[test]
    fn cold_load_timing_harness_and_lru_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let key = "cold-load-key";
        let path = hsaco_cache_path(root, key);
        let elf = fake_elf(0x44, 2048);
        let compile_calls = Cell::new(0);

        let (module1, cold) = load_or_compile_hsaco_with(
            Some(root),
            key,
            |bytes| {
                if bytes == elf.as_slice() {
                    Ok(1u32)
                } else {
                    Err(1)
                }
            },
            || {
                compile_calls.set(compile_calls.get() + 1);
                let mut acc = 0u64;
                for i in 0..200_000u64 {
                    acc = acc.wrapping_mul(6364136223846793005).wrapping_add(i);
                    acc ^= acc >> 29;
                }
                std::hint::black_box(acc);
                Ok(elf.clone())
            },
        )
        .unwrap();
        assert_eq!(module1, 1);
        assert!(!cold.cache_hit);
        assert!(!cold.fallback_jit);
        assert!(cold.jit_elapsed_us > 0);
        assert_eq!(cold.elf_bytes, elf.len());
        assert!(path.exists());

        let (module2, warm) = load_or_compile_hsaco_with(
            Some(root),
            key,
            |bytes| {
                if bytes == elf.as_slice() {
                    Ok(2u32)
                } else {
                    Err(1)
                }
            },
            || {
                compile_calls.set(compile_calls.get() + 1);
                Ok(elf.clone())
            },
        )
        .unwrap();
        assert_eq!(module2, 2);
        assert!(warm.cache_hit);
        assert!(!warm.fallback_jit);
        assert_eq!(warm.jit_elapsed_us, 0);
        assert_eq!(warm.elf_bytes, elf.len());
        assert_eq!(compile_calls.get(), 1);

        let line = format_cache_load_telemetry("gfx1151", false, &cold);
        for field in [
            "cache_hit=false",
            "fallback_jit=false",
            "load_elapsed_us=",
            "jit_elapsed_us=",
            "elf_bytes=",
        ] {
            assert!(
                line.contains(field),
                "telemetry line missing {field}: {line}"
            );
        }
        assert!(line.contains(&format!("jit_elapsed_us={}", cold.jit_elapsed_us)));
        assert!(line.contains(&format!("elf_bytes={}", cold.elf_bytes)));

        let lru_dir = tempfile::tempdir().unwrap();
        let lru_root = lru_dir.path();
        let payload_len = 2048;
        let entry_len = (HSACO_CACHE_HEADER_LEN + payload_len) as u64;
        let mut entries = Vec::new();
        for i in 0..3u8 {
            let entry_key = format!("lru-key-{i}");
            let entry_path = hsaco_cache_path(lru_root, &entry_key);
            write_hsaco_cache(
                lru_root,
                &entry_path,
                &entry_key,
                &fake_elf(i + 1, payload_len),
            );
            let file = std::fs::File::options()
                .write(true)
                .open(&entry_path)
                .unwrap();
            file.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1000 + i as u64 * 10))
                .unwrap();
            entries.push((entry_key, entry_path));
        }

        evict_hsaco_cache_lru(lru_root, entry_len * 2);
        assert!(!entries[0].1.exists());
        assert!(entries[1].1.exists());
        assert!(entries[2].1.exists());
        assert!(read_hsaco_cache(&entries[2].1, &entries[2].0).is_some());
    }

    #[test]
    fn elf_header_requires_elf64_le_amdgpu() {
        let good = fake_elf(0x61, 2048);
        assert!(is_valid_hsaco_elf(&good));

        let mut wrong_machine = good.clone();
        wrong_machine[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
        assert!(!is_valid_hsaco_elf(&wrong_machine));
        assert!(encode_hsaco_cache_entry("k", &wrong_machine).is_none());

        let mut wrong_class = good.clone();
        wrong_class[4] = 1; // ELFCLASS32
        assert!(!is_valid_hsaco_elf(&wrong_class));
        assert!(encode_hsaco_cache_entry("k", &wrong_class).is_none());

        let mut wrong_data = good.clone();
        wrong_data[5] = 2; // ELFDATA2MSB
        assert!(!is_valid_hsaco_elf(&wrong_data));

        let short = good[..HSACO_MIN_ELF_BYTES - 1].to_vec();
        assert!(!is_valid_hsaco_elf(&short));
    }

    #[test]
    fn create_new_temp_and_atomic_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let key = "atomic-replace-key";
        let path = hsaco_cache_path(root, key);

        let (first_file, first_tmp) =
            create_temp_cache_file(root, OsStr::new("probe.hsaco"), key).unwrap();
        drop(first_file);
        let (second_file, second_tmp) =
            create_temp_cache_file(root, OsStr::new("probe.hsaco"), key).unwrap();
        drop(second_file);
        assert_ne!(first_tmp, second_tmp);
        assert!(first_tmp.exists() && second_tmp.exists());
        std::fs::remove_file(&first_tmp).unwrap();
        std::fs::remove_file(&second_tmp).unwrap();

        let payload1 = fake_elf(0x71, 2048);
        let payload2 = fake_elf(0x72, 3072);
        write_hsaco_cache(root, &path, key, &payload1);
        assert_eq!(
            read_hsaco_cache(&path, key).as_deref(),
            Some(payload1.as_slice())
        );
        write_hsaco_cache(root, &path, key, &payload2);
        assert_eq!(
            read_hsaco_cache(&path, key).as_deref(),
            Some(payload2.as_slice())
        );
        // Atomic replacement leaves no temp files behind.
        let leftovers: Vec<_> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
    }

    #[test]
    #[cfg(unix)]
    fn symlink_target_subdir_and_root_are_refused_and_lru_stays_confined() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("cache");
        std::fs::create_dir_all(&root).unwrap();
        let outside = tempfile::tempdir().unwrap();

        // Symlinked target file must not be read, touched, replaced, or removed.
        let key = "symlink-target-key";
        let path = hsaco_cache_path(&root, key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let outside_file = outside.path().join("outside-target.hsaco");
        let entry = encode_hsaco_cache_entry(key, &fake_elf(0x81, 2048)).unwrap();
        std::fs::write(&outside_file, &entry).unwrap();
        symlink(&outside_file, &path).unwrap();

        assert!(read_hsaco_cache(&path, key).is_none());
        assert!(outside_file.exists());
        assert_eq!(std::fs::read(&outside_file).unwrap(), entry);
        assert!(
            std::fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        write_hsaco_cache(&root, &path, key, &fake_elf(0x82, 2048));
        assert!(
            std::fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read(&outside_file).unwrap(), entry);

        // Symlinked prefix subdirectory must be refused for reads/writes and skipped by LRU.
        let key2 = "symlink-subdir-key";
        let path2 = hsaco_cache_path(&root, key2);
        let outside_dir = outside.path().join("outside-dir");
        std::fs::create_dir_all(&outside_dir).unwrap();
        let outside_cache = outside_dir.join(format!("{key2}.hsaco"));
        let entry2 = encode_hsaco_cache_entry(key2, &fake_elf(0x83, 2048)).unwrap();
        std::fs::write(&outside_cache, &entry2).unwrap();
        symlink(&outside_dir, path2.parent().unwrap()).unwrap();
        assert!(read_hsaco_cache(&path2, key2).is_none());
        write_hsaco_cache(&root, &path2, key2, &fake_elf(0x84, 2048));
        assert_eq!(std::fs::read(&outside_cache).unwrap(), entry2);

        // Add one real cache file so LRU actually runs its deletion loop, then evict to zero.
        let key3 = "real-lru-key";
        let path3 = hsaco_cache_path(&root, key3);
        write_hsaco_cache(&root, &path3, key3, &fake_elf(0x85, 2048));
        assert!(path3.exists());
        evict_hsaco_cache_lru(&root, 0);
        assert!(!path3.exists());
        assert_eq!(std::fs::read(&outside_cache).unwrap(), entry2);
        assert_eq!(std::fs::read(&outside_file).unwrap(), entry);

        // Symlinked cache root is rejected outright.
        let real_root = dir.path().join("real-root");
        std::fs::create_dir_all(&real_root).unwrap();
        let link_root = dir.path().join("link-root");
        symlink(&real_root, &link_root).unwrap();
        let link_key = "symlink-root-key";
        let link_path = hsaco_cache_path(&link_root, link_key);
        write_hsaco_cache(&link_root, &link_path, link_key, &fake_elf(0x86, 2048));
        assert!(!hsaco_cache_path(&real_root, link_key).exists());
        assert!(read_hsaco_cache(&link_path, link_key).is_none());
    }
}
