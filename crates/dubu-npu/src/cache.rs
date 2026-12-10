use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::thread;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{NpuError, Result};

const ARTIFACT_MAGIC: &[u8; 8] = b"DUBUNPU1";
const ARTIFACT_VERSION: u32 = 1;

/// Key uniquely identifying a compiled NPU binary/context artifact.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NpuArtifactKey {
    pub model_sha256: String,
    pub hw_fingerprint: String,
    pub shape_bucket: String,
    pub quant_tag: String,
}

impl NpuArtifactKey {
    pub fn digest_hex(&self) -> String {
        let mut hasher = Sha256::new();
        for field in [
            &self.model_sha256,
            &self.hw_fingerprint,
            &self.shape_bucket,
            &self.quant_tag,
        ] {
            hasher.update((field.len() as u32).to_le_bytes());
            hasher.update(field.as_bytes());
        }
        hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

/// On-disk header written before the compiled NPU payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuArtifactMetadata {
    pub version: u32,
    pub key: NpuArtifactKey,
    pub payload_len: u64,
    pub payload_sha256: [u8; 32],
}

/// Loaded or freshly compiled NPU binary artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledArtifact {
    pub key: NpuArtifactKey,
    pub payload: Vec<u8>,
}

/// Persistent sidecar cache for compiled NPU context binaries (`<hash>.dubu-npu`),
/// bounded by `max_bytes` with oldest-modified LRU disk eviction.
#[derive(Debug, Clone)]
pub struct NpuArtifactCache {
    dir: PathBuf,
    max_bytes: u64,
}

impl NpuArtifactCache {
    pub const DEFAULT_MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;

    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            max_bytes: Self::DEFAULT_MAX_BYTES,
        }
    }

    pub fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    pub fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// Total bytes occupied by `.dubu-npu` artifacts currently on disk.
    pub fn total_bytes(&self) -> u64 {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return 0;
        };
        entries
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("dubu-npu"))
            .filter_map(|e| e.metadata().ok())
            .map(|m| m.len())
            .sum()
    }

    fn evict_if_needed(&self, keep: Option<&Path>) {
        if self.max_bytes == 0 {
            return;
        }
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut files: Vec<(PathBuf, u64, std::time::SystemTime)> = entries
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("dubu-npu"))
            .filter_map(|p| {
                let meta = fs::metadata(&p).ok()?;
                let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                Some((p, meta.len(), mtime))
            })
            .collect();

        let mut total: u64 = files.iter().map(|(_, len, _)| *len).sum();
        if total <= self.max_bytes {
            return;
        }
        files.sort_by_key(|(_, _, mtime)| *mtime);
        for (path, len, _) in files {
            if total <= self.max_bytes {
                break;
            }
            if keep.is_some_and(|k| k == path.as_path()) {
                continue;
            }
            if fs::remove_file(&path).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }

    pub fn default_cache_dir() -> PathBuf {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
            && !xdg.is_empty()
        {
            return PathBuf::from(xdg).join("dubu").join("npu");
        }
        if let Ok(local) = std::env::var("LOCALAPPDATA")
            && !local.is_empty()
        {
            return PathBuf::from(local).join("dubu").join("npu");
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.is_empty()
        {
            return PathBuf::from(home).join(".cache").join("dubu").join("npu");
        }
        std::env::temp_dir().join("dubu-npu-cache")
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn path_for(&self, key: &NpuArtifactKey) -> PathBuf {
        self.dir.join(format!("{}.dubu-npu", key.digest_hex()))
    }

    pub fn get(&self, key: &NpuArtifactKey) -> Result<Option<CompiledArtifact>> {
        let path = self.path_for(key);
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read(&path)
            .map_err(|e| NpuError::CacheError(format!("read {}: {e}", path.display())))?;
        if raw.len() < 12 {
            return Err(NpuError::CacheError(format!(
                "corrupt npu artifact {} (too short)",
                path.display()
            )));
        }
        if &raw[0..8] != ARTIFACT_MAGIC {
            return Err(NpuError::CacheError(format!(
                "invalid npu artifact magic in {}",
                path.display()
            )));
        }
        let meta_len = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        if 12 + meta_len > raw.len() {
            return Err(NpuError::CacheError(format!(
                "truncated metadata in {}",
                path.display()
            )));
        }
        let meta: NpuArtifactMetadata = serde_json::from_slice(&raw[12..12 + meta_len])
            .map_err(|e| NpuError::CacheError(format!("parse metadata {}: {e}", path.display())))?;
        if meta.version != ARTIFACT_VERSION || &meta.key != key {
            return Ok(None);
        }
        let payload = &raw[12 + meta_len..];
        if payload.len() as u64 != meta.payload_len {
            return Err(NpuError::CacheError(format!(
                "payload length mismatch in {}",
                path.display()
            )));
        }
        let digest: [u8; 32] = Sha256::digest(payload).into();
        if digest != meta.payload_sha256 {
            return Err(NpuError::CacheError(format!(
                "payload sha256 checksum mismatch in {}",
                path.display()
            )));
        }
        Ok(Some(CompiledArtifact {
            key: meta.key,
            payload: payload.to_vec(),
        }))
    }

    pub fn put(&self, artifact: &CompiledArtifact) -> Result<PathBuf> {
        fs::create_dir_all(&self.dir)
            .map_err(|e| NpuError::CacheError(format!("mkdir {}: {e}", self.dir.display())))?;
        let digest: [u8; 32] = Sha256::digest(&artifact.payload).into();
        let meta = NpuArtifactMetadata {
            version: ARTIFACT_VERSION,
            key: artifact.key.clone(),
            payload_len: artifact.payload.len() as u64,
            payload_sha256: digest,
        };
        let meta_bytes = serde_json::to_vec(&meta)
            .map_err(|e| NpuError::CacheError(format!("serialize metadata: {e}")))?;
        let path = self.path_for(&artifact.key);
        let tmp = path.with_extension("dubu-npu.tmp");
        {
            let mut f = fs::File::create(&tmp)
                .map_err(|e| NpuError::CacheError(format!("create {}: {e}", tmp.display())))?;
            f.write_all(ARTIFACT_MAGIC)
                .and_then(|()| f.write_all(&(meta_bytes.len() as u32).to_le_bytes()))
                .and_then(|()| f.write_all(&meta_bytes))
                .and_then(|()| f.write_all(&artifact.payload))
                .and_then(|()| f.sync_all())
                .map_err(|e| NpuError::CacheError(format!("write {}: {e}", tmp.display())))?;
        }
        fs::rename(&tmp, &path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            NpuError::CacheError(format!("commit {}: {e}", path.display()))
        })?;
        self.evict_if_needed(Some(&path));
        Ok(path)
    }
}

/// Non-blocking NPU artifact compiler: hits cache immediately on warm start, or compiles in a background
/// thread while the GPU serves requests immediately (`wait_compile = false`).
pub struct BackgroundCompiler {
    slot: Arc<RwLock<Option<CompiledArtifact>>>,
    last_error: Arc<RwLock<Option<String>>>,
    cache_hit: bool,
}

impl BackgroundCompiler {
    pub fn start<F>(
        cache: NpuArtifactCache,
        key: NpuArtifactKey,
        wait_compile: bool,
        compile_fn: F,
    ) -> Self
    where
        F: FnOnce() -> Result<Vec<u8>> + Send + 'static,
    {
        let slot = Arc::new(RwLock::new(None));
        let last_error = Arc::new(RwLock::new(None));

        if let Ok(Some(hit)) = cache.get(&key) {
            *slot.write().unwrap() = Some(hit);
            return Self {
                slot,
                last_error,
                cache_hit: true,
            };
        }

        let slot_bg = Arc::clone(&slot);
        let err_bg = Arc::clone(&last_error);
        let run = move || match compile_fn() {
            Ok(payload) => {
                let artifact = CompiledArtifact {
                    key: key.clone(),
                    payload,
                };
                if let Err(e) = cache.put(&artifact) {
                    tracing::warn!(error = %e, "failed to persist compiled NPU artifact");
                }
                *slot_bg.write().unwrap() = Some(artifact);
            }
            Err(e) => {
                *err_bg.write().unwrap() = Some(e.to_string());
            }
        };

        if wait_compile {
            run();
        } else {
            let _ = thread::Builder::new()
                .name("dubu-npu-compile".into())
                .spawn(run);
        }

        Self {
            slot,
            last_error,
            cache_hit: false,
        }
    }

    pub fn is_cache_hit(&self) -> bool {
        self.cache_hit
    }

    pub fn try_get(&self) -> Option<CompiledArtifact> {
        self.slot.read().unwrap().clone()
    }

    pub fn error(&self) -> Option<String> {
        self.last_error.read().unwrap().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn artifact_cache_roundtrip_and_tamper_detection() {
        let dir = std::env::temp_dir().join("dubu_npu_cache_unit_test");
        let _ = fs::remove_dir_all(&dir);
        let cache = NpuArtifactCache::new(&dir);
        let key = NpuArtifactKey {
            model_sha256: "abc123".into(),
            hw_fingerprint: "v81".into(),
            shape_bucket: "m64".into(),
            quant_tag: "q8_0".into(),
        };
        assert!(cache.get(&key).unwrap().is_none());

        let art = CompiledArtifact {
            key: key.clone(),
            payload: vec![1, 2, 3, 4, 5, 6, 7, 8],
        };
        let written = cache.put(&art).unwrap();
        let loaded = cache.get(&key).unwrap().expect("expected cache hit");
        assert_eq!(loaded, art);

        // Corrupt last byte -> checksum error.
        let mut raw = fs::read(&written).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&written, &raw).unwrap();
        assert!(matches!(cache.get(&key), Err(NpuError::CacheError(_))));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_compiler_non_blocking_swap_and_warm_hit() {
        let dir = std::env::temp_dir().join("dubu_npu_bg_compile_test");
        let _ = fs::remove_dir_all(&dir);
        let cache = NpuArtifactCache::new(&dir);
        let key = NpuArtifactKey {
            model_sha256: "model_x".into(),
            hw_fingerprint: "xdna2".into(),
            shape_bucket: "m128".into(),
            quant_tag: "q4_0".into(),
        };

        let bg = BackgroundCompiler::start(cache.clone(), key.clone(), false, || {
            thread::sleep(Duration::from_millis(25));
            Ok(b"compiled-xclbin-bytes".to_vec())
        });
        assert!(!bg.is_cache_hit());

        let deadline = Instant::now() + Duration::from_secs(3);
        let compiled = loop {
            if let Some(a) = bg.try_get() {
                break a;
            }
            assert!(Instant::now() < deadline, "background compiler timed out");
            thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(compiled.payload, b"compiled-xclbin-bytes");

        // Second start hits disk cache synchronously without invoking compile_fn.
        let warm = BackgroundCompiler::start(cache, key, false, || {
            panic!("warm cache hit must not recompile");
        });
        assert!(warm.is_cache_hit());
        assert_eq!(warm.try_get().unwrap().payload, b"compiled-xclbin-bytes");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn artifact_cache_evicts_oldest_entries_beyond_max_bytes() {
        let dir = std::env::temp_dir().join("dubu_npu_cache_evict_test");
        let _ = fs::remove_dir_all(&dir);
        let cache = NpuArtifactCache::new(&dir).with_max_bytes(220);

        let k1 = NpuArtifactKey {
            model_sha256: "m1".into(),
            hw_fingerprint: "fp".into(),
            shape_bucket: "m64".into(),
            quant_tag: "q8_0".into(),
        };
        let k2 = NpuArtifactKey {
            model_sha256: "m2".into(),
            hw_fingerprint: "fp".into(),
            shape_bucket: "m64".into(),
            quant_tag: "q8_0".into(),
        };

        cache
            .put(&CompiledArtifact {
                key: k1.clone(),
                payload: vec![1u8; 64],
            })
            .unwrap();
        thread::sleep(Duration::from_millis(20));
        cache
            .put(&CompiledArtifact {
                key: k2.clone(),
                payload: vec![2u8; 64],
            })
            .unwrap();

        assert!(cache.get(&k1).unwrap().is_none(), "oldest artifact evicted");
        assert!(
            cache.get(&k2).unwrap().is_some(),
            "newest artifact retained"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
