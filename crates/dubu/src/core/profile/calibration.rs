use crate::core::dtype::{CoreError, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

/// Persisted first-run STREAM & autotuning calibration per `(fingerprint, backend)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareCalibration {
    pub schema_version: u32,
    pub fingerprint: String,
    pub adapter_name: String,
    pub measured_stream_read_gbs: f64,
    pub measured_stream_copy_gbs: f64,
    #[serde(default)]
    pub dense_gemv_max_batch: Option<usize>,
    #[serde(default)]
    pub q4k_ksplit: Option<u32>,
    #[serde(default)]
    pub kv_row_pad_bytes: Option<usize>,
}
impl HardwareCalibration {
    pub const CURRENT_SCHEMA_VERSION: u32 = 1;

    pub fn cache_dir() -> Option<PathBuf> {
        #[cfg(target_os = "windows")]
        {
            std::env::var_os("LOCALAPPDATA")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(|root| PathBuf::from(root).join("dubu").join("hw"))
        }
        #[cfg(not(target_os = "windows"))]
        {
            if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
                return Some(PathBuf::from(xdg).join("dubu").join("hw"));
            }
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join(".cache").join("dubu").join("hw"))
        }
    }

    pub fn sanitized_fingerprint(fingerprint: &str) -> String {
        let s: String = fingerprint
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        if s.is_empty() {
            "unknown".to_owned()
        } else {
            s
        }
    }

    pub fn cache_path(fingerprint: &str) -> Option<PathBuf> {
        Self::cache_dir()
            .map(|dir| dir.join(format!("{}.json", Self::sanitized_fingerprint(fingerprint))))
    }

    pub fn load_from_path(path: &std::path::Path) -> Option<Self> {
        let text = fs::read_to_string(path).ok()?;
        let cal: Self = serde_json::from_str(&text).ok()?;
        if cal.schema_version != Self::CURRENT_SCHEMA_VERSION {
            return None;
        }
        Some(cal)
    }

    pub fn load_cached(fingerprint: &str) -> Option<Self> {
        let path = Self::cache_path(fingerprint)?;
        Self::load_from_path(&path)
    }

    pub fn save_to_path(&self, path: &std::path::Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                CoreError::CacheError(format!(
                    "create hw calibration dir {}: {e}",
                    parent.display()
                ))
            })?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| CoreError::CacheError(format!("serialize hw calibration: {e}")))?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json).map_err(|e| {
            CoreError::CacheError(format!("write hw calibration {}: {e}", tmp.display()))
        })?;
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            CoreError::CacheError(format!("commit hw calibration {}: {e}", path.display()))
        })?;
        Ok(())
    }

    pub fn save_cached(&self) -> Result<PathBuf> {
        let path = Self::cache_path(&self.fingerprint).ok_or_else(|| {
            CoreError::CacheError("unable to determine hw calibration cache directory".into())
        })?;
        self.save_to_path(&path)?;
        Ok(path)
    }
}
