use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::core::dtype::{CoreError, Result};

/// Default checked-in media model catalog relative to workspace root.
pub const DEFAULT_LOCK_PATH: &str = "catalog/media/models.json";

/// Return whether `s` is a 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelLock {
    pub schema: u32,
    pub models: BTreeMap<String, ModelLockEntry>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelLockEntry {
    pub name: String,
    #[serde(default)]
    pub modality: Option<String>,
    pub repo: String,
    pub revision: String,
    pub license: String,
    #[serde(default)]
    pub files: Vec<LockedFile>,
    #[serde(default)]
    pub loras: BTreeMap<String, LoraSpec>,
}

impl ModelLockEntry {
    /// Return the declared modality (`image`, `video`, `tts`, `stt`), inferring if omitted.
    pub fn modality_str(&self) -> &str {
        if let Some(m) = self.modality.as_deref()
            && !m.is_empty()
        {
            return m;
        }
        if self.files.iter().any(|f| f.role == "asr") {
            "stt"
        } else if self
            .files
            .iter()
            .any(|f| matches!(f.role.as_str(), "backbone" | "codec" | "speaker_encoder"))
        {
            "tts"
        } else if self.files.iter().any(|f| f.role == "audio_vae") {
            "video"
        } else {
            "image"
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LockedFile {
    pub role: String,
    pub repo: String,
    pub revision: String,
    pub path: String,
    pub target: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LoraSpec {
    pub style_id: Option<String>,
    pub trigger: Option<String>,
    #[serde(default = "default_lora_scale")]
    pub scale: f64,
    pub repo: String,
    pub revision: String,
    pub path: String,
    pub target: String,
    pub size: u64,
    pub sha256: String,
}

fn default_lora_scale() -> f64 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LockedArtifact {
    pub model_id: String,
    pub kind: &'static str,
    pub role: String,
    pub repo: String,
    pub revision: String,
    pub path: String,
    pub target: String,
    pub size: u64,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub style_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trigger: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
}

pub fn load_lock(path: &Path) -> Result<ModelLock> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        CoreError::CacheError(format!("failed to read model lock {}: {e}", path.display()))
    })?;
    let lock: ModelLock = serde_json::from_str(&raw).map_err(|e| {
        CoreError::CacheError(format!(
            "failed to parse model lock {}: {e}",
            path.display()
        ))
    })?;
    if lock.schema != 1 {
        return Err(CoreError::CacheError(format!(
            "unsupported model lock schema {} in {}",
            lock.schema,
            path.display()
        )));
    }
    Ok(lock)
}
