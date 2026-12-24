use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, bail};
pub use dubu::serving::{
    DEFAULT_LOCK_PATH, LockedArtifact, LockedFile, LoraSpec, ModelLock, ModelLockEntry,
};
use serde::Serialize;
use sha2::{Digest, Sha256};

pub fn load_lock(path: &Path) -> Result<ModelLock> {
    if path == Path::new(DEFAULT_LOCK_PATH) && !path.try_exists()? {
        let assets: serde_json::Value =
            serde_json::from_str(include_str!("../../media-defaults.json"))?;
        let mut file = tempfile::NamedTempFile::new()?;
        serde_json::to_writer(&mut file, &assets["models.json"])?;
        return dubu::serving::load_lock(file.path()).map_err(Into::into);
    }
    dubu::serving::load_lock(path).map_err(Into::into)
}

#[derive(Debug, Clone, Serialize)]
pub struct ArtifactCheckRecord {
    pub model_id: String,
    pub kind: &'static str,
    pub target: String,
    pub size: u64,
    pub sha256: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_name: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub root: String,
    pub ok: bool,
    pub verified_count: usize,
    pub failure_count: usize,
    pub verified: Vec<ArtifactCheckRecord>,
    pub failures: Vec<ArtifactCheckRecord>,
}

pub fn iter_locked_artifacts(
    lock: &ModelLock,
    models: Option<&[String]>,
) -> Result<Vec<LockedArtifact>> {
    let selected: Option<BTreeSet<&str>> = models.map(|m| m.iter().map(String::as_str).collect());
    if let Some(sel) = &selected {
        let unknown: Vec<&str> = sel
            .iter()
            .copied()
            .filter(|id| !lock.models.contains_key(*id))
            .collect();
        if !unknown.is_empty() {
            bail!("unknown model IDs in lock: {}", unknown.join(", "));
        }
    }

    let mut items = Vec::new();
    for (model_id, entry) in &lock.models {
        if let Some(sel) = &selected
            && !sel.contains(model_id.as_str())
        {
            continue;
        }
        for file_spec in &entry.files {
            items.push(LockedArtifact {
                model_id: model_id.clone(),
                kind: "base",
                role: file_spec.role.clone(),
                repo: file_spec.repo.clone(),
                revision: file_spec.revision.clone(),
                path: file_spec.path.clone(),
                target: file_spec.target.clone(),
                size: file_spec.size,
                sha256: file_spec.sha256.clone(),
                lora_name: None,
                style_id: None,
                trigger: None,
                scale: None,
            });
        }
        for (lora_name, lora_spec) in &entry.loras {
            items.push(LockedArtifact {
                model_id: model_id.clone(),
                kind: "lora",
                role: "lora".to_owned(),
                repo: lora_spec.repo.clone(),
                revision: lora_spec.revision.clone(),
                path: lora_spec.path.clone(),
                target: lora_spec.target.clone(),
                size: lora_spec.size,
                sha256: lora_spec.sha256.clone(),
                lora_name: Some(lora_name.clone()),
                style_id: Some(
                    lora_spec
                        .style_id
                        .clone()
                        .unwrap_or_else(|| lora_name.clone()),
                ),
                trigger: Some(lora_spec.trigger.clone().unwrap_or_default()),
                scale: Some(lora_spec.scale),
            });
        }
    }
    Ok(items)
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub fn verify_file(path: &Path, expected_size: u64, expected_sha256: &str) -> (bool, String) {
    if !path.is_file() {
        return (false, "missing".to_owned());
    }
    let actual_size = match path.metadata() {
        Ok(m) => m.len(),
        Err(_) => return (false, "missing".to_owned()),
    };
    if actual_size != expected_size {
        return (
            false,
            format!("size_mismatch:{actual_size}!={expected_size}"),
        );
    }
    match sha256_file(path) {
        Ok(actual_sha) if actual_sha == expected_sha256 => (true, "ok".to_owned()),
        Ok(actual_sha) => (
            false,
            format!("sha256_mismatch:{actual_sha}!={expected_sha256}"),
        ),
        Err(err) => (false, format!("read_error:{err}")),
    }
}

pub fn verify_model_root(
    root: &Path,
    lock: &ModelLock,
    models: Option<&[String]>,
) -> Result<VerifyReport> {
    let artifacts = iter_locked_artifacts(lock, models)?;
    let mut verified = Vec::new();
    let mut failures = Vec::new();
    for item in artifacts {
        let candidate = root.join(&item.target);
        let (ok, status) = verify_file(&candidate, item.size, &item.sha256);
        let record = ArtifactCheckRecord {
            model_id: item.model_id,
            kind: item.kind,
            target: item.target,
            size: item.size,
            sha256: item.sha256,
            status,
            lora_name: item.lora_name,
        };
        if ok {
            verified.push(record);
        } else {
            failures.push(record);
        }
    }
    Ok(VerifyReport {
        root: root.display().to_string(),
        ok: failures.is_empty(),
        verified_count: verified.len(),
        failure_count: failures.len(),
        verified,
        failures,
    })
}
