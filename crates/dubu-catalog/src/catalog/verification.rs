use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use dubu_core::core::media_lock::{is_hex64, load_lock};
use serde::Serialize;
use serde_json::Value;

use crate::catalog::profile::{Manifest, load_model_docs, validate_artifact};

#[derive(Debug, Clone, Serialize)]
pub struct CatalogReport {
    pub ok: bool,
    pub models_checked: usize,
    pub profiles_checked: usize,
    pub media_models_checked: usize,
    pub errors: Vec<String>,
}

pub fn verify_catalog(root: &Path) -> Result<CatalogReport> {
    let catalog_dir = root.join("catalog");
    let mut errors = Vec::new();
    let mut profiles_checked = 0usize;

    let models_dir = catalog_dir.join("models");
    let model_docs = match load_model_docs(&models_dir) {
        Ok(docs) => docs,
        Err(err) => {
            errors.push(format!("{}: {err}", models_dir.display()));
            Default::default()
        }
    };
    let models_checked = model_docs.len();
    for (id, doc) in &model_docs {
        if let Some(dv) = doc.default_variant.as_deref()
            && !doc.variants.contains_key(dv)
        {
            errors.push(format!(
                "model '{id}': default_variant '{dv}' does not exist in variants"
            ));
        }
        if doc.variants.is_empty() {
            errors.push(format!("model '{id}' declares no variants"));
        }
        for (vname, variant) in &doc.variants {
            if variant.files.is_empty() {
                errors.push(format!("model '{id}/{vname}' has no files"));
            }
            let total_bytes = match variant.checked_total_bytes() {
                Ok(total) => total,
                Err(_) => {
                    errors.push(format!("model '{id}/{vname}': byte total overflow"));
                    continue;
                }
            };
            let lazy_ok = match variant.lazy_table_bytes {
                Some(size) => variant.lazy_table && size > 0 && size < total_bytes,
                None => !variant.lazy_table,
            };
            if !lazy_ok {
                errors.push(format!(
                    "model '{id}/{vname}': invalid lazy_table / lazy_table_bytes invariant (lazy_table={}, lazy_table_bytes={:?}, total_bytes={total_bytes})",
                    variant.lazy_table, variant.lazy_table_bytes
                ));
            }
            for f in &variant.files {
                if let Err(err) = validate_artifact(f) {
                    errors.push(format!("model '{id}/{vname}': {}: {err}", f.path));
                }
            }
        }
    }

    let profiles_dir = catalog_dir.join("profiles");
    let mut seen_profiles = BTreeSet::new();
    if profiles_dir.is_dir() {
        for entry in fs::read_dir(&profiles_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_owned();
            let raw = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
            let val: Value = match serde_json::from_slice(&raw) {
                Ok(v) => v,
                Err(err) => {
                    errors.push(format!("{}: {err}", path.display()));
                    continue;
                }
            };
            let nodes = val.get("nodes").and_then(Value::as_u64).unwrap_or(1) as usize;
            match Manifest::parse_with_models(&raw, &model_docs, nodes, true) {
                Ok(manifest) => {
                    if manifest.profile.as_deref() != Some(stem.as_str()) {
                        errors.push(format!(
                            "{}: profile '{:?}' does not match filename '{stem}'",
                            path.display(),
                            manifest.profile
                        ));
                    }
                    seen_profiles.insert(stem);
                    profiles_checked += 1;
                }
                Err(err) => errors.push(format!("{}: {err}", path.display())),
            }
        }
    } else {
        errors.push(format!(
            "missing profiles directory {}",
            profiles_dir.display()
        ));
    }

    let media_path = catalog_dir.join("media").join("models.json");
    let mut media_models_checked = 0usize;
    match load_lock(&media_path) {
        Ok(lock) => {
            media_models_checked = lock.models.len();
            if media_models_checked == 0 {
                errors.push(format!("{}: no models declared", media_path.display()));
            }
            for required_modality in ["image", "video", "tts", "stt"] {
                if !lock
                    .models
                    .values()
                    .any(|entry| entry.modality_str() == required_modality)
                {
                    errors.push(format!(
                        "{}: missing any {required_modality} model declaration",
                        media_path.display()
                    ));
                }
            }
            for (model_id, entry) in &lock.models {
                for f in &entry.files {
                    if !is_hex64(&f.sha256) || f.size == 0 {
                        errors.push(format!(
                            "{}: invalid file digest or size for {model_id}/{}",
                            media_path.display(),
                            f.target
                        ));
                    }
                }
                for (lora_id, l) in &entry.loras {
                    if !is_hex64(&l.sha256) || l.size == 0 {
                        errors.push(format!(
                            "{}: invalid lora digest or size for {model_id}/{lora_id}",
                            media_path.display()
                        ));
                    }
                }
            }
        }
        Err(err) => errors.push(format!("{}: {err}", media_path.display())),
    }

    let workflows_dir = catalog_dir.join("media").join("workflows");
    if workflows_dir.is_dir() {
        let mut workflow_count = 0usize;
        for entry in fs::read_dir(&workflows_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            match fs::read_to_string(&path)
                .with_context(|| format!("read {}", path.display()))
                .and_then(|raw| serde_json::from_str::<Value>(&raw).map_err(Into::into))
            {
                Ok(Value::Object(obj)) if !obj.is_empty() => workflow_count += 1,
                Ok(_) => errors.push(format!(
                    "{}: expected non-empty JSON object",
                    path.display()
                )),
                Err(err) => errors.push(format!("{}: {err}", path.display())),
            }
        }
        if workflow_count == 0 {
            errors.push(format!(
                "{}: no workflow JSON templates found",
                workflows_dir.display()
            ));
        }
    } else {
        errors.push(format!(
            "missing workflows directory {}",
            workflows_dir.display()
        ));
    }

    Ok(CatalogReport {
        ok: errors.is_empty(),
        models_checked,
        profiles_checked,
        media_models_checked,
        errors,
    })
}
