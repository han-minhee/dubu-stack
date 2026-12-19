use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use dubu_media::is_hex64;
use dubu_media::models::load_lock;
use serde::Serialize;
use serde_json::Value;

#[derive(Debug, Clone, Serialize)]
pub struct CatalogReport {
    pub ok: bool,
    pub recipes_checked: usize,
    pub profiles_checked: usize,
    pub media_lock_models: usize,
    pub heretic_config_present: bool,
    pub errors: Vec<String>,
}

pub fn verify_catalog(root: &Path) -> Result<CatalogReport> {
    let catalog_dir = root.join("catalog");
    let mut errors = Vec::new();
    let mut recipes_checked = 0usize;
    let mut profiles_checked = 0usize;

    let generation_path = catalog_dir.join("generation.json");
    let generation: BTreeSet<String> = match fs::read_to_string(&generation_path)
        .with_context(|| format!("read {}", generation_path.display()))
        .and_then(|raw| serde_json::from_str::<BTreeSet<String>>(&raw).map_err(Into::into))
    {
        Ok(set) => {
            if set.is_empty() {
                errors.push(format!("{}: must not be empty", generation_path.display()));
            }
            set
        }
        Err(err) => {
            errors.push(format!("{}: {err}", generation_path.display()));
            BTreeSet::new()
        }
    };

    let recipes_dir = catalog_dir.join("recipes");
    let mut recipe_ids = BTreeSet::new();
    if recipes_dir.is_dir() {
        for entry in fs::read_dir(&recipes_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            match fs::read_to_string(&path)
                .with_context(|| format!("read {}", path.display()))
                .and_then(|raw| serde_json::from_str::<Value>(&raw).map_err(Into::into))
            {
                Ok(val) if val.is_object() => {
                    recipes_checked += 1;
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                        recipe_ids.insert(stem.to_owned());
                        if !generation.is_empty() && !generation.contains(stem) {
                            errors.push(format!(
                                "{}: recipe '{stem}' is not listed in catalog/generation.json",
                                path.display()
                            ));
                        }
                    }
                }
                Ok(_) => errors.push(format!("{}: expected JSON object", path.display())),
                Err(err) => errors.push(format!("{}: {err}", path.display())),
            }
        }
        for id in &generation {
            if !recipe_ids.contains(id) {
                errors.push(format!(
                    "{}: generation model '{id}' is missing catalog/recipes/{id}.json",
                    generation_path.display()
                ));
            }
        }
    } else {
        errors.push(format!(
            "missing recipes directory {}",
            recipes_dir.display()
        ));
    }

    let profiles_dir = catalog_dir.join("profiles");
    if profiles_dir.is_dir() {
        for entry in fs::read_dir(&profiles_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            match fs::read_to_string(&path)
                .with_context(|| format!("read {}", path.display()))
                .and_then(|raw| serde_json::from_str::<Value>(&raw).map_err(Into::into))
            {
                Ok(val) => {
                    if let Some(obj) = val.as_object() {
                        if let Some(schema) = obj.get("schema").and_then(Value::as_u64)
                            && schema != 1
                        {
                            errors.push(format!("{}: unsupported schema {schema}", path.display()));
                        }
                        if let Some(models) = obj.get("models") {
                            if let Some(arr) = models.as_array().filter(|a| !a.is_empty()) {
                                for model in arr {
                                    let model_id = model
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .unwrap_or("<unknown>");
                                    if model.get("kind").and_then(Value::as_str)
                                        == Some("generation")
                                        && !generation.is_empty()
                                        && !generation.contains(model_id)
                                    {
                                        errors.push(format!(
                                            "{}: generation model '{model_id}' is not listed in catalog/generation.json",
                                            path.display()
                                        ));
                                    }
                                    if let Some(files) =
                                        model.get("files").and_then(Value::as_array)
                                    {
                                        for file in files {
                                            let sha = file
                                                .get("sha256")
                                                .and_then(Value::as_str)
                                                .unwrap_or("");
                                            let bytes = file
                                                .get("bytes")
                                                .and_then(Value::as_u64)
                                                .unwrap_or(0);
                                            if !is_hex64(sha) || bytes == 0 {
                                                errors.push(format!(
                                                    "{}: invalid file digest or size for {model_id}",
                                                    path.display()
                                                ));
                                            }
                                        }
                                    } else {
                                        errors.push(format!(
                                            "{}: {model_id} missing files array",
                                            path.display()
                                        ));
                                    }
                                }
                            } else {
                                errors.push(format!(
                                    "{}: models must be a non-empty array",
                                    path.display()
                                ));
                            }
                        }
                        profiles_checked += 1;
                    } else {
                        errors.push(format!("{}: expected JSON object", path.display()));
                    }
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

    let lock_path = catalog_dir.join("media").join("lock.json");
    let mut media_lock_models = 0usize;
    match load_lock(&lock_path) {
        Ok(lock) => {
            media_lock_models = lock.models.len();
            if media_lock_models == 0 {
                errors.push(format!("{}: no models declared", lock_path.display()));
            }
            for required_modality in ["image", "video", "tts", "stt"] {
                if !lock
                    .models
                    .values()
                    .any(|entry| entry.modality_str() == required_modality)
                {
                    errors.push(format!(
                        "{}: missing any {required_modality} model declaration",
                        lock_path.display()
                    ));
                }
            }
            for (model_id, entry) in &lock.models {
                for f in &entry.files {
                    if !is_hex64(&f.sha256) || f.size == 0 {
                        errors.push(format!(
                            "{}: invalid file digest or size for {model_id}/{}",
                            lock_path.display(),
                            f.target
                        ));
                    }
                }
                for (lora_id, l) in &entry.loras {
                    if !is_hex64(&l.sha256) || l.size == 0 {
                        errors.push(format!(
                            "{}: invalid lora digest or size for {model_id}/{lora_id}",
                            lock_path.display()
                        ));
                    }
                }
            }
        }
        Err(err) => errors.push(format!("{}: {err}", lock_path.display())),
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

    let heretic_cfg = catalog_dir.join("heretic").join("config.toml");
    let heretic_config_present = heretic_cfg.is_file()
        && fs::read_to_string(&heretic_cfg).is_ok_and(|s| !s.trim().is_empty());
    if !heretic_config_present {
        errors.push(format!("missing or empty {}", heretic_cfg.display()));
    }

    Ok(CatalogReport {
        ok: errors.is_empty(),
        recipes_checked,
        profiles_checked,
        media_lock_models,
        heretic_config_present,
        errors,
    })
}
