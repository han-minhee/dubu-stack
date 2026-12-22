use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::Value;

#[derive(Debug, Clone, Serialize)]
pub struct CatalogReport {
    pub ok: bool,
    pub layout: &'static str,
    pub models_checked: usize,
    pub profiles_checked: usize,
    pub media_models_checked: usize,
    pub errors: Vec<String>,
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_hex40(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Supports both the new normalized layout (`catalog/models/*.json` + `catalog/media/models.json`)
/// during Phase 1 and the legacy layout (`catalog/generation.json` + `catalog/recipes/*.json` +
/// `catalog/media/lock.json`) until Phase 2 completes.
pub fn verify_catalog(root: &Path) -> Result<CatalogReport> {
    let catalog_dir = root.join("catalog");
    let models_dir = catalog_dir.join("models");
    if models_dir.is_dir() {
        verify_normalized_catalog(&catalog_dir)
    } else {
        verify_legacy_catalog(&catalog_dir)
    }
}

fn verify_normalized_catalog(catalog_dir: &Path) -> Result<CatalogReport> {
    let mut errors = Vec::new();
    let mut models_checked = 0usize;
    let mut profiles_checked = 0usize;
    let mut media_models_checked = 0usize;

    let models_dir = catalog_dir.join("models");
    let mut model_variants: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for entry in fs::read_dir(&models_dir)? {
        let path = entry?.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_owned();
        let val: Value = match fs::read_to_string(&path)
            .with_context(|| format!("read {}", path.display()))
            .and_then(|raw| serde_json::from_str(&raw).map_err(Into::into))
        {
            Ok(v) => v,
            Err(err) => {
                errors.push(format!("{}: {err}", path.display()));
                continue;
            }
        };
        models_checked += 1;
        let id = val.get("id").and_then(Value::as_str).unwrap_or("");
        if id != stem {
            errors.push(format!(
                "{}: id '{id}' does not match filename '{stem}'",
                path.display()
            ));
        }
        let mut variants = BTreeSet::new();
        if let Some(vars) = val.get("variants").and_then(Value::as_object) {
            for (vname, vobj) in vars {
                variants.insert(vname.clone());
                if let Some(files) = vobj.get("files").and_then(Value::as_array) {
                    for f in files {
                        let sha = f.get("sha256").and_then(Value::as_str).unwrap_or("");
                        if !is_hex64(sha) {
                            errors.push(format!(
                                "{}: variant '{vname}' file missing valid 64-hex sha256",
                                path.display()
                            ));
                        }
                        if let Some(rev) = f.get("revision").and_then(Value::as_str)
                            && !is_hex40(rev)
                        {
                            errors.push(format!(
                                "{}: variant '{vname}' file has non-40-hex revision '{rev}'",
                                path.display()
                            ));
                        }
                    }
                }
            }
        }
        model_variants.insert(stem, variants);
    }

    let profiles_dir = catalog_dir.join("profiles");
    if profiles_dir.is_dir() {
        for entry in fs::read_dir(&profiles_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let val: Value = match fs::read_to_string(&path)
                .with_context(|| format!("read {}", path.display()))
                .and_then(|raw| serde_json::from_str(&raw).map_err(Into::into))
            {
                Ok(v) => v,
                Err(err) => {
                    errors.push(format!("{}: {err}", path.display()));
                    continue;
                }
            };
            profiles_checked += 1;
            if let Some(models) = val.get("models").and_then(Value::as_array) {
                for entry in models {
                    let mid = entry.get("id").and_then(Value::as_str).unwrap_or("");
                    let Some(vars) = model_variants.get(mid) else {
                        errors.push(format!(
                            "{}: references unknown model '{mid}'",
                            path.display()
                        ));
                        continue;
                    };
                    if let Some(variant) = entry.get("variant").and_then(Value::as_str)
                        && !vars.contains(variant)
                    {
                        errors.push(format!(
                            "{}: model '{mid}' references unknown variant '{variant}'",
                            path.display()
                        ));
                    }
                }
            } else {
                errors.push(format!("{}: missing models array", path.display()));
            }
        }
    }

    let media_path = catalog_dir.join("media").join("models.json");
    if media_path.is_file() {
        let val: Value = serde_json::from_str(&fs::read_to_string(&media_path)?)?;
        if let Some(models) = val.get("models").and_then(Value::as_object) {
            media_models_checked = models.len();
            for (mid, mobj) in models {
                if let Some(files) = mobj.get("files").and_then(Value::as_array) {
                    for f in files {
                        let sha = f.get("sha256").and_then(Value::as_str).unwrap_or("");
                        if !is_hex64(sha) {
                            errors.push(format!(
                                "{}: media model '{mid}' file missing valid 64-hex sha256",
                                media_path.display()
                            ));
                        }
                    }
                }
            }
        }
    } else {
        errors.push(format!("missing {}", media_path.display()));
    }

    Ok(CatalogReport {
        ok: errors.is_empty(),
        layout: "normalized",
        models_checked,
        profiles_checked,
        media_models_checked,
        errors,
    })
}

fn verify_legacy_catalog(catalog_dir: &Path) -> Result<CatalogReport> {
    let mut errors = Vec::new();
    let mut models_checked = 0usize;
    let mut profiles_checked = 0usize;
    let mut media_models_checked = 0usize;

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
            let val: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
            if val.is_object() {
                models_checked += 1;
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    recipe_ids.insert(stem.to_owned());
                    if !generation.is_empty() && !generation.contains(stem) {
                        errors.push(format!(
                            "{}: recipe '{stem}' missing from generation.json",
                            path.display()
                        ));
                    }
                }
            }
        }
        for id in &generation {
            if !recipe_ids.contains(id) {
                errors.push(format!(
                    "{}: generation model '{id}' missing recipe",
                    generation_path.display()
                ));
            }
        }
    }

    let profiles_dir = catalog_dir.join("profiles");
    if profiles_dir.is_dir() {
        for entry in fs::read_dir(&profiles_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let val: Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
            if val.get("models").and_then(Value::as_array).is_some() {
                profiles_checked += 1;
            } else {
                errors.push(format!("{}: missing models array", path.display()));
            }
        }
    }

    let lock_path = catalog_dir.join("media").join("lock.json");
    if lock_path.is_file() {
        let val: Value = serde_json::from_str(&fs::read_to_string(&lock_path)?)?;
        if let Some(models) = val.get("models").and_then(Value::as_object) {
            media_models_checked = models.len();
        }
    }

    Ok(CatalogReport {
        ok: errors.is_empty(),
        layout: "legacy",
        models_checked,
        profiles_checked,
        media_models_checked,
        errors,
    })
}
