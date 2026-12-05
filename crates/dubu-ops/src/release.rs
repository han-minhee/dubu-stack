use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::catalog::verify_catalog;

#[derive(Debug, Clone, Serialize)]
pub struct ReleaseCheckReport {
    pub ok: bool,
    pub workspace_version: String,
    pub crate_versions: BTreeMap<String, String>,
    pub cosign_pub_present: bool,
    pub catalog_ok: bool,
    pub errors: Vec<String>,
}

fn parse_quoted_toml_value(line: &str) -> Option<String> {
    let (_, rhs) = line.split_once('=')?;
    let trimmed = rhs.trim();
    let stripped = trimmed.strip_prefix('"')?.strip_suffix('"')?;
    Some(stripped.to_owned())
}

fn extract_workspace_version(cargo_toml: &str) -> Option<String> {
    let mut in_ws_pkg = false;
    for raw_line in cargo_toml.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') {
            in_ws_pkg = line == "[workspace.package]";
            continue;
        }
        if in_ws_pkg && line.starts_with("version") && !line.starts_with("version.") {
            return parse_quoted_toml_value(line);
        }
    }
    None
}

fn extract_crate_version(cargo_toml: &str) -> Option<String> {
    let mut in_pkg = false;
    for raw_line in cargo_toml.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') {
            in_pkg = line == "[package]";
            continue;
        }
        if in_pkg {
            if line.starts_with("version.workspace") && line.contains("true") {
                return Some("workspace".to_owned());
            }
            if line.starts_with("version") && !line.starts_with("version.") {
                return parse_quoted_toml_value(line);
            }
        }
    }
    None
}

pub fn check_release_readiness(root: &Path) -> Result<ReleaseCheckReport> {
    let mut errors = Vec::new();
    let root_manifest = fs::read_to_string(root.join("Cargo.toml"))
        .with_context(|| format!("read {}", root.join("Cargo.toml").display()))?;
    let workspace_version = extract_workspace_version(&root_manifest)
        .context("root Cargo.toml missing [workspace.package].version")?;

    let mut crate_versions = BTreeMap::new();
    let crates_dir = root.join("crates");
    for entry in fs::read_dir(&crates_dir)? {
        let path = entry?.path();
        if !path.is_dir() {
            continue;
        }
        let manifest_path = path.join("Cargo.toml");
        if !manifest_path.is_file() {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_owned();
        let text = fs::read_to_string(&manifest_path)?;
        match extract_crate_version(&text) {
            Some(v) if v == "workspace" => {
                crate_versions.insert(name, workspace_version.clone());
            }
            Some(v) if v == workspace_version => {
                crate_versions.insert(name, v);
            }
            Some(v) => {
                errors.push(format!(
                    "{}: version {v} differs from workspace {workspace_version}",
                    manifest_path.display()
                ));
                crate_versions.insert(name, v);
            }
            None => errors.push(format!(
                "{}: missing package version",
                manifest_path.display()
            )),
        }
    }

    let cosign_path = root.join("keys").join("cosign.pub");
    let cosign_pub_present = cosign_path.is_file()
        && fs::read_to_string(&cosign_path).is_ok_and(|s| !s.trim().is_empty());
    if !cosign_pub_present {
        errors.push(format!(
            "missing cosign public key {}",
            cosign_path.display()
        ));
    }

    let catalog_report = verify_catalog(root)?;
    errors.extend(catalog_report.errors);

    Ok(ReleaseCheckReport {
        ok: errors.is_empty(),
        workspace_version,
        crate_versions,
        cosign_pub_present,
        catalog_ok: catalog_report.ok,
        errors,
    })
}
