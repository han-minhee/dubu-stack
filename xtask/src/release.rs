use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;

use dubu::tooling::catalog::verification::verify_catalog;

#[derive(Debug, Clone, Serialize)]
pub struct ReleaseCheckReport {
    pub ok: bool,
    pub workspace_version: String,
    pub crate_versions: BTreeMap<String, String>,
    pub cosign_pub_present: bool,
    pub catalog_ok: bool,
    pub docs_ok: bool,
    pub errors: Vec<String>,
}

pub fn check_release_readiness(root: &Path) -> Result<ReleaseCheckReport> {
    let mut errors = Vec::new();
    let root_manifest_path = root.join("Cargo.toml");
    let root_manifest: toml::Value = toml::from_str(
        &fs::read_to_string(&root_manifest_path)
            .with_context(|| format!("read {}", root_manifest_path.display()))?,
    )
    .with_context(|| format!("parse {}", root_manifest_path.display()))?;

    let workspace_version = root_manifest
        .get("workspace")
        .and_then(|w| w.get("package"))
        .and_then(|p| p.get("version"))
        .and_then(toml::Value::as_str)
        .context("root Cargo.toml missing [workspace.package].version")?
        .to_owned();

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
        let doc: toml::Value = toml::from_str(&fs::read_to_string(&manifest_path)?)
            .with_context(|| format!("parse {}", manifest_path.display()))?;
        let pkg = doc.get("package");
        let version_val = pkg.and_then(|p| p.get("version"));
        match version_val {
            Some(toml::Value::Table(t))
                if t.get("workspace").and_then(toml::Value::as_bool) == Some(true) =>
            {
                crate_versions.insert(name, workspace_version.clone());
            }
            Some(toml::Value::String(v)) if v == &workspace_version => {
                crate_versions.insert(name, v.clone());
            }
            Some(toml::Value::String(v)) => {
                errors.push(format!(
                    "{}: version {v} differs from workspace {workspace_version}",
                    manifest_path.display()
                ));
                crate_versions.insert(name, v.clone());
            }
            _ => errors.push(format!(
                "{}: missing package version",
                manifest_path.display()
            )),
        }
        for key in ["edition", "rust-version", "license", "repository"] {
            let inherits = pkg
                .and_then(|p| p.get(key))
                .and_then(toml::Value::as_table)
                .and_then(|t| t.get("workspace"))
                .and_then(toml::Value::as_bool)
                == Some(true);
            if !inherits {
                errors.push(format!(
                    "{}: package.{key} should inherit workspace = true",
                    manifest_path.display()
                ));
            }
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

    let docs_errors_start = errors.len();
    verify_docs_hygiene(root, &workspace_version, &crate_versions, &mut errors);
    let docs_ok = errors.len() == docs_errors_start;

    Ok(ReleaseCheckReport {
        ok: errors.is_empty(),
        workspace_version,
        crate_versions,
        cosign_pub_present,
        catalog_ok: catalog_report.ok,
        docs_ok,
        errors,
    })
}

fn extract_relative_markdown_links(text: &str) -> Vec<&str> {
    let mut links = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find("](") {
        let after = &rest[open + 2..];
        let Some(close) = after.find(')') else {
            break;
        };
        let target = after[..close].trim();
        let target = target.split_whitespace().next().unwrap_or("");
        if !target.is_empty()
            && !target.starts_with("http://")
            && !target.starts_with("https://")
            && !target.starts_with("mailto:")
            && !target.starts_with('#')
        {
            links.push(target);
        }
        rest = &after[close + 1..];
    }
    links
}

fn verify_docs_hygiene(
    root: &Path,
    workspace_version: &str,
    crate_versions: &BTreeMap<String, String>,
    errors: &mut Vec<String>,
) {
    let changelog_path = root.join("CHANGELOG.md");
    match fs::read_to_string(&changelog_path) {
        Ok(text) => {
            let marker = format!("[{workspace_version}]");
            if !text.contains(&marker) {
                errors.push(format!("CHANGELOG.md missing section {marker}"));
            }
        }
        Err(err) => errors.push(format!("missing CHANGELOG.md: {err}")),
    }

    let llms_path = root.join("llms.txt");
    let llms_text = match fs::read_to_string(&llms_path) {
        Ok(text) => text,
        Err(err) => {
            errors.push(format!("missing llms.txt: {err}"));
            return;
        }
    };
    for crate_name in crate_versions.keys() {
        if !llms_text.contains(crate_name.as_str()) {
            errors.push(format!("llms.txt missing crate {crate_name}"));
        }
    }
    if !llms_text.contains("xtask") {
        errors.push("llms.txt missing crate xtask".to_owned());
    }

    for doc_name in ["llms.txt", "AGENTS.md"] {
        let doc_path = root.join(doc_name);
        let Ok(doc_text) = fs::read_to_string(&doc_path) else {
            errors.push(format!("missing {doc_name}"));
            continue;
        };
        for target in extract_relative_markdown_links(&doc_text) {
            let rel = target.split('#').next().unwrap_or(target);
            if !rel.is_empty() && !root.join(rel).exists() {
                errors.push(format!("{doc_name} has broken relative link: {target}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::extract_relative_markdown_links;

    #[test]
    fn parses_relative_markdown_links() {
        let sample = concat!(
            "- [Web](https://example.com/a)\n",
            "- [Mail](mailto:a@example.com)\n",
            "- [Anchor](#section)\n",
            "- [Doc](docs/setup.md#install)\n",
            "- [Dir](catalog/models/)\n",
        );
        assert_eq!(
            extract_relative_markdown_links(sample),
            vec!["docs/setup.md#install", "catalog/models/"]
        );
    }
}
