use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::env;
use std::fs::{self};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::catalog::profile::{Kind, ModelDoc, load_embedded_model_docs, load_model_docs};

use super::*;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CatalogFileSpec {
    pub path: String,
    #[serde(default)]
    pub bytes: Option<u64>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub repo: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub source_path: Option<String>,
}

impl CatalogFileSpec {
    pub fn file_name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CatalogModelEntry {
    pub id: String,
    pub kind: String,
    #[serde(default)]
    pub context: Option<usize>,
    #[serde(default)]
    pub approx_gib: Option<f64>,
    #[serde(default)]
    pub source: String,
    pub files: Vec<CatalogFileSpec>,
}

pub fn built_in_starter_entry() -> CatalogModelEntry {
    CatalogModelEntry {
        id: DEFAULT_STARTER_MODEL.to_owned(),
        kind: "generation".to_owned(),
        context: Some(4096),
        approx_gib: Some((DEFAULT_STARTER_GGUF_BYTES as f64) / GIB_F),
        source: "built-in".to_owned(),
        files: vec![CatalogFileSpec {
            path: DEFAULT_STARTER_GGUF_FILE.to_owned(),
            bytes: Some(DEFAULT_STARTER_GGUF_BYTES),
            sha256: Some(DEFAULT_STARTER_GGUF_SHA256.to_owned()),
            repo: Some(DEFAULT_STARTER_GGUF_REPO.to_owned()),
            revision: Some(DEFAULT_STARTER_GGUF_REVISION.to_owned()),
            source_path: None,
        }],
    }
}

pub fn find_checkout_catalog_dir() -> Option<PathBuf> {
    let mut dir = env::current_dir().ok()?;
    for _ in 0..5 {
        let candidate = dir.join("catalog");
        if candidate.join("profiles").is_dir() {
            return Some(candidate);
        }
        if !dir.pop() {
            break;
        }
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CatalogSnapshot {
    pub label: String,
    pub entries: Vec<CatalogModelEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct CachedRemoteCatalog {
    endpoint: String,
    pub(super) schema: u32,
    pub(super) repo: String,
    pub(super) revision: String,
    pub(super) entries: Vec<CatalogModelEntry>,
}

pub(super) fn catalog_cache_path(paths: &Paths) -> PathBuf {
    paths.home_dir.join("catalog-cache.json")
}

pub(super) fn load_cached_remote_catalog(
    paths: &Paths,
    hub: &HubConfig,
) -> Option<Vec<CatalogModelEntry>> {
    let path = catalog_cache_path(paths);
    let raw = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return None,
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "failed to read catalog cache");
            return None;
        }
    };
    let cached: CachedRemoteCatalog = match serde_json::from_slice(&raw) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(path = %path.display(), error = %err, "failed to parse catalog cache");
            return None;
        }
    };
    if cached.schema == 2
        && cached.endpoint == hub.endpoint
        && cached.repo == hub.repo
        && cached.revision == hub.revision
        && !cached.entries.is_empty()
    {
        Some(cached.entries)
    } else {
        None
    }
}

pub(super) fn save_cached_remote_catalog(
    paths: &Paths,
    hub: &HubConfig,
    entries: &[CatalogModelEntry],
) -> Result<()> {
    fs::create_dir_all(&paths.home_dir)?;
    let path = catalog_cache_path(paths);
    let cached = CachedRemoteCatalog {
        endpoint: hub.endpoint.clone(),
        schema: 2,
        repo: hub.repo.clone(),
        revision: hub.revision.clone(),
        entries: entries.to_vec(),
    };
    let mut tmp = tempfile::NamedTempFile::new_in(&paths.home_dir)?;
    serde_json::to_writer_pretty(&mut tmp, &cached)?;
    tmp.write_all(b"\n")?;
    tmp.flush()?;
    atomic_replace_file(tmp.path(), &path)
}

fn entries_from_model_docs(
    docs: &BTreeMap<String, ModelDoc>,
    source_label: &str,
    include_starter: bool,
) -> Result<Vec<CatalogModelEntry>> {
    let mut by_id = BTreeMap::new();
    for doc in docs.values() {
        if doc.starter && !include_starter {
            continue;
        }
        let chosen = doc
            .default_variant
            .as_deref()
            .and_then(|v| doc.variants.get(v))
            .or_else(|| doc.variants.values().next());
        let Some(var) = chosen else {
            continue;
        };
        let files: Vec<CatalogFileSpec> = var
            .files
            .iter()
            .map(|f| CatalogFileSpec {
                path: f.path.clone(),
                bytes: Some(f.bytes),
                sha256: Some(f.sha256.clone()),
                repo: f.repo.clone(),
                revision: f.revision.clone(),
                source_path: f.source_path.clone(),
            })
            .collect();
        let total_bytes = var
            .checked_total_bytes()
            .with_context(|| format!("model '{}' byte total overflow", doc.id))?;
        let resident_bytes = total_bytes
            .checked_sub(var.lazy_table_bytes.unwrap_or(0))
            .with_context(|| format!("model '{}': lazy_table_bytes exceeds total", doc.id))?;
        let kind = match doc.kind {
            Kind::Generation => "generation",
            Kind::Embedding => "embedding",
        };
        let entry = CatalogModelEntry {
            id: doc.id.clone(),
            kind: kind.to_owned(),
            context: doc.context.map(|c| c as usize).or_else(|| {
                var.kv_bytes_by_context
                    .keys()
                    .filter_map(|k| k.parse::<usize>().ok())
                    .min()
            }),
            approx_gib: (resident_bytes > 0).then_some((resident_bytes as f64) / GIB_F),
            source: source_label.to_owned(),
            files,
        };
        merge_catalog_entry(&mut by_id, entry);
    }
    Ok(by_id.into_values().collect())
}

pub fn load_embedded_catalog_entries() -> Vec<CatalogModelEntry> {
    let docs = load_embedded_model_docs();
    match entries_from_model_docs(&docs, "built-in", false) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::error!("built-in catalog is invalid: {err:#}");
            Vec::new()
        }
    }
}

pub fn resolve_selected_hub(
    paths: &Paths,
    repo_override: Option<&str>,
    revision_override: Option<&str>,
) -> Result<HubConfig> {
    let saved = match dubu_core::core::DubuConfig::load_toml_patch(&paths.config_path) {
        Ok(cfg) => Some(cfg),
        Err(err) => {
            tracing::warn!(
                path = %paths.config_path.display(),
                error = %err,
                "failed to load dubu config; ignoring saved hub settings"
            );
            None
        }
    };
    let repo = first_non_empty(&[
        repo_override.map(str::to_owned),
        env::var("DUBU_HUB__REPO").ok(),
        saved.as_ref().and_then(|s| s.hub.as_ref()?.repo.clone()),
    ]);
    let revision = first_non_empty(&[
        revision_override.map(str::to_owned),
        env::var("DUBU_HUB__REVISION").ok(),
        saved
            .as_ref()
            .and_then(|s| s.hub.as_ref()?.revision.clone()),
    ]);
    let endpoint = first_non_empty(&[
        env::var("DUBU_HUB__ENDPOINT").ok(),
        saved
            .as_ref()
            .and_then(|s| s.hub.as_ref()?.endpoint.clone()),
    ]);
    HubConfig::from_env(
        repo.as_deref(),
        revision.as_deref(),
        endpoint.as_deref(),
        None,
    )
}

pub fn load_selected_catalog_local(
    paths: &Paths,
    catalog_dir: Option<&Path>,
    hub: &HubConfig,
) -> CatalogSnapshot {
    if let Some(dir) = catalog_dir {
        return CatalogSnapshot {
            label: dir.display().to_string(),
            entries: load_catalog_entries(Some(dir)),
        };
    }
    if let Some(entries) = load_cached_remote_catalog(paths, hub) {
        return CatalogSnapshot {
            label: hub.repo.clone(),
            entries,
        };
    }
    if let Some(dir) = find_checkout_catalog_dir() {
        let entries = load_catalog_entries(Some(&dir));
        if !entries.is_empty() {
            return CatalogSnapshot {
                label: format!("{} (local)", hub.repo),
                entries,
            };
        }
    }
    CatalogSnapshot {
        label: format!("{} (built-in)", hub.repo),
        entries: load_embedded_catalog_entries(),
    }
}

/// Blocking discovery for interactive callers. Explicit local directories stay offline.
pub fn discover_catalog(paths: &Paths, dir: Option<&Path>, hub: &HubConfig) -> CatalogSnapshot {
    if dir.is_none() {
        match refresh_remote_catalog(paths, hub) {
            Ok(snapshot) => return snapshot,
            Err(err) => {
                tracing::debug!(repo = %hub.repo, error = %err, "remote catalog refresh failed; using local catalog");
            }
        }
    }
    load_selected_catalog_local(paths, dir, hub)
}

pub fn refresh_remote_catalog(paths: &Paths, hub: &HubConfig) -> Result<CatalogSnapshot> {
    let entries = fetch_remote_catalog(hub)?;
    if let Err(err) = save_cached_remote_catalog(paths, hub, &entries) {
        tracing::warn!("failed to cache remote catalog for {}: {err}", hub.repo);
    }
    Ok(CatalogSnapshot {
        label: hub.repo.clone(),
        entries,
    })
}

pub fn load_catalog_entries(catalog_dir: Option<&Path>) -> Vec<CatalogModelEntry> {
    if catalog_dir.is_none() && find_checkout_catalog_dir().is_none() {
        return load_embedded_catalog_entries();
    }
    let resolved = catalog_dir
        .map(Path::to_path_buf)
        .or_else(find_checkout_catalog_dir);
    if let Some(dir) = resolved {
        let models_dir = dir.join("models");
        if models_dir.is_dir() {
            match load_model_docs(&models_dir) {
                Ok(docs) => match entries_from_model_docs(&docs, &dir.display().to_string(), false)
                {
                    Ok(entries) => return entries,
                    Err(err) => {
                        tracing::warn!("invalid model docs in {}: {err:#}", models_dir.display());
                    }
                },
                Err(err) => {
                    tracing::warn!(
                        "failed to load model docs from {}: {err}",
                        models_dir.display()
                    );
                }
            }
        }
        let mut by_id: BTreeMap<String, CatalogModelEntry> = BTreeMap::new();
        let profiles_dir = dir.join("profiles");
        match fs::read_dir(&profiles_dir) {
            Ok(read_dir) => {
                let mut files: Vec<PathBuf> = read_dir
                    .filter_map(|e| match e {
                        Ok(item) => Some(item.path()),
                        Err(err) => {
                            tracing::warn!(
                                "failed reading entry in {}: {err}",
                                profiles_dir.display()
                            );
                            None
                        }
                    })
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
                    .collect();
                files.sort();
                for path in files {
                    match fs::read(&path) {
                        Ok(raw) => {
                            let label = path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("profile")
                                .to_owned();
                            match try_parse_catalog_manifest_bytes(&raw, &label) {
                                Ok(entries) => {
                                    for entry in entries {
                                        merge_catalog_entry(&mut by_id, entry);
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        "failed to parse profile {}: {err:#}",
                                        path.display()
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            tracing::warn!("failed to read profile {}: {err}", path.display());
                        }
                    }
                }
            }
            Err(err) if err.kind() != io::ErrorKind::NotFound => {
                tracing::warn!("failed to read {}: {err}", profiles_dir.display());
            }
            Err(_) => {}
        }
        return by_id.into_values().collect();
    }

    Vec::new()
}

pub(super) fn merge_catalog_entry(
    by_id: &mut BTreeMap<String, CatalogModelEntry>,
    entry: CatalogModelEntry,
) {
    match by_id.get(&entry.id) {
        None => {
            by_id.insert(entry.id.clone(), entry);
        }
        Some(existing) => {
            let existing_has_upstream = existing.files.iter().any(|f| f.repo.is_some());
            let new_has_upstream = entry.files.iter().any(|f| f.repo.is_some());
            let existing_bytes = crate::catalog::profile::checked_byte_sum(
                existing.files.iter().filter_map(|f| f.bytes),
            );
            let new_bytes = crate::catalog::profile::checked_byte_sum(
                entry.files.iter().filter_map(|f| f.bytes),
            );
            let Some(new_sum) = new_bytes else {
                tracing::warn!(
                    id = %entry.id,
                    source = %entry.source,
                    "ignoring catalog entry with overflowing byte total"
                );
                return;
            };
            let should_replace = match existing_bytes {
                None => true,
                Some(existing_sum) => {
                    (!existing_has_upstream && new_has_upstream)
                        || (existing_has_upstream == new_has_upstream
                            && new_sum > 0
                            && (existing_sum == 0 || new_sum < existing_sum))
                }
            };
            if should_replace {
                by_id.insert(entry.id.clone(), entry);
            }
        }
    }
}

#[derive(Deserialize)]
pub(super) struct RawManifest {
    #[serde(default)]
    pub(super) models: Vec<RawManifestModel>,
}

#[derive(Deserialize)]
pub(super) struct RawManifestModel {
    pub(super) id: String,
    #[serde(default = "default_kind")]
    pub(super) kind: String,
    #[serde(default)]
    pub(super) context: Option<usize>,
    #[serde(default)]
    pub(super) files: Vec<CatalogFileSpec>,
}

pub(super) fn default_kind() -> String {
    "generation".to_owned()
}

pub(super) fn try_parse_catalog_manifest_bytes(
    raw: &[u8],
    source_label: &str,
) -> Result<Vec<CatalogModelEntry>> {
    let manifest_err = match serde_json::from_slice::<RawManifest>(raw) {
        Ok(manifest) if !manifest.models.is_empty() => {
            let mut out = Vec::with_capacity(manifest.models.len());
            for m in manifest.models {
                if m.id.is_empty() || m.files.is_empty() {
                    tracing::warn!(
                        source = source_label,
                        id = %m.id,
                        "skipping incomplete catalog manifest entry"
                    );
                    continue;
                }
                let total_bytes = crate::catalog::profile::checked_byte_sum(
                    m.files.iter().filter_map(|f| f.bytes),
                )
                .with_context(|| {
                    format!(
                        "catalog manifest '{source_label}' model '{}': byte total overflow",
                        m.id
                    )
                })?;
                out.push(CatalogModelEntry {
                    id: m.id,
                    kind: m.kind,
                    context: m.context,
                    approx_gib: (total_bytes > 0).then_some((total_bytes as f64) / GIB_F),
                    source: source_label.to_owned(),
                    files: m.files,
                });
            }
            return Ok(out);
        }
        Ok(_) => None,
        Err(err) => Some(err),
    };

    match serde_json::from_slice::<Vec<CatalogModelEntry>>(raw) {
        Ok(entries) => Ok(entries),
        Err(array_err) => {
            if let Some(manifest_err) = manifest_err {
                anyhow::bail!(
                    "parse catalog manifest '{source_label}': manifest={manifest_err}; list={array_err}"
                );
            }
            anyhow::bail!("parse catalog manifest '{source_label}': {array_err}");
        }
    }
}

pub fn parse_catalog_manifest_bytes(raw: &[u8], source_label: &str) -> Vec<CatalogModelEntry> {
    match try_parse_catalog_manifest_bytes(raw, source_label) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::warn!("{err:#}");
            Vec::new()
        }
    }
}

pub fn fetch_remote_catalog(hub: &HubConfig) -> Result<Vec<CatalogModelEntry>> {
    let entries = bundle::Registry::fetch(hub)?.catalog_entries(&format!("hf:{}", hub.repo));
    ensure!(
        !entries.is_empty(),
        "no native catalog models found in {}",
        hub.repo
    );
    Ok(entries)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InstalledFile {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InstalledModel {
    pub id: String,
    pub repo: String,
    pub revision: String,
    pub files: Vec<InstalledFile>,
    pub primary_path: PathBuf,
    pub total_bytes: u64,
    #[serde(default)]
    pub context: Option<usize>,
    pub installed_at_unix: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelRegistry {
    #[serde(default = "registry_schema")]
    pub schema: u32,
    #[serde(default)]
    pub models: BTreeMap<String, InstalledModel>,
}

pub(super) fn registry_schema() -> u32 {
    1
}

impl ModelRegistry {
    pub fn load(path: &Path) -> Result<Self> {
        match fs::read(path) {
            Ok(raw) => serde_json::from_slice(&raw)
                .with_context(|| format!("parse model registry {}", path.display())),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(Self {
                schema: 1,
                models: BTreeMap::new(),
            }),
            Err(err) => Err(err).with_context(|| format!("read {}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let parent = path
            .parent()
            .context("registry path missing parent directory")?;
        fs::create_dir_all(parent)?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        serde_json::to_writer_pretty(&mut tmp, self)?;
        tmp.write_all(b"\n")?;
        tmp.flush()?;
        atomic_replace_file(tmp.path(), path)
    }

    pub fn get(&self, id: &str) -> Option<&InstalledModel> {
        self.models.get(id)
    }

    pub fn upsert(&mut self, entry: InstalledModel) {
        self.models.insert(entry.id.clone(), entry);
    }

    pub fn remove(&mut self, id: &str, delete_files: bool) -> Result<Option<InstalledModel>> {
        let Some(entry) = self.models.get(id) else {
            return Ok(None);
        };
        if delete_files {
            // Attempt every deletion before removing the registry entry so partial
            // failures keep the entry registered for retry.
            let mut errors: Vec<String> = Vec::new();
            for f in &entry.files {
                match fs::remove_file(&f.path) {
                    Ok(()) => {}
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                    Err(err) => {
                        errors.push(format!("remove model file {}: {err}", f.path.display()));
                    }
                }
            }
            if let Some(dir) = entry.primary_path.parent()
                && dir.file_name().and_then(|s| s.to_str()) == Some(id)
            {
                let is_empty = match fs::read_dir(dir) {
                    Ok(mut it) => match it.next().transpose() {
                        Ok(next) => next.is_none(),
                        Err(err) => {
                            errors.push(format!("read model dir {}: {err}", dir.display()));
                            false
                        }
                    },
                    Err(err) if err.kind() == io::ErrorKind::NotFound => false,
                    Err(err) => {
                        errors.push(format!("read model dir {}: {err}", dir.display()));
                        false
                    }
                };
                if is_empty {
                    match fs::remove_dir(dir) {
                        Ok(()) => {}
                        Err(err)
                            if matches!(
                                err.kind(),
                                io::ErrorKind::NotFound | io::ErrorKind::DirectoryNotEmpty
                            ) => {}
                        Err(err) => {
                            errors.push(format!("remove model dir {}: {err}", dir.display()));
                        }
                    }
                }
            }
            ensure!(
                errors.is_empty(),
                "failed to remove model '{id}': {}",
                errors.join("; ")
            );
        }
        Ok(self.models.remove(id))
    }

    pub fn resolve_path(&self, id_or_path: &str) -> Option<PathBuf> {
        let key = id_or_path.trim().to_ascii_lowercase();
        let entry = self.models.get(&key)?;
        entry
            .primary_path
            .is_file()
            .then(|| entry.primary_path.clone())
    }
}
