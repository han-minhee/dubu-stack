use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::Digest;
use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs::{self};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

#[allow(unused_imports)]
use super::download::*;
#[allow(unused_imports)]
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
    pub(super) schema: u32,
    pub(super) repo: String,
    pub(super) revision: String,
    pub(super) entries: Vec<CatalogModelEntry>,
}

pub(super) fn catalog_cache_path(paths: &DubuPaths) -> PathBuf {
    paths.home_dir.join("catalog-cache.json")
}

pub(super) fn load_cached_remote_catalog(
    paths: &DubuPaths,
    hub: &HubConfig,
) -> Option<Vec<CatalogModelEntry>> {
    let raw = fs::read(catalog_cache_path(paths)).ok()?;
    let cached: CachedRemoteCatalog = serde_json::from_slice(&raw).ok()?;
    if cached.schema == 1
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
    paths: &DubuPaths,
    hub: &HubConfig,
    entries: &[CatalogModelEntry],
) -> Result<()> {
    fs::create_dir_all(&paths.home_dir)?;
    let path = catalog_cache_path(paths);
    let cached = CachedRemoteCatalog {
        schema: 1,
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

pub fn load_embedded_catalog_entries() -> Vec<CatalogModelEntry> {
    let mut by_id: BTreeMap<String, CatalogModelEntry> = BTreeMap::new();
    let selection = embedded_catalog::EMBEDDED_GENERATION_JSON
        .map(|raw| serde_json::from_str::<HashSet<String>>(raw).unwrap_or_default());
    for (label, raw) in embedded_catalog::EMBEDDED_PROFILE_MANIFESTS {
        for entry in parse_catalog_manifest_bytes(raw.as_bytes(), label) {
            if entry.kind != "generation"
                || selection.as_ref().is_none_or(|ids| ids.contains(&entry.id))
            {
                merge_catalog_entry(&mut by_id, entry);
            }
        }
    }
    by_id.into_values().collect()
}

pub fn resolve_selected_hub(
    paths: &DubuPaths,
    repo_override: Option<&str>,
    revision_override: Option<&str>,
) -> Result<HubConfig> {
    let saved = crate::setup::SetupState::load(&paths.state_path)
        .ok()
        .flatten();
    let repo = first_non_empty(&[
        repo_override.map(str::to_owned),
        env::var("DUBU_HF_REPO").ok(),
        env::var("HF_REPO").ok(),
        saved.as_ref().map(|s| s.hf_repo.clone()),
    ]);
    let revision = first_non_empty(&[
        revision_override.map(str::to_owned),
        env::var("DUBU_HF_REVISION").ok(),
        env::var("HF_REVISION").ok(),
        saved.as_ref().map(|s| s.hf_revision.clone()),
    ]);
    HubConfig::from_env(repo.as_deref(), revision.as_deref(), None, None)
}

pub fn load_selected_catalog_local(
    paths: &DubuPaths,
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

pub fn refresh_remote_catalog(paths: &DubuPaths, hub: &HubConfig) -> Result<CatalogSnapshot> {
    let entries = fetch_remote_catalog(hub)?;
    let _ = save_cached_remote_catalog(paths, hub, &entries);
    Ok(CatalogSnapshot {
        label: hub.repo.clone(),
        entries,
    })
}

pub fn load_catalog_entries(catalog_dir: Option<&Path>) -> Vec<CatalogModelEntry> {
    if catalog_dir.is_none() && find_checkout_catalog_dir().is_none() {
        return load_embedded_catalog_entries();
    }
    let mut by_id: BTreeMap<String, CatalogModelEntry> = BTreeMap::new();

    let resolved = catalog_dir
        .map(Path::to_path_buf)
        .or_else(find_checkout_catalog_dir);
    if let Some(dir) = resolved {
        // Custom catalogs without a selection file keep their own model set.
        let selection = fs::read(dir.join("generation.json"))
            .ok()
            .map(|raw| serde_json::from_slice::<HashSet<String>>(&raw).unwrap_or_default());
        let profiles_dir = dir.join("profiles");
        if let Ok(read_dir) = fs::read_dir(&profiles_dir) {
            let mut files: Vec<PathBuf> = read_dir
                .filter_map(|e| e.ok().map(|item| item.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
                .collect();
            files.sort();
            for path in files {
                if let Ok(raw) = fs::read(&path) {
                    let label = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("profile")
                        .to_owned();
                    for entry in parse_catalog_manifest_bytes(&raw, &label) {
                        if entry.kind != "generation"
                            || selection.as_ref().is_none_or(|ids| ids.contains(&entry.id))
                        {
                            merge_catalog_entry(&mut by_id, entry);
                        }
                    }
                }
            }
        }
    }

    by_id.into_values().collect()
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
            let existing_bytes: u64 = existing.files.iter().filter_map(|f| f.bytes).sum();
            let new_bytes: u64 = entry.files.iter().filter_map(|f| f.bytes).sum();
            if (!existing_has_upstream && new_has_upstream)
                || (existing_has_upstream == new_has_upstream
                    && new_bytes > 0
                    && (existing_bytes == 0 || new_bytes < existing_bytes))
            {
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

pub fn parse_catalog_manifest_bytes(raw: &[u8], source_label: &str) -> Vec<CatalogModelEntry> {
    if let Ok(manifest) = serde_json::from_slice::<RawManifest>(raw)
        && !manifest.models.is_empty()
    {
        return manifest
            .models
            .into_iter()
            .filter(|m| !m.id.is_empty() && !m.files.is_empty())
            .map(|m| {
                let total_bytes: u64 = m.files.iter().filter_map(|f| f.bytes).sum();
                CatalogModelEntry {
                    id: m.id,
                    kind: m.kind,
                    context: m.context,
                    approx_gib: (total_bytes > 0).then_some((total_bytes as f64) / GIB_F),
                    source: source_label.to_owned(),
                    files: m.files,
                }
            })
            .collect();
    }

    if let Ok(entries) = serde_json::from_slice::<Vec<CatalogModelEntry>>(raw) {
        return entries;
    }

    Vec::new()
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
        let Some(removed) = self.models.remove(id) else {
            return Ok(None);
        };
        if delete_files {
            for f in &removed.files {
                if f.path.exists() {
                    let _ = fs::remove_file(&f.path);
                }
            }
            if let Some(dir) = removed.primary_path.parent()
                && dir.file_name().and_then(|s| s.to_str()) == Some(id)
                && fs::read_dir(dir).is_ok_and(|mut it| it.next().is_none())
            {
                let _ = fs::remove_dir(dir);
            }
        }
        Ok(Some(removed))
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
