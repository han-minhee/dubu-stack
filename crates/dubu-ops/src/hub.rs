use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use reqwest::blocking::{Client, Response};
use reqwest::{StatusCode, Url, header, redirect};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const DEFAULT_HF_REPO: &str = "dubu-stack/catalog";
pub const DEFAULT_HF_REVISION: &str = "main";
pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
pub const DEFAULT_STARTER_MODEL: &str = "qwen3-0.6b";
const DEFAULT_STARTER_GGUF_REPO: &str = "Qwen/Qwen3-0.6B-GGUF";
const DEFAULT_STARTER_GGUF_REVISION: &str = "23749fefcc72300e3a2ad315e1317431b06b590a";
const DEFAULT_STARTER_GGUF_FILE: &str = "Qwen3-0.6B-Q8_0.gguf";
const DEFAULT_STARTER_GGUF_BYTES: u64 = 639_446_688;
const DEFAULT_STARTER_GGUF_SHA256: &str =
    "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031";
const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DubuPaths {
    pub home_dir: PathBuf,
    pub model_dir: PathBuf,
    pub config_path: PathBuf,
    pub state_path: PathBuf,
    pub registry_path: PathBuf,
}

impl DubuPaths {
    pub fn resolve() -> Self {
        let home_dir = env::var_os("DUBU_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(default_home_dir);
        let model_dir = env::var_os("DUBU_MODEL_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir.join("models"));
        let config_path = env::var_os("DUBU_CONFIG_PATH")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir.join("config.json"));
        let state_path = home_dir.join("dubu.json");
        let registry_path = model_dir.join("registry.json");
        Self {
            home_dir,
            model_dir,
            config_path,
            state_path,
            registry_path,
        }
    }

    pub fn from_home(home_dir: PathBuf) -> Self {
        let model_dir = home_dir.join("models");
        let config_path = home_dir.join("config.json");
        let state_path = home_dir.join("dubu.json");
        let registry_path = model_dir.join("registry.json");
        Self {
            home_dir,
            model_dir,
            config_path,
            state_path,
            registry_path,
        }
    }
}

fn default_home_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
            return PathBuf::from(local).join("dubu");
        }
        if let Some(profile) = env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
            return PathBuf::from(profile).join(".dubu");
        }
        PathBuf::from(".dubu")
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(xdg) = env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join("dubu");
        }
        if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("dubu");
        }
        PathBuf::from(".dubu")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HubConfig {
    pub repo: String,
    pub revision: String,
    pub endpoint: String,
    pub token: Option<String>,
}

impl HubConfig {
    pub fn from_env(
        repo: Option<&str>,
        revision: Option<&str>,
        endpoint: Option<&str>,
        token: Option<&str>,
    ) -> Result<Self> {
        let repo = first_non_empty(&[
            repo.map(str::to_owned),
            env::var("DUBU_HF_REPO").ok(),
            env::var("HF_REPO").ok(),
        ])
        .unwrap_or_else(|| DEFAULT_HF_REPO.to_owned());
        ensure!(
            valid_repo_slug(&repo),
            "invalid Hugging Face repository '{repo}' (expected owner/repo)"
        );

        let revision = first_non_empty(&[
            revision.map(str::to_owned),
            env::var("DUBU_HF_REVISION").ok(),
            env::var("HF_REVISION").ok(),
        ])
        .unwrap_or_else(|| DEFAULT_HF_REVISION.to_owned());
        ensure!(valid_revision(&revision), "invalid revision '{revision}'");

        let endpoint_raw = first_non_empty(&[
            endpoint.map(str::to_owned),
            env::var("DUBU_HF_ENDPOINT").ok(),
        ])
        .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());
        let endpoint_url = Url::parse(endpoint_raw.trim_end_matches('/'))
            .with_context(|| format!("invalid Hub endpoint '{endpoint_raw}'"))?;
        ensure_allowed_hub_url(&endpoint_url)?;

        let file_token = env::var_os("HF_TOKEN_FILE")
            .filter(|v| !v.is_empty())
            .map(fs::read_to_string)
            .transpose()
            .context("read HF_TOKEN_FILE")?;
        let token = first_non_empty(&[
            token.map(str::to_owned),
            env::var("DUBU_HF_TOKEN").ok(),
            env::var("HF_TOKEN").ok(),
            env::var("HUGGING_FACE_HUB_TOKEN").ok(),
            file_token,
        ]);

        Ok(Self {
            repo,
            revision,
            endpoint: endpoint_url.as_str().trim_end_matches('/').to_owned(),
            token,
        })
    }
}

fn first_non_empty(candidates: &[Option<String>]) -> Option<String> {
    candidates
        .iter()
        .flatten()
        .map(|s| s.trim())
        .find(|s| !s.is_empty())
        .map(str::to_owned)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSpec {
    LocalPath(PathBuf),
    HfFile {
        repo: String,
        revision: Option<String>,
        file: String,
    },
    HfRepo {
        repo: String,
        revision: Option<String>,
    },
    Alias(String),
}

impl ModelSpec {
    pub fn parse(input: &str) -> Result<Self> {
        let trimmed = input.trim();
        ensure!(!trimmed.is_empty(), "model specifier cannot be empty");

        let candidate_path = Path::new(trimmed);
        let looks_like_path = !trimmed.starts_with("hf://")
            && !trimmed.contains(':')
            && (trimmed.starts_with('.')
                || trimmed.starts_with('~')
                || trimmed.contains('\\')
                || trimmed.starts_with('/'))
            || (trimmed.len() >= 2
                && trimmed.as_bytes()[0].is_ascii_alphabetic()
                && trimmed.as_bytes()[1] == b':'
                && trimmed
                    .as_bytes()
                    .get(2)
                    .is_some_and(|b| *b == b'\\' || *b == b'/'))
            || candidate_path.exists();
        if looks_like_path {
            return Ok(Self::LocalPath(PathBuf::from(trimmed)));
        }

        if let Some(rest) = trimmed.strip_prefix("hf://") {
            let clean = rest.trim_matches('/');
            let mut parts = clean.splitn(3, '/');
            let owner = parts.next().unwrap_or_default();
            let repo_and_rev = parts.next().unwrap_or_default();
            let file_opt = parts.next();
            let (repo_name, revision) = split_rev(repo_and_rev)?;
            let repo = format!("{owner}/{repo_name}");
            ensure!(
                valid_repo_slug(&repo),
                "invalid Hugging Face specifier '{trimmed}'"
            );
            if let Some(file) = file_opt {
                ensure!(
                    valid_relative_file(file),
                    "invalid Hugging Face file path '{file}'"
                );
                return Ok(Self::HfFile {
                    repo,
                    revision,
                    file: file.to_owned(),
                });
            }
            return Ok(Self::HfRepo { repo, revision });
        }

        if let Some((repo_part, file_part)) = trimmed.split_once(':') {
            let (repo, revision) = split_rev(repo_part)?;
            ensure!(
                valid_repo_slug(&repo),
                "invalid Hugging Face repository '{repo_part}'"
            );
            ensure!(
                valid_relative_file(file_part),
                "invalid Hugging Face file path '{file_part}'"
            );
            return Ok(Self::HfFile {
                repo,
                revision,
                file: file_part.to_owned(),
            });
        }

        if trimmed.contains('/') {
            let (repo, revision) = split_rev(trimmed)?;
            if valid_repo_slug(&repo) {
                return Ok(Self::HfRepo { repo, revision });
            }
            if trimmed.ends_with(".gguf") || trimmed.ends_with(".dubu") {
                return Ok(Self::LocalPath(PathBuf::from(trimmed)));
            }
            bail!("invalid Hugging Face repository '{trimmed}' (expected owner/repo)");
        }

        if trimmed.ends_with(".gguf") || trimmed.ends_with(".dubu") {
            return Ok(Self::LocalPath(PathBuf::from(trimmed)));
        }

        ensure!(
            valid_alias(trimmed),
            "invalid model alias '{trimmed}' (use letters, digits, '.', '_', or '-')"
        );
        Ok(Self::Alias(trimmed.to_ascii_lowercase()))
    }
}

fn split_rev(input: &str) -> Result<(String, Option<String>)> {
    if let Some((repo, rev)) = input.split_once('@') {
        ensure!(valid_revision(rev), "invalid Hugging Face revision '{rev}'");
        Ok((repo.to_owned(), Some(rev.to_owned())))
    } else {
        Ok((input.to_owned(), None))
    }
}

fn ascii_ident(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}

fn valid_repo_slug(repo: &str) -> bool {
    let mut parts = repo.split('/');
    let Some(owner) = parts.next() else {
        return false;
    };
    let Some(name) = parts.next() else {
        return false;
    };
    parts.next().is_none()
        && ascii_ident(owner)
        && ascii_ident(name)
        && !matches!(owner, "." | "..")
        && !matches!(name, "." | "..")
}

fn valid_revision(rev: &str) -> bool {
    !rev.is_empty()
        && !rev.contains("..")
        && rev
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-/".contains(&b))
        && !rev.starts_with('/')
        && !rev.ends_with('/')
}

fn valid_relative_file(path: &str) -> bool {
    !path.is_empty()
        && !path.bytes().any(|b| b < 32 || b == b'\\')
        && path
            .split('/')
            .all(|seg| !matches!(seg, "" | "." | "..") && ascii_ident(seg))
}

fn valid_alias(alias: &str) -> bool {
    !alias.is_empty()
        && alias.len() <= 80
        && alias
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
        && !matches!(alias, "." | "..")
}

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

mod embedded_catalog {
    include!(concat!(env!("OUT_DIR"), "/embedded_catalog.rs"));
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CatalogSnapshot {
    pub label: String,
    pub entries: Vec<CatalogModelEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedRemoteCatalog {
    schema: u32,
    repo: String,
    revision: String,
    entries: Vec<CatalogModelEntry>,
}

fn catalog_cache_path(paths: &DubuPaths) -> PathBuf {
    paths.home_dir.join("catalog-cache.json")
}

fn load_cached_remote_catalog(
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

fn save_cached_remote_catalog(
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

fn merge_catalog_entry(by_id: &mut BTreeMap<String, CatalogModelEntry>, entry: CatalogModelEntry) {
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
struct RawManifest {
    #[serde(default)]
    models: Vec<RawManifestModel>,
}

#[derive(Deserialize)]
struct RawManifestModel {
    id: String,
    #[serde(default = "default_kind")]
    kind: String,
    #[serde(default)]
    context: Option<usize>,
    #[serde(default)]
    files: Vec<CatalogFileSpec>,
}

fn default_kind() -> String {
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

fn registry_schema() -> u32 {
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

#[derive(Debug, Clone, Default)]
pub struct PullOptions {
    pub id_override: Option<String>,
    pub quant: Option<String>,
    pub catalog_dir: Option<PathBuf>,
    pub from_hub: bool,
    pub quiet: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PullOutcome {
    pub id: String,
    pub repo: String,
    pub revision: String,
    pub primary_path: PathBuf,
    pub files: Vec<InstalledFile>,
    pub total_bytes: u64,
    pub already_installed: bool,
}

#[derive(Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<HfTreeLfs>,
}

#[derive(Deserialize)]
struct HfTreeLfs {
    #[serde(default)]
    oid: Option<String>,
    #[serde(default)]
    size: Option<u64>,
}

pub fn pull_model(
    spec: &ModelSpec,
    hub: &HubConfig,
    paths: &DubuPaths,
    opts: &PullOptions,
) -> Result<PullOutcome> {
    let client = build_http_client()?;
    match spec {
        ModelSpec::LocalPath(path) => {
            ensure!(
                path.is_file(),
                "local model file does not exist: {}",
                path.display()
            );
            let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
            let name = canonical
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.gguf")
                .to_owned();
            let id = opts.id_override.clone().unwrap_or_else(|| {
                sanitize_id(
                    path.file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("local-model"),
                )
            });
            let (bytes, sha256) = hash_file(&canonical)?;
            let file = InstalledFile {
                name,
                path: canonical.clone(),
                bytes,
                sha256,
            };
            let entry = InstalledModel {
                id: id.clone(),
                repo: "local".to_owned(),
                revision: "local".to_owned(),
                files: vec![file.clone()],
                primary_path: canonical.clone(),
                total_bytes: bytes,
                context: None,
                installed_at_unix: unix_timestamp(),
            };
            let mut reg = ModelRegistry::load(&paths.registry_path)?;
            reg.upsert(entry);
            reg.save(&paths.registry_path)?;
            Ok(PullOutcome {
                id,
                repo: "local".to_owned(),
                revision: "local".to_owned(),
                primary_path: canonical,
                files: vec![file],
                total_bytes: bytes,
                already_installed: true,
            })
        }
        ModelSpec::Alias(alias) => {
            let entry = resolve_alias_entry(alias, hub, opts)?;
            let id = opts.id_override.clone().unwrap_or_else(|| entry.id.clone());
            download_catalog_entry(&client, hub, paths, &id, &entry, opts.quiet)
        }
        ModelSpec::HfFile {
            repo,
            revision,
            file,
        } => {
            let rev = revision.as_deref().unwrap_or(&hub.revision);
            let id = opts
                .id_override
                .clone()
                .unwrap_or_else(|| derive_id_from_repo(repo, Some(file)));
            let entry = CatalogModelEntry {
                id: id.clone(),
                kind: "generation".to_owned(),
                context: None,
                approx_gib: None,
                source: format!("hf:{repo}"),
                files: vec![CatalogFileSpec {
                    path: file.clone(),
                    bytes: None,
                    sha256: None,
                    repo: Some(repo.clone()),
                    revision: Some(rev.to_owned()),
                    source_path: None,
                }],
            };
            download_catalog_entry(&client, hub, paths, &id, &entry, opts.quiet)
        }
        ModelSpec::HfRepo { repo, revision } => {
            let rev = revision.as_deref().unwrap_or(&hub.revision);
            let selected = select_gguf_from_repo(&client, hub, repo, rev, opts.quant.as_deref())?;
            let id = opts
                .id_override
                .clone()
                .unwrap_or_else(|| derive_id_from_repo(repo, Some(&selected.path)));
            let entry = CatalogModelEntry {
                id: id.clone(),
                kind: "generation".to_owned(),
                context: None,
                approx_gib: selected.size.map(|b| (b as f64) / GIB_F),
                source: format!("hf:{repo}"),
                files: vec![CatalogFileSpec {
                    path: selected.path,
                    bytes: selected.size,
                    sha256: selected.sha256,
                    repo: Some(repo.clone()),
                    revision: Some(rev.to_owned()),
                    source_path: None,
                }],
            };
            download_catalog_entry(&client, hub, paths, &id, &entry, opts.quiet)
        }
    }
}

fn resolve_alias_entry(
    alias: &str,
    hub: &HubConfig,
    opts: &PullOptions,
) -> Result<CatalogModelEntry> {
    if alias == DEFAULT_STARTER_MODEL && !opts.from_hub {
        return Ok(built_in_starter_entry());
    }
    let local_entries = load_catalog_entries(opts.catalog_dir.as_deref());
    if !opts.from_hub
        && let Some(found) = local_entries.into_iter().find(|e| e.id == alias)
    {
        return Ok(found);
    }

    if let Ok(remote_entries) = fetch_remote_catalog(hub)
        && let Some(found) = remote_entries.into_iter().find(|e| e.id == alias)
    {
        return Ok(found);
    }

    if alias == DEFAULT_STARTER_MODEL {
        return Ok(built_in_starter_entry());
    }
    if let Some(found) = load_catalog_entries(opts.catalog_dir.as_deref())
        .into_iter()
        .find(|e| e.id == alias)
    {
        return Ok(found);
    }

    let available: Vec<String> = load_catalog_entries(opts.catalog_dir.as_deref())
        .into_iter()
        .map(|e| e.id)
        .collect();
    bail!(
        "unknown model alias '{alias}'. Known catalog models: {}. Or pass a Hugging Face repo directly: dubu pull owner/repo",
        available.join(", ")
    );
}

struct SelectedRepoFile {
    path: String,
    size: Option<u64>,
    sha256: Option<String>,
}

fn select_gguf_from_repo(
    client: &Client,
    hub: &HubConfig,
    repo: &str,
    revision: &str,
    quant: Option<&str>,
) -> Result<SelectedRepoFile> {
    let entries = fetch_repo_tree(client, hub, repo, revision)?;
    let ggufs: Vec<&HfTreeEntry> = entries
        .iter()
        .filter(|e| e.kind == "file" && e.path.to_ascii_lowercase().ends_with(".gguf"))
        .filter(|e| quant.is_some() || !e.path.to_ascii_lowercase().contains("mmproj"))
        .collect();
    ensure!(
        !ggufs.is_empty(),
        "no .gguf files found in Hugging Face repo {repo}@{revision}"
    );

    let chosen = if let Some(q) = quant {
        let q_lower = q.to_ascii_lowercase();
        let matches: Vec<&HfTreeEntry> = ggufs
            .iter()
            .copied()
            .filter(|e| e.path.to_ascii_lowercase().contains(&q_lower))
            .collect();
        ensure!(
            !matches.is_empty(),
            "no .gguf file matching '--quant {q}' in {repo}. Available: {}",
            list_tree_paths(&ggufs)
        );
        pick_preferred_gguf(&matches)?
    } else {
        pick_preferred_gguf(&ggufs)?
    };

    let size = chosen.lfs.as_ref().and_then(|l| l.size).or(chosen.size);
    let sha256 = chosen
        .lfs
        .as_ref()
        .and_then(|l| l.oid.as_deref())
        .map(|oid| oid.strip_prefix("sha256:").unwrap_or(oid))
        .filter(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase);

    Ok(SelectedRepoFile {
        path: chosen.path.clone(),
        size,
        sha256,
    })
}

fn pick_preferred_gguf<'a>(candidates: &[&'a HfTreeEntry]) -> Result<&'a HfTreeEntry> {
    if candidates.len() == 1 {
        return Ok(candidates[0]);
    }
    let non_sharded: Vec<&HfTreeEntry> = candidates
        .iter()
        .copied()
        .filter(|e| !e.path.contains("-0000") && !e.path.contains("-of-"))
        .collect();
    let pool = if non_sharded.is_empty() {
        candidates
    } else {
        &non_sharded
    };
    for needle in ["q4_k_m", "q8_0", "iq4_nl", "q4_k_s", "q5_k_m"] {
        let matched: Vec<&HfTreeEntry> = pool
            .iter()
            .copied()
            .filter(|e| e.path.to_ascii_lowercase().contains(needle))
            .collect();
        if matched.len() == 1 {
            return Ok(matched[0]);
        }
    }
    bail!(
        "multiple GGUF files found; specify one with `owner/repo:file.gguf` or `--quant`. Available: {}",
        list_tree_paths(candidates)
    );
}

fn list_tree_paths(entries: &[&HfTreeEntry]) -> String {
    entries
        .iter()
        .take(10)
        .map(|e| e.path.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

fn fetch_repo_tree(
    client: &Client,
    hub: &HubConfig,
    repo: &str,
    revision: &str,
) -> Result<Vec<HfTreeEntry>> {
    let mut url = Url::parse(&hub.endpoint)?;
    url.path_segments_mut()
        .map_err(|()| anyhow::anyhow!("invalid endpoint URL"))?
        .extend(["api", "models"])
        .extend(repo.split('/'))
        .push("tree")
        .push(revision);

    let resp = send_with_safe_redirects(client, url, hub.token.as_deref(), None)?;
    ensure!(
        resp.status().is_success(),
        "Hugging Face API returned HTTP {} when listing {repo}@{revision}",
        resp.status()
    );
    let entries: Vec<HfTreeEntry> = resp
        .json()
        .with_context(|| format!("parse Hugging Face tree listing for {repo}"))?;
    Ok(entries)
}

fn download_catalog_entry(
    client: &Client,
    hub: &HubConfig,
    paths: &DubuPaths,
    id: &str,
    entry: &CatalogModelEntry,
    quiet: bool,
) -> Result<PullOutcome> {
    let model_dir = paths.model_dir.join(id);
    fs::create_dir_all(&model_dir)?;

    let mut installed_files = Vec::new();
    let mut all_cached = true;
    let mut primary_repo = hub.repo.clone();
    let mut primary_rev = hub.revision.clone();

    for (idx, file_spec) in entry.files.iter().enumerate() {
        let repo = file_spec.repo.as_deref().unwrap_or(&hub.repo);
        let revision = file_spec.revision.as_deref().unwrap_or(&hub.revision);
        let remote_path = file_spec.source_path.as_deref().unwrap_or(&file_spec.path);
        if idx == 0 {
            primary_repo = repo.to_owned();
            primary_rev = revision.to_owned();
        }
        let target_name = file_spec.file_name().to_owned();
        let dest = model_dir.join(&target_name);
        let (cached, bytes, sha256) = download_single_artifact(
            client,
            hub,
            repo,
            revision,
            remote_path,
            &dest,
            file_spec.bytes,
            file_spec.sha256.as_deref(),
            quiet,
        )?;
        all_cached &= cached;
        installed_files.push(InstalledFile {
            name: target_name,
            path: dest,
            bytes,
            sha256,
        });
    }

    let primary_path = installed_files
        .first()
        .map(|f| f.path.clone())
        .context("model entry had no files")?;
    let total_bytes: u64 = installed_files.iter().map(|f| f.bytes).sum();

    let installed = InstalledModel {
        id: id.to_owned(),
        repo: primary_repo.clone(),
        revision: primary_rev.clone(),
        files: installed_files.clone(),
        primary_path: primary_path.clone(),
        total_bytes,
        context: entry.context,
        installed_at_unix: unix_timestamp(),
    };

    let mut reg = ModelRegistry::load(&paths.registry_path)?;
    reg.upsert(installed);
    reg.save(&paths.registry_path)?;

    Ok(PullOutcome {
        id: id.to_owned(),
        repo: primary_repo,
        revision: primary_rev,
        primary_path,
        files: installed_files,
        total_bytes,
        already_installed: all_cached,
    })
}

#[allow(clippy::too_many_arguments)]
fn download_single_artifact(
    client: &Client,
    hub: &HubConfig,
    repo: &str,
    revision: &str,
    remote_path: &str,
    dest: &Path,
    expected_bytes: Option<u64>,
    expected_sha256: Option<&str>,
    quiet: bool,
) -> Result<(bool, u64, String)> {
    if dest.is_file() {
        let (actual_bytes, actual_sha) = hash_file(dest)?;
        let size_ok = expected_bytes.is_none_or(|b| b == actual_bytes);
        let sha_ok = expected_sha256.is_none_or(|s| s.eq_ignore_ascii_case(&actual_sha));
        if size_ok && sha_ok {
            return Ok((true, actual_bytes, actual_sha));
        }
        if !quiet {
            eprintln!(
                "Existing {} failed verification; re-downloading...",
                dest.display()
            );
        }
        fs::remove_file(dest)?;
    }

    let part_path = part_file_path(dest);
    let mut resume_offset = match fs::metadata(&part_path) {
        Ok(meta) if meta.is_file() => {
            if expected_bytes.is_some_and(|exp| meta.len() > exp) {
                fs::remove_file(&part_path)?;
                0
            } else {
                meta.len()
            }
        }
        Ok(_) => bail!("invalid partial download path {}", part_path.display()),
        Err(err) if err.kind() == io::ErrorKind::NotFound => 0,
        Err(err) => return Err(err.into()),
    };

    if expected_bytes.is_some_and(|exp| exp > 0 && resume_offset == exp) {
        let (bytes, sha) = hash_file(&part_path)?;
        if expected_sha256.is_none_or(|s| s.eq_ignore_ascii_case(&sha)) {
            atomic_replace_file(&part_path, dest)?;
            return Ok((false, bytes, sha));
        }
        fs::remove_file(&part_path)?;
        resume_offset = 0;
    }

    let resp = match fetch_hub_response(client, hub, repo, revision, remote_path, resume_offset) {
        Ok(r) => r,
        Err(err) if repo == hub.repo && remote_path.starts_with("weights/") => {
            return Err(err).with_context(|| {
                format!(
                    "catalog model '{remote_path}' is not published in {}@{revision} yet. Set DUBU_HF_REPO / --hf-repo to a populated catalog or pull a public GGUF directly (e.g. `dubu pull owner/repo:file.gguf`)",
                    hub.repo
                )
            });
        }
        Err(err) => return Err(err),
    };

    let status = resp.status();
    let is_partial = status == StatusCode::PARTIAL_CONTENT;
    ensure!(
        status == StatusCode::OK || is_partial,
        "Hugging Face returned HTTP {status} for {repo}/{remote_path}"
    );

    if is_partial {
        ensure!(
            resume_offset > 0,
            "unexpected HTTP 206 Partial Content without Range request"
        );
    } else {
        resume_offset = 0;
    }

    let content_length = resp
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok());
    let total_expected = expected_bytes.or_else(|| content_length.map(|cl| resume_offset + cl));

    let mut file = if resume_offset > 0 {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&part_path)
            .with_context(|| format!("open partial file {}", part_path.display()))?;
        f.seek(SeekFrom::Start(resume_offset))?;
        f
    } else {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&part_path)
            .with_context(|| format!("create partial file {}", part_path.display()))?
    };

    if !quiet {
        let name = dest.file_name().and_then(|s| s.to_str()).unwrap_or("model");
        if resume_offset > 0 {
            eprintln!(
                "Resuming {name} from {} MiB ({repo})...",
                resume_offset / (1024 * 1024)
            );
        } else {
            eprintln!("Downloading {name} from {repo}...");
        }
    }

    let mut reader = resp;
    let mut buf = vec![0u8; 256 * 1024];
    let mut downloaded = resume_offset;
    let mut last_report = Instant::now();
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;
        if let Some(limit) = expected_bytes
            && downloaded > limit
        {
            drop(file);
            let _ = fs::remove_file(&part_path);
            bail!("download exceeded expected byte length ({limit} bytes)");
        }
        if !quiet && last_report.elapsed() >= Duration::from_millis(750) {
            last_report = Instant::now();
            if let Some(total) = total_expected.filter(|&t| t > 0) {
                let pct = (downloaded as f64 / total as f64) * 100.0;
                eprint!(
                    "\r  {:.1} / {:.1} MiB ({:.0}%)",
                    downloaded as f64 / (1024.0 * 1024.0),
                    total as f64 / (1024.0 * 1024.0),
                    pct
                );
            } else {
                eprint!("\r  {:.1} MiB", downloaded as f64 / (1024.0 * 1024.0));
            }
            let _ = io::stderr().flush();
        }
    }
    if !quiet {
        eprintln!();
    }
    file.sync_all()?;
    drop(file);

    let (actual_bytes, actual_sha) = hash_file(&part_path)?;
    if let Some(exp_bytes) = expected_bytes
        && actual_bytes != exp_bytes
    {
        let _ = fs::remove_file(&part_path);
        bail!(
            "size mismatch for {}: expected {exp_bytes} bytes, got {actual_bytes}",
            dest.display()
        );
    }
    if let Some(exp_sha) = expected_sha256
        && !actual_sha.eq_ignore_ascii_case(exp_sha)
    {
        let _ = fs::remove_file(&part_path);
        bail!(
            "SHA-256 mismatch for {}: expected {exp_sha}, got {actual_sha}",
            dest.display()
        );
    }

    atomic_replace_file(&part_path, dest)?;
    Ok((false, actual_bytes, actual_sha))
}

fn fetch_hub_response(
    client: &Client,
    hub: &HubConfig,
    repo: &str,
    revision: &str,
    remote_path: &str,
    offset: u64,
) -> Result<Response> {
    let mut url = Url::parse(&hub.endpoint)?;
    url.path_segments_mut()
        .map_err(|()| anyhow::anyhow!("invalid endpoint URL"))?
        .extend(repo.split('/'))
        .push("resolve")
        .push(revision)
        .extend(remote_path.split('/'));

    let resp = send_with_safe_redirects(
        client,
        url,
        hub.token.as_deref(),
        (offset > 0).then_some(offset),
    )?;
    ensure!(
        matches!(resp.status(), StatusCode::OK | StatusCode::PARTIAL_CONTENT),
        "Hugging Face returned HTTP {} for {repo}/{remote_path}",
        resp.status()
    );
    Ok(resp)
}

fn send_with_safe_redirects(
    client: &Client,
    initial_url: Url,
    token: Option<&str>,
    range_offset: Option<u64>,
) -> Result<Response> {
    let initial_host = initial_url.host_str().map(str::to_owned);
    let initial_port = initial_url.port_or_known_default();
    let mut current = initial_url;
    let mut send_token = token.is_some();

    for _ in 0..10 {
        ensure_allowed_hub_url(&current)?;
        let mut req = client
            .get(current.clone())
            .header(header::ACCEPT_ENCODING, "identity");
        if let Some(offset) = range_offset {
            req = req.header(header::RANGE, format!("bytes={offset}-"));
        }
        if send_token && let Some(tok) = token {
            req = req.bearer_auth(tok);
        }
        let resp = req.send().map_err(reqwest::Error::without_url)?;
        if resp.status().is_redirection() {
            let loc = resp
                .headers()
                .get(header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .context("missing redirect Location header")?;
            let next = current
                .join(loc)
                .map_err(|_| anyhow::anyhow!("invalid redirect URL"))?;
            ensure_allowed_hub_url(&next)?;
            let same_origin = next.host_str() == initial_host.as_deref()
                && next.port_or_known_default() == initial_port;
            send_token &= same_origin;
            current = next;
            continue;
        }
        return Ok(resp);
    }
    bail!("too many redirects from Hub")
}

fn ensure_allowed_hub_url(url: &Url) -> Result<()> {
    let is_loopback = matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    ensure!(
        url.scheme() == "https" || (url.scheme() == "http" && is_loopback),
        "Hub URLs must use HTTPS (or loopback HTTP for tests)"
    );
    ensure!(
        url.username().is_empty() && url.password().is_none(),
        "Hub URLs must not contain embedded credentials"
    );
    Ok(())
}

fn build_http_client() -> Result<Client> {
    Client::builder()
        .redirect(redirect::Policy::none())
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(3600))
        .build()
        .context("build HTTP client")
}

fn part_file_path(dest: &Path) -> PathBuf {
    let name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("download");
    dest.with_file_name(format!("{name}.part"))
}

fn atomic_replace_file(src: &Path, dst: &Path) -> Result<()> {
    #[cfg(target_os = "windows")]
    if dst.exists() {
        fs::remove_file(dst)?;
    }
    fs::rename(src, dst).with_context(|| format!("move {} to {}", src.display(), dst.display()))
}

fn hash_file(path: &Path) -> Result<(u64, String)> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hex::encode(hasher.finalize())))
}

fn derive_id_from_repo(repo: &str, file: Option<&str>) -> String {
    let base = file
        .and_then(|f| Path::new(f).file_stem().and_then(|s| s.to_str()))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| repo.rsplit('/').next().unwrap_or("model"));
    sanitize_id(base)
}

fn sanitize_id(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() || c == '.' {
            out.push(c);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "model".to_owned()
    } else {
        trimmed.chars().take(80).collect()
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GiB", bytes as f64 / GIB_F)
    } else if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

pub fn dedup_catalog_ids(entries: &[CatalogModelEntry]) -> Vec<String> {
    let mut seen = HashSet::new();
    entries
        .iter()
        .filter(|e| seen.insert(e.id.clone()))
        .map(|e| e.id.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;

    #[test]
    fn parses_model_specs_and_rejects_traversal() -> Result<()> {
        assert_eq!(
            ModelSpec::parse("qwen3-0.6b")?,
            ModelSpec::Alias("qwen3-0.6b".to_owned())
        );
        assert_eq!(
            ModelSpec::parse("Qwen/Qwen3-0.6B-GGUF")?,
            ModelSpec::HfRepo {
                repo: "Qwen/Qwen3-0.6B-GGUF".to_owned(),
                revision: None,
            }
        );
        assert_eq!(
            ModelSpec::parse("Qwen/Qwen3-0.6B-GGUF@abc123:Qwen3-0.6B-Q8_0.gguf")?,
            ModelSpec::HfFile {
                repo: "Qwen/Qwen3-0.6B-GGUF".to_owned(),
                revision: Some("abc123".to_owned()),
                file: "Qwen3-0.6B-Q8_0.gguf".to_owned(),
            }
        );
        assert_eq!(
            ModelSpec::parse("hf://unsloth/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-IQ4_NL.gguf")?,
            ModelSpec::HfFile {
                repo: "unsloth/gemma-4-E4B-it-GGUF".to_owned(),
                revision: None,
                file: "gemma-4-E4B-it-IQ4_NL.gguf".to_owned(),
            }
        );
        assert!(ModelSpec::parse("owner/repo:../secret.gguf").is_err());
        assert!(ModelSpec::parse("owner/repo:a\\b.gguf").is_err());
        assert!(ModelSpec::parse("   ").is_err());
        Ok(())
    }

    fn spawn_once_server(
        handler: impl FnOnce(Vec<String>) -> Vec<u8> + Send + 'static,
    ) -> (String, mpsc::Receiver<Vec<String>>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                let mut reader = io::BufReader::new(stream.try_clone().expect("clone stream"));
                let mut lines = Vec::new();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    lines.push(line.trim_end_matches(['\r', '\n']).to_owned());
                }
                let _ = tx.send(lines.clone());
                let resp = handler(lines);
                let _ = stream.write_all(&resp);
            }
        });
        (format!("http://{addr}"), rx)
    }

    #[test]
    fn pulls_verifies_sha_and_registers_model() -> Result<()> {
        let payload = b"GGUF_TEST_MODEL_BYTES";
        let sha = hex::encode(Sha256::digest(payload));
        let (endpoint, rx) = spawn_once_server(move |_| {
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                payload.len(),
                String::from_utf8_lossy(payload)
            )
            .into_bytes()
        });

        let tmp = tempfile::tempdir()?;
        let paths = DubuPaths::from_home(tmp.path().to_path_buf());
        let hub = HubConfig::from_env(
            Some("dubu-stack/catalog"),
            Some("main"),
            Some(&endpoint),
            Some("secret-token"),
        )?;
        let spec = ModelSpec::parse("demo/repo:demo-model.gguf")?;
        let out = pull_model(
            &spec,
            &hub,
            &paths,
            &PullOptions {
                quiet: true,
                ..PullOptions::default()
            },
        )?;
        assert_eq!(out.total_bytes, payload.len() as u64);
        assert_eq!(out.files[0].sha256, sha);
        assert!(out.primary_path.is_file());

        let req_lines = rx.recv_timeout(Duration::from_secs(2))?;
        assert!(
            req_lines
                .iter()
                .any(|l| l.eq_ignore_ascii_case("authorization: Bearer secret-token"))
        );

        let mut reg = ModelRegistry::load(&paths.registry_path)?;
        assert_eq!(reg.resolve_path(&out.id), Some(out.primary_path.clone()));
        assert!(reg.remove(&out.id, true)?.is_some());
        assert!(!out.primary_path.exists());
        Ok(())
    }

    #[test]
    fn resumes_partial_download_and_strips_token_on_cross_origin_redirect() -> Result<()> {
        let full = b"0123456789";
        let (cdn_url, cdn_rx) = spawn_once_server(move |lines| {
            let has_range = lines
                .iter()
                .any(|l| l.to_ascii_lowercase().starts_with("range: bytes=4-"));
            assert!(has_range, "expected range resume header");
            let body = &full[4..];
            format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 4-9/10\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                String::from_utf8_lossy(body)
            )
            .into_bytes()
        });

        let redirect_target = format!("{cdn_url}/signed-blob");
        let (hub_url, hub_rx) = spawn_once_server(move |_| {
            format!(
                "HTTP/1.1 302 Found\r\nLocation: {redirect_target}\r\nContent-Length: 0\r\n\r\n"
            )
            .into_bytes()
        });

        let tmp = tempfile::tempdir()?;
        let paths = DubuPaths::from_home(tmp.path().to_path_buf());
        let model_dir = paths.model_dir.join("resume-model");
        fs::create_dir_all(&model_dir)?;
        fs::write(model_dir.join("resume.gguf.part"), b"0123")?;

        let hub = HubConfig::from_env(None, None, Some(&hub_url), Some("hf_secret"))?;
        let out = pull_model(
            &ModelSpec::HfFile {
                repo: "demo/repo".to_owned(),
                revision: Some("main".to_owned()),
                file: "resume.gguf".to_owned(),
            },
            &hub,
            &paths,
            &PullOptions {
                id_override: Some("resume-model".to_owned()),
                quiet: true,
                ..PullOptions::default()
            },
        )?;
        assert_eq!(fs::read(&out.primary_path)?, b"0123456789");

        let hub_headers = hub_rx.recv_timeout(Duration::from_secs(2))?;
        assert!(
            hub_headers
                .iter()
                .any(|l| l.eq_ignore_ascii_case("authorization: Bearer hf_secret"))
        );
        let cdn_headers = cdn_rx.recv_timeout(Duration::from_secs(2))?;
        assert!(
            !cdn_headers
                .iter()
                .any(|l| l.to_ascii_lowercase().starts_with("authorization:")),
            "token must be stripped on cross-origin redirect"
        );
        Ok(())
    }

    #[test]
    fn tree_api_selects_quant_and_rejects_bad_sha_cleanup() -> Result<()> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let addr = listener.local_addr()?;
        let endpoint = format!("http://{addr}");
        let bad_sha = "0".repeat(64);
        thread::spawn(move || {
            for idx in 0..2 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut reader = io::BufReader::new(stream.try_clone().expect("clone"));
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                    }
                    let resp = if idx == 0 {
                        let json = serde_json::json!([
                            {"type": "file", "path": "model-Q8_0.gguf", "size": 5, "lfs": {"oid": format!("sha256:{bad_sha}"), "size": 5}},
                            {"type": "file", "path": "model-Q4_K_M.gguf", "size": 5}
                        ])
                        .to_string();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                            json.len(),
                            json
                        )
                    } else {
                        "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nHELLO".to_owned()
                    };
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
        });

        let tmp = tempfile::tempdir()?;
        let paths = DubuPaths::from_home(tmp.path().to_path_buf());
        let hub = HubConfig::from_env(None, None, Some(&endpoint), None)?;
        let err = pull_model(
            &ModelSpec::HfRepo {
                repo: "demo/quant-repo".to_owned(),
                revision: Some("main".to_owned()),
            },
            &hub,
            &paths,
            &PullOptions {
                quant: Some("Q8_0".to_owned()),
                quiet: true,
                ..PullOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert!(
            !paths
                .model_dir
                .join("model-q8-0/model-Q8_0.gguf.part")
                .exists()
        );
        Ok(())
    }

    #[test]
    fn embedded_catalog_contains_selected_generation_models() {
        let entries = load_embedded_catalog_entries();
        let gen_ids: std::collections::BTreeSet<&str> = entries
            .iter()
            .filter(|e| e.kind == "generation")
            .map(|e| e.id.as_str())
            .collect();
        let expected: std::collections::BTreeSet<&str> = [
            "deepseek-4-1-flash",
            "gemma-4-31b",
            "mistral-5-nano",
            "muse-glimmer-1-5",
            "qwen4-35b-a3b",
        ]
        .into_iter()
        .collect();
        assert_eq!(gen_ids, expected);
    }

    #[test]
    fn selected_catalog_cache_matches_repo_and_revision() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let paths = DubuPaths::from_home(tmp.path().to_path_buf());
        let hub = HubConfig::from_env(Some("org/custom-catalog"), Some("main"), None, None)?;
        let cached_entries = vec![CatalogModelEntry {
            id: "muse-glimmer".to_owned(),
            kind: "generation".to_owned(),
            context: Some(32768),
            approx_gib: Some(12.0),
            source: "hf:org/custom-catalog".to_owned(),
            files: vec![],
        }];
        save_cached_remote_catalog(&paths, &hub, &cached_entries)?;

        let loaded = load_selected_catalog_local(&paths, None, &hub);
        assert_eq!(loaded.label, "org/custom-catalog");
        assert_eq!(loaded.entries, cached_entries);

        let other_hub = HubConfig::from_env(Some("org/other-catalog"), Some("main"), None, None)?;
        let other_loaded = load_selected_catalog_local(&paths, None, &other_hub);
        assert_ne!(other_loaded.entries, cached_entries);
        Ok(())
    }
}

pub mod bundle;
