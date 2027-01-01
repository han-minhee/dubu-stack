use anyhow::{Context, Result, bail, ensure};
use reqwest::Url;
use std::env;
use std::fs::{self};
use std::path::{Path, PathBuf};

pub(super) mod embedded_catalog {
    include!(concat!(env!("OUT_DIR"), "/embedded_catalog.rs"));
}
pub mod bundle;
mod catalog;
use catalog::*;
mod download;
use download::*;
mod http;
use http::*;
mod select;
#[cfg(test)]
mod tests;

pub use catalog::CatalogFileSpec;
pub use catalog::CatalogModelEntry;
pub use catalog::CatalogSnapshot;
pub use catalog::InstalledFile;
pub use catalog::InstalledModel;
pub use catalog::ModelRegistry;
pub use catalog::built_in_starter_entry;
pub use catalog::discover_catalog;
pub use catalog::fetch_remote_catalog;
pub use catalog::find_checkout_catalog_dir;
pub use catalog::load_catalog_entries;
pub use catalog::load_embedded_catalog_entries;
pub use catalog::load_selected_catalog_local;
pub use catalog::parse_catalog_manifest_bytes;
pub use catalog::refresh_remote_catalog;
pub use catalog::resolve_selected_hub;
pub use download::PullOptions;
pub use download::PullOutcome;
pub use download::pull_model;
pub use http::dedup_catalog_ids;
pub use http::format_bytes;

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
pub struct Paths {
    pub home_dir: PathBuf,
    pub model_dir: PathBuf,
    pub config_path: PathBuf,
    pub registry_path: PathBuf,
}

impl Paths {
    /// Available bytes on the volume that will store downloaded models.
    pub fn available_model_bytes(&self) -> Option<u64> {
        self.model_dir
            .ancestors()
            .find(|p| p.is_dir())
            .and_then(|p| fs2::available_space(p).ok())
    }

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
            .unwrap_or_else(|| home_dir.join("dubu.toml"));
        let registry_path = model_dir.join("registry.json");
        Self {
            home_dir,
            model_dir,
            config_path,
            registry_path,
        }
    }

    pub fn from_home(home_dir: PathBuf) -> Self {
        let model_dir = home_dir.join("models");
        let config_path = home_dir.join("dubu.toml");
        let registry_path = model_dir.join("registry.json");
        Self {
            home_dir,
            model_dir,
            config_path,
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

impl std::fmt::Debug for HubConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HubConfig").finish_non_exhaustive()
    }
}

#[derive(Clone, PartialEq, Eq)]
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
        let repo = first_non_empty(&[repo.map(str::to_owned), env::var("DUBU_HUB__REPO").ok()])
            .unwrap_or_else(|| DEFAULT_HF_REPO.to_owned());
        ensure!(
            valid_repo_slug(&repo),
            "invalid Hugging Face repository '{repo}' (expected owner/repo)"
        );

        let revision = first_non_empty(&[
            revision.map(str::to_owned),
            env::var("DUBU_HUB__REVISION").ok(),
        ])
        .unwrap_or_else(|| DEFAULT_HF_REVISION.to_owned());
        ensure!(valid_revision(&revision), "invalid revision '{revision}'");

        let endpoint_raw = first_non_empty(&[
            endpoint.map(str::to_owned),
            env::var("DUBU_HUB__ENDPOINT").ok(),
        ])
        .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());
        let endpoint_url =
            Url::parse(endpoint_raw.trim_end_matches('/')).context("invalid Hub endpoint")?;
        ensure_allowed_hub_url(&endpoint_url)?;
        ensure!(
            endpoint_url.query().is_none() && endpoint_url.fragment().is_none(),
            "Hub endpoints cannot contain a query or fragment"
        );

        let mut token = first_non_empty(&[token.map(str::to_owned), env::var("HF_TOKEN").ok()]);
        if token.is_none()
            && let Some(path) = env::var_os("HF_TOKEN_FILE").filter(|v| !v.is_empty())
        {
            token = first_non_empty(&[Some(
                fs::read_to_string(path).context("read HF_TOKEN_FILE")?,
            )]);
        }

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
