use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use reqwest::blocking::{Client, Response};
use reqwest::{StatusCode, Url, header, redirect};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static DUBU_RANK_SHARD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^rank([0-9]+)-of-([0-9]+)\.dubu$").expect("valid rank regex"));

use super::catalog::*;
use super::*;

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
pub(super) struct HfTreeEntry {
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) path: String,
    #[serde(default)]
    pub(super) size: Option<u64>,
    #[serde(default)]
    pub(super) lfs: Option<HfTreeLfs>,
}

#[derive(Deserialize)]
pub(super) struct HfTreeLfs {
    #[serde(default)]
    pub(super) oid: Option<String>,
    #[serde(default)]
    pub(super) size: Option<u64>,
}

pub fn pull_model(
    spec: &ModelSpec,
    hub: &HubConfig,
    paths: &Paths,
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
            let entry = resolve_alias_entry(alias, paths, hub, opts)?;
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
            let selected = select_model_from_repo(&client, hub, repo, rev, opts.quant.as_deref())?;
            let first = selected
                .first()
                .context("no model file selected from Hugging Face repository")?;
            let id = opts
                .id_override
                .clone()
                .unwrap_or_else(|| derive_id_from_repo(repo, Some(&first.path)));
            let total_bytes: Option<u64> = selected
                .iter()
                .try_fold(0u64, |acc, f| acc.checked_add(f.size?));
            let files = selected
                .into_iter()
                .map(|f| CatalogFileSpec {
                    path: f.path,
                    bytes: f.size,
                    sha256: f.sha256,
                    repo: Some(repo.clone()),
                    revision: Some(rev.to_owned()),
                    source_path: None,
                })
                .collect();
            let entry = CatalogModelEntry {
                id: id.clone(),
                kind: "generation".to_owned(),
                context: None,
                approx_gib: total_bytes.map(|b| (b as f64) / GIB_F),
                source: format!("hf:{repo}"),
                files,
            };
            download_catalog_entry(&client, hub, paths, &id, &entry, opts.quiet)
        }
    }
}

pub(super) fn resolve_alias_entry(
    alias: &str,
    paths: &Paths,
    hub: &HubConfig,
    opts: &PullOptions,
) -> Result<CatalogModelEntry> {
    if opts.from_hub {
        return fetch_remote_catalog(hub)
            .context("fetch requested Hub catalog")?
            .into_iter()
            .find(|e| e.id == alias)
            .with_context(|| format!("model alias '{alias}' absent from requested Hub catalog"));
    }
    if alias == DEFAULT_STARTER_MODEL {
        return Ok(built_in_starter_entry());
    }
    let local_entries = discover_catalog(paths, opts.catalog_dir.as_deref(), hub).entries;
    if let Some(found) = local_entries.iter().find(|e| e.id == alias) {
        return Ok(found.clone());
    }

    let available: Vec<String> = local_entries.into_iter().map(|e| e.id).collect();
    bail!(
        "unknown model alias '{alias}'. Known catalog models: {}. Or pass a Hugging Face repo directly: dubu pull owner/repo",
        available.join(", ")
    );
}

pub(super) struct SelectedRepoFile {
    pub(super) path: String,
    pub(super) size: Option<u64>,
    pub(super) sha256: Option<String>,
}

fn repo_parent_dir(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(dir, _)| dir)
}

fn repo_file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn is_table_path(path: &str) -> bool {
    path.to_ascii_lowercase()
        .split('/')
        .any(|seg| seg == "tables")
}

fn is_dubu_path(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".dubu")
}

fn is_gguf_path(path: &str) -> bool {
    path.to_ascii_lowercase().ends_with(".gguf")
}

fn to_selected_repo_file(entry: &HfTreeEntry) -> SelectedRepoFile {
    let size = entry.lfs.as_ref().and_then(|l| l.size).or(entry.size);
    let sha256 = entry
        .lfs
        .as_ref()
        .and_then(|l| l.oid.as_deref())
        .map(|oid| oid.strip_prefix("sha256:").unwrap_or(oid))
        .filter(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_ascii_lowercase);
    SelectedRepoFile {
        path: entry.path.clone(),
        size,
        sha256,
    }
}

fn complete_gguf_shard_set<'a>(candidates: &[&'a HfTreeEntry]) -> Option<Vec<&'a HfTreeEntry>> {
    if candidates.is_empty() || !candidates.iter().all(|e| is_gguf_path(&e.path)) {
        return None;
    }
    let dir = repo_parent_dir(&candidates[0].path);
    let mut prefix: Option<String> = None;
    let mut total: Option<usize> = None;
    let mut numbered: Vec<(usize, &'a HfTreeEntry)> = Vec::with_capacity(candidates.len());

    for &entry in candidates {
        if repo_parent_dir(&entry.path) != dir {
            return None;
        }
        let name = repo_file_name(&entry.path);
        let caps = crate::catalog::profile::SHARD.captures(name)?;
        let p = &caps[1];
        let idx: usize = caps[2].parse().ok()?;
        let n: usize = caps[3].parse().ok()?;
        if n == 0 || idx == 0 || idx > n {
            return None;
        }
        if let Some(prev_p) = &prefix {
            if prev_p != p {
                return None;
            }
        } else {
            prefix = Some(p.to_owned());
        }
        if let Some(prev_n) = total {
            if prev_n != n {
                return None;
            }
        } else {
            total = Some(n);
        }
        numbered.push((idx, entry));
    }

    let expected = total?;
    if numbered.len() != expected {
        return None;
    }
    numbered.sort_by_key(|(idx, e)| (*idx, e.path.as_str()));
    for (pos, (idx, _)) in numbered.iter().enumerate() {
        if *idx != pos + 1 {
            return None;
        }
    }
    Some(numbered.into_iter().map(|(_, e)| e).collect())
}

fn complete_dubu_shard_set<'a>(
    candidates: &[&'a HfTreeEntry],
    all_entries: &'a [HfTreeEntry],
) -> Option<Vec<&'a HfTreeEntry>> {
    let mut dir: Option<&str> = None;
    let mut total: Option<usize> = None;
    let mut numbered: Vec<(usize, &'a HfTreeEntry)> = Vec::new();
    let mut extras: Vec<&'a HfTreeEntry> = Vec::new();

    for &entry in candidates {
        if !is_dubu_path(&entry.path) {
            return None;
        }
        let name_lower = repo_file_name(&entry.path).to_ascii_lowercase();
        let entry_dir = repo_parent_dir(&entry.path);
        if let Some(caps) = DUBU_RANK_SHARD.captures(&name_lower) {
            let idx: usize = caps[1].parse().ok()?;
            let n: usize = caps[2].parse().ok()?;
            if n == 0 || idx >= n {
                return None;
            }
            if let Some(prev_dir) = dir {
                if prev_dir != entry_dir {
                    return None;
                }
            } else {
                dir = Some(entry_dir);
            }
            if let Some(prev_n) = total {
                if prev_n != n {
                    return None;
                }
            } else {
                total = Some(n);
            }
            numbered.push((idx, entry));
        } else if name_lower == "engram.dubu" {
            extras.push(entry);
        } else {
            return None;
        }
    }

    let shard_dir = dir?;
    let expected = total?;
    if numbered.len() != expected || extras.iter().any(|e| repo_parent_dir(&e.path) != shard_dir) {
        return None;
    }
    numbered.sort_by_key(|(idx, e)| (*idx, e.path.as_str()));
    for (pos, (idx, _)) in numbered.iter().enumerate() {
        if *idx != pos {
            return None;
        }
    }
    let mut out: Vec<&'a HfTreeEntry> = numbered.into_iter().map(|(_, e)| e).collect();
    let mut seen: HashSet<&str> = out.iter().map(|e| e.path.as_str()).collect();
    for sibling in all_entries {
        if sibling.kind == "file"
            && repo_parent_dir(&sibling.path) == shard_dir
            && repo_file_name(&sibling.path).eq_ignore_ascii_case("engram.dubu")
            && seen.insert(sibling.path.as_str())
        {
            out.push(sibling);
        }
    }
    Some(out)
}

pub(super) fn select_model_from_repo(
    client: &Client,
    hub: &HubConfig,
    repo: &str,
    revision: &str,
    quant: Option<&str>,
) -> Result<Vec<SelectedRepoFile>> {
    let entries = fetch_repo_tree(client, hub, repo, revision)?;
    let quant_lower = quant.map(str::to_ascii_lowercase);
    let quant_wants_tables = quant_lower
        .as_deref()
        .is_some_and(|q| q.contains("tables") || q.contains("engram"));
    let quant_wants_heretic = quant_lower
        .as_deref()
        .is_some_and(|q| q.contains("heretic"));

    let mut candidates: Vec<&HfTreeEntry> = entries
        .iter()
        .filter(|e| e.kind == "file" && (is_dubu_path(&e.path) || is_gguf_path(&e.path)))
        .filter(|e| quant.is_some() || !e.path.to_ascii_lowercase().contains("mmproj"))
        .collect();

    let has_runnable_dubu = candidates
        .iter()
        .any(|e| is_dubu_path(&e.path) && !is_table_path(&e.path));
    let has_gguf = candidates.iter().any(|e| is_gguf_path(&e.path));
    let has_table_dubu = candidates
        .iter()
        .any(|e| is_dubu_path(&e.path) && is_table_path(&e.path));

    if !has_runnable_dubu && !has_gguf {
        if has_table_dubu && !quant_wants_tables {
            bail!(
                "only auxiliary tables exist in {repo}@{revision}; no runnable model weights are published yet"
            );
        }
        ensure!(
            !candidates.is_empty(),
            "no .dubu or .gguf files found in Hugging Face repo {repo}@{revision}"
        );
    } else if has_runnable_dubu && !quant_wants_tables {
        candidates.retain(|e| !is_dubu_path(&e.path) || !is_table_path(&e.path));
    }

    let mut filtered = if let Some(q_lower) = quant_lower.as_deref() {
        let q = quant.unwrap_or(q_lower);
        let matches: Vec<&HfTreeEntry> = candidates
            .iter()
            .copied()
            .filter(|e| e.path.to_ascii_lowercase().contains(q_lower))
            .collect();
        ensure!(
            !matches.is_empty(),
            "no .dubu or .gguf file matching '--quant {q}' in {repo}. Available: {}",
            list_tree_paths(&candidates)
        );
        matches
    } else {
        candidates.clone()
    };

    if filtered.iter().all(|e| is_dubu_path(&e.path)) && filtered.len() > 1 && !quant_wants_heretic
    {
        let non_heretic: Vec<&HfTreeEntry> = filtered
            .iter()
            .copied()
            .filter(|e| !e.path.to_ascii_lowercase().contains("heretic"))
            .collect();
        if !non_heretic.is_empty() {
            filtered = non_heretic;
        }
    }

    if let Some(shards) = complete_gguf_shard_set(&filtered) {
        return Ok(shards.into_iter().map(to_selected_repo_file).collect());
    }
    // This profile uses a shared table outside the rank directory. Resolve the
    // whole set before downloading anything, even for a rank-specific filter.
    let deepseek_tp2 = (repo.eq_ignore_ascii_case("dubu-stack/DeepSeek-V4.1-Flash-1214-DUBU")
        || repo.eq_ignore_ascii_case("dubu-stack/DeepSeek-V4.1-Flash-1214-Uncensored-DUBU"))
        && filtered
            .iter()
            .any(|e| e.path.starts_with("weights/200gb-2node/rank"));
    let hy4_tp = repo.eq_ignore_ascii_case("dubu-stack/Hy4.1-flash-DUBU")
        && filtered
            .iter()
            .any(|e| e.path.starts_with("weights/") && repo_file_name(&e.path).contains("-of-"));
    if let Some(mut shards) = complete_dubu_shard_set(&filtered, &entries) {
        if deepseek_tp2
            && !shards
                .iter()
                .any(|e| repo_file_name(&e.path) == "engram.dubu")
        {
            let table = entries
                .iter()
                .find(|e| e.kind == "file" && e.path == "tables/engram/fp8/engram.dubu")
                .context(
                    "DeepSeek 200gb-2node requires the FP8 Engram table at the same revision",
                )?;
            shards.push(table);
        } else if hy4_tp
            && !shards
                .iter()
                .any(|e| repo_file_name(&e.path) == "engram.dubu")
            && let Some(table) = entries
                .iter()
                .find(|e| e.kind == "file" && e.path == "tables/engram/q8_0/engram.dubu")
        {
            shards.push(table);
        }
        return Ok(shards.into_iter().map(to_selected_repo_file).collect());
    }
    ensure!(
        !deepseek_tp2,
        "DeepSeek 200gb-2node requires both rank files"
    );

    if filtered.iter().all(|e| is_dubu_path(&e.path)) {
        if filtered.len() == 1 {
            let mut out = vec![filtered[0]];
            if repo.eq_ignore_ascii_case("dubu-stack/Hy4.1-flash-DUBU")
                && filtered[0].path.starts_with("weights/")
                && !repo_file_name(&filtered[0].path).eq_ignore_ascii_case("engram.dubu")
            {
                let table = entries
                    .iter()
                    .find(|e| e.kind == "file" && e.path == "tables/engram/q8_0/engram.dubu")
                    .context("Hy4.1-flash requires the Q8_0 Engram table at the same revision")?;
                out.push(table);
            }
            return Ok(out.into_iter().map(to_selected_repo_file).collect());
        }
        bail!(
            "multiple .dubu files found in {repo}; specify one with `owner/repo:weights/...` or `--quant <profile>`. Available: {}",
            list_tree_paths(&filtered)
        );
    }

    if filtered.iter().all(|e| is_gguf_path(&e.path)) {
        let chosen = pick_preferred_gguf(&filtered)?;
        return Ok(vec![to_selected_repo_file(chosen)]);
    }

    bail!(
        "multiple model files found in {repo}; specify one with `owner/repo:path` or `--quant`. Available: {}",
        list_tree_paths(&filtered)
    );
}

pub(super) fn pick_preferred_gguf<'a>(candidates: &[&'a HfTreeEntry]) -> Result<&'a HfTreeEntry> {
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

pub(super) fn list_tree_paths(entries: &[&HfTreeEntry]) -> String {
    entries
        .iter()
        .take(10)
        .map(|e| e.path.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) fn fetch_repo_tree(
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
    url.set_query(Some("recursive=true"));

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

pub(super) fn download_catalog_entry(
    client: &Client,
    hub: &HubConfig,
    paths: &Paths,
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
pub(super) fn download_single_artifact(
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
                    "catalog model '{remote_path}' is not published in {}@{revision} yet. Set DUBU_HUB__REPO or -s hub.repo=<owner/repo> to a populated catalog or pull a public GGUF directly (e.g. `dubu pull owner/repo:file.gguf`)",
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

    if resume_offset > 0 {
        let range = resp
            .headers()
            .get(header::CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .context("missing Content-Range on resume")?;
        verify_resume(range, resume_offset, total_expected)?;
    }
    if let Some(total) = total_expected {
        let dir = dest.parent().context("missing download directory")?;
        let free = fs2::available_space(dir).context("check model cache free space")?;
        check_space(total.saturating_sub(resume_offset), free)?;
    }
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
        let n = reader
            .read(&mut buf)
            .context("download interrupted. Retry the same model to resume")?;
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

pub(super) fn fetch_hub_response(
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

pub(super) fn send_with_safe_redirects(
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

pub(super) fn ensure_allowed_hub_url(url: &Url) -> Result<()> {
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

pub(super) fn build_http_client() -> Result<Client> {
    Client::builder()
        .redirect(redirect::Policy::none())
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(3600))
        .build()
        .context("build HTTP client")
}

pub(super) fn part_file_path(dest: &Path) -> PathBuf {
    let name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("download");
    dest.with_file_name(format!("{name}.part"))
}

pub(super) fn atomic_replace_file(src: &Path, dst: &Path) -> Result<()> {
    #[cfg(target_os = "windows")]
    if dst.exists() {
        fs::remove_file(dst)?;
    }
    fs::rename(src, dst).with_context(|| format!("move {} to {}", src.display(), dst.display()))
}

pub(super) fn hash_file(path: &Path) -> Result<(u64, String)> {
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

fn is_generic_model_stem(stem_lower: &str) -> bool {
    if matches!(stem_lower, "model" | "weights" | "engram") {
        return true;
    }
    if let Some(rest) = stem_lower.strip_prefix("rank") {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
        if let Some((a, b)) = rest.split_once("-of-") {
            return !a.is_empty()
                && !b.is_empty()
                && a.bytes().all(|c| c.is_ascii_digit())
                && b.bytes().all(|c| c.is_ascii_digit());
        }
    }
    false
}

pub(super) fn derive_id_from_repo(repo: &str, file: Option<&str>) -> String {
    let repo_name = repo.rsplit('/').next().unwrap_or("model");
    if let Some(f) = file
        && let Some(stem) = Path::new(f)
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
    {
        if is_generic_model_stem(&stem.to_ascii_lowercase()) {
            let parent_dir = f.rsplit_once('/').map(|(dir, _)| dir).and_then(|dir| {
                dir.split('/').rev().find(|seg| {
                    !seg.is_empty()
                        && !matches!(
                            seg.to_ascii_lowercase().as_str(),
                            "weights" | "models" | "shards"
                        )
                })
            });
            return match parent_dir {
                Some(seg) => sanitize_id(&format!("{repo_name}-{seg}")),
                None => sanitize_id(repo_name),
            };
        }
        return sanitize_id(stem);
    }
    sanitize_id(repo_name)
}

pub(super) fn sanitize_id(raw: &str) -> String {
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

pub(super) fn unix_timestamp() -> u64 {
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

fn verify_resume(range: &str, offset: u64, expected: Option<u64>) -> Result<()> {
    let (bounds, total) = range
        .strip_prefix("bytes ")
        .and_then(|v| v.split_once('/'))
        .context("invalid Content-Range")?;
    let (start, end) = bounds.split_once('-').context("invalid byte range")?;
    let total = total.parse::<u64>()?;
    ensure!(
        start.parse::<u64>()? == offset
            && offset < total
            && end.parse::<u64>()?.checked_add(1) == Some(total)
            && expected.is_none_or(|n| n == total),
        "unexpected resume range. Partial file preserved"
    );
    Ok(())
}

fn check_space(needed: u64, free: u64) -> Result<()> {
    ensure!(
        needed <= free,
        "insufficient model cache space. Need {needed} bytes, {free} available. Free space and retry to resume"
    );
    Ok(())
}

#[cfg(test)]
mod preflight {
    use super::*;
    #[test]
    fn resume_checks_range_and_space() {
        assert!(verify_resume("bytes 4-9/10", 4, Some(10)).is_ok());
        for range in ["bytes 0-9/10", "bytes 4-8/10", "bytes 4-10/11", "invalid"] {
            assert!(verify_resume(range, 4, Some(10)).is_err());
        }
        assert!(check_space(6, 6).is_ok());
        assert!(check_space(6, 5).is_err());
    }
}
