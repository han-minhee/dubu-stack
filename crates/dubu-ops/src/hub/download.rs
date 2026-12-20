use anyhow::{Context, Result, bail, ensure};
use reqwest::blocking::{Client, Response};
use reqwest::{StatusCode, Url, header, redirect};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[allow(unused_imports)]
use super::catalog::*;
#[allow(unused_imports)]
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

pub(super) fn resolve_alias_entry(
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

pub(super) struct SelectedRepoFile {
    pub(super) path: String,
    pub(super) size: Option<u64>,
    pub(super) sha256: Option<String>,
}

pub(super) fn select_gguf_from_repo(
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

pub(super) fn derive_id_from_repo(repo: &str, file: Option<&str>) -> String {
    let base = file
        .and_then(|f| Path::new(f).file_stem().and_then(|s| s.to_str()))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| repo.rsplit('/').next().unwrap_or("model"));
    sanitize_id(base)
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
