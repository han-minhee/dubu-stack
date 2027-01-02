use anyhow::{Context, Result, bail, ensure};
use reqwest::blocking::Client;
use reqwest::{StatusCode, header};
use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::catalog::*;
use super::*;

#[cfg(test)]
pub(super) use super::select::*;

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
            let selected = super::select::select_model_from_repo(
                &client,
                hub,
                repo,
                rev,
                opts.quant.as_deref(),
            )?;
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

    let mut available: Vec<String> = local_entries.into_iter().map(|e| e.id).collect();
    if opts.catalog_dir.is_none() {
        let bundled = load_catalog_entries(None);
        if let Some(found) = bundled.iter().find(|e| e.id == alias) {
            return Ok(found.clone());
        }
        for entry in bundled {
            if !available.iter().any(|id| id == &entry.id) {
                available.push(entry.id);
            }
        }
        available.sort();
    }

    bail!(
        "unknown model alias '{alias}'. Known catalog models: {}. Or pass a Hugging Face repo directly: dubu pull owner/repo",
        available.join(", ")
    );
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
    let total_bytes =
        crate::catalog::profile::checked_byte_sum(installed_files.iter().map(|f| f.bytes))
            .context("installed model byte total overflow")?;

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

    let content_length = match resp.headers().get(header::CONTENT_LENGTH) {
        Some(v) => Some(
            v.to_str()
                .context("invalid Content-Length header")?
                .trim()
                .parse::<u64>()
                .context("invalid Content-Length value")?,
        ),
        None => None,
    };
    let total_expected = match expected_bytes {
        Some(v) => Some(v),
        None => match content_length {
            Some(cl) => Some(
                resume_offset
                    .checked_add(cl)
                    .context("HTTP Content-Length plus resume offset overflows u64")?,
            ),
            None => None,
        },
    };

    if resume_offset > 0 {
        let range = match resp.headers().get(header::CONTENT_RANGE) {
            Some(v) => v.to_str().context("invalid Content-Range header")?,
            None => bail!("missing Content-Range on resume"),
        };
        verify_resume(range, resume_offset, total_expected)?;
    }
    if let Some(total) = total_expected {
        let dir = dest.parent().context("missing download directory")?;
        let free = fs2::available_space(dir).context("check model cache free space")?;
        let needed = total
            .checked_sub(resume_offset)
            .context("download resume offset exceeds total length")?;
        check_space(needed, free)?;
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
        downloaded = downloaded
            .checked_add(n as u64)
            .context("downloaded byte count overflow")?;
        if let Some(limit) = expected_bytes
            && downloaded > limit
        {
            drop(file);
            if let Err(cleanup_err) = fs::remove_file(&part_path) {
                tracing::warn!(
                    path = %part_path.display(),
                    error = %cleanup_err,
                    "failed to remove oversized partial download"
                );
            }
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
        if let Err(cleanup_err) = fs::remove_file(&part_path) {
            tracing::warn!(
                path = %part_path.display(),
                error = %cleanup_err,
                "failed to remove mismatched-size partial download"
            );
        }
        bail!(
            "size mismatch for {}: expected {exp_bytes} bytes, got {actual_bytes}",
            dest.display()
        );
    }
    if let Some(exp_sha) = expected_sha256
        && !actual_sha.eq_ignore_ascii_case(exp_sha)
    {
        if let Err(cleanup_err) = fs::remove_file(&part_path) {
            tracing::warn!(
                path = %part_path.display(),
                error = %cleanup_err,
                "failed to remove bad-SHA partial download"
            );
        }
        bail!(
            "SHA-256 mismatch for {}: expected {exp_sha}, got {actual_sha}",
            dest.display()
        );
    }

    atomic_replace_file(&part_path, dest)?;
    Ok((false, actual_bytes, actual_sha))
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
