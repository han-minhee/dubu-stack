use anyhow::{Context, Result, bail, ensure};
use reqwest::blocking::{Client, Response};
use reqwest::{StatusCode, Url, header, redirect};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::catalog::CatalogModelEntry;
use super::{GIB_F, HubConfig};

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
            let loc = match resp.headers().get(header::LOCATION) {
                Some(v) => v.to_str().context("invalid redirect Location header")?,
                None => bail!("missing redirect Location header"),
            };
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
        total = total
            .checked_add(n as u64)
            .context("hashed file byte count overflow")?;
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
