use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use reqwest::Url;
use reqwest::blocking::Client;
use serde::Deserialize;
use std::collections::HashSet;
use std::sync::LazyLock;

use super::HubConfig;
use super::http::send_with_safe_redirects;

static DUBU_RANK_SHARD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^rank([0-9]+)-of-([0-9]+)\.dubu$").expect("valid rank regex"));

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
