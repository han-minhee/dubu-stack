use std::path::{Path, PathBuf};

/// Role of a `.dubu` file inferred strictly from its filename.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileRole {
    /// Single-node or full model weights (`model.dubu`, `<model>-<size>.dubu`).
    Model,
    /// Distributed tensor/pipeline rank shard (`rank<r>-of-<w>.dubu`, `<stem>.rank<r>-of-<w>.dubu`).
    RankShard {
        rank: usize,
        world_size: Option<usize>,
    },
    /// Offloaded Engram conditional-memory table (`engram.dubu`, `<stem>.engram.dubu`).
    Engram,
}
fn strip_dubu_ext(fname: &str) -> Option<&str> {
    fname.strip_suffix(".dubu")
}
/// Return `true` for canonical `.dubu` filenames.
pub fn is_shard_extension(name: &str) -> bool {
    name.ends_with(".dubu")
}
/// Classify a `.dubu` file by filename alone.
pub fn classify_shard_filename(name: &str) -> Option<FileRole> {
    let fname = Path::new(name).file_name().and_then(|s| s.to_str())?;
    let stem = strip_dubu_ext(fname)?;
    if stem == "engram" || stem.ends_with(".engram") {
        return Some(FileRole::Engram);
    }
    let tag = stem.rsplit('.').next().unwrap_or(stem);
    if let Some(rest) = tag.strip_prefix("rank") {
        if let Some((r_str, w_str)) = rest.split_once("-of-") {
            if !r_str.is_empty()
                && !w_str.is_empty()
                && r_str.bytes().all(|b| b.is_ascii_digit())
                && w_str.bytes().all(|b| b.is_ascii_digit())
                && let (Ok(rank), Ok(world_size)) = (r_str.parse::<usize>(), w_str.parse::<usize>())
                && world_size > 0
                && rank < world_size
            {
                return Some(FileRole::RankShard {
                    rank,
                    world_size: Some(world_size),
                });
            }
        } else if !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
            && let Ok(rank) = rest.parse::<usize>()
        {
            return Some(FileRole::RankShard {
                rank,
                world_size: None,
            });
        }
    }
    Some(FileRole::Model)
}
/// Canonical weight filename inside a quantized `.dubu` output directory.
pub fn weight_filename(rank: usize, world_size: usize) -> String {
    if world_size <= 1 {
        "model.dubu".to_owned()
    } else {
        format!("rank{rank}-of-{world_size}.dubu")
    }
}
/// Canonical Engram table filename inside a quantized `.dubu` output directory.
pub const fn engram_filename() -> &'static str {
    "engram.dubu"
}
fn dir_dubu_entries(dir: &Path) -> Vec<(String, PathBuf, FileRole)> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(role) = classify_shard_filename(fname) {
            entries.push((fname.to_owned(), p, role));
        }
    }
    // Sort lexicographically for determinism.
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
}
/// Resolve a `.dubu` model directory or file path for `rank` and `world_size`.
pub fn resolve_shard_path(path: &Path, rank: usize, world_size: usize) -> PathBuf {
    if path.is_dir() {
        let entries = dir_dubu_entries(path);
        if world_size > 1 {
            let exact = path.join(format!("rank{rank}-of-{world_size}.dubu"));
            if exact.is_file() {
                return exact;
            }
            if let Some((_, p, _)) = entries.iter().find(|(_, _, role)| {
                matches!(
                    role,
                    FileRole::RankShard {
                        rank: r,
                        world_size: Some(w)
                    } if *r == rank && *w == world_size
                )
            }) {
                return p.clone();
            }
            if let Some((_, p, _)) = entries.iter().find(|(_, _, role)| {
                matches!(
                    role,
                    FileRole::RankShard {
                        rank: r,
                        world_size: None
                    } if *r == rank
                )
            }) {
                return p.clone();
            }
        } else {
            let model = path.join("model.dubu");
            if model.is_file() {
                return model;
            }
            let non_engram_models: Vec<&PathBuf> = entries
                .iter()
                .filter(|(_, _, role)| matches!(role, FileRole::Model))
                .map(|(_, p, _)| p)
                .collect();
            if let Some(first) = non_engram_models.first() {
                return (*first).clone();
            }
            if let Some((_, p, _)) = entries.iter().find(|(_, _, role)| {
                matches!(
                    role,
                    FileRole::RankShard {
                        rank: 0,
                        world_size: Some(_)
                    }
                )
            }) {
                return p.clone();
            }
            if let Some((_, p, _)) = entries.iter().find(|(_, _, role)| {
                matches!(
                    role,
                    FileRole::RankShard {
                        rank: 0,
                        world_size: None
                    }
                )
            }) {
                return p.clone();
            }
        }
    } else if rank > 0
        && let Some(fname) = path.file_name().and_then(|s| s.to_str())
        && let Some(stem) = strip_dubu_ext(fname)
        && let Some((prefix, tag)) = stem
            .rsplit_once('.')
            .map(|(p, t)| (Some(p), t))
            .or(Some((None, stem)))
        && let Some(rest) = tag.strip_prefix("rank0")
    {
        let sibling_name = match (prefix, rest) {
            (Some(pfx), "") => format!("{pfx}.rank{rank}.dubu"),
            (Some(pfx), suffix) if suffix.starts_with("-of-") => {
                format!("{pfx}.rank{rank}{suffix}.dubu")
            }
            (None, "") => format!("rank{rank}.dubu"),
            (None, suffix) if suffix.starts_with("-of-") => {
                format!("rank{rank}{suffix}.dubu")
            }
            _ => String::new(),
        };
        if !sibling_name.is_empty() {
            let sibling = path.with_file_name(sibling_name);
            if sibling.is_file() {
                return sibling;
            }
        }
    }
    path.to_path_buf()
}
/// Find the companion Engram `.dubu` file alongside `model_path` (or inside `model_path` when it
/// is a directory, supporting `engram.dubu` and `<stem>.engram.dubu`).
pub fn find_engram_path(model_path: &Path) -> Option<PathBuf> {
    if model_path.is_dir() {
        let engram = model_path.join("engram.dubu");
        if engram.is_file() {
            return Some(engram);
        }
        let entries = dir_dubu_entries(model_path);
        if let Some((_, p, _)) = entries
            .iter()
            .find(|(_, _, role)| matches!(role, FileRole::Engram))
        {
            return Some(p.clone());
        }
        return None;
    }
    let parent = model_path.parent()?;
    if let Some(fname) = model_path.file_name().and_then(|s| s.to_str())
        && let Some(raw_stem) = strip_dubu_ext(fname)
    {
        let base_stem = match raw_stem.rsplit_once('.') {
            Some((pfx, tag))
                if matches!(
                    classify_shard_filename(&format!("{tag}.dubu")),
                    Some(FileRole::RankShard { .. })
                ) =>
            {
                pfx
            }
            _ => raw_stem,
        };
        if !base_stem.is_empty()
            && base_stem != "model"
            && !matches!(
                classify_shard_filename(&format!("{base_stem}.dubu")),
                Some(FileRole::RankShard { .. } | FileRole::Engram)
            )
        {
            let stem_engram = parent.join(format!("{base_stem}.engram.dubu"));
            if stem_engram.is_file() {
                return Some(stem_engram);
            }
        }
    }
    let engram = parent.join("engram.dubu");
    if engram.is_file() {
        return Some(engram);
    }
    None
}
