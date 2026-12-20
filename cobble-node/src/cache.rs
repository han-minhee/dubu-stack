//! On-disk shard cache.
//!
//! Both sides use it: the coordinator caches shards it has carved so it does
//! not re-read a 500 MB model for every node, and a worker caches shards it has
//! been sent so rejoining a cluster costs no download at all.
//!
//! Writes go to a `.part` file and are renamed into place only once complete.
//! A worker that dies mid-transfer therefore leaves no truncated shard that
//! would later load as a corrupt model.

use std::path::{Path, PathBuf};

/// Where shards live.
#[derive(Clone, Debug)]
pub struct ShardCache {
    root: PathBuf,
}

impl ShardCache {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The default location, overridable with `COBBLE_CACHE_DIR`.
    ///
    /// Mobile hosts must pass their own path instead: Android and iOS give an
    /// app a sandboxed cache directory that only the platform layer knows.
    pub fn default_location() -> Self {
        if let Ok(dir) = std::env::var("COBBLE_CACHE_DIR") {
            return Self::new(dir);
        }
        let base = std::env::var("XDG_CACHE_HOME")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .map(|h| PathBuf::from(h).join(".cache"))
            })
            .unwrap_or_else(std::env::temp_dir);
        Self::new(base.join("cobble").join("shards"))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path a shard occupies once complete. Ids are sanitized because they are
    /// built from model identifiers that may come off the wire.
    pub fn path(&self, id: &str) -> PathBuf {
        self.root.join(format!("{}.gguf", sanitize(id)))
    }

    pub fn contains(&self, id: &str) -> bool {
        self.path(id).is_file()
    }

    /// Size on disk, or `None` if absent.
    pub fn size(&self, id: &str) -> Option<u64> {
        std::fs::metadata(self.path(id)).ok().map(|m| m.len())
    }

    pub fn ensure_dir(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.root)
    }

    /// The temporary path a shard is written to before being renamed into place.
    pub fn partial_path(&self, id: &str) -> PathBuf {
        self.root.join(format!("{}.part", sanitize(id)))
    }

    /// Promote a completed `.part` file to its final name.
    pub fn commit(&self, id: &str) -> std::io::Result<PathBuf> {
        let final_path = self.path(id);
        std::fs::rename(self.partial_path(id), &final_path)?;
        Ok(final_path)
    }

    /// Drop a cached shard. Used when a transfer is abandoned.
    pub fn discard_partial(&self, id: &str) {
        let _ = std::fs::remove_file(self.partial_path(id));
    }
}

/// Reduce an id to characters that are safe in a filename on every platform.
///
/// A shard id arrives over the network, so `../` or a drive letter must not be
/// able to steer a write outside the cache directory.
fn sanitize(id: &str) -> String {
    let cleaned: String = id
        .chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' | '.' => c,
            _ => '_',
        })
        .collect();
    // A name of all dots would still resolve to a directory entry.
    if cleaned.chars().all(|c| c == '.') {
        format!("shard_{}", cleaned.len())
    } else {
        cleaned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_stay_inside_the_cache_root() {
        let cache = ShardCache::new("/tmp/cobble-cache-test");
        for hostile in [
            "../../etc/passwd",
            "/etc/passwd",
            "..",
            "....//....//x",
            "C:\\Windows\\system32",
        ] {
            let path = cache.path(hostile);
            assert_eq!(
                path.parent(),
                Some(Path::new("/tmp/cobble-cache-test")),
                "id {hostile:?} escaped the cache root as {path:?}"
            );
        }
    }

    #[test]
    fn ordinary_ids_stay_readable() {
        let cache = ShardCache::new("/tmp/cobble-cache-test");
        assert_eq!(
            cache.path("qwen2.5-0.5b-12-24"),
            Path::new("/tmp/cobble-cache-test/qwen2.5-0.5b-12-24.gguf")
        );
    }

    #[test]
    fn partial_and_final_paths_differ() {
        let cache = ShardCache::new("/tmp/cobble-cache-test");
        assert_ne!(cache.path("x"), cache.partial_path("x"));
    }
}
