use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use dubu_core::core::NpuVendor;
use serde::{Deserialize, Serialize};

/// Minimum recommended `RLIMIT_MEMLOCK` bytes for AMD XDNA 2 XRT 64 MiB ring `mmap`.
pub const XDNA_MIN_MEMLOCK_BYTES: u64 = 64 * 1024 * 1024;
/// Failure cooldown before retrying an automatic runtime download (`24h`).
pub const AUTO_DEP_FAILURE_COOLDOWN_SECS: u64 = 24 * 60 * 60;
const AUTO_DEPS_STATE_FILE: &str = ".auto-deps-state.json";

static AUTO_DEPS_ENABLED: AtomicBool = AtomicBool::new(true);
static AUTO_DEPS_RAN_ONCE: Mutex<bool> = Mutex::new(false);

/// Set the process-wide toggle synced from `runtime.auto_deps`.
pub fn set_auto_deps_enabled(enabled: bool) {
    AUTO_DEPS_ENABLED.store(enabled, Ordering::Relaxed);
}

#[cfg(not(test))]
fn env_is_truthy(name: &str) -> Option<bool> {
    let v = std::env::var(name).ok()?;
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Pure env/toggle gate deciding whether automatic runtime downloads may run.
pub fn auto_deps_allowed() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        if !AUTO_DEPS_ENABLED.load(Ordering::Relaxed) {
            return false;
        }
        if env_is_truthy("DUBU_OFFLINE") == Some(true) {
            return false;
        }
        if env_is_truthy("DUBU_AUTO_DEPS") == Some(false) {
            return false;
        }
        if env_is_truthy("DUBU_RUNTIME__AUTO_DEPS") == Some(false) {
            return false;
        }
        if env_is_truthy("CI") == Some(true) && env_is_truthy("DUBU_AUTO_DEPS") != Some(true) {
            return false;
        }
        true
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MemlockAdjustResult {
    AlreadySufficient { bytes: u64 },
    Raised { from_bytes: u64, to_bytes: u64 },
    HardLimitTooLow { soft_bytes: u64, hard_bytes: u64 },
    Unsupported,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoDepAttempt {
    pub artifact: String,
    pub vendor: String,
    pub sha256: String,
    pub status: String,
    pub attempted_at_unix: u64,
    pub detail: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoDepsState {
    #[serde(default)]
    pub attempts: Vec<AutoDepAttempt>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoDepsOutcome {
    pub enabled: bool,
    pub memlock: MemlockAdjustResult,
    pub installed: Vec<NpuFixAction>,
    pub skipped_cooldown: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackDependencyReport {
    pub os: String,
    pub arch: String,
    pub auto_deps_enabled: bool,
    pub managed_runtime_root: PathBuf,
    pub gpu_checks: Vec<DepCheck>,
    pub host_checks: Vec<DepCheck>,
    pub npu: DependencyReport,
    pub media_checks: Vec<DepCheck>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub managed_state: Option<AutoDepsState>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackFixReport {
    pub memlock: MemlockAdjustResult,
    pub npu_fixes: Vec<NpuFixReport>,
    pub after: StackDependencyReport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepStatus {
    Ok,
    Warn,
    Missing,
}

impl DepStatus {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Missing => "missing",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DepCheck {
    pub vendor: String,
    pub name: String,
    pub status: DepStatus,
    pub detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyReport {
    pub os: String,
    pub arch: String,
    pub ready: bool,
    pub detected_npus: usize,
    pub checks: Vec<DepCheck>,
}

/// Pinned, SHA-256-verified minimal runtime artifact descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NpuRuntimeArtifact {
    pub name: &'static str,
    pub vendor: NpuVendor,
    pub os: &'static str,
    pub arch: &'static str,
    pub archive_kind: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub min_bytes: u64,
    pub license: &'static str,
    pub extract_members: &'static [&'static str],
    pub flatten: bool,
    pub marker_file: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct NpuFixOptions {
    pub vendor: Option<NpuVendor>,
    pub force: bool,
    pub dry_run: bool,
    pub mirror_base_url: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuFixAction {
    pub vendor: String,
    pub artifact: String,
    pub target_dir: PathBuf,
    pub status: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuFixReport {
    pub runtime_root: PathBuf,
    pub dry_run: bool,
    pub ready_after: bool,
    pub actions: Vec<NpuFixAction>,
    pub warnings: Vec<String>,
}

/// Category of managed or probed runtime dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DependencyKind {
    Gpu,
    Dxc,
    Npu,
    Rdma,
    Media,
    Host,
}

impl DependencyKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Dxc => "dxc",
            Self::Npu => "npu",
            Self::Rdma => "rdma",
            Self::Media => "media",
            Self::Host => "host",
        }
    }

    /// Parse a CLI filter (`"all"` -> `Ok(None)`).
    pub fn parse_filter(raw: &str) -> std::result::Result<Option<Self>, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" | "" => Ok(None),
            "gpu" => Ok(Some(Self::Gpu)),
            "dxc" => Ok(Some(Self::Dxc)),
            "npu" => Ok(Some(Self::Npu)),
            "rdma" => Ok(Some(Self::Rdma)),
            "media" => Ok(Some(Self::Media)),
            "host" => Ok(Some(Self::Host)),
            other => Err(format!(
                "unsupported dependency kind '{other}' (expected all, gpu, dxc, npu, rdma, media, or host)"
            )),
        }
    }
}

/// Owned, manifest-extensible SHA-256-verified runtime artifact descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackRuntimeArtifact {
    pub name: String,
    pub kind: DependencyKind,
    pub subdir: String,
    #[serde(default)]
    pub vendor: NpuVendor,
    pub os: String,
    pub arch: String,
    pub archive_kind: String,
    pub url: String,
    pub sha256: String,
    #[serde(default)]
    pub min_bytes: u64,
    #[serde(default)]
    pub license: String,
    pub extract_members: Vec<String>,
    #[serde(default = "default_flatten_true")]
    pub flatten: bool,
    pub marker_file: String,
}

fn default_flatten_true() -> bool {
    true
}

/// Optional JSON manifest extending or overriding pinned artifacts without recompiling.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackDepsManifest {
    #[serde(default)]
    pub artifacts: Vec<StackRuntimeArtifact>,
}

#[derive(Debug, Clone, Default)]
pub struct StackDepsOptions {
    pub filter: Option<DependencyKind>,
    pub vendor: Option<NpuVendor>,
    pub force: bool,
    pub dry_run: bool,
    pub mirror_base_url: Option<String>,
    pub manifest_path: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackDepAction {
    pub kind: DependencyKind,
    pub vendor: String,
    pub artifact: String,
    pub target_dir: PathBuf,
    pub status: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackDepPlanReport {
    pub runtime_root: PathBuf,
    pub dry_run: bool,
    pub actions: Vec<StackDepAction>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackDepVerifyEntry {
    pub kind: DependencyKind,
    pub artifact: String,
    pub target_dir: PathBuf,
    pub marker_file: String,
    pub status: DepStatus,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackDepVerifyReport {
    pub runtime_root: PathBuf,
    pub ok: bool,
    pub entries: Vec<StackDepVerifyEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackDepCleanReport {
    pub runtime_root: PathBuf,
    pub dry_run: bool,
    pub removed: Vec<PathBuf>,
    pub reclaimed_bytes: u64,
    pub managed_bytes: u64,
}

mod artifacts;
mod checks;
mod fix;
mod stack;

#[cfg(test)]
mod tests;

pub use artifacts::*;
pub use checks::*;
pub use fix::*;
pub use stack::*;
