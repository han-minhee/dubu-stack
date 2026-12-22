use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::dtype::{CoreError, Result};

const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct MemorySnapshot {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub gtt_total_bytes: u64,
    pub gtt_used_bytes: u64,
    pub junction_temp_c: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdmissionLimits {
    pub reserve_bytes: u64,
    pub max_junction_c: f32,
}

impl Default for AdmissionLimits {
    fn default() -> Self {
        Self {
            reserve_bytes: 16 * GIB,
            max_junction_c: 95.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionDecision {
    Admitted {
        usable_bytes: u64,
        headroom_bytes: u64,
    },
    Denied {
        code: &'static str,
        reason: String,
        retry_after_s: u64,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CoordinationState {
    pub schema: u32,
    pub service: String,
    pub active_generation_requests: usize,
    pub active_model: Option<String>,
    pub updated_at_ms: u64,
    pub mem_available_bytes: Option<u64>,
    pub gtt_used_bytes: Option<u64>,
    pub gtt_total_bytes: Option<u64>,
    pub junction_temp_c: Option<f32>,
}

pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

/// Evaluate whether unified memory and GPU junction temperature permit admitting `required_bytes`.
pub fn evaluate_admission(
    snapshot: &MemorySnapshot,
    limits: &AdmissionLimits,
    required_bytes: u64,
) -> AdmissionDecision {
    if let Some(temp_c) = snapshot.junction_temp_c
        && temp_c >= limits.max_junction_c
    {
        return AdmissionDecision::Denied {
            code: "thermal_throttled",
            reason: format!(
                "GPU junction temperature {temp_c:.1}C reached limit {:.1}C",
                limits.max_junction_c
            ),
            retry_after_s: 5,
        };
    }

    let usable = snapshot.total_bytes.saturating_sub(limits.reserve_bytes);
    let required_available = limits.reserve_bytes.saturating_add(required_bytes);
    let projected_gtt = snapshot.gtt_used_bytes.saturating_add(required_bytes);
    if snapshot.available_bytes < required_available || projected_gtt > usable {
        return AdmissionDecision::Denied {
            code: "insufficient_headroom",
            reason: format!(
                "Unified memory headroom exhausted (available={} MiB, gtt_used={} MiB, usable={} MiB)",
                snapshot.available_bytes / (1024 * 1024),
                snapshot.gtt_used_bytes / (1024 * 1024),
                usable / (1024 * 1024),
            ),
            retry_after_s: 5,
        };
    }

    AdmissionDecision::Admitted {
        usable_bytes: usable,
        headroom_bytes: snapshot
            .available_bytes
            .saturating_sub(limits.reserve_bytes),
    }
}

static COORD_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Atomically persist node-local coordination state for co-located media workers.
pub fn write_coordination_state(path: &Path, state: &CoordinationState) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| CoreError::CacheError(format!("create {}: {e}", parent.display())))?;
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("coordination.json");
    let seq = COORD_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
    let payload = serde_json::to_vec(state)
        .map_err(|e| CoreError::CacheError(format!("serialize coordination state: {e}")))?;
    if let Err(err) = fs::write(&tmp, payload) {
        let _ = fs::remove_file(&tmp);
        return Err(CoreError::CacheError(format!(
            "write {}: {err}",
            tmp.display()
        )));
    }
    #[cfg(windows)]
    let _replace_guard = {
        static REPLACE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        REPLACE.lock().unwrap_or_else(|err| err.into_inner())
    };
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(CoreError::CacheError(format!(
            "rename {} -> {}: {err}",
            tmp.display(),
            path.display()
        )));
    }
    Ok(())
}

/// Bounded exponential backoff tracker for supervised worker restarts.
#[derive(Debug)]
pub struct RestartTracker {
    window: Duration,
    max_restarts: usize,
    base_backoff: Duration,
    history: VecDeque<Instant>,
}

impl Default for RestartTracker {
    fn default() -> Self {
        Self::new(Duration::from_secs(120), 3, Duration::from_secs(1))
    }
}

impl RestartTracker {
    pub fn new(window: Duration, max_restarts: usize, base_backoff: Duration) -> Self {
        Self {
            window,
            max_restarts,
            base_backoff,
            history: VecDeque::new(),
        }
    }

    pub fn record_failure(&mut self, now: Instant) -> Option<Duration> {
        while let Some(&oldest) = self.history.front() {
            if now.saturating_duration_since(oldest) > self.window {
                self.history.pop_front();
            } else {
                break;
            }
        }
        if self.history.len() >= self.max_restarts {
            return None;
        }
        let attempt = u32::try_from(self.history.len()).unwrap_or(u32::MAX);
        self.history.push_back(now);
        let multiplier = 1u32.checked_shl(attempt.min(4)).unwrap_or(16);
        Some(self.base_backoff.saturating_mul(multiplier))
    }
}
