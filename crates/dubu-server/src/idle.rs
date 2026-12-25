use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::state::ServerState;

pub(crate) fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub(crate) fn is_exempt_path(path: &str) -> bool {
    matches!(
        path,
        "/" | "/healthz" | "/readyz" | "/props" | "/metrics" | "/favicon.ico"
    )
}

pub(crate) fn sleep_idle_ttl_from_env() -> Option<Duration> {
    let raw = std::env::var("DUBU_SLEEP_IDLE_SECONDS").ok()?;
    let secs: u64 = raw.trim().parse().ok()?;
    (secs > 0).then(|| Duration::from_secs(secs))
}

pub(crate) struct IdleTracker {
    last_activity_ms: AtomicU64,
}

impl Default for IdleTracker {
    fn default() -> Self {
        Self::new(now_millis())
    }
}

impl IdleTracker {
    pub(crate) fn new(initial_ms: u64) -> Self {
        Self {
            last_activity_ms: AtomicU64::new(initial_ms),
        }
    }

    pub(crate) fn touch(&self) {
        self.touch_at(now_millis());
    }

    pub(crate) fn touch_at(&self, ms: u64) {
        self.last_activity_ms.store(ms, Ordering::Relaxed);
    }

    pub(crate) fn last_activity_ms(&self) -> u64 {
        self.last_activity_ms.load(Ordering::Relaxed)
    }

    pub(crate) fn is_idle_at(&self, now_ms: u64, ttl: Duration) -> bool {
        let last = self.last_activity_ms();
        let ttl_ms = u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX);
        now_ms.saturating_sub(last) >= ttl_ms
    }
}

pub(crate) fn select_idle_models_to_sleep(
    fixed_model: bool,
    in_flight: u64,
    is_idle: bool,
    loaded_ids: &[String],
) -> Vec<String> {
    if fixed_model || in_flight > 0 || !is_idle {
        return Vec::new();
    }
    loaded_ids.to_vec()
}

pub(crate) struct IdleReaperGuard {
    stop: Arc<AtomicBool>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl Drop for IdleReaperGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            h.abort();
        }
    }
}

pub(crate) fn spawn_idle_reaper(state: Arc<ServerState>, ttl: Duration) -> IdleReaperGuard {
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let interval = (ttl / 4).clamp(Duration::from_secs(1), Duration::from_secs(30));
    let handle = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticker.tick().await;
            if stop_bg.load(Ordering::Relaxed) {
                break;
            }
            let in_flight = state.metrics.requests_in_flight.load(Ordering::Relaxed);
            let is_idle = state.idle.is_idle_at(now_millis(), ttl);
            if !is_idle || in_flight > 0 || state.fixed_model {
                continue;
            }
            let loaded_ids = state.loaded_model_ids();
            let victims =
                select_idle_models_to_sleep(state.fixed_model, in_flight, is_idle, &loaded_ids);
            for id in victims {
                if let Err(err) = state.sleep_model(&id) {
                    tracing::warn!(model = %id, error = %err, "idle reaper failed to sleep model");
                } else {
                    tracing::info!(model = %id, idle_ttl_secs = ttl.as_secs(), "idle reaper put model to sleep");
                }
            }
        }
    });
    IdleReaperGuard {
        stop,
        handle: Some(handle),
    }
}
