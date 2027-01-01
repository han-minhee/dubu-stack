//! Two-level UMA sleep/wake lifecycle controls and stoppable 1 Hz Linux cgroup v2 observer.

use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::sync::Weak;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::engine::{Engine, Result};
use dubu_kv::kv::{SleepLevel, SleepReport, SleepState};
use dubu_models::models::ExecutionScratch;

/// Stoppable RAII guard owning the optional background cgroup v2 page-cache sampling thread.
///
/// Holds only a `Weak<Engine>` so the observer never extends engine lifetime; dropping the guard
/// signals termination and joins the background thread cleanly.
pub struct CgroupObserverGuard {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl CgroupObserverGuard {
    /// Return a no-op guard (used on non-Linux hosts or when cgroup v2 is unavailable).
    pub fn noop() -> Self {
        Self {
            stop: Arc::new(AtomicBool::new(true)),
            handle: None,
        }
    }

    /// Return whether an active background observer thread is running.
    pub fn is_active(&self) -> bool {
        self.handle.is_some() && !self.stop.load(Ordering::Relaxed)
    }

    /// Stop and join the observer thread explicitly.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for CgroupObserverGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Engine {
    /// Current residency/sleep state of this engine instance.
    pub fn sleep_state(&self) -> SleepState {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .sleep_state()
    }

    /// Transition this engine into hibernation (`Level1Hibernate`) or full discard readiness
    /// (`Level2Discard`).
    ///
    /// - `Level1Hibernate`: flushes dirty committed prefix blocks to persistent KV storage (when
    ///   configured), releases active KV GPU allocations, advises owned host staging pages cold
    ///   (`MADV_COLD` on Linux / `MADV_FREE_REUSABLE` on macOS), and shrinks `ExecutionScratch` to
    ///   batch 1 while retaining model weights, tokenizer, and `NpuSession` for fast wake.
    /// - `Level2Discard`: flushes persistent KV state & manifest, releases KV buffers, and marks
    ///   the engine `SleepingLevel2` so the caller may drop weights cleanly.
    ///
    /// Note: mmap-backed weight regions inside `self.model.weights` are retained untouched here
    /// until Phase 2B exposes an immutable host-region iterator on `TransformerWeights`.
    pub fn sleep(&self, level: SleepLevel) -> Result<SleepReport> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let report = kv.release_pool_for_sleep(&self.dev, level)?;

        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if kv.saved_scratch_batch.is_none() && scratch.max_batch > 1 {
            kv.saved_scratch_batch = Some(scratch.max_batch);
            *scratch = ExecutionScratch::new(&self.dev, &self.model.config, 1);
        }
        Ok(report)
    }

    /// Rehydrate GPU KV allocations and execution scratch after `Engine::sleep`.
    ///
    /// Idempotent when already `SleepState::Awake`. Persistent SSD prefix entries remain indexed
    /// in `RadixPrefixIndex` and are faulted back lazily on matching prompts.
    pub fn wake(&self) -> Result<()> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.rehydrate_pool_after_wake(&self.dev)?;

        if let Some(saved_batch) = kv.saved_scratch_batch.take() {
            let mut scratch = self
                .scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if scratch.max_batch != saved_batch {
                *scratch = ExecutionScratch::new(&self.dev, &self.model.config, saved_batch);
            }
        }
        Ok(())
    }

    /// Start a stoppable 1 Hz (or custom-interval) Linux cgroup v2 observer forwarding samples to
    /// [`Engine::observe_cgroup_sample`]. Returns a no-op guard on non-Linux hosts or when
    /// cgroup v2 accounting files are unavailable.
    pub fn start_cgroup_observer(self: &Arc<Self>, interval: Duration) -> CgroupObserverGuard {
        #[cfg(target_os = "linux")]
        {
            if dubu_core::topo::probe::linux::read_cgroup_v2().is_none() {
                return CgroupObserverGuard::noop();
            }
            let weak: Weak<Engine> = Arc::downgrade(self);
            let stop = Arc::new(AtomicBool::new(false));
            let stop_flag = Arc::clone(&stop);
            let step = interval.max(Duration::from_millis(100));
            let slice = Duration::from_millis(50);

            let spawned = std::thread::Builder::new()
                .name("dubu-cgroup-obs".into())
                .spawn(move || {
                    let start = std::time::Instant::now();
                    while !stop_flag.load(Ordering::Acquire) {
                        let Some(engine) = weak.upgrade() else {
                            break;
                        };
                        if let Some(raw) = dubu_core::topo::probe::linux::read_cgroup_v2() {
                            let sample = dubu_core::ledger::CgroupMemorySample {
                                current_bytes: raw.current_bytes,
                                high_bytes: raw.high_bytes,
                                max_bytes: raw.max_bytes,
                                file_bytes: raw.file_bytes,
                                active_file_bytes: raw.active_file_bytes,
                                inactive_file_bytes: raw.inactive_file_bytes,
                                sampled_at_ms: start.elapsed().as_millis() as u64,
                            };
                            let _ = engine.observe_cgroup_sample(sample);
                        }
                        drop(engine);

                        let mut waited = Duration::ZERO;
                        while waited < step && !stop_flag.load(Ordering::Acquire) {
                            let sleep_for = (step - waited).min(slice);
                            std::thread::sleep(sleep_for);
                            waited += sleep_for;
                        }
                    }
                });
            match spawned {
                Ok(handle) => CgroupObserverGuard {
                    stop,
                    handle: Some(handle),
                },
                Err(_) => CgroupObserverGuard::noop(),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (self, interval);
            CgroupObserverGuard::noop()
        }
    }
}
