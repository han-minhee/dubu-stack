use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::Notify;

use super::{Gateway, TelemetryHook};
use crate::admission::{CoordinationState, now_epoch_ms, write_coordination_state};

const SWITCH_TIMEOUT: Duration = Duration::from_secs(120);
const RETRY: u64 = 3;

struct Resident {
    active: Option<String>,
    pending: bool,
    readers: usize,
    failures: BTreeMap<String, Instant>,
}

pub(super) struct Generation {
    state: Mutex<Resident>,
    publish_lock: Mutex<()>,
    drained: Notify,
    coordination_file: Option<PathBuf>,
    telemetry: Option<TelemetryHook>,
    active_model_watch: Option<Arc<Mutex<Option<String>>>>,
}

impl Generation {
    pub(super) fn new(
        active: String,
        coordination_file: Option<PathBuf>,
        telemetry: Option<TelemetryHook>,
        active_model_watch: Option<Arc<Mutex<Option<String>>>>,
    ) -> Self {
        Self {
            state: Mutex::new(Resident {
                active: Some(active),
                pending: false,
                readers: 0,
                failures: BTreeMap::new(),
            }),
            publish_lock: Mutex::new(()),
            drained: Notify::new(),
            coordination_file,
            telemetry,
            active_model_watch,
        }
    }

    pub(super) fn publish_coordination(&self, _readers: usize, _active: Option<String>) {
        // Serialize file publishes and re-read latest state so out-of-order tasks cannot
        // overwrite `readers = 0` with a stale `readers > 0` snapshot.
        let _pub = self
            .publish_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (readers, active) = {
            let slot = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (slot.readers, slot.active.clone())
        };
        if let Some(watch) = &self.active_model_watch {
            *watch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = active.clone();
        }
        let Some(path) = &self.coordination_file else {
            return;
        };
        let snapshot = self.telemetry.as_ref().and_then(|probe| {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| probe())) {
                Ok(snap) => snap,
                Err(_) => {
                    eprintln!("Dubu telemetry probe panicked; skipping snapshot");
                    None
                }
            }
        });
        let state = CoordinationState {
            schema: 1,
            service: "dubu-llm".to_owned(),
            active_generation_requests: readers,
            active_model: active,
            updated_at_ms: now_epoch_ms(),
            mem_available_bytes: snapshot.as_ref().map(|s| s.available_bytes),
            gtt_used_bytes: snapshot.as_ref().map(|s| s.gtt_used_bytes),
            gtt_total_bytes: snapshot.as_ref().map(|s| s.gtt_total_bytes),
            junction_temp_c: snapshot.and_then(|s| s.junction_temp_c),
        };
        if let Err(error) = write_coordination_state(path, &state) {
            eprintln!("Dubu coordination state write: {error:#}");
        }
    }

    #[allow(dead_code)]
    pub(super) fn active_generation_requests(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .readers
    }
}

pub(super) struct Lease(Arc<Generation>);

impl Drop for Lease {
    fn drop(&mut self) {
        let (readers, active) = {
            let mut slot = self
                .0
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.readers -= 1;
            if slot.readers == 0 {
                self.0.drained.notify_one();
            }
            (slot.readers, slot.active.clone())
        };
        self.0.publish_coordination(readers, active);
    }
}

impl Gateway {
    pub(super) fn acquire(self: &Arc<Self>, model: &str) -> std::result::Result<Lease, u64> {
        let granted = {
            let mut slot = self
                .generation
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.pending {
                return Err(RETRY);
            }
            if slot.active.as_deref() == Some(model) {
                slot.readers += 1;
                Some((slot.readers, slot.active.clone()))
            } else if let Some(wait) = slot
                .failures
                .get(model)
                .and_then(|end| end.checked_duration_since(Instant::now()))
            {
                return Err(wait.as_secs() + 1);
            } else {
                slot.pending = true;
                let previous = slot.active.clone();
                let target = model.to_owned();
                let gateway = self.clone();
                tokio::spawn(async move {
                    struct PendingGuard {
                        gen_state: Arc<Generation>,
                        armed: bool,
                    }
                    impl Drop for PendingGuard {
                        fn drop(&mut self) {
                            if self.armed {
                                let mut slot = self
                                    .gen_state
                                    .state
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                slot.pending = false;
                            }
                        }
                    }

                    let mut guard = PendingGuard {
                        gen_state: gateway.generation.clone(),
                        armed: true,
                    };
                    let drained = tokio::time::timeout(SWITCH_TIMEOUT, async {
                        loop {
                            if gateway
                                .generation
                                .state
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .readers
                                == 0
                            {
                                return;
                            }
                            gateway.generation.drained.notified().await;
                        }
                    })
                    .await;
                    let active = if drained.is_ok() {
                        match gateway
                            .upstream
                            .switch(&gateway.models, previous, &target)
                            .await
                        {
                            Ok(model) => model,
                            Err(error) => {
                                eprintln!("UMA model switch: {error:#}");
                                None
                            }
                        }
                    } else {
                        previous
                    };
                    let (readers, published_active) = {
                        let mut slot = gateway
                            .generation
                            .state
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if active.as_deref() != Some(&target) {
                            eprintln!("UMA model activation for {target} did not complete");
                            slot.failures
                                .insert(target, Instant::now() + Duration::from_secs(30));
                        } else {
                            slot.failures.remove(&target);
                        }
                        slot.active = active;
                        slot.pending = false;
                        guard.armed = false;
                        (slot.readers, slot.active.clone())
                    };
                    gateway
                        .generation
                        .publish_coordination(readers, published_active);
                });
                None
            }
        };
        if let Some((readers, active)) = granted {
            self.generation.publish_coordination(readers, active);
            return Ok(Lease(self.generation.clone()));
        }
        Err(RETRY)
    }
}
