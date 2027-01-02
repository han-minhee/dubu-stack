//! Profiling telemetry, execution path selection, and CLI probe helpers.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use super::acyclic::check_magos_acyclic;
use super::config::{CuSplitAllocation, CuSplitConfig};
use super::dispatch::{DispatchBuildError, build_indirect_dispatch_table};
use super::graph::{DecodePlanSpec, PersistentDecodeError, plan_decode_cu_split};

/// Snapshot of persistent decode selector counters and last-selection gauges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PersistentDecodeProfileSnapshot {
    pub selected_persistent: u64,
    pub selected_fallback: u64,
    pub rejected_prefill: u64,
    pub rejected_cycle: u64,
    pub rejected_cus: u64,
    pub worker_cus: u64,
    pub scheduler_cus: u64,
    pub reserved_media_cus: u64,
    pub total_tasks: u64,
    pub max_wave_depth: u64,
}

/// Atomic profiling telemetry for [`PersistentDecodeSelector`].
#[derive(Debug, Default)]
pub struct PersistentDecodeProfileTelemetry {
    selected_persistent: AtomicU64,
    selected_fallback: AtomicU64,
    rejected_prefill: AtomicU64,
    rejected_cycle: AtomicU64,
    rejected_cus: AtomicU64,
    worker_cus: AtomicU64,
    scheduler_cus: AtomicU64,
    reserved_media_cus: AtomicU64,
    total_tasks: AtomicU64,
    max_wave_depth: AtomicU64,
}

/// True when `DUBU_PERSISTENT_DECODE_PROFILE` requests telemetry output.
pub fn persistent_decode_profile_enabled_from_lookup<F>(lookup: F) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    lookup("DUBU_PERSISTENT_DECODE_PROFILE")
        .is_some_and(|raw| raw.trim() == "1" || raw.trim().eq_ignore_ascii_case("true"))
}

fn persistent_decode_profile_enabled() -> bool {
    persistent_decode_profile_enabled_from_lookup(|name| std::env::var(name).ok())
}

impl PersistentDecodeProfileTelemetry {
    pub fn new() -> Self {
        Self::default()
    }

    fn inc(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn record_rejected_prefill(&self) {
        Self::inc(&self.rejected_prefill);
    }

    pub(super) fn record_rejected_cycle(&self) {
        Self::inc(&self.rejected_cycle);
    }

    fn record_rejected_cus(&self) {
        Self::inc(&self.rejected_cus);
    }

    fn record_selected_fallback(&self) {
        Self::inc(&self.selected_fallback);
    }

    fn record_allocation(&self, allocation: &CuSplitAllocation) {
        self.worker_cus
            .store(u64::from(allocation.worker_cus), Ordering::Relaxed);
        self.scheduler_cus
            .store(u64::from(allocation.scheduler_cus), Ordering::Relaxed);
        self.reserved_media_cus.store(
            u64::from(allocation.reserved_media_audio_cus),
            Ordering::Relaxed,
        );
    }

    fn record_selected_persistent(&self, total_tasks: u64, max_wave_depth: u64) {
        Self::inc(&self.selected_persistent);
        self.total_tasks.store(total_tasks, Ordering::Relaxed);
        self.max_wave_depth.store(max_wave_depth, Ordering::Relaxed);
    }

    /// Reset all counters and gauges for a new profiling window.
    pub fn reset(&self) {
        self.selected_persistent.store(0, Ordering::Relaxed);
        self.selected_fallback.store(0, Ordering::Relaxed);
        self.rejected_prefill.store(0, Ordering::Relaxed);
        self.rejected_cycle.store(0, Ordering::Relaxed);
        self.rejected_cus.store(0, Ordering::Relaxed);
        self.worker_cus.store(0, Ordering::Relaxed);
        self.scheduler_cus.store(0, Ordering::Relaxed);
        self.reserved_media_cus.store(0, Ordering::Relaxed);
        self.total_tasks.store(0, Ordering::Relaxed);
        self.max_wave_depth.store(0, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> PersistentDecodeProfileSnapshot {
        PersistentDecodeProfileSnapshot {
            selected_persistent: self.selected_persistent.load(Ordering::Relaxed),
            selected_fallback: self.selected_fallback.load(Ordering::Relaxed),
            rejected_prefill: self.rejected_prefill.load(Ordering::Relaxed),
            rejected_cycle: self.rejected_cycle.load(Ordering::Relaxed),
            rejected_cus: self.rejected_cus.load(Ordering::Relaxed),
            worker_cus: self.worker_cus.load(Ordering::Relaxed),
            scheduler_cus: self.scheduler_cus.load(Ordering::Relaxed),
            reserved_media_cus: self.reserved_media_cus.load(Ordering::Relaxed),
            total_tasks: self.total_tasks.load(Ordering::Relaxed),
            max_wave_depth: self.max_wave_depth.load(Ordering::Relaxed),
        }
    }

    /// Format the `[dubu-persistent-decode]` telemetry line.
    pub fn telemetry_line(&self) -> String {
        let s = self.snapshot();
        format!(
            "[dubu-persistent-decode] selected_persistent={} selected_fallback={} rejected_prefill={} rejected_cycle={} rejected_cus={} worker_cus={} scheduler_cus={} reserved_media_cus={} total_tasks={} max_wave_depth={}",
            s.selected_persistent,
            s.selected_fallback,
            s.rejected_prefill,
            s.rejected_cycle,
            s.rejected_cus,
            s.worker_cus,
            s.scheduler_cus,
            s.reserved_media_cus,
            s.total_tasks,
            s.max_wave_depth
        )
    }

    /// Emit the telemetry line when `DUBU_PERSISTENT_DECODE_PROFILE=1`.
    pub fn emit_profile_if_enabled(&self) {
        if persistent_decode_profile_enabled() {
            eprintln!("{}", self.telemetry_line());
        }
    }
}

/// Chosen decode execution path returned by [`PersistentDecodeSelector`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PersistentDecodeExecutionPath {
    /// Decode-only persistent megakernel with a verified descriptor table.
    PersistentMegakernel,
    /// Standard decode fallback with an explicit reason string.
    StandardDecodeFallback { reason: String },
}

impl PersistentDecodeExecutionPath {
    #[inline]
    pub fn is_persistent(&self) -> bool {
        matches!(self, Self::PersistentMegakernel)
    }

    #[inline]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::PersistentMegakernel => "PersistentMegakernel",
            Self::StandardDecodeFallback { .. } => "StandardDecodeFallback",
        }
    }

    #[inline]
    pub fn fallback_reason(&self) -> Option<&str> {
        match self {
            Self::PersistentMegakernel => None,
            Self::StandardDecodeFallback { reason } => Some(reason.as_str()),
        }
    }
}

/// Selects between the persistent decode megakernel and the standard fallback with telemetry.
#[derive(Debug, Default)]
pub struct PersistentDecodeSelector {
    telemetry: PersistentDecodeProfileTelemetry,
}

impl PersistentDecodeSelector {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn telemetry(&self) -> &PersistentDecodeProfileTelemetry {
        &self.telemetry
    }

    #[inline]
    pub fn snapshot(&self) -> PersistentDecodeProfileSnapshot {
        self.telemetry.snapshot()
    }

    #[inline]
    pub fn telemetry_line(&self) -> String {
        self.telemetry.telemetry_line()
    }

    pub fn emit_profile_if_enabled(&self) {
        self.telemetry.emit_profile_if_enabled();
    }

    /// Decide whether `batch` should use the persistent decode megakernel.
    pub fn select(
        &self,
        cfg: &CuSplitConfig,
        batch: usize,
        is_decode: bool,
        spec: &DecodePlanSpec,
    ) -> PersistentDecodeExecutionPath {
        let path = Self::evaluate(&self.telemetry, cfg, batch, is_decode, spec);
        self.emit_profile_if_enabled();
        path
    }

    fn evaluate(
        telemetry: &PersistentDecodeProfileTelemetry,
        cfg: &CuSplitConfig,
        batch: usize,
        is_decode: bool,
        spec: &DecodePlanSpec,
    ) -> PersistentDecodeExecutionPath {
        let fallback = |reason: String| {
            telemetry.record_selected_fallback();
            PersistentDecodeExecutionPath::StandardDecodeFallback { reason }
        };
        if !is_decode {
            telemetry.record_rejected_prefill();
            return fallback("prefill_step_rejected: selector is decode-only".to_owned());
        }
        if batch == 0 {
            return fallback("empty_batch".to_owned());
        }
        if batch > cfg.max_decode_batch as usize {
            telemetry.record_rejected_prefill();
            return fallback(format!(
                "prefill_batch_rejected: batch={batch} exceeds max_decode_batch={}",
                cfg.max_decode_batch
            ));
        }
        let allocation = match CuSplitAllocation::compute(cfg) {
            Ok(allocation) => allocation,
            Err(err) => {
                telemetry.record_rejected_cus();
                return fallback(format!("cu_split_rejected: {err:?}"));
            }
        };
        telemetry.record_allocation(&allocation);
        let graph = match plan_decode_cu_split(cfg, batch, spec) {
            Ok(graph) => graph,
            Err(PersistentDecodeError::PrefillRejected {
                batch,
                max_decode_batch,
            }) => {
                telemetry.record_rejected_prefill();
                return fallback(format!(
                    "prefill_batch_rejected: batch={batch} exceeds max_decode_batch={max_decode_batch}"
                ));
            }
            Err(
                PersistentDecodeError::InsufficientCus { .. }
                | PersistentDecodeError::CuBudgetOverflow { .. }
                | PersistentDecodeError::InvalidCusConfig { .. },
            ) => {
                telemetry.record_rejected_cus();
                return fallback("cu_split_rejected".to_owned());
            }
            Err(PersistentDecodeError::GraphInvalid(err)) => {
                telemetry.record_rejected_cycle();
                return fallback(format!("magos_acyclic_rejected: {err:?}"));
            }
            Err(err) => {
                return fallback(format!("plan_rejected: {err:?}"));
            }
        };
        let schedule = match check_magos_acyclic(&graph) {
            Ok(schedule) => schedule,
            Err(err) => {
                telemetry.record_rejected_cycle();
                return fallback(format!("magos_acyclic_rejected: {err:?}"));
            }
        };
        if let Err(err) = build_indirect_dispatch_table(&graph) {
            if matches!(err, DispatchBuildError::GraphInvalid(_)) {
                telemetry.record_rejected_cycle();
            }
            return fallback(format!("descriptor_table_rejected: {err:?}"));
        }
        let total_tasks = graph.nodes.len() as u64;
        let max_wave_depth = schedule
            .node_waves
            .iter()
            .map(|(_, wave)| wave.saturating_add(1))
            .max()
            .unwrap_or(0) as u64;
        telemetry.record_selected_persistent(total_tasks, max_wave_depth);
        PersistentDecodeExecutionPath::PersistentMegakernel
    }
}

/// Decide decode execution path with a fresh one-shot selector.
pub fn select_decode_execution_path(
    cfg: &CuSplitConfig,
    batch: usize,
    is_decode: bool,
    spec: &DecodePlanSpec,
) -> PersistentDecodeExecutionPath {
    PersistentDecodeSelector::new().select(cfg, batch, is_decode, spec)
}

/// Deterministic hidden size used by the persistent decode profile probe.
pub const PERSISTENT_DECODE_PROBE_HIDDEN_SIZE: u32 = 2048;
/// Deterministic intermediate size used by the persistent decode profile probe.
pub const PERSISTENT_DECODE_PROBE_INTERMEDIATE_SIZE: u32 = 4096;

/// Structured JSON-friendly metrics for live persistent decode selector validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistentDecodeProfileProbe {
    pub batch: usize,
    pub n_experts: u32,
    pub top_k: u32,
    pub media_reserved_cus: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub selected_path: String,
    pub fallback_reason: Option<String>,
    pub selected_persistent: u64,
    pub selected_fallback: u64,
    pub rejected_prefill: u64,
    pub rejected_cycle: u64,
    pub rejected_cus: u64,
    pub worker_cus: u64,
    pub scheduler_cus: u64,
    pub reserved_media_cus: u64,
    pub total_tasks: u64,
    pub max_wave_depth: u64,
}

/// Run one deterministic persistent decode selector probe for CLI/bench validation.
pub fn run_persistent_decode_profile_probe(
    batch: usize,
    n_experts: u32,
    top_k: u32,
    media_reserved_cus: u32,
) -> PersistentDecodeProfileProbe {
    const MAX_PROBE_ACTIVE_EXPERTS: u32 = 1024;
    let cfg = CuSplitConfig::gfx1151_default().with_reserved_media_audio(media_reserved_cus);
    let batch_u32 = u32::try_from(batch.max(1)).unwrap_or(u32::MAX);
    let active_count = if batch == 0 || n_experts == 0 || top_k == 0 || top_k > n_experts {
        0
    } else {
        n_experts
            .min(top_k.saturating_mul(batch_u32).max(1))
            .min(MAX_PROBE_ACTIVE_EXPERTS)
    };
    let spec = DecodePlanSpec {
        hidden_size: PERSISTENT_DECODE_PROBE_HIDDEN_SIZE,
        intermediate_size: PERSISTENT_DECODE_PROBE_INTERMEDIATE_SIZE,
        n_experts,
        top_k,
        active_experts: (0..active_count).collect(),
        include_shared_expert: true,
    };
    let selector = PersistentDecodeSelector::new();
    let path = selector.select(&cfg, batch, true, &spec);
    let snapshot = selector.snapshot();
    PersistentDecodeProfileProbe {
        batch,
        n_experts,
        top_k,
        media_reserved_cus,
        hidden_size: PERSISTENT_DECODE_PROBE_HIDDEN_SIZE,
        intermediate_size: PERSISTENT_DECODE_PROBE_INTERMEDIATE_SIZE,
        selected_path: path.as_str().to_owned(),
        fallback_reason: path.fallback_reason().map(str::to_owned),
        selected_persistent: snapshot.selected_persistent,
        selected_fallback: snapshot.selected_fallback,
        rejected_prefill: snapshot.rejected_prefill,
        rejected_cycle: snapshot.rejected_cycle,
        rejected_cus: snapshot.rejected_cus,
        worker_cus: snapshot.worker_cus,
        scheduler_cus: snapshot.scheduler_cus,
        reserved_media_cus: snapshot.reserved_media_cus,
        total_tasks: snapshot.total_tasks,
        max_wave_depth: snapshot.max_wave_depth,
    }
}
