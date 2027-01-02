use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use usb4_rdma_core::{WcOpcode, WcStatus, WorkCompletion};

use crate::dist::{DistError, Result};

pub(super) const STANDING_IMM_RECVS: u32 = 6;
pub(super) const STANDING_IMM_REFILL_AT: u32 = 3;
pub(super) const DEFAULT_SPIN_US: u64 = 2_000;
pub(super) const DEFAULT_IDLE_SLEEP_US: u64 = 500;
pub(super) const MAX_SPIN_US: u64 = 50_000;
pub(super) const MAX_IDLE_SLEEP_US: u64 = 10_000;

#[inline]
pub(super) fn parse_micros(raw: Option<&str>, default_us: u64, min_us: u64, max_us: u64) -> u64 {
    let value = raw
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(default_us);
    value.clamp(min_us, max_us)
}

#[inline]
pub(super) fn env_duration_micros(
    name: &str,
    default_us: u64,
    min_us: u64,
    max_us: u64,
) -> Duration {
    let raw = std::env::var(name).ok();
    Duration::from_micros(parse_micros(raw.as_deref(), default_us, min_us, max_us))
}

#[inline]
pub(super) fn resolve_spin_budget() -> Duration {
    static CACHED: OnceLock<Duration> = OnceLock::new();
    *CACHED
        .get_or_init(|| env_duration_micros("DUBU_USB4_SPIN_US", DEFAULT_SPIN_US, 0, MAX_SPIN_US))
}

#[inline]
pub(super) fn resolve_idle_sleep() -> Duration {
    static CACHED: OnceLock<Duration> = OnceLock::new();
    *CACHED.get_or_init(|| {
        env_duration_micros(
            "DUBU_USB4_IDLE_SLEEP_US",
            DEFAULT_IDLE_SLEEP_US,
            50,
            MAX_IDLE_SLEEP_US,
        )
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BackoffAction {
    Spin,
    Yield,
    Sleep(Duration),
}

#[inline]
pub(super) fn escalating_backoff(elapsed: Duration, spin_budget: Duration) -> BackoffAction {
    if elapsed < spin_budget {
        return BackoffAction::Spin;
    }
    let over = elapsed - spin_budget;
    if over < Duration::from_micros(25) {
        BackoffAction::Yield
    } else if over < Duration::from_millis(1) {
        BackoffAction::Sleep(Duration::from_micros(50))
    } else if over < Duration::from_millis(5) {
        BackoffAction::Sleep(Duration::from_micros(200))
    } else {
        BackoffAction::Sleep(Duration::from_micros(500))
    }
}

#[inline]
pub(super) fn validate_slot_capacity(eff_cap: usize, payload_bytes: usize, op: &str) -> Result<()> {
    if payload_bytes > eff_cap {
        return Err(DistError::InvalidArg(format!(
            "{op} payload {payload_bytes} exceeds recv slot {eff_cap}"
        )));
    }
    Ok(())
}

#[inline]
pub(super) fn decrement_posted_imm_recv(counter: &AtomicU32) -> Result<u32> {
    counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            (cur > 0).then(|| cur - 1)
        })
        .map(|prev| prev - 1)
        .map_err(|_| DistError::Protocol("usb4 imm recv underflow: posted counter is zero".into()))
}

#[inline]
pub(super) fn resolve_standing_imm_watermarks() -> (u32, u32) {
    let recvs = std::env::var("DUBU_USB4_STANDING_RECVS")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| v.clamp(2, 64))
        .unwrap_or(STANDING_IMM_RECVS);
    let refill_at = std::env::var("DUBU_USB4_STANDING_REFILL_AT")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| v.clamp(1, recvs - 1))
        .unwrap_or_else(|| STANDING_IMM_REFILL_AT.min(recvs - 1).max(1));
    (recvs, refill_at)
}

#[inline]
pub(super) fn is_send_opcode(op: WcOpcode) -> bool {
    matches!(
        op,
        WcOpcode::Send | WcOpcode::RdmaWrite | WcOpcode::RdmaRead
    )
}

#[inline]
pub(super) fn empty_wc() -> WorkCompletion {
    WorkCompletion {
        wr_id: 0,
        status: WcStatus::Success,
        opcode: WcOpcode::Send,
        byte_len: 0,
        tag_or_imm: 0,
        has_imm: false,
        qp_id: 0,
    }
}
