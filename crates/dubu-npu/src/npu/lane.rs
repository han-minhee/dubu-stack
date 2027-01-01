//! Dedicated NPU co-processing lane scheduler and per-lane telemetry.
//!
//! Allows multimodal vision encoders, audio STT/TTS (`Whisper` / `EAR_VAE`), `/v1/embeddings`
//! / rerankers, and resident INT4 speculative drafters to execute concurrently on the NPU
//! alongside GPU LLM decode while respecting job limits and memory-bus contention throttling.

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::npu::backend::NpuSession;
use dubu_core::core::DType;

/// Logical co-processing workload lane scheduled onto an on-die NPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuLaneKind {
    Prefill,
    Embedding,
    Vision,
    Diffusion,
    Audio,
    Draft,
}

impl NpuLaneKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Embedding => "embedding",
            Self::Vision => "vision",
            Self::Diffusion => "diffusion",
            Self::Audio => "audio",
            Self::Draft => "draft",
        }
    }

    /// Non-prefill co-processing lanes may run concurrently with GPU LLM decode when the
    /// shared memory-bus contention guard is not tripped.
    pub const fn allows_concurrent_with_decode(&self) -> bool {
        !matches!(self, Self::Prefill)
    }
}

/// Snapshot of per-lane NPU co-processing counters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuLaneSnapshot {
    pub prefill_ops: u64,
    pub embedding_ops: u64,
    pub vision_ops: u64,
    #[serde(default)]
    pub diffusion_ops: u64,
    pub audio_ops: u64,
    pub draft_ops: u64,
}

/// Lock-free atomic counters for NPU co-processing lanes.
#[derive(Debug, Default)]
pub struct NpuLaneTelemetry {
    prefill_ops: AtomicU64,
    embedding_ops: AtomicU64,
    vision_ops: AtomicU64,
    diffusion_ops: AtomicU64,
    audio_ops: AtomicU64,
    draft_ops: AtomicU64,
}

impl NpuLaneTelemetry {
    pub fn record(&self, lane: NpuLaneKind) {
        match lane {
            NpuLaneKind::Prefill => self.prefill_ops.fetch_add(1, Ordering::Relaxed),
            NpuLaneKind::Embedding => self.embedding_ops.fetch_add(1, Ordering::Relaxed),
            NpuLaneKind::Vision => self.vision_ops.fetch_add(1, Ordering::Relaxed),
            NpuLaneKind::Diffusion => self.diffusion_ops.fetch_add(1, Ordering::Relaxed),
            NpuLaneKind::Audio => self.audio_ops.fetch_add(1, Ordering::Relaxed),
            NpuLaneKind::Draft => self.draft_ops.fetch_add(1, Ordering::Relaxed),
        };
    }

    pub fn snapshot(&self) -> NpuLaneSnapshot {
        NpuLaneSnapshot {
            prefill_ops: self.prefill_ops.load(Ordering::Relaxed),
            embedding_ops: self.embedding_ops.load(Ordering::Relaxed),
            vision_ops: self.vision_ops.load(Ordering::Relaxed),
            diffusion_ops: self.diffusion_ops.load(Ordering::Relaxed),
            audio_ops: self.audio_ops.load(Ordering::Relaxed),
            draft_ops: self.draft_ops.load(Ordering::Relaxed),
        }
    }

    pub fn reset(&self) {
        self.prefill_ops.store(0, Ordering::Relaxed);
        self.embedding_ops.store(0, Ordering::Relaxed);
        self.vision_ops.store(0, Ordering::Relaxed);
        self.diffusion_ops.store(0, Ordering::Relaxed);
        self.audio_ops.store(0, Ordering::Relaxed);
        self.draft_ops.store(0, Ordering::Relaxed);
    }
}

/// Helper deciding whether a co-processing lane may dispatch onto `session`.
pub fn can_dispatch_lane(session: &NpuSession, lane: NpuLaneKind, dtype: DType) -> bool {
    if !session.capability.available
        || session.config.mode == dubu_core::core::NpuMode::Off
        || session.is_circuit_open()
        || session.is_decode_contention_throttled()
    {
        return false;
    }
    let Some(exec) = session.gemm_executor() else {
        return false;
    };
    if lane == NpuLaneKind::Prefill && !session.config.mode.allows_prefill() {
        return false;
    }
    exec.supports_dtype(dtype)
        || (exec.supports_f16_gemm() && matches!(dtype, DType::F16 | DType::BF16 | DType::F32))
}

/// Execute a linear projection (`out[batch, rows] = x[batch, cols] * W_kn[cols, rows]`) on a
/// dedicated NPU co-processing lane (`Embedding`, `Vision`, `Audio`, or `Draft`), returning
/// `None` for transparent GPU fallback when unavailable or throttled.
pub fn try_gemm_on_lane(
    session: &NpuSession,
    lane: NpuLaneKind,
    x_f32: &[f32],
    w_kn_f16: &[u16],
    batch: usize,
    rows: usize,
    cols: usize,
) -> Option<Vec<f32>> {
    if batch == 0 || rows == 0 || cols == 0 {
        return Some(Vec::new());
    }
    if !can_dispatch_lane(session, lane, DType::F16) {
        return None;
    }
    let exec = session.gemm_executor()?;
    if !exec.supports_f16_gemm() {
        return None;
    }
    match exec.gemm_f32_with_f16_weights(x_f32, w_kn_f16, batch, cols, rows) {
        Ok(out) => {
            session.record_lane_op(lane);
            Some(out)
        }
        Err(err) => {
            session.record_fallback(format!("npu lane '{}' fallback: {err}", lane.as_str()));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::backend::GemmExecutor;
    use crate::npu::error::{NpuError, Result};
    use dubu_core::core::{NpuMode, NpuOffloadConfig};
    use std::sync::Arc;

    struct MockF16LaneExec;

    impl GemmExecutor for MockF16LaneExec {
        fn name(&self) -> &'static str {
            "mock-f16-lane"
        }

        fn supports_dtype(&self, dtype: DType) -> bool {
            matches!(dtype, DType::F16 | DType::F32)
        }

        fn supports_f16_gemm(&self) -> bool {
            true
        }

        fn gemm_f32_with_f16_weights(
            &self,
            x_f32: &[f32],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<f32>> {
            let mut out = vec![0.0f32; batch * rows];
            for b in 0..batch {
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += x_f32[b * cols + c]
                            * half::f16::from_bits(w_kn_f16[c * rows + r]).to_f32();
                    }
                    out[b * rows + r] = acc;
                }
            }
            Ok(out)
        }

        fn gemm_q8_0_soa(
            &self,
            _: &[u32],
            _: &[u32],
            _: &[f32],
            _: usize,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) -> Result<Vec<f32>> {
            Err(NpuError::UnsupportedDType("unused".into()))
        }

        fn gemm_q4_0_soa(
            &self,
            _: &[u32],
            _: &[u32],
            _: &[f32],
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) -> Result<Vec<f32>> {
            Err(NpuError::UnsupportedDType("unused".into()))
        }
    }

    #[test]
    fn coprocessing_lanes_execute_match_ref_and_respect_throttle() {
        let mut base = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Auto,
            ..Default::default()
        });
        let session = NpuSession::from_parts(
            base.capability.clone(),
            base.config.clone(),
            base.calibration_snapshot(),
            base.cache.clone(),
            Some(Arc::new(MockF16LaneExec)),
        );
        let x = vec![1.0f32, 2.0, -1.0, 0.5]; // [2, 2]
        let w_kn: Vec<u16> = [1.0f32, 0.0, 0.0, 2.0]
            .into_iter()
            .map(|v| half::f16::from_f32(v).to_bits())
            .collect();
        let emb =
            try_gemm_on_lane(&session, NpuLaneKind::Embedding, &x, &w_kn, 2, 2, 2).expect("emb");
        assert!((emb[0] - 1.0).abs() < 1e-3 && (emb[1] - 4.0).abs() < 1e-3);
        let vis = try_gemm_on_lane(&session, NpuLaneKind::Vision, &x, &w_kn, 2, 2, 2).expect("vis");
        let aud = try_gemm_on_lane(&session, NpuLaneKind::Audio, &x, &w_kn, 2, 2, 2).expect("aud");
        assert_eq!(emb, vis);
        assert_eq!(vis, aud);

        let snap = session.lane_snapshot();
        assert_eq!(snap.embedding_ops, 1);
        assert_eq!(snap.vision_ops, 1);
        assert_eq!(snap.audio_ops, 1);

        // Throttled contention disables lane dispatch cleanly.
        let _ = session.update_contention_throttle(215.0e9, 18.3, 21.0, 100.0e9);
        assert!(try_gemm_on_lane(&session, NpuLaneKind::Embedding, &x, &w_kn, 2, 2, 2).is_none());
        let _ = &mut base;
    }
}
