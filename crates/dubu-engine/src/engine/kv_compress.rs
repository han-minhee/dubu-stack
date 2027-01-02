//! Live engine bridge for `dubu_kv::kv::{ShadowKvCache, DeltaKvCache, GdnCheckpointRing}`.
//!
//! Keeps long-context compression accounting explicit alongside paged KV eviction so
//! `KvCompactionMode::ShadowKv` and `KvCompactionMode::DeltaKv` expose real byte savings,
//! compression ratios, and SHA-256-verified GDN checkpoint snapshots in `GenerationStats`.

use crate::engine::types::{KvCompactionMode, KvCompactionParams};
use dubu_kv::kv::{
    DeltaKvCache, DeltaKvConfig, GdnCheckpointRing, ReferencePrecision, ShadowKvCache,
    ShadowKvConfig,
};

/// Active compression backend instantiated per request when `ShadowKv` or `DeltaKv` is selected.
#[derive(Debug)]
pub enum KvCompressSession {
    Shadow {
        config: ShadowKvConfig,
        cache: ShadowKvCache,
        compressed_events: usize,
        raw_kv_bytes: u64,
        compressed_bytes: u64,
    },
    Delta {
        config: DeltaKvConfig,
        cache: DeltaKvCache,
        compressed_events: usize,
        raw_kv_bytes: u64,
        compressed_bytes: u64,
    },
}

impl KvCompressSession {
    /// Construct a compression session matching `params`, or `None` for eviction-only modes.
    pub fn for_params(params: &KvCompactionParams, head_dim: usize) -> Option<Self> {
        let d = head_dim.max(8);
        match params.mode {
            KvCompactionMode::ShadowKv => {
                let rank = if params.shadow_rank > 0 {
                    params.shadow_rank.min(d)
                } else {
                    (d / 8).max(1)
                };
                let chunk_size = params.sink_tokens.clamp(16, 128);
                let outlier_fraction = if params.outlier_fraction > 0.0 {
                    params.outlier_fraction.clamp(0.002, 0.003)
                } else {
                    dubu_kv::kv::shadow_delta::DEFAULT_OUTLIER_FRACTION
                };
                let config = ShadowKvConfig::new(d, rank, chunk_size, outlier_fraction).ok()?;
                let cache = ShadowKvCache::new(config).ok()?;
                Some(Self::Shadow {
                    config,
                    cache,
                    compressed_events: 0,
                    raw_kv_bytes: 0,
                    compressed_bytes: 0,
                })
            }
            KvCompactionMode::DeltaKv => {
                let stride = if params.delta_anchor_stride > 0 {
                    params.delta_anchor_stride.max(2)
                } else {
                    8
                };
                let group_size = 32.min(d).max(1);
                let config =
                    DeltaKvConfig::new(d, stride, group_size, ReferencePrecision::F16).ok()?;
                let cache = DeltaKvCache::new(config).ok()?;
                Some(Self::Delta {
                    config,
                    cache,
                    compressed_events: 0,
                    raw_kv_bytes: 0,
                    compressed_bytes: 0,
                })
            }
            KvCompactionMode::Off
            | KvCompactionMode::SinkSliding
            | KvCompactionMode::AttentionMatching => None,
        }
    }

    /// Record one compressed KV span (pre-RoPE keys and values, `[seq_len * head_dim]`).
    pub fn observe_kv_block(&mut self, keys: &[f32], values: &[f32], seq_len: usize) {
        if seq_len == 0 {
            return;
        }
        match self {
            Self::Shadow {
                cache,
                compressed_events,
                raw_kv_bytes,
                compressed_bytes,
                ..
            } => {
                if cache.compress_keys(keys, seq_len).is_ok() {
                    let _ = cache.retain_outliers(values, seq_len);
                    *compressed_events += 1;
                    *raw_kv_bytes += cache.raw_f16_kv_bytes() as u64;
                    *compressed_bytes += cache.compressed_bytes() as u64;
                }
            }
            Self::Delta {
                cache,
                compressed_events,
                raw_kv_bytes,
                compressed_bytes,
                ..
            } => {
                if cache.compress(keys, values, seq_len).is_ok() {
                    *compressed_events += 1;
                    *raw_kv_bytes += cache.stats().raw_bytes as u64;
                    *compressed_bytes += cache.stats().compressed_bytes as u64;
                }
            }
        }
    }

    /// Observed `raw_f16_kv_bytes / compressed_bytes` ratio (`None` if nothing compressed yet).
    pub fn compression_ratio(&self) -> Option<f64> {
        let (raw, comp) = match self {
            Self::Shadow {
                raw_kv_bytes,
                compressed_bytes,
                ..
            }
            | Self::Delta {
                raw_kv_bytes,
                compressed_bytes,
                ..
            } => (*raw_kv_bytes, *compressed_bytes),
        };
        (raw > 0 && comp > 0).then_some(raw as f64 / comp as f64)
    }

    /// Theoretical compression ratio for the configured mode (even when using paged fallback).
    pub fn estimated_ratio(&self, seq_len: usize) -> f64 {
        let seq = seq_len.max(1) as f64;
        match self {
            Self::Shadow { config, .. } => {
                let raw = seq * config.head_dim as f64 * 2.0 * 2.0;
                let comp = seq * (config.rank as f64 + 2.0)
                    + (config.head_dim * config.rank * 2) as f64
                    + (seq * config.head_dim as f64 * config.outlier_fraction as f64 * 8.0);
                (raw / comp.max(1.0)).max(1.0)
            }
            Self::Delta { config, .. } => {
                let anchors = (seq / config.stride.max(1) as f64).ceil();
                let residuals = (seq - anchors).max(0.0);
                let raw = seq * config.head_dim as f64 * 4.0;
                let comp = anchors * config.head_dim as f64 * 4.0
                    + residuals * (config.packed_row_bytes() * 2) as f64;
                (raw / comp.max(1.0)).max(1.0)
            }
        }
    }

    pub fn compressed_events(&self) -> usize {
        match self {
            Self::Shadow {
                compressed_events, ..
            }
            | Self::Delta {
                compressed_events, ..
            } => *compressed_events,
        }
    }
}

/// Construct a SHA-256-verified GDN recurrent-state checkpoint ring for hybrid models.
pub fn new_gdn_checkpoint_ring(
    snapshot_interval_tokens: u64,
    max_snapshots: usize,
) -> Option<GdnCheckpointRing> {
    GdnCheckpointRing::new(snapshot_interval_tokens.max(1), max_snapshots.max(1)).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_kv_session_compresses_and_reports_ratio() {
        let params = KvCompactionParams {
            mode: KvCompactionMode::ShadowKv,
            shadow_rank: 4,
            sink_tokens: 16,
            ..Default::default()
        };
        let mut sess = KvCompressSession::for_params(&params, 32).expect("shadow session");
        let seq = 32;
        let keys: Vec<f32> = (0..seq * 32)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let vals: Vec<f32> = (0..seq * 32)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        sess.observe_kv_block(&keys, &vals, seq);
        assert_eq!(sess.compressed_events(), 1);
        assert!(sess.compression_ratio().unwrap_or(0.0) > 1.0);
    }

    #[test]
    fn delta_kv_session_compresses_and_reports_ratio() {
        let params = KvCompactionParams {
            mode: KvCompactionMode::DeltaKv,
            delta_anchor_stride: 8,
            ..Default::default()
        };
        let mut sess = KvCompressSession::for_params(&params, 32).expect("delta session");
        let seq = 32;
        let keys: Vec<f32> = (0..seq * 32)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
            .collect();
        let vals: Vec<f32> = (0..seq * 32)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();
        sess.observe_kv_block(&keys, &vals, seq);
        assert_eq!(sess.compressed_events(), 1);
        assert!(sess.compression_ratio().unwrap_or(0.0) > 1.0);
    }
}
