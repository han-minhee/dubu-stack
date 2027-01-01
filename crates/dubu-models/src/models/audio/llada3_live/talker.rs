//! `LLaDA3.0-Live` Talker (`28`-layer GQA backbone + `TemporalCodebookMTP` + `FeedbackRouter`)
//! with FP32 rotary delta KV-reindex for constant-memory infinite streaming.

use serde::{Deserialize, Serialize};

/// Rotate cached Talker keys (half-split RoPE) by integer position `delta` in FP32.
pub fn rotate_keys_half_delta_fp32(k: &mut [f32], head_dim: usize, delta: i32, rope_theta: f32) {
    let half = head_dim / 2;
    let d = delta as f32;
    for i in 0..half {
        let inv = rope_theta.powf(-((2 * i) as f32) / (head_dim as f32));
        let (sin, cos) = (d * inv).sin_cos();
        let x1 = k[i];
        let x2 = k[i + half];
        k[i] = x1 * cos - x2 * sin;
        k[i + half] = x2 * cos + x1 * sin;
    }
}

/// Rotate cached MTP keys (interleaved RoPE) by integer position `delta` in FP32.
pub fn rotate_keys_interleaved_delta_fp32(
    k: &mut [f32],
    head_dim: usize,
    delta: i32,
    rope_theta: f32,
) {
    let half = head_dim / 2;
    let d = delta as f32;
    for i in 0..half {
        let inv = rope_theta.powf(-((2 * i) as f32) / (head_dim as f32));
        let (sin, cos) = (d * inv).sin_cos();
        let even = k[2 * i];
        let odd = k[2 * i + 1];
        k[2 * i] = even * cos - odd * sin;
        k[2 * i + 1] = odd * cos + even * sin;
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Llada3TalkerConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub num_codebooks: usize,
    pub codebook_vocab: usize,
    pub mtp_dim: usize,
    pub mtp_shared_layers: usize,
    pub anchor_frames: usize,
    pub keep_recent_frames: usize,
    pub rope_theta: f32,
    pub sample_rate: u32,
    pub frame_rate_hz: f32,
}

impl Llada3TalkerConfig {
    pub fn production() -> Self {
        Self {
            hidden_size: 2048,
            num_layers: 28,
            num_heads: 16,
            num_kv_heads: 8,
            head_dim: 128,
            vocab_size: 3072,
            num_codebooks: 16,
            codebook_vocab: 2048,
            mtp_dim: 1024,
            mtp_shared_layers: 4,
            anchor_frames: 64,
            keep_recent_frames: 256,
            rope_theta: 1_000_000.0,
            sample_rate: 24_000,
            frame_rate_hz: 12.5,
        }
    }

    pub fn tiny_for_test() -> Self {
        Self {
            hidden_size: 16,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            vocab_size: 32,
            num_codebooks: 4,
            codebook_vocab: 16,
            mtp_dim: 16,
            mtp_shared_layers: 1,
            anchor_frames: 2,
            keep_recent_frames: 4,
            rope_theta: 10_000.0,
            sample_rate: 24_000,
            frame_rate_hz: 12.5,
        }
    }
}

/// Sliding KV cache with anchor preservation and FP32 rotary delta reindexing.
#[derive(Debug, Clone)]
pub struct TalkerKvCache {
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub anchor_frames: usize,
    pub keep_recent: usize,
}

impl TalkerKvCache {
    pub fn new(cfg: &Llada3TalkerConfig) -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
            anchor_frames: cfg.anchor_frames,
            keep_recent: cfg.keep_recent_frames,
        }
    }

    /// Evict middle entries between `anchor_frames` and the trailing `keep_recent` window,
    /// rotating retained tail keys in FP32 to keep relative rotary positions exact.
    pub fn compact_and_reindex(&mut self) -> usize {
        let cap = self.anchor_frames + self.keep_recent;
        if self.keys.len() <= cap {
            return 0;
        }
        let drop_count = self.keys.len() - cap;
        let tail_start = self.anchor_frames + drop_count;
        self.keys.drain(self.anchor_frames..tail_start);
        self.values.drain(self.anchor_frames..tail_start);
        let delta = -(drop_count as i32);
        for k in &mut self.keys[self.anchor_frames..] {
            for head_k in k.chunks_exact_mut(self.head_dim) {
                rotate_keys_half_delta_fp32(head_k, self.head_dim, delta, self.rope_theta);
            }
        }
        drop_count
    }
}

/// Talker + `TemporalCodebookMTP` + `FeedbackRouter` generating 16 RVQ codes per 80 ms frame.
#[derive(Debug, Clone)]
pub struct Llada3TalkerEngine {
    pub config: Llada3TalkerConfig,
    pub hidden_proj: Vec<f32>,
    pub codebook_heads: Vec<Vec<f32>>,
}

impl Llada3TalkerEngine {
    pub fn new_synthetic(config: Llada3TalkerConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0xC0DE_2400_1250_0001);
        let mut rng_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    (((st & 0xFFFF) as f32 / 32768.0) - 1.0) * scale
                })
                .collect()
        };
        let d = config.mtp_dim;
        let heads = (0..config.num_codebooks)
            .map(|_| rng_vec(config.codebook_vocab * d, 0.08))
            .collect();
        Self {
            hidden_proj: rng_vec(d * config.hidden_size, 0.08),
            codebook_heads: heads,
            config,
        }
    }

    /// Generate one frame of `num_codebooks` discrete RVQ tokens from a backbone hidden vector.
    pub fn sample_frame_codes(&self, backbone_hidden: &[f32]) -> Vec<u32> {
        let h = self.config.hidden_size;
        let d = self.config.mtp_dim;
        let mut mtp_h = vec![0.0f32; d];
        for r in 0..d {
            let mut acc = 0.0f32;
            for c in 0..h {
                acc += self.hidden_proj[r * h + c] * backbone_hidden[c];
            }
            mtp_h[r] = acc;
        }
        let mut codes = Vec::with_capacity(self.config.num_codebooks);
        for hw in &self.codebook_heads {
            let mut best = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for v in 0..self.config.codebook_vocab {
                let wr = &hw[v * d..(v + 1) * d];
                let mut dot = 0.0f32;
                for c in 0..d {
                    dot += wr[c] * mtp_h[c];
                }
                if dot > best_v {
                    best_v = dot;
                    best = v as u32;
                }
            }
            codes.push(best);
        }
        codes
    }
}
