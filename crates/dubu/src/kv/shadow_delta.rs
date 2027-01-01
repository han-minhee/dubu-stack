//! ShadowKV and DeltaKV pure-Rust KV compression structures.
//!
//! - **ShadowKV**: online per-sequence pre-RoPE truncated SVD key compression (deterministic
//!   power iteration with modified Gram-Schmidt re-orthogonalization), sparse 0.2–0.3%
//!   outlier V retention, and chunk landmark scoring with oracle overlap tracking.
//! - **DeltaKV**: strided full-precision reference tokens with low-energy 4-bit residual
//!   quantization across every `head_dim` channel (no V-channel pruning).
//!
//! All byte accounting is explicit: compressed bytes are the exact payloads stored in the
//! structures below compared against raw FP16 KV bytes.

#![forbid(unsafe_code)]

use half::f16;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default static outlier retention fraction for ShadowKV V values (0.25%).
pub const DEFAULT_OUTLIER_FRACTION: f32 = 0.0025;
/// Lower bound for static outlier retention (0.2%).
pub const MIN_OUTLIER_FRACTION: f32 = 0.002;
/// Upper bound for static outlier retention (0.3%).
pub const MAX_OUTLIER_FRACTION: f32 = 0.003;
/// Stored byte size of one sparse outlier entry: `token_idx: u32` + `chan_idx: u16` +
/// `value_bits: u16`.
pub const OUTLIER_ENTRY_BYTES: usize = 8;
/// Per-landmark metadata bytes (`chunk_index`, `start_token`, `token_count` as `usize` each).
pub const LANDMARK_META_BYTES: usize = 3 * std::mem::size_of::<usize>();
/// Bytes per ShadowKV coordinate scale (`f16`).
pub const SHADOW_SCALE_BYTES: usize = 2;
/// Bytes per DeltaKV residual group scale (`f32`).
pub const DELTA_SCALE_BYTES: usize = 4;

/// Errors produced by ShadowKV configuration or input validation.
#[derive(Debug, Error)]
pub enum ShadowKvError {
    #[error("invalid ShadowKV config: {0}")]
    InvalidConfig(String),
    #[error("invalid ShadowKV input: {0}")]
    InvalidInput(String),
}

/// Errors produced by DeltaKV configuration or input validation.
#[derive(Debug, Error)]
pub enum DeltaKvError {
    #[error("invalid DeltaKV config: {0}")]
    InvalidConfig(String),
    #[error("invalid DeltaKV input: {0}")]
    InvalidInput(String),
}

fn validate_outlier_fraction(fraction: f32) -> Result<(), ShadowKvError> {
    if !fraction.is_finite() || !(MIN_OUTLIER_FRACTION..=MAX_OUTLIER_FRACTION).contains(&fraction) {
        return Err(ShadowKvError::InvalidConfig(format!(
            "outlier_fraction={fraction} outside [{MIN_OUTLIER_FRACTION}, {MAX_OUTLIER_FRACTION}]"
        )));
    }
    Ok(())
}

fn cosine_similarity_norm(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

// ---------------------------------------------------------------------------
// ShadowKV
// ---------------------------------------------------------------------------

/// Configuration for ShadowKV low-rank key compression, outlier V retention, and chunk landmarks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShadowKvConfig {
    /// Per-head key dimension `d`.
    pub head_dim: usize,
    /// Low-rank basis rank `r << d`.
    pub rank: usize,
    /// Token chunk/window size `B` for covariance streaming and landmark scoring.
    pub chunk_size: usize,
    /// Fraction of V elements retained as static outliers (`[0.002, 0.003]`).
    pub outlier_fraction: f32,
}

impl Default for ShadowKvConfig {
    fn default() -> Self {
        Self {
            head_dim: 128,
            rank: 16,
            chunk_size: 64,
            outlier_fraction: DEFAULT_OUTLIER_FRACTION,
        }
    }
}

impl ShadowKvConfig {
    /// Build and validate a configuration.
    pub fn new(
        head_dim: usize,
        rank: usize,
        chunk_size: usize,
        outlier_fraction: f32,
    ) -> Result<Self, ShadowKvError> {
        let cfg = Self {
            head_dim,
            rank,
            chunk_size,
            outlier_fraction,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate dimensions, rank, chunk size, and outlier bounds.
    pub fn validate(&self) -> Result<(), ShadowKvError> {
        if self.head_dim == 0 {
            return Err(ShadowKvError::InvalidConfig(
                "head_dim must be > 0".to_owned(),
            ));
        }
        if self.head_dim > usize::from(u16::MAX) {
            return Err(ShadowKvError::InvalidConfig(format!(
                "head_dim={} exceeds u16 outlier channel index",
                self.head_dim
            )));
        }
        if self.rank == 0 || self.rank > self.head_dim {
            return Err(ShadowKvError::InvalidConfig(format!(
                "rank={} must be in 1..={}",
                self.rank, self.head_dim
            )));
        }
        if self.chunk_size == 0 {
            return Err(ShadowKvError::InvalidConfig(
                "chunk_size must be > 0".to_owned(),
            ));
        }
        validate_outlier_fraction(self.outlier_fraction)
    }

    /// Raw FP16 KV baseline bytes for `seq_len` tokens: `2 (K+V) * seq_len * head_dim * 2 B`.
    pub fn raw_f16_kv_bytes(&self, seq_len: usize) -> usize {
        seq_len
            .saturating_mul(self.head_dim)
            .saturating_mul(2)
            .saturating_mul(2)
    }
}

/// One sparse retained outlier V entry, stored sorted by `(token_idx, chan_idx)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutlierEntry {
    /// Sequence token index.
    pub token_idx: u32,
    /// Channel index within `head_dim`.
    pub chan_idx: u16,
    /// Raw IEEE-754 half-precision bits of the retained value.
    pub value_bits: u16,
}

impl OutlierEntry {
    /// Decode the retained V value as `f32`.
    pub fn value(&self) -> f32 {
        f16::from_bits(self.value_bits).to_f32()
    }
}

/// Summary returned by [`ShadowKvCache::retain_outliers`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OutlierRetention {
    /// Exact number of retained V elements.
    pub retained_count: usize,
    /// Exact retained fraction of all `seq_len * head_dim` V elements.
    pub retained_fraction: f64,
    /// Exact byte overhead of the sparse outlier entries.
    pub byte_overhead: usize,
}

/// Chunk landmark representative (mean pre-RoPE key over a chunk) for coarse chunk scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkLandmark {
    /// Chunk index (`0..ceil(seq_len / chunk_size)`).
    pub chunk_index: usize,
    /// First token index covered by this chunk.
    pub start_token: usize,
    /// Number of tokens in this chunk.
    pub token_count: usize,
    /// Mean pre-RoPE key vector in `R^d`.
    pub vector: Vec<f32>,
}

impl ChunkLandmark {
    /// Exact accounted bytes: `dim * 4` vector bytes plus metadata.
    pub fn byte_size(&self, dim: usize) -> usize {
        dim.saturating_mul(4).saturating_add(LANDMARK_META_BYTES)
    }
}

/// Telemetry for ShadowKV compression, outliers, and landmark scoring.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ShadowKvStats {
    pub seq_len: usize,
    pub head_dim: usize,
    pub rank: usize,
    pub chunk_size: usize,
    /// Raw FP16 KV baseline (`2 * seq_len * head_dim * 2` bytes).
    pub raw_f16_kv_bytes: usize,
    pub basis_bytes: usize,
    pub coord_bytes: usize,
    pub scale_bytes: usize,
    pub outlier_bytes: usize,
    pub landmark_bytes: usize,
    /// Sum of every stored component above.
    pub compressed_bytes: usize,
    pub outlier_count: usize,
    pub outlier_fraction_requested: f32,
    pub outlier_fraction_retained: f64,
    pub landmark_lookups: u64,
    pub landmark_hits: u64,
    pub landmark_selected_total: u64,
}

impl ShadowKvStats {
    /// Real compression ratio versus the raw FP16 K+V baseline (all stored bytes included).
    pub fn compression_ratio(&self) -> f64 {
        if self.compressed_bytes == 0 {
            1.0
        } else {
            self.raw_f16_kv_bytes as f64 / self.compressed_bytes as f64
        }
    }

    /// Fraction of selected chunks that overlapped the oracle top chunks.
    pub fn landmark_hit_rate(&self) -> f64 {
        if self.landmark_selected_total == 0 {
            0.0
        } else {
            self.landmark_hits as f64 / self.landmark_selected_total as f64
        }
    }
}

/// Deterministic SplitMix64 step used for seed vectors (no external RNG dependency).
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn seed_vector(dim: usize, component: usize, salt: u64) -> Vec<f32> {
    let mut state = salt
        ^ (component as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut v = Vec::with_capacity(dim);
    for _ in 0..dim {
        state = splitmix64(state);
        let unit = (state >> 40) as f32 / ((1u32 << 24) - 1) as f32;
        v.push(unit * 2.0 - 1.0);
    }
    v
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn orthonormalize_against(v: &mut [f32], columns: &[Vec<f32>]) {
    // Two modified Gram-Schmidt passes give robust re-orthogonalization.
    for _ in 0..2 {
        for col in columns {
            let proj = dot(v, col);
            for (vi, &ci) in v.iter_mut().zip(col.iter()) {
                *vi -= proj * ci;
            }
        }
    }
}

fn normalize(v: &mut [f32]) -> f32 {
    let norm = dot(v, v).sqrt();
    if norm > 1.0e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
        norm
    } else {
        0.0
    }
}

/// Canonical unit vector orthogonal to `columns`, used when power iteration has zero residual
/// (zero or rank-deficient covariance matrices).
fn canonical_complement(dim: usize, columns: &[Vec<f32>]) -> Vec<f32> {
    for axis in 0..dim {
        let mut candidate = vec![0.0f32; dim];
        candidate[axis] = 1.0;
        orthonormalize_against(&mut candidate, columns);
        if normalize(&mut candidate) > 0.5 {
            return candidate;
        }
    }
    // Only reachable when rank > dim, which config validation rejects.
    vec![0.0f32; dim]
}

fn matvec(cov: &[f32], dim: usize, v: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; dim];
    for i in 0..dim {
        let row = &cov[i * dim..(i + 1) * dim];
        out[i] = dot(row, v);
    }
    out
}

/// Thin orthonormal basis `U_r in R^{dim x rank}` stored compactly in `f16`.
///
/// Columns are stored column-major: column `j` occupies `data_f16[j * dim .. (j + 1) * dim]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowKvBasis {
    dim: usize,
    rank: usize,
    data_f16: Vec<f16>,
}

impl ShadowKvBasis {
    /// Stored basis dimension `d`.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Stored basis rank `r`.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Exact stored bytes (`d * r * 2` for `f16` basis columns).
    pub fn byte_size(&self) -> usize {
        self.data_f16.len() * 2
    }

    /// Raw `f16` column storage (column-major).
    pub fn data_f16(&self) -> &[f16] {
        &self.data_f16
    }

    /// Extract column `j` as `f32`.
    pub fn column_f32(&self, j: usize) -> Vec<f32> {
        let start = j * self.dim;
        self.data_f16[start..start + self.dim]
            .iter()
            .map(|v| v.to_f32())
            .collect()
    }

    /// Fit a deterministic rank-`rank` basis from the covariance matrix `K^T K`.
    fn fit_from_covariance(cov: &[f32], dim: usize, rank: usize) -> Self {
        let mut columns: Vec<Vec<f32>> = Vec::with_capacity(rank);
        let salt = 0x243F_6A88_85A3_08D3u64;
        for j in 0..rank {
            let mut v = seed_vector(dim, j, salt);
            orthonormalize_against(&mut v, &columns);
            if normalize(&mut v) == 0.0 {
                v = canonical_complement(dim, &columns);
            }
            let mut converged = false;
            for _ in 0..64 {
                let mut w = matvec(cov, dim, &v);
                orthonormalize_against(&mut w, &columns);
                if normalize(&mut w) == 0.0 {
                    converged = false;
                    break;
                }
                let align = dot(&v, &w).abs();
                v = w;
                if align > 1.0 - 1.0e-6 {
                    converged = true;
                    break;
                }
            }
            if !converged {
                let mut retry = matvec(cov, dim, &v);
                orthonormalize_against(&mut retry, &columns);
                if normalize(&mut retry) == 0.0 {
                    retry = canonical_complement(dim, &columns);
                }
                v = retry;
            }
            orthonormalize_against(&mut v, &columns);
            if normalize(&mut v) == 0.0 {
                v = canonical_complement(dim, &columns);
            }
            columns.push(v);
        }
        let mut data_f16 = Vec::with_capacity(dim * rank);
        for col in &columns {
            for &x in col {
                data_f16.push(f16::from_f32(x));
            }
        }
        Self {
            dim,
            rank,
            data_f16,
        }
    }

    /// Fit a thin basis directly from `seq_len` keys laid out contiguous row-major `[seq, dim]`.
    pub fn fit_from_keys(
        keys: &[f32],
        seq_len: usize,
        dim: usize,
        rank: usize,
    ) -> Result<Self, ShadowKvError> {
        if dim == 0 || rank == 0 || rank > dim {
            return Err(ShadowKvError::InvalidConfig(format!(
                "dim={dim}, rank={rank} invalid"
            )));
        }
        let expected = seq_len
            .checked_mul(dim)
            .ok_or_else(|| ShadowKvError::InvalidInput("sequence length overflow".to_owned()))?;
        if keys.len() != expected {
            return Err(ShadowKvError::InvalidInput(format!(
                "keys len {} != seq_len*dim ({expected})",
                keys.len()
            )));
        }
        let mut cov = vec![0.0f32; dim * dim];
        for t in 0..seq_len {
            let k = &keys[t * dim..(t + 1) * dim];
            for i in 0..dim {
                let ki = k[i];
                if ki == 0.0 {
                    continue;
                }
                for j in i..dim {
                    cov[i * dim + j] += ki * k[j];
                }
            }
        }
        for i in 0..dim {
            for j in i + 1..dim {
                cov[j * dim + i] = cov[i * dim + j];
            }
        }
        Ok(Self::fit_from_covariance(&cov, dim, rank))
    }

    /// Project a key vector into low-rank coordinates `c = U_r^T k`.
    pub fn project(&self, key: &[f32]) -> Vec<f32> {
        let mut coords = Vec::with_capacity(self.rank);
        for j in 0..self.rank {
            let start = j * self.dim;
            let col = &self.data_f16[start..start + self.dim];
            let mut sum = 0.0f32;
            for (ck, &k) in col.iter().zip(key.iter()) {
                sum += ck.to_f32() * k;
            }
            coords.push(sum);
        }
        coords
    }

    /// Reconstruct `k_hat = U_r c` from low-rank coordinates.
    pub fn reconstruct(&self, coords: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim];
        for (j, &cj) in coords.iter().enumerate().take(self.rank) {
            if cj == 0.0 {
                continue;
            }
            let start = j * self.dim;
            let col = &self.data_f16[start..start + self.dim];
            for (o, &ck) in out.iter_mut().zip(col.iter()) {
                *o += cj * ck.to_f32();
            }
        }
        out
    }

    /// Maximum orthonormality deviation `max |<u_i, u_j> - delta_ij|`.
    pub fn orthonormality_error(&self) -> f32 {
        let mut max_err = 0.0f32;
        let columns: Vec<Vec<f32>> = (0..self.rank).map(|j| self.column_f32(j)).collect();
        for i in 0..self.rank {
            for j in 0..self.rank {
                let expected = if i == j { 1.0 } else { 0.0 };
                let err = (dot(&columns[i], &columns[j]) - expected).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        max_err
    }
}

/// Online ShadowKV cache: compressed pre-RoPE keys, sparse outlier V retention, chunk landmarks,
/// and landmark hit-rate tracking.
#[derive(Debug, Clone)]
pub struct ShadowKvCache {
    config: ShadowKvConfig,
    seq_len: usize,
    basis: Option<ShadowKvBasis>,
    coords_q: Vec<i8>,
    scale_f16: Vec<f16>,
    landmarks: Vec<ChunkLandmark>,
    outliers: Vec<OutlierEntry>,
    stats: ShadowKvStats,
}

impl ShadowKvCache {
    /// Create an empty cache after validating `config`.
    pub fn new(config: ShadowKvConfig) -> Result<Self, ShadowKvError> {
        config.validate()?;
        let stats = ShadowKvStats {
            head_dim: config.head_dim,
            rank: config.rank,
            chunk_size: config.chunk_size,
            outlier_fraction_requested: config.outlier_fraction,
            ..ShadowKvStats::default()
        };
        Ok(Self {
            config,
            seq_len: 0,
            basis: None,
            coords_q: Vec::new(),
            scale_f16: Vec::new(),
            landmarks: Vec::new(),
            outliers: Vec::new(),
            stats,
        })
    }

    /// Convenience constructor that compresses `keys` in one call.
    pub fn from_keys(
        config: ShadowKvConfig,
        keys: &[f32],
        seq_len: usize,
    ) -> Result<Self, ShadowKvError> {
        let mut cache = Self::new(config)?;
        cache.compress_keys(keys, seq_len)?;
        Ok(cache)
    }

    pub fn config(&self) -> &ShadowKvConfig {
        &self.config
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn basis(&self) -> Option<&ShadowKvBasis> {
        self.basis.as_ref()
    }

    pub fn landmarks(&self) -> &[ChunkLandmark] {
        &self.landmarks
    }

    pub fn outliers(&self) -> &[OutlierEntry] {
        &self.outliers
    }

    /// Compress pre-RoPE keys `[seq_len, head_dim]` online in chunks of `chunk_size`.
    ///
    /// Resets outlier retention and landmark counters; call [`Self::retain_outliers`] afterwards.
    pub fn compress_keys(
        &mut self,
        keys: &[f32],
        seq_len: usize,
    ) -> Result<&ShadowKvBasis, ShadowKvError> {
        let dim = self.config.head_dim;
        let expected = seq_len
            .checked_mul(dim)
            .ok_or_else(|| ShadowKvError::InvalidInput("sequence length overflow".to_owned()))?;
        if keys.len() != expected {
            return Err(ShadowKvError::InvalidInput(format!(
                "keys len {} != seq_len*head_dim ({expected})",
                keys.len()
            )));
        }
        if seq_len > u32::MAX as usize {
            return Err(ShadowKvError::InvalidInput(format!(
                "seq_len={seq_len} exceeds u32 token index"
            )));
        }

        // Two-pass chunked covariance SVD:
        // Pass 1: chunked upper-triangle covariance accumulation and landmark computation.
        let mut cov = vec![0.0f32; dim * dim];
        let mut landmarks = Vec::with_capacity(seq_len.div_ceil(self.config.chunk_size));
        for (chunk_index, chunk_start) in (0..seq_len).step_by(self.config.chunk_size).enumerate() {
            let chunk_end = (chunk_start + self.config.chunk_size).min(seq_len);
            let mut sum = vec![0.0f32; dim];
            for t in chunk_start..chunk_end {
                let k = &keys[t * dim..(t + 1) * dim];
                for i in 0..dim {
                    let ki = k[i];
                    if ki == 0.0 {
                        continue;
                    }
                    for j in i..dim {
                        cov[i * dim + j] += ki * k[j];
                    }
                }
                for (s, &ki) in sum.iter_mut().zip(k.iter()) {
                    *s += ki;
                }
            }
            let token_count = chunk_end - chunk_start;
            let inv = 1.0 / token_count as f32;
            let vector = sum.into_iter().map(|s| s * inv).collect();
            landmarks.push(ChunkLandmark {
                chunk_index,
                start_token: chunk_start,
                token_count,
                vector,
            });
        }
        for i in 0..dim {
            for j in i + 1..dim {
                cov[j * dim + i] = cov[i * dim + j];
            }
        }

        let basis = ShadowKvBasis::fit_from_covariance(&cov, dim, self.config.rank);
        let rank = self.config.rank;
        let coord_cap = seq_len.checked_mul(rank).ok_or_else(|| {
            ShadowKvError::InvalidInput("coordinate buffer size overflow".to_owned())
        })?;
        // Pass 2: project each key into the r-dimensional basis and store exactly seq_len * rank bytes.
        let mut coords_q = Vec::with_capacity(coord_cap);
        let mut scale_f16 = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let key = &keys[t * dim..(t + 1) * dim];
            let coords = basis.project(key);
            let max_abs =
                coords.iter().fold(
                    0.0f32,
                    |m, &c| {
                        if c.is_finite() { m.max(c.abs()) } else { m }
                    },
                );
            let scale_val = if max_abs == 0.0 || !max_abs.is_finite() {
                f16::ZERO
            } else {
                let s = f16::from_f32(max_abs / 127.0);
                if s.is_finite() && s.to_f32() > 0.0 {
                    s
                } else {
                    f16::ZERO
                }
            };
            let scale = scale_val.to_f32();
            scale_f16.push(scale_val);
            if scale > 0.0 {
                for &c in &coords {
                    let q = if c.is_finite() {
                        (c / scale).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0i8
                    };
                    coords_q.push(q);
                }
            } else {
                coords_q.extend(std::iter::repeat_n(0i8, rank));
            }
        }

        self.seq_len = seq_len;
        self.basis = Some(basis);
        self.coords_q = coords_q;
        self.scale_f16 = scale_f16;
        self.landmarks = landmarks;
        self.outliers.clear();
        self.stats.landmark_lookups = 0;
        self.stats.landmark_hits = 0;
        self.stats.landmark_selected_total = 0;
        self.refresh_stats();
        Ok(self.basis.as_ref().expect("basis inserted above"))
    }

    /// Retain the top `outlier_fraction` V elements as sparse `(token, chan, value)` entries.
    pub fn retain_outliers(
        &mut self,
        v_values: &[f32],
        seq_len: usize,
    ) -> Result<OutlierRetention, ShadowKvError> {
        let dim = self.config.head_dim;
        let expected = seq_len
            .checked_mul(dim)
            .ok_or_else(|| ShadowKvError::InvalidInput("sequence length overflow".to_owned()))?;
        if v_values.len() != expected {
            return Err(ShadowKvError::InvalidInput(format!(
                "v_values len {} != seq_len*head_dim ({expected})",
                v_values.len()
            )));
        }
        if seq_len > u32::MAX as usize {
            return Err(ShadowKvError::InvalidInput(format!(
                "seq_len={seq_len} exceeds u32 token index"
            )));
        }
        if self.basis.is_none() && seq_len > 0 {
            return Err(ShadowKvError::InvalidInput(
                "compress keys before retaining V outliers".to_owned(),
            ));
        }
        if seq_len != self.seq_len {
            return Err(ShadowKvError::InvalidInput(format!(
                "V seq_len={seq_len} does not match compressed K seq_len={}",
                self.seq_len
            )));
        }
        let total = expected;
        let count = ((total as f64) * f64::from(self.config.outlier_fraction)).round() as usize;
        let count = count.min(total);
        let mut indices: Vec<usize> = (0..total).collect();
        if count == 0 {
            indices.clear();
        } else if count < total {
            indices.select_nth_unstable_by(count - 1, |&a, &b| {
                let aa = v_values[a].abs();
                let bb = v_values[b].abs();
                bb.total_cmp(&aa).then_with(|| a.cmp(&b))
            });
            indices.truncate(count);
        }
        indices.sort_unstable_by_key(|&idx| (idx / dim, idx % dim));
        self.outliers = indices
            .iter()
            .map(|&idx| {
                let token = idx / dim;
                let chan = idx % dim;
                OutlierEntry {
                    token_idx: token as u32,
                    chan_idx: chan as u16,
                    value_bits: f16::from_f32(v_values[idx]).to_bits(),
                }
            })
            .collect();
        self.refresh_stats();
        let retained_fraction = if total == 0 {
            0.0
        } else {
            count as f64 / total as f64
        };
        Ok(OutlierRetention {
            retained_count: count,
            retained_fraction,
            byte_overhead: count * OUTLIER_ENTRY_BYTES,
        })
    }

    /// Reconstruct token `token_idx` as `k_hat_t = U_r c_t`.
    pub fn reconstruct_key(&self, token_idx: usize) -> Result<Vec<f32>, ShadowKvError> {
        let basis = self
            .basis
            .as_ref()
            .ok_or_else(|| ShadowKvError::InvalidInput("keys not compressed yet".to_owned()))?;
        if token_idx >= self.seq_len {
            return Err(ShadowKvError::InvalidInput(format!(
                "token_idx={token_idx} >= seq_len={}",
                self.seq_len
            )));
        }
        let rank = self.config.rank;
        let scale = self.scale_f16[token_idx].to_f32();
        if !scale.is_finite() || scale == 0.0 {
            return Ok(vec![0.0; self.config.head_dim]);
        }
        let q_row = &self.coords_q[token_idx * rank..(token_idx + 1) * rank];
        let coords: Vec<f32> = q_row.iter().map(|&q| f32::from(q) * scale).collect();
        Ok(basis.reconstruct(&coords))
    }

    /// Reconstruct all compressed keys.
    pub fn reconstruct_keys(&self) -> Result<Vec<f32>, ShadowKvError> {
        let dim = self.config.head_dim;
        let mut out = Vec::with_capacity(self.seq_len * dim);
        for t in 0..self.seq_len {
            out.extend_from_slice(&self.reconstruct_key(t)?);
        }
        Ok(out)
    }

    /// Mean per-token cosine similarity between original pre-RoPE keys and `k_hat`.
    pub fn mean_key_cosine(&self, originals: &[f32], seq_len: usize) -> Result<f64, ShadowKvError> {
        let dim = self.config.head_dim;
        let expected = seq_len
            .checked_mul(dim)
            .ok_or_else(|| ShadowKvError::InvalidInput("sequence length overflow".to_owned()))?;
        if originals.len() != expected {
            return Err(ShadowKvError::InvalidInput(format!(
                "originals len {} != seq_len*head_dim ({expected})",
                originals.len()
            )));
        }
        if seq_len == 0 {
            return Ok(1.0);
        }
        if seq_len != self.seq_len {
            return Err(ShadowKvError::InvalidInput(format!(
                "seq_len={seq_len} != compressed seq_len={}",
                self.seq_len
            )));
        }
        let mut sum = 0.0f64;
        for t in 0..seq_len {
            let orig = &originals[t * dim..(t + 1) * dim];
            let hat = self.reconstruct_key(t)?;
            sum += cosine_similarity_norm(orig, &hat);
        }
        Ok(sum / seq_len as f64)
    }

    /// Score chunk landmarks against `query` by cosine similarity and return the top `top_m`
    /// chunk indices in descending score order.
    pub fn select_top_chunks(&mut self, query: &[f32], top_m: usize) -> Vec<usize> {
        self.stats.landmark_lookups += 1;
        if top_m == 0 || self.landmarks.is_empty() || query.len() != self.config.head_dim {
            return Vec::new();
        }
        let mut scored: Vec<(usize, f64)> = self
            .landmarks
            .iter()
            .map(|lm| {
                let s = cosine_similarity_norm(query, &lm.vector);
                let s = if s.is_finite() { s } else { f64::NEG_INFINITY };
                (lm.chunk_index, s)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let take = top_m.min(scored.len());
        scored.truncate(take);
        scored.into_iter().map(|(idx, _)| idx).collect()
    }

    /// Record overlap between selected chunks and the oracle top chunks; returns the fraction of
    /// selected chunks that hit the oracle and accumulates hit-rate telemetry.
    pub fn record_oracle_overlap(&mut self, selected: &[usize], actual_topk: &[usize]) -> f64 {
        let matched = selected
            .iter()
            .filter(|chunk| actual_topk.contains(chunk))
            .count();
        self.stats.landmark_hits += matched as u64;
        self.stats.landmark_selected_total += selected.len() as u64;
        if selected.is_empty() {
            0.0
        } else {
            matched as f64 / selected.len() as f64
        }
    }

    /// Landmark hit rate: matched selected chunks / total evaluated selected chunks.
    pub fn hit_rate(&self) -> f64 {
        self.stats.landmark_hit_rate()
    }

    /// Exact allocated bytes for the coordinate buffer (`coords_q.capacity()`), verifying
    /// there is no hidden `seq_len * head_dim` over-allocation.
    pub fn coords_q_capacity(&self) -> usize {
        self.coords_q.capacity()
    }

    /// Exact compressed bytes: basis + coordinates + scales + outlier entries + landmarks.
    pub fn compressed_bytes(&self) -> usize {
        let basis_bytes = self.basis.as_ref().map_or(0, ShadowKvBasis::byte_size);
        let coord_bytes = self.coords_q.len();
        let scale_bytes = self.scale_f16.len() * SHADOW_SCALE_BYTES;
        let outlier_bytes = self.outliers.len() * OUTLIER_ENTRY_BYTES;
        let landmark_bytes = self
            .landmarks
            .iter()
            .map(|lm| lm.byte_size(self.config.head_dim))
            .sum::<usize>();
        basis_bytes + coord_bytes + scale_bytes + outlier_bytes + landmark_bytes
    }

    /// Raw FP16 K+V bytes for the compressed sequence.
    pub fn raw_f16_kv_bytes(&self) -> usize {
        self.config.raw_f16_kv_bytes(self.seq_len)
    }

    /// Real compression ratio over all stored ShadowKV bytes.
    pub fn compression_ratio(&self) -> f64 {
        let compressed = self.compressed_bytes();
        if compressed == 0 {
            1.0
        } else {
            self.raw_f16_kv_bytes() as f64 / compressed as f64
        }
    }

    /// Retained fraction of V elements represented as sparse outliers.
    pub fn outlier_retention_fraction(&self) -> f64 {
        let total = self.seq_len.saturating_mul(self.config.head_dim);
        if total == 0 {
            0.0
        } else {
            self.outliers.len() as f64 / total as f64
        }
    }

    /// Current telemetry snapshot.
    pub fn stats(&self) -> ShadowKvStats {
        self.stats.clone()
    }

    pub fn landmark_lookups(&self) -> u64 {
        self.stats.landmark_lookups
    }

    pub fn landmark_hits(&self) -> u64 {
        self.stats.landmark_hits
    }

    fn refresh_stats(&mut self) {
        let dim = self.config.head_dim;
        let basis_bytes = self.basis.as_ref().map_or(0, ShadowKvBasis::byte_size);
        let coord_bytes = self.coords_q.len();
        let scale_bytes = self.scale_f16.len() * SHADOW_SCALE_BYTES;
        let outlier_bytes = self.outliers.len() * OUTLIER_ENTRY_BYTES;
        let landmark_bytes = self
            .landmarks
            .iter()
            .map(|lm| lm.byte_size(dim))
            .sum::<usize>();
        let total = self.seq_len.saturating_mul(dim);
        self.stats.seq_len = self.seq_len;
        self.stats.head_dim = dim;
        self.stats.rank = self.config.rank;
        self.stats.chunk_size = self.config.chunk_size;
        self.stats.raw_f16_kv_bytes = self.config.raw_f16_kv_bytes(self.seq_len);
        self.stats.basis_bytes = basis_bytes;
        self.stats.coord_bytes = coord_bytes;
        self.stats.scale_bytes = scale_bytes;
        self.stats.outlier_bytes = outlier_bytes;
        self.stats.landmark_bytes = landmark_bytes;
        self.stats.compressed_bytes =
            basis_bytes + coord_bytes + scale_bytes + outlier_bytes + landmark_bytes;
        self.stats.outlier_count = self.outliers.len();
        self.stats.outlier_fraction_requested = self.config.outlier_fraction;
        self.stats.outlier_fraction_retained = if total == 0 {
            0.0
        } else {
            self.outliers.len() as f64 / total as f64
        };
    }
}

// ---------------------------------------------------------------------------
// DeltaKV
// ---------------------------------------------------------------------------

/// Reference token precision for DeltaKV strided anchors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferencePrecision {
    /// Full-channel IEEE-754 half precision (2 B/element, default).
    #[default]
    F16,
    /// Full-channel single precision (4 B/element).
    F32,
}

impl ReferencePrecision {
    /// Bytes stored per reference channel element.
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Configuration for DeltaKV strided-reference 4-bit residual KV compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaKvConfig {
    /// Full head dimension retained for both K and V (never pruned).
    pub head_dim: usize,
    /// Strided reference interval (every `stride`-th token stores a full reference).
    pub stride: usize,
    /// Residual 4-bit quantization group size (one `f32` scale per group).
    pub group_size: usize,
    /// Precision for full-channel strided reference anchors.
    pub reference_precision: ReferencePrecision,
}

impl Default for DeltaKvConfig {
    fn default() -> Self {
        Self {
            head_dim: 128,
            stride: 16,
            group_size: 32,
            reference_precision: ReferencePrecision::F16,
        }
    }
}

impl DeltaKvConfig {
    /// Build and validate a configuration (`head_dim == 0` is allowed for empty edge cases).
    pub fn new(
        head_dim: usize,
        stride: usize,
        group_size: usize,
        reference_precision: ReferencePrecision,
    ) -> Result<Self, DeltaKvError> {
        let cfg = Self {
            head_dim,
            stride,
            group_size,
            reference_precision,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate stride and group size.
    pub fn validate(&self) -> Result<(), DeltaKvError> {
        if self.stride == 0 {
            return Err(DeltaKvError::InvalidConfig("stride must be > 0".to_owned()));
        }
        if self.group_size == 0 {
            return Err(DeltaKvError::InvalidConfig(
                "group_size must be > 0".to_owned(),
            ));
        }
        Ok(())
    }

    /// Packed 4-bit bytes per residual token (2 nibbles per byte, final odd nibble zero-padded).
    pub fn packed_row_bytes(&self) -> usize {
        self.head_dim.div_ceil(2)
    }

    /// Number of quantization groups per residual token.
    pub fn n_groups(&self) -> usize {
        self.head_dim.div_ceil(self.group_size)
    }

    /// Raw FP16 K+V baseline bytes: `2 (K+V) * seq_len * head_dim * 2 B`.
    pub fn raw_f16_kv_bytes(&self, seq_len: usize) -> usize {
        seq_len
            .saturating_mul(self.head_dim)
            .saturating_mul(2)
            .saturating_mul(2)
    }
}

/// Stored full-channel reference anchor vector, either `f16` or `f32`.
#[derive(Debug, Clone, PartialEq)]
pub enum ReferenceVector {
    F16(Vec<f16>),
    F32(Vec<f32>),
}

impl ReferenceVector {
    /// Quantize/copy a full-channel reference slice at the configured precision.
    pub fn from_slice(src: &[f32], precision: ReferencePrecision) -> Self {
        match precision {
            ReferencePrecision::F16 => Self::F16(src.iter().map(|&v| f16::from_f32(v)).collect()),
            ReferencePrecision::F32 => Self::F32(src.to_vec()),
        }
    }

    /// Number of retained channels.
    pub fn len(&self) -> usize {
        match self {
            Self::F16(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    /// True when zero channels are stored (`head_dim == 0`).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Decode element `i` to `f32` using the stored precision.
    pub fn get(&self, i: usize) -> f32 {
        match self {
            Self::F16(v) => v[i].to_f32(),
            Self::F32(v) => v[i],
        }
    }

    /// Exact stored bytes.
    pub fn byte_size(&self) -> usize {
        match self {
            Self::F16(v) => v.len() * 2,
            Self::F32(v) => v.len() * 4,
        }
    }

    /// Decode the entire vector to `f32`.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Self::F16(v) => v.iter().map(|x| x.to_f32()).collect(),
            Self::F32(v) => v.clone(),
        }
    }
}

/// One stride window of DeltaKV: full reference `(K_ref, V_ref)` plus packed 4-bit residuals for
/// all non-reference tokens in the window.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaKvBlock {
    /// First token index covered by this window (always a full reference token).
    pub token_start: usize,
    /// Number of tokens in this window (`<= stride`).
    pub token_count: usize,
    /// Full-channel reference key at `token_start`.
    pub reference_k: ReferenceVector,
    /// Full-channel reference value at `token_start`.
    pub reference_v: ReferenceVector,
    /// Packed 4-bit K residuals for `token_count - 1` non-reference tokens.
    pub packed_delta_k: Vec<u8>,
    /// Packed 4-bit V residuals for `token_count - 1` non-reference tokens.
    pub packed_delta_v: Vec<u8>,
    /// Per-group `f32` scales for packed K residuals, `(token_count - 1) * n_groups` entries.
    pub scales_k: Vec<f32>,
    /// Per-group `f32` scales for packed V residuals, `(token_count - 1) * n_groups` entries.
    pub scales_v: Vec<f32>,
}

impl DeltaKvBlock {
    /// Exact stored bytes for this window.
    pub fn byte_size(&self) -> usize {
        self.reference_k.byte_size()
            + self.reference_v.byte_size()
            + self.packed_delta_k.len()
            + self.packed_delta_v.len()
            + self.scales_k.len() * DELTA_SCALE_BYTES
            + self.scales_v.len() * DELTA_SCALE_BYTES
    }

    fn reference_bytes(&self) -> usize {
        self.reference_k.byte_size() + self.reference_v.byte_size()
    }

    fn delta_bytes(&self) -> usize {
        self.packed_delta_k.len() + self.packed_delta_v.len()
    }

    fn scale_bytes(&self) -> usize {
        (self.scales_k.len() + self.scales_v.len()) * DELTA_SCALE_BYTES
    }
}

fn quantize_residual_row(
    residual: &[f32],
    group_size: usize,
    packed: &mut Vec<u8>,
    scales: &mut Vec<f32>,
) {
    let dim = residual.len();
    let row_bytes = dim.div_ceil(2);
    let row_start = packed.len();
    packed.resize(row_start + row_bytes, 0);
    let n_groups = dim.div_ceil(group_size);
    for g in 0..n_groups {
        let start = g * group_size;
        let end = (start + group_size).min(dim);
        let max_abs = residual[start..end]
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs == 0.0 || !max_abs.is_finite() {
            0.0
        } else {
            max_abs / 7.0
        };
        scales.push(scale);
        let inv = if scale > 0.0 && scale.is_finite() {
            1.0 / scale
        } else {
            0.0
        };
        for (offset, &value) in residual[start..end].iter().enumerate() {
            let i = start + offset;
            let q = if inv == 0.0 || !inv.is_finite() || !value.is_finite() {
                0i8
            } else {
                (value * inv).round().clamp(-8.0, 7.0) as i8
            };
            let nibble = (q as u8) & 0x0F;
            let byte = row_start + i / 2;
            if i.is_multiple_of(2) {
                packed[byte] |= nibble;
            } else {
                packed[byte] |= nibble << 4;
            }
        }
    }
}

fn unpack_4bit(row: &[u8], i: usize) -> i8 {
    let byte = row[i / 2];
    let nibble = if i.is_multiple_of(2) {
        byte & 0x0F
    } else {
        byte >> 4
    };
    if nibble & 0x08 != 0 {
        (nibble as i8) - 16
    } else {
        nibble as i8
    }
}

fn reconstruct_residual_token(
    packed: &[u8],
    scales: &[f32],
    token_idx: usize,
    dim: usize,
    group_size: usize,
    n_groups: usize,
) -> Vec<f32> {
    let row_bytes = dim.div_ceil(2);
    let row_offset = token_idx * row_bytes;
    let row = &packed[row_offset..row_offset + row_bytes];
    let scale_offset = token_idx * n_groups;
    let mut out = Vec::with_capacity(dim);
    for i in 0..dim {
        let q = unpack_4bit(row, i);
        let scale = scales[scale_offset + i / group_size];
        out.push(f32::from(q) * scale);
    }
    out
}

/// Exact DeltaKV compression and reconstruction telemetry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DeltaKvStats {
    /// Raw full-precision FP16 K+V baseline bytes (`2 * seq_len * head_dim * 2`).
    pub raw_bytes: usize,
    /// Exact stored bytes (references + packed residuals + `f32` scales).
    pub compressed_bytes: usize,
    /// `raw_bytes / compressed_bytes` (`1.0` for empty input).
    pub compression_ratio: f64,
    pub key_rmse: f32,
    pub val_rmse: f32,
    pub key_cosine_sim: f32,
    pub val_cosine_sim: f32,
    pub max_abs_err_k: f32,
    pub max_abs_err_v: f32,
    /// Full-channel invariant: always equals `head_dim`.
    pub v_channels_retained: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    pub reference_tokens: usize,
    pub packed_tokens: usize,
    pub reference_bytes: usize,
    pub delta_bytes: usize,
    pub scale_bytes: usize,
}

/// DeltaKV cache storing strided full-channel references and 4-bit residual deltas.
#[derive(Debug, Clone)]
pub struct DeltaKvCache {
    config: DeltaKvConfig,
    seq_len: usize,
    blocks: Vec<DeltaKvBlock>,
    stats: DeltaKvStats,
}

impl DeltaKvCache {
    /// Create an empty cache after validating `config`.
    pub fn new(config: DeltaKvConfig) -> Result<Self, DeltaKvError> {
        config.validate()?;
        let stats = DeltaKvStats {
            head_dim: config.head_dim,
            v_channels_retained: config.head_dim,
            ..DeltaKvStats::default()
        };
        Ok(Self {
            config,
            seq_len: 0,
            blocks: Vec::new(),
            stats,
        })
    }

    pub fn config(&self) -> &DeltaKvConfig {
        &self.config
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn blocks(&self) -> &[DeltaKvBlock] {
        &self.blocks
    }

    pub fn stats(&self) -> &DeltaKvStats {
        &self.stats
    }

    /// Compress full-channel `keys` and `values` `[seq_len, head_dim]` into strided references
    /// and 4-bit residual deltas, returning exact compression and reconstruction statistics.
    pub fn compress(
        &mut self,
        keys: &[f32],
        values: &[f32],
        seq_len: usize,
    ) -> Result<DeltaKvStats, DeltaKvError> {
        let dim = self.config.head_dim;
        let expected = seq_len
            .checked_mul(dim)
            .ok_or_else(|| DeltaKvError::InvalidInput("sequence length overflow".to_owned()))?;
        if keys.len() != expected || values.len() != expected {
            return Err(DeltaKvError::InvalidInput(format!(
                "keys len {} / values len {} != seq_len*head_dim ({expected})",
                keys.len(),
                values.len()
            )));
        }
        self.blocks.clear();
        self.seq_len = seq_len;
        if seq_len == 0 || expected == 0 {
            self.stats = DeltaKvStats {
                head_dim: dim,
                v_channels_retained: dim,
                compression_ratio: 1.0,
                key_cosine_sim: 1.0,
                val_cosine_sim: 1.0,
                ..DeltaKvStats::default()
            };
            return Ok(self.stats.clone());
        }

        let stride = self.config.stride;
        let group_size = self.config.group_size;
        let precision = self.config.reference_precision;
        let mut residual = vec![0.0f32; dim];
        for window_start in (0..seq_len).step_by(stride) {
            let window_end = (window_start + stride).min(seq_len);
            let token_count = window_end - window_start;
            let reference_k = ReferenceVector::from_slice(
                &keys[window_start * dim..(window_start + 1) * dim],
                precision,
            );
            let reference_v = ReferenceVector::from_slice(
                &values[window_start * dim..(window_start + 1) * dim],
                precision,
            );
            let n_residual_tokens = token_count - 1;
            let row_bytes = self.config.packed_row_bytes();
            let n_groups = self.config.n_groups();
            let mut packed_delta_k = Vec::with_capacity(n_residual_tokens * row_bytes);
            let mut packed_delta_v = Vec::with_capacity(n_residual_tokens * row_bytes);
            let mut scales_k = Vec::with_capacity(n_residual_tokens * n_groups);
            let mut scales_v = Vec::with_capacity(n_residual_tokens * n_groups);
            for t in window_start + 1..window_end {
                let k_t = &keys[t * dim..(t + 1) * dim];
                let v_t = &values[t * dim..(t + 1) * dim];
                for i in 0..dim {
                    residual[i] = k_t[i] - reference_k.get(i);
                }
                quantize_residual_row(&residual, group_size, &mut packed_delta_k, &mut scales_k);
                for i in 0..dim {
                    residual[i] = v_t[i] - reference_v.get(i);
                }
                quantize_residual_row(&residual, group_size, &mut packed_delta_v, &mut scales_v);
            }
            self.blocks.push(DeltaKvBlock {
                token_start: window_start,
                token_count,
                reference_k,
                reference_v,
                packed_delta_k,
                packed_delta_v,
                scales_k,
                scales_v,
            });
        }

        self.stats = self.compute_stats(keys, values)?;
        Ok(self.stats.clone())
    }

    /// Reconstruct full-channel `(keys, values)` from stored references and 4-bit residuals.
    pub fn dequantize(&self) -> (Vec<f32>, Vec<f32>) {
        let dim = self.config.head_dim;
        let group_size = self.config.group_size;
        let n_groups = self.config.n_groups();
        let expected = self.seq_len * dim;
        let mut keys = Vec::with_capacity(expected);
        let mut values = Vec::with_capacity(expected);
        for block in &self.blocks {
            keys.extend_from_slice(&block.reference_k.to_f32_vec());
            values.extend_from_slice(&block.reference_v.to_f32_vec());
            for local in 1..block.token_count {
                let delta_idx = local - 1;
                let k_delta = reconstruct_residual_token(
                    &block.packed_delta_k,
                    &block.scales_k,
                    delta_idx,
                    dim,
                    group_size,
                    n_groups,
                );
                let v_delta = reconstruct_residual_token(
                    &block.packed_delta_v,
                    &block.scales_v,
                    delta_idx,
                    dim,
                    group_size,
                    n_groups,
                );
                for i in 0..dim {
                    keys.push(block.reference_k.get(i) + k_delta[i]);
                    values.push(block.reference_v.get(i) + v_delta[i]);
                }
            }
        }
        debug_assert_eq!(keys.len(), expected);
        debug_assert_eq!(values.len(), expected);
        (keys, values)
    }

    /// Reconstruct one token as full-channel `(k_hat, v_hat)` vectors.
    pub fn reconstruct_token(&self, token_idx: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        if token_idx >= self.seq_len {
            return None;
        }
        let (keys, values) = self.dequantize();
        let dim = self.config.head_dim;
        Some((
            keys[token_idx * dim..(token_idx + 1) * dim].to_vec(),
            values[token_idx * dim..(token_idx + 1) * dim].to_vec(),
        ))
    }

    pub fn compression_ratio(&self) -> f64 {
        self.stats.compression_ratio
    }

    fn compute_stats(&self, keys: &[f32], values: &[f32]) -> Result<DeltaKvStats, DeltaKvError> {
        let dim = self.config.head_dim;
        let expected = self.seq_len * dim;
        let (k_hat, v_hat) = self.dequantize();
        if k_hat.len() != expected || v_hat.len() != expected {
            return Err(DeltaKvError::InvalidInput(
                "reconstructed tensor length mismatch".to_owned(),
            ));
        }
        let mut sum_sq_k = 0.0f64;
        let mut sum_sq_v = 0.0f64;
        let mut max_abs_err_k = 0.0f32;
        let mut max_abs_err_v = 0.0f32;
        for i in 0..expected {
            let ek = k_hat[i] - keys[i];
            let ev = v_hat[i] - values[i];
            sum_sq_k += f64::from(ek) * f64::from(ek);
            sum_sq_v += f64::from(ev) * f64::from(ev);
            max_abs_err_k = max_abs_err_k.max(ek.abs());
            max_abs_err_v = max_abs_err_v.max(ev.abs());
        }
        let key_rmse = if expected == 0 {
            0.0
        } else {
            (sum_sq_k / expected as f64).sqrt() as f32
        };
        let val_rmse = if expected == 0 {
            0.0
        } else {
            (sum_sq_v / expected as f64).sqrt() as f32
        };
        let key_cosine_sim = cosine_similarity_norm(keys, &k_hat) as f32;
        let val_cosine_sim = cosine_similarity_norm(values, &v_hat) as f32;

        let reference_tokens = self.blocks.len();
        let packed_tokens = self.seq_len.saturating_sub(reference_tokens);
        let reference_bytes = self
            .blocks
            .iter()
            .map(DeltaKvBlock::reference_bytes)
            .sum::<usize>();
        let delta_bytes = self
            .blocks
            .iter()
            .map(DeltaKvBlock::delta_bytes)
            .sum::<usize>();
        let scale_bytes = self
            .blocks
            .iter()
            .map(DeltaKvBlock::scale_bytes)
            .sum::<usize>();
        let compressed_bytes = reference_bytes + delta_bytes + scale_bytes;
        let raw_bytes = self.config.raw_f16_kv_bytes(self.seq_len);
        let compression_ratio = if raw_bytes == 0 || compressed_bytes == 0 {
            1.0
        } else {
            raw_bytes as f64 / compressed_bytes as f64
        };
        Ok(DeltaKvStats {
            raw_bytes,
            compressed_bytes,
            compression_ratio,
            key_rmse,
            val_rmse,
            key_cosine_sim,
            val_cosine_sim,
            max_abs_err_k,
            max_abs_err_v,
            v_channels_retained: dim,
            head_dim: dim,
            seq_len: self.seq_len,
            reference_tokens,
            packed_tokens,
            reference_bytes,
            delta_bytes,
            scale_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_sequence(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state = splitmix64(state);
            let unit = (state >> 40) as f32 / ((1u32 << 24) - 1) as f32;
            out.push(unit * 2.0 - 1.0);
        }
        out
    }

    fn low_rank_pre_rope_keys(seq_len: usize, dim: usize, signal_rank: usize) -> Vec<f32> {
        // Deterministic orthonormal-ish subspace columns.
        let mut columns: Vec<Vec<f32>> = Vec::with_capacity(signal_rank);
        for c in 0..signal_rank {
            let mut v = lcg_sequence(0xA11C_E123 + c as u64 * 977, dim);
            orthonormalize_against(&mut v, &columns);
            normalize(&mut v);
            columns.push(v);
        }
        let noise = lcg_sequence(0xD00D_5EED, seq_len * dim);
        let mut keys = vec![0.0f32; seq_len * dim];
        let mut state = 0xBEEF_CAFE_1234u64;
        for t in 0..seq_len {
            state = splitmix64(state);
            let base = t * dim;
            for j in 0..dim {
                let mut sum = 0.0f32;
                for (c, col) in columns.iter().enumerate() {
                    // Smooth token-varying coefficients with periodic sign flips.
                    let phase = (t as f32 * (0.031 + c as f32 * 0.017)).sin()
                        + 0.25 * ((t as f32 * 0.007 * (c + 1) as f32).cos());
                    sum += phase * col[j];
                }
                keys[base + j] = sum + 0.004 * noise[base + j];
            }
        }
        keys
    }

    #[test]
    fn shadowkv_config_bounds_and_outlier_validation() {
        let default = ShadowKvConfig::default();
        assert_eq!(default.head_dim, 128);
        assert_eq!(default.rank, 16);
        assert_eq!(default.chunk_size, 64);
        assert!((default.outlier_fraction - 0.0025).abs() < 1e-7);
        assert!(ShadowKvConfig::new(128, 16, 64, 0.0025).is_ok());
        assert!(ShadowKvConfig::new(128, 16, 64, 0.001).is_err());
        assert!(ShadowKvConfig::new(128, 16, 64, 0.004).is_err());
        assert!(ShadowKvConfig::new(128, 16, 64, f32::NAN).is_err());
        assert!(ShadowKvConfig::new(0, 1, 8, 0.0025).is_err());
        assert!(ShadowKvConfig::new(128, 0, 8, 0.0025).is_err());
        assert!(ShadowKvConfig::new(128, 129, 8, 0.0025).is_err());
        assert!(ShadowKvConfig::new(128, 16, 0, 0.0025).is_err());
    }

    #[test]
    fn shadowkv_pre_rope_low_rank_compression_gt_6x() {
        let cfg = ShadowKvConfig::new(128, 16, 64, 0.0025).unwrap();
        let seq_len = 2048usize;
        let dim = cfg.head_dim;
        let keys = low_rank_pre_rope_keys(seq_len, dim, 12);
        let values = lcg_sequence(0x5151_2323, seq_len * dim);

        let mut cache = ShadowKvCache::new(cfg).unwrap();
        let basis = cache.compress_keys(&keys, seq_len).unwrap().clone();
        assert_eq!(basis.dim(), 128);
        assert_eq!(basis.rank(), 16);
        assert!(
            basis.orthonormality_error() < 5.0e-3,
            "basis orthonormality error {}",
            basis.orthonormality_error()
        );

        let retention = cache.retain_outliers(&values, seq_len).unwrap();
        assert_eq!(retention.retained_count, 655); // round(2048 * 128 * 0.0025)
        assert_eq!(retention.byte_overhead, 655 * OUTLIER_ENTRY_BYTES);
        assert!(retention.retained_fraction >= 0.002 && retention.retained_fraction <= 0.003);
        assert_eq!(cache.outliers().len(), 655);
        // Sparse list is sorted by (token_idx, chan_idx).
        for pair in cache.outliers().windows(2) {
            let prev = (u64::from(pair[0].token_idx), u64::from(pair[0].chan_idx));
            let next = (u64::from(pair[1].token_idx), u64::from(pair[1].chan_idx));
            assert!(prev < next);
        }

        let cosine = cache.mean_key_cosine(&keys, seq_len).unwrap();
        assert!(cosine >= 0.98, "ShadowKV key cosine {cosine} < 0.98");

        let ratio = cache.compression_ratio();
        assert!(ratio > 6.0, "ShadowKV ratio {ratio} not > 6x");
        let stats = cache.stats();
        assert_eq!(stats.basis_bytes, 128 * 16 * 2);
        assert_eq!(stats.coord_bytes, seq_len * 16);
        assert_eq!(
            cache.coords_q_capacity(),
            stats.coord_bytes,
            "coords_q must allocate seq_len * rank bytes, never seq_len * head_dim"
        );
        assert_eq!(stats.scale_bytes, seq_len * 2);
        assert_eq!(stats.outlier_bytes, 655 * OUTLIER_ENTRY_BYTES);
        assert_eq!(stats.landmark_bytes, 32 * (128 * 4 + LANDMARK_META_BYTES));
        assert_eq!(
            stats.compressed_bytes,
            stats.basis_bytes
                + stats.coord_bytes
                + stats.scale_bytes
                + stats.outlier_bytes
                + stats.landmark_bytes
        );
        assert_eq!(stats.raw_f16_kv_bytes, seq_len * dim * 2 * 2);
        assert!((stats.compression_ratio() - ratio).abs() < 1e-12);
        assert_eq!(stats.outlier_count, 655);
        assert!((stats.outlier_fraction_retained - 655.0 / (2048.0 * 128.0)).abs() < 1e-12);
        assert!(cache.select_top_chunks(&[0.0f32; 4], 2).is_empty());
        assert!(cache.retain_outliers(&vec![0.0f32; 128], 1).is_err());
        let mut empty_k =
            ShadowKvCache::new(ShadowKvConfig::new(128, 16, 64, 0.0025).unwrap()).unwrap();
        assert!(empty_k.retain_outliers(&vec![0.0f32; 128], 1).is_err());
        println!(
            "ShadowKV: ratio={ratio:.2}x, key_cosine={cosine:.5}, outliers={} ({:.4}%), \
             compressed_bytes={}, raw_bytes={}",
            retention.retained_count,
            retention.retained_fraction * 100.0,
            stats.compressed_bytes,
            stats.raw_f16_kv_bytes
        );
    }

    #[test]
    fn shadowkv_handles_zero_and_rank_deficient_keys() {
        let cfg = ShadowKvConfig::new(32, 8, 16, 0.0025).unwrap();
        let seq_len = 64usize;
        // Zero keys: basis stays orthonormal and reconstruction is exact zero without NaN.
        let zeros = vec![0.0f32; seq_len * cfg.head_dim];
        let mut cache = ShadowKvCache::from_keys(cfg, &zeros, seq_len).unwrap();
        let basis = cache.basis().unwrap();
        assert!(basis.orthonormality_error() < 1.0e-3);
        let cosine = cache.mean_key_cosine(&zeros, seq_len).unwrap();
        assert!((cosine - 1.0).abs() < 1e-9);
        for t in 0..seq_len {
            let hat = cache.reconstruct_key(t).unwrap();
            assert!(hat.iter().all(|v| *v == 0.0));
        }
        let mut v = lcg_sequence(7, seq_len * cfg.head_dim);
        for (i, x) in v.iter_mut().enumerate() {
            *x = (i as f32 * 0.001).sin();
        }
        let ret = cache.retain_outliers(&v, seq_len).unwrap();
        assert!(ret.retained_count > 0);
        assert_eq!(cache.stats().compressed_bytes, cache.compressed_bytes());

        // Rank-deficient keys: only 2 signal dimensions for an 8-column basis.
        let dim = cfg.head_dim;
        let mut c0 = vec![0.0f32; dim];
        let mut c1 = vec![0.0f32; dim];
        for i in 0..dim {
            c0[i] = (i as f32 * 0.31).cos();
            c1[i] = (i as f32 * 0.17).sin();
        }
        let mut keys = Vec::with_capacity(seq_len * dim);
        for t in 0..seq_len {
            let a = ((t as f32) * 0.11).sin();
            let b = ((t as f32) * 0.07).cos();
            for i in 0..dim {
                keys.push(a * c0[i] + b * c1[i]);
            }
        }
        let mut cache2 = ShadowKvCache::from_keys(cfg, &keys, seq_len).unwrap();
        assert!(cache2.basis().unwrap().orthonormality_error() < 1.0e-3);
        let cosine2 = cache2.mean_key_cosine(&keys, seq_len).unwrap();
        assert!(cosine2 >= 0.995, "rank-deficient cosine {cosine2}");
        let ret2 = cache2.retain_outliers(&v, seq_len).unwrap();
        assert_eq!(ret2.retained_count, 5); // round(64 * 32 * 0.0025) = round(5.12)
        assert!((ret2.retained_fraction - 5.0 / (64.0 * 32.0)).abs() < 1e-12);
    }

    #[test]
    fn shadowkv_landmark_scoring_and_hit_rate() {
        let cfg = ShadowKvConfig::new(64, 8, 32, 0.0025).unwrap();
        let dim = cfg.head_dim;
        let n_chunks = 16usize;
        let chunk_size = cfg.chunk_size;
        let seq_len = n_chunks * chunk_size;
        // Each chunk has a coherent random direction; query matches chunk 3 strongly.
        let mut keys = vec![0.0f32; seq_len * dim];
        let dirs: Vec<Vec<f32>> = (0..n_chunks)
            .map(|c| {
                let mut v = lcg_sequence(0xCAFE_0000 + c as u64 * 131, dim);
                normalize(&mut v);
                v
            })
            .collect();
        for (chunk, dir) in dirs.iter().enumerate() {
            for local in 0..chunk_size {
                let t = chunk * chunk_size + local;
                let jitter = lcg_sequence(0x7777 + (t as u64) * 17, dim);
                for (i, slot) in keys[t * dim..(t + 1) * dim].iter_mut().enumerate() {
                    *slot = dir[i] + 0.05 * jitter[i];
                }
            }
        }
        let mut cache = ShadowKvCache::from_keys(cfg, &keys, seq_len).unwrap();
        assert_eq!(cache.landmarks().len(), n_chunks);
        assert_eq!(cache.landmarks()[0].start_token, 0);
        assert_eq!(cache.landmarks()[0].token_count, chunk_size);

        let mut query = dirs[3].clone();
        for (i, q) in query.iter_mut().enumerate() {
            *q += 0.02 * (i as f32 * 0.3).sin();
        }
        let selected = cache.select_top_chunks(&query, 4);
        assert_eq!(selected.len(), 4);
        assert_eq!(selected[0], 3);
        assert_eq!(cache.landmark_lookups(), 1);

        // Oracle top-4 chunks by max token cosine against the query (real token attention proxy).
        let mut chunk_scores: Vec<(usize, f64)> = (0..n_chunks)
            .map(|chunk| {
                let best = (0..chunk_size)
                    .map(|local| {
                        let t = chunk * chunk_size + local;
                        cosine_similarity_norm(&query, &keys[t * dim..(t + 1) * dim])
                    })
                    .fold(f64::NEG_INFINITY, f64::max);
                (chunk, best)
            })
            .collect();
        chunk_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let oracle: Vec<usize> = chunk_scores.into_iter().take(4).map(|(c, _)| c).collect();
        let overlap = cache.record_oracle_overlap(&selected, &oracle);
        assert!(overlap >= 0.75, "overlap {overlap} too low");
        assert!(cache.hit_rate() >= 0.75, "hit rate {}", cache.hit_rate());

        // Second lookup with a query matching another chunk accumulates telemetry honestly.
        let query2 = dirs[11].clone();
        let selected2 = cache.select_top_chunks(&query2, 4);
        assert_eq!(selected2[0], 11);
        let oracle2 = vec![11usize, 12, 10, 13];
        let _ = cache.record_oracle_overlap(&selected2, &oracle2);
        let stats = cache.stats();
        assert_eq!(stats.landmark_lookups, 2);
        assert!(stats.landmark_selected_total == 8);
        assert!(stats.landmark_hits >= 6);
        let expected_hit_rate = stats.landmark_hits as f64 / 8.0;
        assert!((cache.hit_rate() - expected_hit_rate).abs() < 1e-12);
        println!(
            "ShadowKV landmarks: lookups={}, hits={}, hit_rate={:.3}, overlap={:.3}",
            stats.landmark_lookups,
            stats.landmark_hits,
            cache.hit_rate(),
            overlap
        );
    }

    fn smooth_kv(seq_len: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
        let mut keys = Vec::with_capacity(seq_len * dim);
        let mut values = Vec::with_capacity(seq_len * dim);
        for t in 0..seq_len {
            for c in 0..dim {
                let tf = t as f32;
                let cf = c as f32;
                keys.push((tf * 0.05 + cf * 0.11).sin() + 0.03 * (tf * 0.37 - cf * 0.19).cos());
                values.push(0.7 * (tf * 0.04 + cf * 0.09).cos() + 0.02 * (tf * 0.23 + cf).sin());
            }
        }
        (keys, values)
    }

    #[test]
    fn deltakv_4bit_residuals_full_channel_and_metrics() {
        let cfg = DeltaKvConfig::new(128, 16, 32, ReferencePrecision::F16).unwrap();
        let seq_len = 1024usize;
        let dim = cfg.head_dim;
        let (keys, values) = smooth_kv(seq_len, dim);
        let mut cache = DeltaKvCache::new(cfg).unwrap();
        let stats = cache.compress(&keys, &values, seq_len).unwrap();

        assert_eq!(stats.raw_bytes, seq_len * dim * 2 * 2);
        assert_eq!(stats.reference_tokens, seq_len.div_ceil(16));
        assert_eq!(stats.packed_tokens, seq_len - stats.reference_tokens);
        assert_eq!(stats.v_channels_retained, dim);
        assert_eq!(stats.head_dim, dim);

        let n_windows = seq_len.div_ceil(16);
        let n_res_tokens = seq_len - n_windows;
        let row_bytes = dim.div_ceil(2);
        let expected_ref_bytes = n_windows * 2 * dim * 2;
        let expected_delta_bytes = n_res_tokens * 2 * row_bytes;
        let expected_scale_bytes = n_res_tokens * 2 * dim.div_ceil(32) * 4;
        assert_eq!(stats.reference_bytes, expected_ref_bytes);
        assert_eq!(stats.delta_bytes, expected_delta_bytes);
        assert_eq!(stats.scale_bytes, expected_scale_bytes);
        assert_eq!(
            stats.compressed_bytes,
            expected_ref_bytes + expected_delta_bytes + expected_scale_bytes
        );
        assert!((stats.compression_ratio - 2.8).abs() < 0.05);
        assert!(
            stats.key_cosine_sim > 0.98,
            "key cos {}",
            stats.key_cosine_sim
        );
        assert!(
            stats.val_cosine_sim > 0.98,
            "val cos {}",
            stats.val_cosine_sim
        );
        assert!(stats.key_rmse < 0.05);
        assert!(stats.val_rmse < 0.05);

        let (k_hat, v_hat) = cache.dequantize();
        assert_eq!(k_hat.len(), seq_len * dim);
        assert_eq!(v_hat.len(), seq_len * dim);
        for t in 0..seq_len {
            let (kt, vt) = cache.reconstruct_token(t).unwrap();
            assert_eq!(kt.len(), dim);
            assert_eq!(vt.len(), dim);
            assert_eq!(vt.len(), stats.v_channels_retained);
        }
        println!(
            "DeltaKV: ratio={:.3}x, key_rmse={:.5}, val_rmse={:.5}, \
             key_cos={:.5}, val_cos={:.5}, max_err_k={:.5}, max_err_v={:.5}, \
             v_channels={}, compressed={}B",
            stats.compression_ratio,
            stats.key_rmse,
            stats.val_rmse,
            stats.key_cosine_sim,
            stats.val_cosine_sim,
            stats.max_abs_err_k,
            stats.max_abs_err_v,
            stats.v_channels_retained,
            stats.compressed_bytes
        );
    }

    #[test]
    fn deltakv_edge_cases_zero_odd_stride1_empty_and_zero_residual() {
        // head_dim == 0
        let cfg0 = DeltaKvConfig::new(0, 4, 8, ReferencePrecision::F16).unwrap();
        let mut cache0 = DeltaKvCache::new(cfg0).unwrap();
        let stats0 = cache0.compress(&[], &[], 3).unwrap();
        assert_eq!(stats0.compressed_bytes, 0);
        assert_eq!(stats0.v_channels_retained, 0);
        assert_eq!(stats0.raw_bytes, 0);
        assert_eq!(stats0.compression_ratio, 1.0);
        let (k0, v0) = cache0.dequantize();
        assert!(k0.is_empty() && v0.is_empty());
        assert!(!stats0.key_rmse.is_nan());
        assert_eq!(stats0.key_rmse, 0.0);

        // odd head_dim and odd group size -> exact packed row bytes, no high-nibble leakage
        let cfg_odd = DeltaKvConfig::new(7, 4, 3, ReferencePrecision::F16).unwrap();
        let dim = 7usize;
        let seq_len = 10usize;
        let mut keys = Vec::with_capacity(seq_len * dim);
        let mut values = Vec::with_capacity(seq_len * dim);
        for t in 0..seq_len {
            for c in 0..dim {
                keys.push((t as f32 * 0.7 + c as f32 * 0.4).sin());
                values.push((t as f32 * 0.2 - c as f32 * 0.9).cos());
            }
        }
        let mut cache_odd = DeltaKvCache::new(cfg_odd).unwrap();
        let stats_odd = cache_odd.compress(&keys, &values, seq_len).unwrap();
        assert_eq!(stats_odd.v_channels_retained, dim);
        assert_eq!(stats_odd.reference_tokens, seq_len.div_ceil(4));
        let row_bytes = dim.div_ceil(2);
        assert_eq!(row_bytes, 4);
        for block in cache_odd.blocks() {
            assert_eq!(
                block.packed_delta_k.len(),
                (block.token_count - 1) * row_bytes
            );
            assert_eq!(
                block.packed_delta_v.len(),
                (block.token_count - 1) * row_bytes
            );
        }
        let (k_hat, v_hat) = cache_odd.dequantize();
        assert_eq!(k_hat.len(), seq_len * dim);
        for t in 0..seq_len {
            let (kt, vt) = cache_odd.reconstruct_token(t).unwrap();
            assert_eq!(kt.len(), dim);
            assert_eq!(vt.len(), dim);
            assert!(kt.iter().chain(vt.iter()).all(|x| x.is_finite()));
        }
        let _ = (k_hat, v_hat);

        // stride == 1: every token is a full reference, zero residual bytes.
        let cfg_s1 = DeltaKvConfig::new(8, 1, 4, ReferencePrecision::F32).unwrap();
        let mut cache_s1 = DeltaKvCache::new(cfg_s1).unwrap();
        let seq1 = 5usize;
        let keys1 = lcg_sequence(11, seq1 * 8);
        let values1 = lcg_sequence(22, seq1 * 8);
        let stats1 = cache_s1.compress(&keys1, &values1, seq1).unwrap();
        assert_eq!(stats1.reference_tokens, seq1);
        assert_eq!(stats1.packed_tokens, 0);
        assert_eq!(stats1.delta_bytes, 0);
        assert_eq!(stats1.scale_bytes, 0);
        assert_eq!(stats1.key_rmse, 0.0);
        assert_eq!(stats1.val_rmse, 0.0);
        assert_eq!(stats1.key_cosine_sim, 1.0);
        let (k1, v1) = cache_s1.dequantize();
        assert_eq!(k1, keys1);
        assert_eq!(v1, values1);

        // zero residual vector: identical window values -> scale == 0, exact zero reconstruction.
        let cfg_z = DeltaKvConfig::new(6, 4, 4, ReferencePrecision::F16).unwrap();
        let mut cache_z = DeltaKvCache::new(cfg_z).unwrap();
        let seq_z = 8usize;
        let row = [0.25f32, -0.5, 1.0, 0.0, -0.125, 0.75];
        let mut kz = Vec::new();
        let mut vz = Vec::new();
        for _ in 0..seq_z {
            kz.extend_from_slice(&row);
            vz.extend_from_slice(&row);
        }
        let stats_z = cache_z.compress(&kz, &vz, seq_z).unwrap();
        assert!(stats_z.delta_bytes > 0);
        for block in cache_z.blocks() {
            assert!(block.scales_k.iter().all(|s| *s == 0.0 && !s.is_nan()));
            assert!(block.scales_v.iter().all(|s| *s == 0.0 && !s.is_nan()));
        }
        let (kz_hat, vz_hat) = cache_z.dequantize();
        assert!(kz_hat.iter().chain(vz_hat.iter()).all(|x| x.is_finite()));
        // Residual quantization error is exactly zero; only f16 reference rounding remains.
        assert!(stats_z.key_rmse <= f16::from_f32(1.0).to_f32() * 1e-3 + 1e-3);

        // empty sequence
        let cfg_e = DeltaKvConfig::new(32, 8, 16, ReferencePrecision::F16).unwrap();
        let mut cache_e = DeltaKvCache::new(cfg_e).unwrap();
        let stats_e = cache_e.compress(&[], &[], 0).unwrap();
        assert_eq!(stats_e.seq_len, 0);
        assert_eq!(stats_e.compressed_bytes, 0);
        assert_eq!(stats_e.raw_bytes, 0);
        assert_eq!(stats_e.compression_ratio, 1.0);
        assert_eq!(stats_e.v_channels_retained, 32);
        assert_eq!(stats_e.key_rmse, 0.0);
        assert_eq!(stats_e.val_rmse, 0.0);
        assert_eq!(stats_e.key_cosine_sim, 1.0);
        assert_eq!(stats_e.val_cosine_sim, 1.0);
        let (ke, ve) = cache_e.dequantize();
        assert!(ke.is_empty() && ve.is_empty());

        // invalid configs / inputs
        assert!(DeltaKvConfig::new(8, 0, 4, ReferencePrecision::F16).is_err());
        assert!(DeltaKvConfig::new(8, 4, 0, ReferencePrecision::F16).is_err());
        let mut cache_bad = DeltaKvCache::new(DeltaKvConfig::default()).unwrap();
        assert!(cache_bad.compress(&[0.0; 3], &[0.0; 3], 1).is_err());
    }

    fn bench_low_rank_keys(seq_len: usize, dim: usize, signal_rank: usize) -> Vec<f32> {
        let mut columns: Vec<Vec<f32>> = Vec::with_capacity(signal_rank);
        for c in 0..signal_rank {
            let mut v = lcg_sequence(0xA11C_E123 + c as u64 * 977, dim);
            orthonormalize_against(&mut v, &columns);
            normalize(&mut v);
            columns.push(v);
        }
        let mut keys = vec![0.0f32; seq_len * dim];
        let mut phases = vec![0.0f32; signal_rank];
        let mut noise_state = 0xBEEF_CAFE_1234_5678u64;
        for t in 0..seq_len {
            let tf = t as f32;
            for (c, phase) in phases.iter_mut().enumerate() {
                // Slowly varying coefficients keep each 64-token chunk coherent so landmark
                // scoring is comparable against the token-level oracle.
                *phase = (tf * (0.0007 + c as f32 * 0.00031)).sin()
                    + 0.25 * (tf * 0.00019 * (c + 1) as f32).cos();
            }
            for j in 0..dim {
                let mut sum = 0.0f32;
                for (c, col) in columns.iter().enumerate() {
                    sum += phases[c] * col[j];
                }
                noise_state = splitmix64(noise_state ^ ((t * dim + j) as u64));
                let noise = ((noise_state >> 40) as f32 / ((1u32 << 24) - 1) as f32) * 2.0 - 1.0;
                keys[t * dim + j] = sum + 0.004 * noise;
            }
        }
        keys
    }

    fn bench_smooth_values(seq_len: usize, dim: usize) -> Vec<f32> {
        let mut values = Vec::with_capacity(seq_len * dim);
        for t in 0..seq_len {
            let tf = t as f32;
            for c in 0..dim {
                let cf = c as f32;
                values.push(0.7 * (tf * 0.04 + cf * 0.09).cos() + 0.02 * (tf * 0.23 + cf).sin());
            }
        }
        values
    }

    fn bench_oracle_top_chunks(
        keys: &[f32],
        seq_len: usize,
        dim: usize,
        chunk_size: usize,
        query: &[f32],
        top_m: usize,
    ) -> Vec<usize> {
        let n_chunks = seq_len.div_ceil(chunk_size);
        let mut scores: Vec<(usize, f64)> = (0..n_chunks)
            .map(|chunk| {
                let start = chunk * chunk_size;
                let end = (start + chunk_size).min(seq_len);
                let best = (start..end)
                    .map(|t| cosine_similarity_norm(query, &keys[t * dim..(t + 1) * dim]))
                    .fold(f64::NEG_INFINITY, f64::max);
                (chunk, best)
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scores.into_iter().take(top_m).map(|(c, _)| c).collect()
    }

    // Synthetic GDN recurrence used by the long-context benchmark.
    const BG_HEADS: usize = 4;
    const BG_KEY_DIM: usize = 8;
    const BG_VAL_DIM: usize = 8;
    const BG_DECAY: f32 = 0.999_999;
    const BG_PASSKEY_STEP: u64 = 1024;
    const BG_LCG_MUL: u64 = 6_364_136_223_846_793_005;
    const BG_LCG_INC: u64 = 1_442_695_040_888_963_407;

    fn bg_next_unit(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(BG_LCG_MUL).wrapping_add(BG_LCG_INC);
        let unit = (*state >> 40) as f32 / ((1u32 << 24) - 1) as f32;
        unit * 2.0 - 1.0
    }

    fn bg_step_key(step: u64) -> ([f32; BG_KEY_DIM], f32) {
        let mut key = [0.0f32; BG_KEY_DIM];
        if step == BG_PASSKEY_STEP {
            key[BG_KEY_DIM - 1] = 1.0;
            return (key, 1.0);
        }
        let mut norm_sq = 0.0f32;
        let mut rng = splitmix64(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for slot in key.iter_mut().take(BG_KEY_DIM - 1) {
            let raw = bg_next_unit(&mut rng);
            *slot = raw;
            norm_sq += raw * raw;
        }
        if norm_sq > 0.0 {
            let inv = 1.0 / norm_sq.sqrt();
            for slot in key.iter_mut().take(BG_KEY_DIM - 1) {
                *slot *= inv;
            }
        }
        (key, 0.25)
    }

    fn bg_step_values(step: u64) -> [f32; BG_HEADS * BG_VAL_DIM] {
        let mut values = [0.0f32; BG_HEADS * BG_VAL_DIM];
        if step == BG_PASSKEY_STEP {
            for head in 0..BG_HEADS {
                for val_row in 0..BG_VAL_DIM {
                    values[head * BG_VAL_DIM + val_row] = if val_row == 3 { 1.0 } else { 0.1 };
                }
            }
            return values;
        }
        let (head_chunks, _) = values.as_mut_slice().as_chunks_mut::<BG_VAL_DIM>();
        for (head, head_slice) in head_chunks.iter_mut().enumerate() {
            let mut rng = splitmix64(
                step.wrapping_mul(0xA24B_AED4_963E_E407)
                    .wrapping_add((head as u64 + 1).wrapping_mul(0x9FB2_1C65_1E98_DF25)),
            );
            for slot in head_slice.iter_mut() {
                *slot = 0.5 * bg_next_unit(&mut rng);
            }
        }
        values
    }

    fn bg_gdn_step(state: &mut [f32], step: u64) {
        let (key, beta) = bg_step_key(step);
        let values = bg_step_values(step);
        let (head_chunks, _) = state.as_chunks_mut::<{ BG_VAL_DIM * BG_KEY_DIM }>();
        for (head, head_slice) in head_chunks.iter_mut().enumerate() {
            let value_slice = &values[head * BG_VAL_DIM..(head + 1) * BG_VAL_DIM];
            let (rows, _) = head_slice.as_chunks_mut::<BG_KEY_DIM>();
            for (val_row, row) in rows.iter_mut().enumerate() {
                let mut pred = 0.0f32;
                for (rk, &kk) in row.iter().zip(key.iter()) {
                    pred += *rk * kk;
                }
                let coeff = beta * (value_slice[val_row] - pred);
                for (rk, &kk) in row.iter_mut().zip(key.iter()) {
                    *rk = BG_DECAY * *rk + coeff * kk;
                }
            }
        }
    }

    fn bg_final_query() -> [f32; BG_KEY_DIM] {
        let mut q = [0.0f32; BG_KEY_DIM];
        q[BG_KEY_DIM - 1] = 1.0;
        for (i, slot) in q.iter_mut().take(BG_KEY_DIM - 1).enumerate() {
            let bits = splitmix64(0x51A7_3C21u64.wrapping_add((i as u64 + 1) * 97));
            let unit = (bits >> 40) as f32 / ((1u32 << 24) - 1) as f32;
            *slot = 0.05 * (unit * 2.0 - 1.0);
        }
        q
    }

    fn bg_final_logits(state: &[f32]) -> Vec<f32> {
        let q = bg_final_query();
        let mut logits = Vec::with_capacity(BG_HEADS * BG_VAL_DIM);
        let (head_chunks, _) = state.as_chunks::<{ BG_VAL_DIM * BG_KEY_DIM }>();
        for head_slice in head_chunks {
            let (rows, _) = head_slice.as_slice().as_chunks::<BG_KEY_DIM>();
            for row in rows {
                let mut acc = 0.0f32;
                for (rk, &qk) in row.iter().zip(q.iter()) {
                    acc += *rk * qk;
                }
                logits.push(acc);
            }
        }
        logits
    }

    fn bg_cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        if na == 0.0 && nb == 0.0 {
            1.0
        } else if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        }
    }

    /// End-to-end 32K/64K long-context KV compression, DeltaKV, and GDN checkpoint benchmark.
    /// Run with: `cargo test --release -p dubu --lib --locked -- bench_long_context_32k_64k_kv_gdn --ignored --nocapture`
    #[test]
    #[ignore = "long-context release benchmark (32K/64K ShadowKV + DeltaKV + GDN ring)"]
    fn bench_long_context_32k_64k_kv_gdn() {
        use crate::kv::gdn_checkpoint::{
            GDN_ROW_SCALE_BYTES, GdnCheckpointRing, GdnStateFormat, GdnStateStats,
            QuantizedGdnState,
        };
        use serde_json::{Map, Value, json};
        use std::sync::Arc;
        use std::time::Instant;

        const MAX_SEQ: usize = 65_536;
        const DIM: usize = 128;
        let seq_lens = [32_768usize, MAX_SEQ];

        let keys_all = bench_low_rank_keys(MAX_SEQ, DIM, 12);
        let values_all = bench_smooth_values(MAX_SEQ, DIM);

        let mut root = Map::new();
        root.insert("seq_lens".into(), json!(seq_lens));

        // --- ShadowKV ---
        let mut shadow_out = Map::new();
        for &len in &seq_lens {
            let keys = &keys_all[..len * DIM];
            let values = &values_all[..len * DIM];
            let cfg = ShadowKvConfig::new(DIM, 16, 64, 0.0025).unwrap();
            let t0 = Instant::now();
            let mut cache = ShadowKvCache::new(cfg).unwrap();
            let basis = cache.compress_keys(keys, len).unwrap().clone();
            let retention = cache.retain_outliers(values, len).unwrap();
            let compress_ms = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(basis.dim(), DIM);
            assert_eq!(basis.rank(), 16);
            assert!(
                basis.orthonormality_error() < 5.0e-3,
                "ShadowKV basis orthonormality {}",
                basis.orthonormality_error()
            );

            let t_rec = Instant::now();
            let reconstructed = cache.reconstruct_keys().unwrap();
            let reconstruct_ms = t_rec.elapsed().as_secs_f64() * 1e3;
            assert_eq!(reconstructed.len(), len * DIM);

            let key_cosine = cache.mean_key_cosine(keys, len).unwrap();
            assert!(key_cosine >= 0.95, "ShadowKV {len} key cosine {key_cosine}");
            let ratio = cache.compression_ratio();
            assert!(ratio > 6.0, "ShadowKV {len} ratio {ratio} not > 6x");
            let stats = cache.stats();
            assert_eq!(stats.compressed_bytes, cache.compressed_bytes());
            assert_eq!(
                cache.coords_q_capacity(),
                stats.coord_bytes,
                "ShadowKV {len} coords_q must be seq_len * rank bytes exactly"
            );
            assert_eq!(stats.raw_f16_kv_bytes, len * DIM * 2 * 2);
            assert_eq!(
                stats.compressed_bytes,
                stats.basis_bytes
                    + stats.coord_bytes
                    + stats.scale_bytes
                    + stats.outlier_bytes
                    + stats.landmark_bytes
            );
            let expected_outliers = ((len * DIM) as f64 * 0.0025f64).round() as usize;
            assert_eq!(retention.retained_count, expected_outliers);
            assert_eq!(stats.outlier_count, expected_outliers);

            let chunk_size = cfg.chunk_size;
            let mut selected_total = 0u64;
            let mut matched_total = 0u64;
            for q in 1..=4usize {
                let t = (len * q) / 5;
                let query = &keys[t * DIM..(t + 1) * DIM];
                let selected = cache.select_top_chunks(query, 4);
                let oracle = bench_oracle_top_chunks(keys, len, DIM, chunk_size, query, 4);
                let matched = selected
                    .iter()
                    .filter(|chunk| oracle.contains(chunk))
                    .count();
                let overlap = cache.record_oracle_overlap(&selected, &oracle);
                assert!((overlap - matched as f64 / selected.len() as f64).abs() < 1e-12);
                selected_total += selected.len() as u64;
                matched_total += matched as u64;
            }
            let final_stats = cache.stats();
            let hit_rate = cache.hit_rate();
            assert!((hit_rate - matched_total as f64 / selected_total as f64).abs() < 1e-12);
            assert!((0.0..=1.0).contains(&hit_rate));
            assert_eq!(final_stats.landmark_lookups, 4);
            assert_eq!(final_stats.landmark_selected_total, selected_total);
            assert_eq!(final_stats.landmark_hits, matched_total);

            shadow_out.insert(
                len.to_string(),
                json!({
                    "compressed_bytes": stats.compressed_bytes,
                    "coord_bytes": stats.coord_bytes,
                    "coords_q_capacity": cache.coords_q_capacity(),
                    "basis_bytes": stats.basis_bytes,
                    "scale_bytes": stats.scale_bytes,
                    "outlier_bytes": stats.outlier_bytes,
                    "landmark_bytes": stats.landmark_bytes,
                    "raw_f16_kv_bytes": stats.raw_f16_kv_bytes,
                    "compression_ratio": ratio,
                    "key_cosine": key_cosine,
                    "compress_ms": compress_ms,
                    "reconstruct_ms": reconstruct_ms,
                    "outlier_count": stats.outlier_count,
                    "outlier_fraction": stats.outlier_fraction_retained,
                    "landmark_lookups": final_stats.landmark_lookups,
                    "landmark_hit_rate": hit_rate,
                }),
            );
        }
        root.insert("shadowkv".into(), Value::Object(shadow_out));

        // --- DeltaKV ---
        let mut delta_out = Map::new();
        for &len in &seq_lens {
            let keys = &keys_all[..len * DIM];
            let values = &values_all[..len * DIM];
            let cfg = DeltaKvConfig::new(DIM, 16, 32, ReferencePrecision::F16).unwrap();
            let t0 = Instant::now();
            let mut cache = DeltaKvCache::new(cfg).unwrap();
            let stats = cache.compress(keys, values, len).unwrap();
            let encode_ms = t0.elapsed().as_secs_f64() * 1e3;
            let t_dec = Instant::now();
            let (k_hat, v_hat) = cache.dequantize();
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
            assert_eq!(k_hat.len(), len * DIM);
            assert_eq!(v_hat.len(), len * DIM);
            assert_eq!(stats.v_channels_retained, DIM);
            assert_eq!(stats.head_dim, DIM);
            assert_eq!(stats.raw_bytes, len * DIM * 2 * 2);

            let n_windows = len.div_ceil(16);
            let n_res_tokens = len - n_windows;
            let row_bytes = DIM.div_ceil(2);
            let expected_ref = n_windows * 2 * DIM * 2;
            let expected_delta = n_res_tokens * 2 * row_bytes;
            let expected_scale = n_res_tokens * 2 * DIM.div_ceil(32) * 4;
            assert_eq!(stats.reference_bytes, expected_ref);
            assert_eq!(stats.delta_bytes, expected_delta);
            assert_eq!(stats.scale_bytes, expected_scale);
            assert_eq!(
                stats.compressed_bytes,
                expected_ref + expected_delta + expected_scale
            );
            let expected_ratio = stats.raw_bytes as f64 / stats.compressed_bytes as f64;
            assert!((stats.compression_ratio - expected_ratio).abs() < 1e-12);
            assert!(stats.compression_ratio > 2.0);
            assert!(
                stats.key_cosine_sim > 0.98,
                "DeltaKV {len} key cosine {}",
                stats.key_cosine_sim
            );
            assert!(
                stats.val_cosine_sim > 0.98,
                "DeltaKV {len} val cosine {}",
                stats.val_cosine_sim
            );
            assert!(stats.key_rmse < 0.05 && stats.val_rmse < 0.05);
            let (kt, vt) = cache.reconstruct_token(len / 2).unwrap();
            assert_eq!(kt.len(), DIM);
            assert_eq!(vt.len(), DIM);

            delta_out.insert(
                len.to_string(),
                json!({
                    "compressed_bytes": stats.compressed_bytes,
                    "raw_bytes": stats.raw_bytes,
                    "compression_ratio": stats.compression_ratio,
                    "reference_bytes": stats.reference_bytes,
                    "delta_bytes": stats.delta_bytes,
                    "scale_bytes": stats.scale_bytes,
                    "reference_tokens": stats.reference_tokens,
                    "packed_tokens": stats.packed_tokens,
                    "v_channels_retained": stats.v_channels_retained,
                    "key_rmse": stats.key_rmse,
                    "val_rmse": stats.val_rmse,
                    "key_cosine": stats.key_cosine_sim,
                    "val_cosine": stats.val_cosine_sim,
                    "max_abs_err_k": stats.max_abs_err_k,
                    "max_abs_err_v": stats.max_abs_err_v,
                    "encode_ms": encode_ms,
                    "decode_ms": decode_ms,
                }),
            );
        }
        root.insert("deltakv".into(), Value::Object(delta_out));

        // --- GDN Q8/FP8-E4M3 Checkpoint Ring ---
        const SNAPSHOT_INTERVAL: u64 = 4096;
        const RING_CAP: usize = 16;
        let state_len = BG_HEADS * BG_VAL_DIM * BG_KEY_DIM;
        let mut gdn_out = Map::new();
        for &len in &seq_lens {
            let mut baseline = vec![0.0f32; state_len];
            let mut q8_ring = GdnCheckpointRing::new(SNAPSHOT_INTERVAL, RING_CAP).unwrap();
            let mut fp8_ring = GdnCheckpointRing::new(SNAPSHOT_INTERVAL, RING_CAP).unwrap();
            for step in 0..len as u64 {
                bg_gdn_step(&mut baseline, step);
                let pos = step + 1;
                if pos % SNAPSHOT_INTERVAL == 0 {
                    for (format, ring) in [
                        (GdnStateFormat::Q8, &mut q8_ring),
                        (GdnStateFormat::Fp8E4M3, &mut fp8_ring),
                    ] {
                        let state = QuantizedGdnState::quantize_from_f32(
                            &baseline, BG_HEADS, BG_KEY_DIM, BG_VAL_DIM, format,
                        )
                        .unwrap();
                        let id = ring
                            .record_if_due(pos, Arc::new(state))
                            .unwrap()
                            .expect("snapshot due at interval boundary");
                        assert!(ring.verify_integrity(id).unwrap());
                    }
                }
            }
            let baseline_logits = bg_final_logits(&baseline);
            let expected_snapshots = len / SNAPSHOT_INTERVAL as usize;
            assert_eq!(q8_ring.len(), expected_snapshots);
            assert_eq!(fp8_ring.len(), expected_snapshots);
            let expected_snapshot_bytes = state_len + BG_HEADS * BG_VAL_DIM * GDN_ROW_SCALE_BYTES;
            let expected_ring_bytes = expected_snapshots * expected_snapshot_bytes;

            let mut format_out = Map::new();
            for (label, ring) in [("q8", &q8_ring), ("fp8_e4m3", &fp8_ring)] {
                assert_eq!(ring.total_bytes(), expected_ring_bytes);
                for entry in ring.iter() {
                    assert!(ring.verify_integrity(entry.epoch_id).unwrap());
                }
                let replay_from_pos = len as u64 - SNAPSHOT_INTERVAL;
                let entry = ring
                    .latest_at_or_before(replay_from_pos)
                    .expect("tail checkpoint available");
                assert_eq!(entry.token_pos, replay_from_pos);
                let t_replay = Instant::now();
                let mut replay = ring.replay_from_checkpoint(entry.epoch_id).unwrap();
                for step in entry.token_pos..len as u64 {
                    bg_gdn_step(&mut replay, step);
                }
                let replay_ms = t_replay.elapsed().as_secs_f64() * 1e3;
                let cosine = bg_cosine(&baseline_logits, &bg_final_logits(&replay));
                assert!(
                    cosine >= 0.999,
                    "GDN {label} {len} replay cosine {cosine} < 0.999"
                );
                format_out.insert(
                    label.into(),
                    json!({
                        "ring_bytes": ring.total_bytes(),
                        "snapshot_bytes": expected_snapshot_bytes,
                        "snapshots": ring.len(),
                        "sha256_verified": true,
                        "replay_ms": replay_ms,
                        "replay_cosine": cosine,
                    }),
                );
            }
            gdn_out.insert(len.to_string(), Value::Object(format_out));
        }

        let q8_b64 = GdnStateStats::for_batch(64, 15, 32, 128, 128, GdnStateFormat::Q8);
        let fp8_b64 = GdnStateStats::for_batch(64, 15, 32, 128, 128, GdnStateFormat::Fp8E4M3);
        assert_eq!(q8_b64.quantized_bytes, 519_045_120);
        assert_eq!(fp8_b64.quantized_bytes, 519_045_120);
        assert_eq!(q8_b64.fp32_bytes, 2_013_265_920);
        assert_eq!(q8_b64.fp16_bytes, 1_006_632_960);
        gdn_out.insert(
            "b64_projected".into(),
            json!({
                "layers": 15,
                "heads": 32,
                "key_dim": 128,
                "val_dim": 128,
                "q8_quantized_bytes": q8_b64.quantized_bytes,
                "fp8_quantized_bytes": fp8_b64.quantized_bytes,
                "fp32_bytes": q8_b64.fp32_bytes,
                "fp16_bytes": q8_b64.fp16_bytes,
                "ratio_vs_fp32": q8_b64.ratio_vs_fp32,
                "ratio_vs_fp16": q8_b64.ratio_vs_fp16,
            }),
        );
        root.insert("gdn".into(), Value::Object(gdn_out));

        println!("LONG_CTX_JSON={}", Value::Object(root));
    }
}
