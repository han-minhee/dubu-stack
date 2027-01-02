//! Row-wise quantized Gated DeltaNet (GDN) recurrent state storage and a SHA-256 frozen
//! Copy-on-Write (CoW) epoch checkpoint ring.
//!
//! The recurrent state is stored row-major as `[n_heads, val_dim, key_dim]`, so each
//! `(head, value-row)` owns exactly one `f32` scale. Quantized payloads use either signed
//! symmetric `Q8` (`i8` in `[-127, 127]`) or pure-Rust `Fp8E4M3` (1 sign, 4 exponent bias 7,
//! 3 mantissa, max finite `448.0`, saturating clamp, no NaN propagation).
//!
//! All byte accounting in [`GdnStateStats`] is exact payload plus row-scale bytes; metadata
//! headers are excluded from payload comparisons and reported separately by callers.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Maximum finite magnitude representable by `Fp8E4M3` (four exponent bits, three mantissa bits).
pub const FP8_E4M3_MAX: f32 = 448.0;
/// Bytes per quantized element for both `Q8` and `Fp8E4M3`.
pub const GDN_ELEMENT_BYTES: usize = 1;
/// Bytes per `(head, value-row)` `f32` scale.
pub const GDN_ROW_SCALE_BYTES: usize = 4;
/// Fixed metadata header size consumed by `sha256_digest`: format tag + three `u64` dims + payload
/// length = `1 + 8 + 8 + 8 + 8 = 33` bytes.
pub const GDN_STATE_HEADER_BYTES: usize = 33;
/// OS/NVMe Direct I/O page alignment (matches `SHARD_SSD_ALIGN`) for host-resident NSD session paging.
pub const GDN_PAGE_ALIGN_BYTES: usize = 4096;

/// Default snapshot interval in tokens.
pub const DEFAULT_SNAPSHOT_INTERVAL_TOKENS: u64 = 4096;
/// Default bounded ring capacity in frozen epoch snapshots.
pub const DEFAULT_MAX_SNAPSHOTS: usize = 16;

/// Errors from GDN state quantization, checkpoint ring management, and integrity verification.
#[derive(Debug, Error)]
pub enum GdnCheckpointError {
    #[error("invalid GDN checkpoint config: {0}")]
    InvalidConfig(String),
    #[error("invalid GDN state shape: {0}")]
    InvalidStateShape(String),
    #[error("checkpoint epoch {epoch_id} not found")]
    EpochNotFound { epoch_id: u64 },
    #[error("non-monotonic checkpoint token_pos: last={last}, requested={requested}")]
    NonMonotonicTokenPos { last: u64, requested: u64 },
    #[error("checkpoint epoch {epoch_id} integrity failure: expected {expected}, actual {actual}")]
    IntegrityFailure {
        epoch_id: u64,
        expected: String,
        actual: String,
    },
}

/// Quantized storage format for GDN recurrent state rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GdnStateFormat {
    /// Per-row symmetric signed 8-bit integers in `[-127, 127]` with one `f32` scale per row.
    Q8,
    /// Per-row pure-Rust IEEE-like E4M3FN bytes with one `f32` scale per row.
    Fp8E4M3,
}

impl GdnStateFormat {
    /// Stable one-byte tag used in SHA-256 shape metadata.
    pub const fn tag(self) -> u8 {
        match self {
            Self::Q8 => 0,
            Self::Fp8E4M3 => 1,
        }
    }

    /// Symmetric saturation amplitude used to derive a row scale.
    pub const fn max_finite(self) -> f32 {
        match self {
            Self::Q8 => 127.0,
            Self::Fp8E4M3 => FP8_E4M3_MAX,
        }
    }
}

/// Encode one `f32` into an `Fp8E4M3` byte (1 sign, 4 exponent bias 7, 3 mantissa).
///
/// Values saturate to `[-448.0, 448.0]`, `-0.0` keeps its sign bit, and non-finite inputs never
/// propagate NaN (NaN encodes to signed zero, infinities saturate).
pub fn fp8_e4m3_encode(value: f32) -> u8 {
    let negative = value.is_sign_negative();
    let sign = if negative { 0x80u8 } else { 0x00u8 };
    if value.is_nan() {
        return sign;
    }
    if value == 0.0 {
        return sign;
    }
    let a = value.abs();
    if !a.is_finite() || a >= FP8_E4M3_MAX {
        return sign | 0x7E;
    }
    let bits = a.to_bits();
    let exp_unbiased = ((bits >> 23) & 0xFF) as i32 - 127;
    if exp_unbiased < -6 {
        // Subnormal grid step is 2^-9.
        let m = (a * 512.0).round_ties_even();
        if m >= 8.0 {
            return sign | 0x08;
        }
        return sign | (m as u8);
    }
    // Normal grid: value = (8 + mant) * 2^(e - 3).
    let scale = f32::from_bits(((3 - exp_unbiased + 127) as u32) << 23);
    let m_scaled = (a * scale).round_ties_even() as i32;
    let mut exp_biased = exp_unbiased + 7;
    let mant = if m_scaled >= 16 {
        exp_biased += 1;
        0u8
    } else {
        (m_scaled - 8) as u8
    };
    if exp_biased > 15 || (exp_biased == 15 && mant > 6) {
        return sign | 0x7E;
    }
    sign | ((exp_biased as u8) << 3) | mant
}

/// Decode one `Fp8E4M3` byte to `f32`.
///
/// Reserved NaN bit patterns (`0x7F`/`0xFF`) saturate to `±448.0` so no NaN propagates.
pub fn fp8_e4m3_decode(byte: u8) -> f32 {
    let sign = (byte >> 7) & 1;
    let exp = i32::from((byte >> 3) & 0x0F);
    let mant = u32::from(byte & 0x07);
    let magnitude = if exp == 0 {
        mant as f32 * (1.0 / 512.0)
    } else if exp == 15 && mant == 7 {
        FP8_E4M3_MAX
    } else {
        f32::from_bits((((exp + 120) as u32) << 23) | (mant << 20))
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// Quantized GDN recurrent state with layout `[n_heads, val_dim, key_dim]`.
///
/// Each `(head, val_row)` row is contiguous `key_dim` elements in `payload` and has exactly one
/// `f32` scale at `scales[head * val_dim + val_row]`, accessible via [`Self::row_scale`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizedGdnState {
    pub format: GdnStateFormat,
    pub n_heads: usize,
    pub key_dim: usize,
    pub val_dim: usize,
    pub payload: Vec<u8>,
    pub scales: Vec<f32>,
}

impl QuantizedGdnState {
    /// Validate exact payload/scale lengths and finite scales before hashing or dequantizing.
    pub fn validate(&self) -> Result<(), GdnCheckpointError> {
        let rows = self.n_heads.checked_mul(self.val_dim).ok_or_else(|| {
            GdnCheckpointError::InvalidStateShape("row count overflow".to_owned())
        })?;
        let elems = rows.checked_mul(self.key_dim).ok_or_else(|| {
            GdnCheckpointError::InvalidStateShape("element count overflow".to_owned())
        })?;
        if self.payload.len() != elems {
            return Err(GdnCheckpointError::InvalidStateShape(format!(
                "payload len {} != n_heads*val_dim*key_dim ({elems})",
                self.payload.len()
            )));
        }
        if self.scales.len() != rows {
            return Err(GdnCheckpointError::InvalidStateShape(format!(
                "scales len {} != n_heads*val_dim ({rows})",
                self.scales.len()
            )));
        }
        if !self.scales.iter().all(|s| s.is_finite()) {
            return Err(GdnCheckpointError::InvalidStateShape(
                "non-finite row scale in quantized GDN state".to_owned(),
            ));
        }
        Ok(())
    }

    /// Total number of scalar state elements.
    pub fn element_count(&self) -> usize {
        self.payload.len()
    }

    /// Number of `(head, value-row)` rows with one `f32` scale each.
    pub fn row_count(&self) -> usize {
        self.n_heads.saturating_mul(self.val_dim)
    }

    /// Quantize a row-major `[n_heads, val_dim, key_dim]` `f32` state into `format`.
    pub fn quantize_from_f32(
        data: &[f32],
        n_heads: usize,
        key_dim: usize,
        val_dim: usize,
        format: GdnStateFormat,
    ) -> Result<Self, GdnCheckpointError> {
        let elements = n_heads
            .checked_mul(val_dim)
            .and_then(|rows| rows.checked_mul(key_dim))
            .ok_or_else(|| {
                GdnCheckpointError::InvalidStateShape(format!(
                    "shape overflow: heads={n_heads}, val_dim={val_dim}, key_dim={key_dim}"
                ))
            })?;
        if data.len() != elements {
            return Err(GdnCheckpointError::InvalidStateShape(format!(
                "input len {} != n_heads*val_dim*key_dim ({elements})",
                data.len()
            )));
        }
        let rows = n_heads.checked_mul(val_dim).ok_or_else(|| {
            GdnCheckpointError::InvalidStateShape("row count overflow".to_owned())
        })?;
        let max_finite = format.max_finite();
        let mut payload = Vec::with_capacity(elements);
        let mut scales = Vec::with_capacity(rows);
        for row_idx in 0..rows {
            let row_start = row_idx * key_dim;
            let row = &data[row_start..row_start + key_dim];
            let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max_abs == 0.0 || !max_abs.is_finite() {
                0.0
            } else {
                max_abs / max_finite
            };
            scales.push(scale);
            match format {
                GdnStateFormat::Q8 => {
                    if scale > 0.0 {
                        for &v in row {
                            let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                            payload.push(q as u8);
                        }
                    } else {
                        payload.extend(std::iter::repeat_n(0u8, key_dim));
                    }
                }
                GdnStateFormat::Fp8E4M3 => {
                    if scale > 0.0 {
                        for &v in row {
                            let normalized = (v / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
                            payload.push(fp8_e4m3_encode(normalized));
                        }
                    } else {
                        payload.extend(std::iter::repeat_n(0u8, key_dim));
                    }
                }
            }
        }
        Ok(Self {
            format,
            n_heads,
            key_dim,
            val_dim,
            payload,
            scales,
        })
    }

    /// Dequantize back to row-major `[n_heads, val_dim, key_dim]` `f32` values.
    pub fn dequantize_to_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.payload.len());
        let rows = self.row_count();
        for row_idx in 0..rows {
            let scale = self.scales[row_idx];
            let row_start = row_idx * self.key_dim;
            let row = &self.payload[row_start..row_start + self.key_dim];
            for &byte in row {
                let decoded = match self.format {
                    GdnStateFormat::Q8 => f32::from(byte as i8),
                    GdnStateFormat::Fp8E4M3 => fp8_e4m3_decode(byte),
                };
                out.push(decoded * scale);
            }
        }
        debug_assert_eq!(out.len(), self.payload.len());
        out
    }

    /// Per-`(head, val_row)` row scale.
    pub fn row_scale(&self, head: usize, val_row: usize) -> f32 {
        assert!(
            head < self.n_heads && val_row < self.val_dim,
            "row index out of bounds: head={head}, val_row={val_row}"
        );
        self.scales[head * self.val_dim + val_row]
    }

    /// Exact stored byte size: payload bytes plus one `f32` scale per row.
    pub fn byte_size(&self) -> usize {
        self.payload.len() + self.scales.len() * GDN_ROW_SCALE_BYTES
    }

    /// 4 KiB page-aligned footprint (`GDN_PAGE_ALIGN_BYTES`) for host-resident NSD session paging.
    pub fn page_aligned_byte_len(&self) -> usize {
        self.byte_size().next_multiple_of(GDN_PAGE_ALIGN_BYTES)
    }

    /// SHA-256 digest over shape metadata, quantized payload, and row scales.
    pub fn sha256_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update([self.format.tag()]);
        hasher.update((self.n_heads as u64).to_le_bytes());
        hasher.update((self.key_dim as u64).to_le_bytes());
        hasher.update((self.val_dim as u64).to_le_bytes());
        hasher.update((self.payload.len() as u64).to_le_bytes());
        hasher.update(&self.payload);
        for &scale in &self.scales {
            hasher.update(scale.to_le_bytes());
        }
        hasher.finalize().into()
    }
}

/// Exact memory accounting for a batched GDN recurrent state across layers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GdnStateStats {
    pub batch: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub key_dim: usize,
    pub val_dim: usize,
    pub format: GdnStateFormat,
    /// `n_heads * val_dim * key_dim` elements per layer per sequence.
    pub elements_per_state: u64,
    /// Exact FP32 bytes: `batch * n_layers * elements * 4`.
    pub fp32_bytes: u64,
    /// Exact FP16/BF16 bytes: `batch * n_layers * elements * 2`.
    pub fp16_bytes: u64,
    /// Quantized payload bytes (1 B/element for both Q8 and FP8-E4M3).
    pub payload_bytes: u64,
    /// Per-`(head, val_row)` `f32` scale bytes (`4 B` per row).
    pub scale_bytes: u64,
    /// `payload_bytes + scale_bytes`.
    pub quantized_bytes: u64,
    pub ratio_vs_fp32: f64,
    pub ratio_vs_fp16: f64,
    /// Effective bytes per element including row scales.
    pub bytes_per_element: f64,
}

impl GdnStateStats {
    /// Compute exact FP32/FP16 versus Q8/FP8-E4M3 memory accounting for a batch of `B` sequences.
    pub fn for_batch(
        batch: usize,
        n_layers: usize,
        n_heads: usize,
        key_dim: usize,
        val_dim: usize,
        format: GdnStateFormat,
    ) -> Self {
        let elements_per_state = (n_heads as u64)
            .saturating_mul(key_dim as u64)
            .saturating_mul(val_dim as u64);
        let states = (batch as u64).saturating_mul(n_layers as u64);
        let fp32_bytes = elements_per_state.saturating_mul(4).saturating_mul(states);
        let fp16_bytes = elements_per_state.saturating_mul(2).saturating_mul(states);
        let payload_bytes = elements_per_state
            .saturating_mul(GDN_ELEMENT_BYTES as u64)
            .saturating_mul(states);
        let scale_bytes = (n_heads as u64)
            .saturating_mul(val_dim as u64)
            .saturating_mul(GDN_ROW_SCALE_BYTES as u64)
            .saturating_mul(states);
        let quantized_bytes = payload_bytes.saturating_add(scale_bytes);
        let ratio_vs_fp32 = if quantized_bytes == 0 {
            1.0
        } else {
            fp32_bytes as f64 / quantized_bytes as f64
        };
        let ratio_vs_fp16 = if quantized_bytes == 0 {
            1.0
        } else {
            fp16_bytes as f64 / quantized_bytes as f64
        };
        let bytes_per_element = if elements_per_state == 0 {
            0.0
        } else {
            1.0 + (n_heads as f64 * val_dim as f64 * GDN_ROW_SCALE_BYTES as f64)
                / (elements_per_state as f64)
        };
        Self {
            batch,
            n_layers,
            n_heads,
            key_dim,
            val_dim,
            format,
            elements_per_state,
            fp32_bytes,
            fp16_bytes,
            payload_bytes,
            scale_bytes,
            quantized_bytes,
            ratio_vs_fp32,
            ratio_vs_fp16,
            bytes_per_element,
        }
    }
}

/// One immutable frozen epoch snapshot held by [`GdnCheckpointRing`].
#[derive(Debug, Clone)]
pub struct GdnCheckpointEntry {
    /// Monotonically assigned epoch identifier.
    pub epoch_id: u64,
    /// Token position at which this snapshot was frozen.
    pub token_pos: u64,
    /// Shared CoW immutable quantized state handle.
    pub state: Arc<QuantizedGdnState>,
    /// SHA-256 digest captured when the snapshot was frozen.
    pub sha256: [u8; 32],
}

/// Bounded ring of SHA-256 content-verified, Copy-on-Write frozen GDN epoch snapshots.
#[derive(Debug, Clone)]
pub struct GdnCheckpointRing {
    snapshot_interval_tokens: u64,
    max_snapshots: usize,
    entries: VecDeque<GdnCheckpointEntry>,
    next_epoch_id: u64,
    last_seen_token_pos: Option<u64>,
}

impl Default for GdnCheckpointRing {
    fn default() -> Self {
        Self::new(DEFAULT_SNAPSHOT_INTERVAL_TOKENS, DEFAULT_MAX_SNAPSHOTS)
            .expect("default checkpoint ring config is non-zero")
    }
}

impl GdnCheckpointRing {
    /// Create a bounded checkpoint ring with a fixed snapshot interval and capacity.
    pub fn new(
        snapshot_interval_tokens: u64,
        max_snapshots: usize,
    ) -> Result<Self, GdnCheckpointError> {
        if snapshot_interval_tokens == 0 {
            return Err(GdnCheckpointError::InvalidConfig(
                "snapshot_interval_tokens must be > 0".to_owned(),
            ));
        }
        if max_snapshots == 0 {
            return Err(GdnCheckpointError::InvalidConfig(
                "max_snapshots must be > 0".to_owned(),
            ));
        }
        Ok(Self {
            snapshot_interval_tokens,
            max_snapshots,
            entries: VecDeque::with_capacity(max_snapshots),
            next_epoch_id: 1,
            last_seen_token_pos: None,
        })
    }

    pub fn snapshot_interval_tokens(&self) -> u64 {
        self.snapshot_interval_tokens
    }

    pub fn max_snapshots(&self) -> usize {
        self.max_snapshots
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate frozen entries in chronological token order (oldest first).
    pub fn iter(&self) -> impl Iterator<Item = &GdnCheckpointEntry> {
        self.entries.iter()
    }

    /// Look up an entry by epoch id.
    pub fn get(&self, epoch_id: u64) -> Option<&GdnCheckpointEntry> {
        self.entries.iter().find(|entry| entry.epoch_id == epoch_id)
    }

    /// Total stored payload plus row-scale bytes across all resident ring snapshots.
    pub fn total_bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.state.byte_size())
            .sum()
    }

    fn check_monotonic_seen(&self, token_pos: u64) -> Result<(), GdnCheckpointError> {
        if let Some(last) = self.last_seen_token_pos
            && token_pos < last
        {
            return Err(GdnCheckpointError::NonMonotonicTokenPos {
                last,
                requested: token_pos,
            });
        }
        Ok(())
    }

    /// Record a snapshot if `token_pos` has reached the configured interval since the newest
    /// frozen snapshot (or since sequence start). Returns `Some(epoch_id)` when recorded.
    pub fn record_if_due(
        &mut self,
        token_pos: u64,
        state: Arc<QuantizedGdnState>,
    ) -> Result<Option<u64>, GdnCheckpointError> {
        state.validate()?;
        self.check_monotonic_seen(token_pos)?;
        self.last_seen_token_pos = Some(token_pos);
        let due = match self.entries.back() {
            Some(last) => token_pos >= last.token_pos.saturating_add(self.snapshot_interval_tokens),
            None => token_pos >= self.snapshot_interval_tokens,
        };
        if !due {
            return Ok(None);
        }
        if let Some(last) = self.entries.back()
            && token_pos <= last.token_pos
        {
            return Err(GdnCheckpointError::NonMonotonicTokenPos {
                last: last.token_pos,
                requested: token_pos,
            });
        }
        Ok(Some(self.push_snapshot(token_pos, state)))
    }

    /// Unconditionally freeze a snapshot at `token_pos`, enforcing strictly increasing snapshot
    /// positions and evicting the oldest entry when the ring is full.
    pub fn force_snapshot(
        &mut self,
        token_pos: u64,
        state: Arc<QuantizedGdnState>,
    ) -> Result<u64, GdnCheckpointError> {
        state.validate()?;
        self.check_monotonic_seen(token_pos)?;
        if let Some(last) = self.entries.back()
            && token_pos <= last.token_pos
        {
            return Err(GdnCheckpointError::NonMonotonicTokenPos {
                last: last.token_pos,
                requested: token_pos,
            });
        }
        self.last_seen_token_pos = Some(token_pos);
        Ok(self.push_snapshot(token_pos, state))
    }

    fn push_snapshot(&mut self, token_pos: u64, state: Arc<QuantizedGdnState>) -> u64 {
        let sha256 = state.sha256_digest();
        let epoch_id = self.next_epoch_id;
        self.next_epoch_id = self.next_epoch_id.wrapping_add(1);
        if self.entries.len() >= self.max_snapshots {
            self.entries.pop_front();
        }
        self.entries.push_back(GdnCheckpointEntry {
            epoch_id,
            token_pos,
            state,
            sha256,
        });
        epoch_id
    }

    /// Recompute SHA-256 over quantized payload, scales, and shape metadata.
    ///
    /// Returns `Ok(true)` when intact, `Ok(false)` on digest mismatch, and `Err` only when the
    /// epoch id is unknown.
    pub fn verify_integrity(&self, epoch_id: u64) -> Result<bool, GdnCheckpointError> {
        let entry = self
            .get(epoch_id)
            .ok_or(GdnCheckpointError::EpochNotFound { epoch_id })?;
        if entry.state.validate().is_err() {
            return Ok(false);
        }
        Ok(entry.state.sha256_digest() == entry.sha256)
    }

    /// Verify a snapshot's shape/scale validity and SHA-256 digest, then return its dequantized
    /// `f32` state for replay.
    ///
    /// A corrupted or malformed snapshot is rejected without panicking.
    pub fn replay_from_checkpoint(&self, epoch_id: u64) -> Result<Vec<f32>, GdnCheckpointError> {
        let entry = self
            .get(epoch_id)
            .ok_or(GdnCheckpointError::EpochNotFound { epoch_id })?;
        entry.state.validate()?;
        let actual = entry.state.sha256_digest();
        if actual != entry.sha256 {
            return Err(GdnCheckpointError::IntegrityFailure {
                epoch_id,
                expected: hex::encode(entry.sha256),
                actual: hex::encode(actual),
            });
        }
        Ok(entry.state.dequantize_to_f32())
    }

    /// Return a shared `Arc` CoW handle for `epoch_id` without cloning state buffers.
    ///
    /// Verifies shape/scale validity and integrity first so corrupted snapshots cannot be forked.
    pub fn fork_branch(&self, epoch_id: u64) -> Result<Arc<QuantizedGdnState>, GdnCheckpointError> {
        let entry = self
            .get(epoch_id)
            .ok_or(GdnCheckpointError::EpochNotFound { epoch_id })?;
        entry.state.validate()?;
        let actual = entry.state.sha256_digest();
        if actual != entry.sha256 {
            return Err(GdnCheckpointError::IntegrityFailure {
                epoch_id,
                expected: hex::encode(entry.sha256),
                actual: hex::encode(actual),
            });
        }
        Ok(Arc::clone(&entry.state))
    }

    /// Latest frozen snapshot with `token_pos <= requested`, for fast prefix rollback/resume.
    pub fn latest_at_or_before(&self, token_pos: u64) -> Option<&GdnCheckpointEntry> {
        self.entries
            .iter()
            .rev()
            .find(|entry| entry.token_pos <= token_pos)
    }
}

/// Free-function form of [`GdnCheckpointRing::replay_from_checkpoint`].
pub fn replay_from_checkpoint(
    ring: &GdnCheckpointRing,
    epoch_id: u64,
) -> Result<Vec<f32>, GdnCheckpointError> {
    ring.replay_from_checkpoint(epoch_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform_from(seed: u64) -> f32 {
        let bits = splitmix64(seed);
        let unit = (bits >> 40) as f32 / ((1u32 << 24) - 1) as f32;
        unit * 2.0 - 1.0
    }

    fn cosine_f64(a: &[f32], b: &[f32]) -> (f64, f32) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_diff = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
            max_diff = max_diff.max((xf - yf).abs() as f32);
        }
        let cosine = if na == 0.0 && nb == 0.0 {
            1.0
        } else if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        };
        (cosine, max_diff)
    }

    #[test]
    fn fp8_e4m3_encoding_round_trip_and_saturation() {
        assert_eq!(fp8_e4m3_encode(0.0), 0x00);
        assert_eq!(fp8_e4m3_encode(-0.0), 0x80);
        assert_eq!(fp8_e4m3_decode(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8_e4m3_encode(1.0), 0x38);
        assert_eq!(fp8_e4m3_decode(0x38), 1.0);
        assert_eq!(fp8_e4m3_encode(-1.0), 0xB8);
        assert_eq!(fp8_e4m3_decode(0xB8), -1.0);
        assert_eq!(fp8_e4m3_encode(448.0), 0x7E);
        assert_eq!(fp8_e4m3_decode(0x7E), 448.0);
        assert_eq!(fp8_e4m3_encode(-448.0), 0xFE);
        assert_eq!(fp8_e4m3_decode(0xFE), -448.0);
        // Saturating clamp for out-of-range and infinities.
        assert_eq!(fp8_e4m3_encode(10_000.0), 0x7E);
        assert_eq!(fp8_e4m3_encode(-10_000.0), 0xFE);
        assert_eq!(fp8_e4m3_encode(f32::INFINITY), 0x7E);
        assert_eq!(fp8_e4m3_encode(f32::NEG_INFINITY), 0xFE);
        assert_eq!(fp8_e4m3_encode(f32::NAN), 0x00);
        // Reserved NaN patterns decode without propagating NaN.
        assert!(!fp8_e4m3_decode(0x7F).is_nan());
        assert!(!fp8_e4m3_decode(0xFF).is_nan());
        assert_eq!(fp8_e4m3_decode(0x7F), 448.0);
        assert_eq!(fp8_e4m3_decode(0xFF), -448.0);
        // Subnormal and normal grid values round trip within quantized step.
        for byte in 0u8..=0x7E {
            let v = fp8_e4m3_decode(byte);
            let re = fp8_e4m3_encode(v);
            assert_eq!(re, byte, "byte {byte:#x} decoded {v} re-encoded {re:#x}");
        }
        for step in -500..=500 {
            let x = step as f32 * 0.9;
            let decoded = fp8_e4m3_decode(fp8_e4m3_encode(x));
            assert!(decoded.is_finite());
            assert!(decoded.abs() <= 448.0);
            assert!((decoded - x.clamp(-448.0, 448.0)).abs() <= x.abs() * 0.0625 + 0.004);
        }
    }

    #[test]
    fn gdn_q8_and_fp8_quantize_round_trip_and_row_scales() {
        let (n_heads, key_dim, val_dim) = (3usize, 16usize, 5usize);
        let elements = n_heads * val_dim * key_dim;
        let data: Vec<f32> = (0..elements)
            .map(|i| {
                let row = i / key_dim;
                let col = i % key_dim;
                ((row as f32) * 0.37 + (col as f32) * 0.21).sin() * ((row % 4) as f32 + 0.5)
            })
            .collect();
        for format in [GdnStateFormat::Q8, GdnStateFormat::Fp8E4M3] {
            let state =
                QuantizedGdnState::quantize_from_f32(&data, n_heads, key_dim, val_dim, format)
                    .unwrap();
            assert_eq!(state.element_count(), elements);
            assert_eq!(state.row_count(), n_heads * val_dim);
            assert_eq!(
                state.byte_size(),
                elements + n_heads * val_dim * GDN_ROW_SCALE_BYTES
            );
            for head in 0..n_heads {
                for row in 0..val_dim {
                    let scale = state.row_scale(head, row);
                    let idx = (head * val_dim + row) * key_dim;
                    let max_abs = data[idx..idx + key_dim]
                        .iter()
                        .fold(0.0f32, |m, &v| m.max(v.abs()));
                    assert!((scale - max_abs / format.max_finite()).abs() < 1e-6);
                }
            }
            let restored = state.dequantize_to_f32();
            assert_eq!(restored.len(), data.len());
            let (cos, max_diff) = cosine_f64(&data, &restored);
            assert!(cos > 0.999, "{format:?} cosine {cos}");
            if format == GdnStateFormat::Fp8E4M3 {
                assert!(cos > 0.998, "fp8 cosine {cos}");
                assert!(max_diff < 0.18, "fp8 max diff {max_diff}");
            } else {
                assert!(max_diff < 0.02, "q8 max diff {max_diff}");
            }
        }

        // Zero state: scale == 0.0 and decode is exact zero without NaN.
        for format in [GdnStateFormat::Q8, GdnStateFormat::Fp8E4M3] {
            let zeros = vec![0.0f32; 2 * 4 * 3];
            let state = QuantizedGdnState::quantize_from_f32(&zeros, 2, 3, 4, format).unwrap();
            assert!(state.scales.iter().all(|s| *s == 0.0 && !s.is_nan()));
            let restored = state.dequantize_to_f32();
            assert!(restored.iter().all(|v| *v == 0.0 && !v.is_nan()));
        }

        // Shape validation and deterministic content digest.
        let err = QuantizedGdnState::quantize_from_f32(&[0.0; 7], 2, 4, 3, GdnStateFormat::Q8);
        assert!(matches!(err, Err(GdnCheckpointError::InvalidStateShape(_))));
        let state_a = QuantizedGdnState::quantize_from_f32(
            &data,
            n_heads,
            key_dim,
            val_dim,
            GdnStateFormat::Q8,
        )
        .unwrap();
        let state_b = QuantizedGdnState::quantize_from_f32(
            &data,
            n_heads,
            key_dim,
            val_dim,
            GdnStateFormat::Q8,
        )
        .unwrap();
        assert_eq!(state_a.sha256_digest(), state_b.sha256_digest());
        let state_fp8 = QuantizedGdnState::quantize_from_f32(
            &data,
            n_heads,
            key_dim,
            val_dim,
            GdnStateFormat::Fp8E4M3,
        )
        .unwrap();
        assert_ne!(state_a.sha256_digest(), state_fp8.sha256_digest());
    }

    #[test]
    fn gdn_state_exact_b64_memory_accounting() {
        let stats_q8 = GdnStateStats::for_batch(64, 15, 32, 128, 128, GdnStateFormat::Q8);
        let stats_fp8 = GdnStateStats::for_batch(64, 15, 32, 128, 128, GdnStateFormat::Fp8E4M3);
        for stats in [stats_q8, stats_fp8] {
            assert_eq!(stats.elements_per_state, 32 * 128 * 128);
            assert_eq!(stats.elements_per_state, 524_288);
            assert_eq!(stats.fp32_bytes, 64 * 15 * 32 * 128 * 128 * 4);
            assert_eq!(stats.fp32_bytes, 2_013_265_920); // 1.875 GiB = 1.88 GiB
            assert_eq!(stats.fp16_bytes, 1_006_632_960); // 0.9375 GiB
            assert_eq!(stats.payload_bytes, 64 * 15 * 524_288);
            assert_eq!(stats.payload_bytes, 503_316_480);
            assert_eq!(stats.scale_bytes, 64 * 15 * 32 * 128 * 4);
            assert_eq!(stats.scale_bytes, 15_728_640);
            assert_eq!(stats.quantized_bytes, 519_045_120);
            assert_eq!(
                stats.quantized_bytes,
                stats.payload_bytes + stats.scale_bytes
            );
            // Exact scale overhead: 4 bytes per 128-element row = 1/32 B/elem -> 33/32 B/elem.
            assert!((stats.bytes_per_element - 33.0 / 32.0).abs() < 1e-12);
            assert!((stats.ratio_vs_fp32 - 128.0 / 33.0).abs() < 1e-12);
            assert!((stats.ratio_vs_fp16 - 64.0 / 33.0).abs() < 1e-12);
            let fp32_gib = stats.fp32_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let fp16_gib = stats.fp16_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let q_gib = stats.quantized_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            assert!((fp32_gib - 1.875).abs() < 1e-12);
            assert!((fp16_gib - 0.9375).abs() < 1e-12);
            assert!((q_gib - 0.4833984375).abs() < 1e-12);
            println!(
                "GDN B=64 {:?}: FP32={:.6} GiB, FP16={:.6} GiB, quantized={:.6} GiB \
                 (payload={}B + scales={}B), ratio_fp32={:.4}x, ratio_fp16={:.4}x, B/elem={:.5}",
                stats.format,
                fp32_gib,
                fp16_gib,
                q_gib,
                stats.payload_bytes,
                stats.scale_bytes,
                stats.ratio_vs_fp32,
                stats.ratio_vs_fp16,
                stats.bytes_per_element
            );
        }
        // Also verify the 12-layer variant mentioned in design notes: 1.50 GiB FP32.
        let stats_12 = GdnStateStats::for_batch(64, 12, 32, 128, 128, GdnStateFormat::Q8);
        assert_eq!(stats_12.fp32_bytes, 1_610_612_736); // 1.50 GiB
        assert!((stats_12.fp32_bytes as f64 / (1024.0 * 1024.0 * 1024.0) - 1.5).abs() < 1e-12);
    }

    #[test]
    fn gdn_checkpoint_ring_interval_eviction_monotonic_and_cow() {
        let cfg = GdnStateFormat::Q8;
        let make = |x: f32| {
            Arc::new(
                QuantizedGdnState::quantize_from_f32(&[x, -x, x * 0.5, -x * 0.25], 1, 4, 1, cfg)
                    .unwrap(),
            )
        };
        let mut ring = GdnCheckpointRing::new(100, 2).unwrap();
        assert!(GdnCheckpointRing::new(0, 4).is_err());
        assert!(GdnCheckpointRing::new(4, 0).is_err());

        // Not due before the first interval elapses.
        assert_eq!(ring.record_if_due(99, make(1.0)).unwrap(), None);
        assert!(ring.is_empty());
        let id1 = ring.record_if_due(100, make(2.0)).unwrap().unwrap();
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.record_if_due(150, make(3.0)).unwrap(), None);
        // Decreasing token_pos is rejected.
        assert!(matches!(
            ring.record_if_due(50, make(4.0)),
            Err(GdnCheckpointError::NonMonotonicTokenPos { .. })
        ));
        let id2 = ring.force_snapshot(160, make(5.0)).unwrap();
        // Force snapshot at the same position is rejected.
        assert!(ring.force_snapshot(160, make(6.0)).is_err());
        // Ring capacity 2 evicts the oldest entry when id3 is recorded at due position 260.
        let id3 = ring.record_if_due(260, make(7.0)).unwrap().unwrap();
        assert_eq!(ring.len(), 2);
        assert!(ring.get(id1).is_none());
        assert!(ring.get(id2).is_some());
        assert!(ring.get(id3).is_some());
        assert_eq!(
            ring.total_bytes(),
            ring.get(id2).unwrap().state.byte_size() + ring.get(id3).unwrap().state.byte_size()
        );

        // latest_at_or_before picks the newest snapshot at or before the requested position.
        assert_eq!(ring.latest_at_or_before(100).map(|e| e.epoch_id), None);
        assert_eq!(ring.latest_at_or_before(200).map(|e| e.epoch_id), Some(id2));
        assert_eq!(ring.latest_at_or_before(260).map(|e| e.epoch_id), Some(id3));
        assert_eq!(
            ring.latest_at_or_before(10_000).map(|e| e.epoch_id),
            Some(id3)
        );

        // CoW fork shares the exact same Arc allocation (zero deep copy).
        let fork_a = ring.fork_branch(id2).unwrap();
        let fork_b = ring.fork_branch(id2).unwrap();
        assert!(Arc::ptr_eq(&fork_a, &fork_b));
        assert!(Arc::ptr_eq(&fork_a, &ring.get(id2).unwrap().state));
        let fork_c = Arc::clone(&fork_a);
        assert!(Arc::ptr_eq(&fork_a, &fork_c));
        assert!(Arc::strong_count(&ring.get(id2).unwrap().state) >= 4);
        assert!(ring.verify_integrity(id2).unwrap());
        assert!(ring.replay_from_checkpoint(id2).is_ok());
        assert!(matches!(
            ring.verify_integrity(9999),
            Err(GdnCheckpointError::EpochNotFound { .. })
        ));
        assert!(matches!(
            ring.fork_branch(9999),
            Err(GdnCheckpointError::EpochNotFound { .. })
        ));

        let default = GdnCheckpointRing::default();
        assert_eq!(default.snapshot_interval_tokens(), 4096);
        assert_eq!(default.max_snapshots(), 16);
    }

    #[test]
    fn gdn_checkpoint_corruption_is_detected_and_rejected() {
        let state = Arc::new(
            QuantizedGdnState::quantize_from_f32(
                &[1.0, -2.0, 0.5, 3.0, -0.25, 0.75, -1.5, 2.25],
                2,
                4,
                1,
                GdnStateFormat::Q8,
            )
            .unwrap(),
        );
        let mut ring = GdnCheckpointRing::new(64, 4).unwrap();
        let id = ring.force_snapshot(128, state).unwrap();
        assert!(ring.verify_integrity(id).unwrap());
        let before = ring.replay_from_checkpoint(id).unwrap();
        assert_eq!(before.len(), 8);

        // Corrupt one quantized payload byte in place (unique Arc before any fork).
        let entry = ring
            .entries
            .iter_mut()
            .find(|entry| entry.epoch_id == id)
            .unwrap();
        let mutable = Arc::get_mut(&mut entry.state).expect("unique Arc ownership");
        mutable.payload[0] ^= 0x5A;
        assert!(!ring.verify_integrity(id).unwrap());
        assert!(matches!(
            ring.replay_from_checkpoint(id),
            Err(GdnCheckpointError::IntegrityFailure { .. })
        ));
        assert!(matches!(
            replay_from_checkpoint(&ring, id),
            Err(GdnCheckpointError::IntegrityFailure { .. })
        ));
        assert!(matches!(
            ring.fork_branch(id),
            Err(GdnCheckpointError::IntegrityFailure { .. })
        ));

        // Corrupt a row-scale float and confirm metadata/scale corruption is also caught.
        let entry = ring
            .entries
            .iter_mut()
            .find(|entry| entry.epoch_id == id)
            .unwrap();
        let mutable = Arc::get_mut(&mut entry.state).expect("unique Arc ownership");
        mutable.scales[1] = f32::NAN;
        assert!(!ring.verify_integrity(id).unwrap());
        assert!(ring.replay_from_checkpoint(id).is_err());
    }

    // -----------------------------------------------------------------------
    // 64K synthetic passkey replay test
    // -----------------------------------------------------------------------

    const TEST_HEADS: usize = 4;
    const TEST_KEY_DIM: usize = 8;
    const TEST_VAL_DIM: usize = 8;
    const TEST_STEPS: usize = 65_536;
    const TEST_INTERVAL: u64 = 4096;
    const PASSKEY_STEP: u64 = 1024;
    const PASSKEY_TOKEN: usize = 3;
    const DECAY: f32 = 0.999_999;
    const PASSKEY_KEY_DIM: usize = TEST_KEY_DIM - 1;
    const LCG_MUL: u64 = 6_364_136_223_846_793_005;
    const LCG_INC: u64 = 1_442_695_040_888_963_407;

    fn next_unit(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(LCG_MUL).wrapping_add(LCG_INC);
        let unit = (*state >> 40) as f32 / ((1u32 << 24) - 1) as f32;
        unit * 2.0 - 1.0
    }

    fn test_step_key(step: u64) -> ([f32; TEST_KEY_DIM], f32) {
        let mut key = [0.0f32; TEST_KEY_DIM];
        if step == PASSKEY_STEP {
            key[PASSKEY_KEY_DIM] = 1.0;
            return (key, 1.0);
        }
        // Background keys live in the first dimensions, orthogonal to the passkey coordinate.
        let mut norm_sq = 0.0f32;
        let mut rng = splitmix64(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for slot in key.iter_mut().take(PASSKEY_KEY_DIM) {
            let raw = next_unit(&mut rng);
            *slot = raw;
            norm_sq += raw * raw;
        }
        if norm_sq > 0.0 {
            let inv = 1.0 / norm_sq.sqrt();
            for slot in key.iter_mut().take(PASSKEY_KEY_DIM) {
                *slot *= inv;
            }
        }
        (key, 0.25)
    }

    fn test_step_values(step: u64) -> [f32; TEST_HEADS * TEST_VAL_DIM] {
        let mut values = [0.0f32; TEST_HEADS * TEST_VAL_DIM];
        if step == PASSKEY_STEP {
            for head in 0..TEST_HEADS {
                for val_row in 0..TEST_VAL_DIM {
                    values[head * TEST_VAL_DIM + val_row] =
                        if val_row == PASSKEY_TOKEN { 1.0 } else { 0.1 };
                }
            }
            return values;
        }
        let (head_chunks, _) = values.as_mut_slice().as_chunks_mut::<TEST_VAL_DIM>();
        for (head, head_slice) in head_chunks.iter_mut().enumerate() {
            let mut rng = splitmix64(
                step.wrapping_mul(0xA24B_AED4_963E_E407)
                    .wrapping_add((head as u64 + 1).wrapping_mul(0x9FB2_1C65_1E98_DF25)),
            );
            for slot in head_slice.iter_mut() {
                *slot = 0.5 * next_unit(&mut rng);
            }
        }
        values
    }

    fn gdn_delta_step(state: &mut [f32], step: u64) {
        let (key, beta) = test_step_key(step);
        let values = test_step_values(step);
        let (head_chunks, _) = state.as_chunks_mut::<{ TEST_VAL_DIM * TEST_KEY_DIM }>();
        for (head, head_slice) in head_chunks.iter_mut().enumerate() {
            let value_slice = &values[head * TEST_VAL_DIM..(head + 1) * TEST_VAL_DIM];
            let (rows, _) = head_slice.as_chunks_mut::<TEST_KEY_DIM>();
            for (val_row, row) in rows.iter_mut().enumerate() {
                let mut pred = 0.0f32;
                for (rk, &kk) in row.iter().zip(key.iter()) {
                    pred += *rk * kk;
                }
                let delta = value_slice[val_row] - pred;
                let coeff = beta * delta;
                for (rk, &kk) in row.iter_mut().zip(key.iter()) {
                    *rk = DECAY * *rk + coeff * kk;
                }
            }
        }
    }

    fn final_query_key() -> [f32; TEST_KEY_DIM] {
        let mut q = [0.0f32; TEST_KEY_DIM];
        q[PASSKEY_KEY_DIM] = 1.0;
        for (i, slot) in q.iter_mut().take(PASSKEY_KEY_DIM).enumerate() {
            *slot = 0.05 * uniform_from(0x51A7_3C21u64.wrapping_add((i as u64 + 1) * 97));
        }
        q
    }

    fn final_logits(state: &[f32]) -> Vec<f32> {
        let q = final_query_key();
        let mut logits = Vec::with_capacity(TEST_HEADS * TEST_VAL_DIM);
        let (head_chunks, _) = state.as_chunks::<{ TEST_VAL_DIM * TEST_KEY_DIM }>();
        for head_slice in head_chunks {
            let (rows, _) = head_slice.as_slice().as_chunks::<TEST_KEY_DIM>();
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

    fn passkey_token_match(logits: &[f32]) -> bool {
        let mut best_idx = 0usize;
        let mut best = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best {
                best = v;
                best_idx = i;
            }
        }
        best_idx % TEST_VAL_DIM == PASSKEY_TOKEN
    }

    #[test]
    fn gdn_q8_64k_passkey_replay_cosine_ge_0999() {
        let state_len = TEST_HEADS * TEST_VAL_DIM * TEST_KEY_DIM;
        let mut baseline = vec![0.0f32; state_len];
        let mut q8_ring = GdnCheckpointRing::new(TEST_INTERVAL, 16).unwrap();
        let mut fp8_ring = GdnCheckpointRing::new(TEST_INTERVAL, 16).unwrap();
        let mut q8_epochs: Vec<(u64, u64)> = Vec::new();
        let mut fp8_epochs: Vec<(u64, u64)> = Vec::new();

        for step in 0..TEST_STEPS as u64 {
            gdn_delta_step(&mut baseline, step);
            let pos = step + 1;
            if pos % TEST_INTERVAL == 0 {
                let q8_state = QuantizedGdnState::quantize_from_f32(
                    &baseline,
                    TEST_HEADS,
                    TEST_KEY_DIM,
                    TEST_VAL_DIM,
                    GdnStateFormat::Q8,
                )
                .unwrap();
                let q8_id = q8_ring
                    .record_if_due(pos, Arc::new(q8_state))
                    .unwrap()
                    .expect("snapshot due at interval boundary");
                assert!(q8_ring.verify_integrity(q8_id).unwrap());
                q8_epochs.push((q8_id, pos));

                let fp8_state = QuantizedGdnState::quantize_from_f32(
                    &baseline,
                    TEST_HEADS,
                    TEST_KEY_DIM,
                    TEST_VAL_DIM,
                    GdnStateFormat::Fp8E4M3,
                )
                .unwrap();
                let fp8_id = fp8_ring
                    .record_if_due(pos, Arc::new(fp8_state))
                    .unwrap()
                    .expect("snapshot due at interval boundary");
                assert!(fp8_ring.verify_integrity(fp8_id).unwrap());
                fp8_epochs.push((fp8_id, pos));
            }
        }
        let baseline_logits = final_logits(&baseline);
        let baseline_match = passkey_token_match(&baseline_logits);
        assert!(baseline_match, "baseline passkey token not recovered");
        let expected_snapshots = (TEST_STEPS as u64 / TEST_INTERVAL) as usize;
        assert_eq!(expected_snapshots, 16);
        assert_eq!(q8_ring.len(), expected_snapshots);
        assert_eq!(fp8_ring.len(), expected_snapshots);
        assert_eq!(q8_epochs.len(), expected_snapshots);
        assert_eq!(fp8_epochs.len(), expected_snapshots);

        for (label, ring) in [("Q8", &q8_ring), ("Fp8E4M3", &fp8_ring)] {
            // Restore the latest snapshot at or before the tail chunk start (65536 - 4096).
            let replay_from_pos = TEST_STEPS as u64 - TEST_INTERVAL;
            let entry = ring
                .latest_at_or_before(replay_from_pos)
                .expect("checkpoint available at tail boundary");
            assert_eq!(entry.token_pos, replay_from_pos);
            let epoch_id = entry.epoch_id;
            assert!(ring.verify_integrity(epoch_id).unwrap());

            // Copy-on-write fork returns the identical Arc allocation (zero deep copy).
            let fork_a = ring.fork_branch(epoch_id).unwrap();
            let fork_b = ring.fork_branch(epoch_id).unwrap();
            assert!(Arc::ptr_eq(&fork_a, &fork_b));
            assert!(Arc::ptr_eq(&fork_a, &entry.state));

            // Verify SHA-256 and dequantize for FP32 tail replay from the frozen checkpoint.
            let restored = ring.replay_from_checkpoint(epoch_id).unwrap();
            assert_eq!(restored.len(), state_len);
            let mut replay = restored;
            for step in entry.token_pos..TEST_STEPS as u64 {
                gdn_delta_step(&mut replay, step);
            }
            let replay_logits = final_logits(&replay);
            let (cosine, max_diff) = cosine_f64(&baseline_logits, &replay_logits);
            let replay_match = passkey_token_match(&replay_logits);
            assert!(
                cosine >= 0.999,
                "{label} 64K passkey replay cosine {cosine} < 0.999"
            );
            assert!(replay_match, "{label} passkey token mismatch");
            println!(
                "{label}: cosine={cosine:.9}, max_abs_diff={max_diff:.6}, \
                 passkey_match={replay_match}, snapshots={}, ring_bytes={}",
                ring.len(),
                ring.total_bytes()
            );
        }
        println!(
            "64K replay summary: steps={TEST_STEPS}, snapshots={}, \
             passkey_token={PASSKEY_TOKEN}, baseline_match={baseline_match}",
            q8_ring.len()
        );
    }

    #[test]
    fn gdn_checkpoint_rejects_malformed_snapshot_lengths_without_panicking() {
        let mut bad =
            QuantizedGdnState::quantize_from_f32(&[1.0f32; 2 * 4 * 4], 2, 4, 4, GdnStateFormat::Q8)
                .unwrap();
        bad.payload.pop();
        let mut ring = GdnCheckpointRing::new(1, 4).unwrap();
        assert!(matches!(
            ring.force_snapshot(1, Arc::new(bad.clone())),
            Err(GdnCheckpointError::InvalidStateShape(_))
        ));
        bad.payload.push(0);
        bad.scales.push(f32::NAN);
        assert!(matches!(
            ring.force_snapshot(2, Arc::new(bad)),
            Err(GdnCheckpointError::InvalidStateShape(_))
        ));
    }
}
