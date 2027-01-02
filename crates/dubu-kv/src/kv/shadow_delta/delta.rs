use super::*;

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

pub(super) fn quantize_residual_row(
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

pub(super) fn unpack_4bit(row: &[u8], i: usize) -> i8 {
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

pub(super) fn reconstruct_residual_token(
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
