use super::*;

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
