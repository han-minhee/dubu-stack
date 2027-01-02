use super::basis::*;
use super::*;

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
