//! Radial Attention multi-band block-sparse mask generation for video diffusion transformers.
//!
//! Divides the `num_blocks x num_blocks` attention block grid into a dense local diagonal
//! band, optional frame-0 sink rows/columns, and geometrically spaced radial ring bands
//! (`d = 1, 2, 4, 8, ...` for the default `decay_factor = 2.0`). Each ring spans a larger
//! token neighborhood while selecting only a constant number of blocks per query, so the
//! active pair count grows as `O(n log n)` and density falls sharply with video length.
//!
//! The resulting mask is a compact bit-packed `Vec<u64>` with one bit per block pair
//! (`1 = active/attended`, `0 = skipped`). All dimension and index arithmetic is checked.

use anyhow::{Result, anyhow, ensure};
use serde::{Deserialize, Serialize};

/// Hard cap on the number of bits in a generated block mask (128 MiB bitmap).
pub const MAX_RADIAL_ATTN_BITMAP_BITS: usize = 1 << 30;

/// Configuration for a multi-band radial block-sparse attention mask.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RadialAttnConfig {
    /// Number of video latent frames.
    pub num_frames: usize,
    /// Tokens per frame.
    pub frame_tokens: usize,
    /// Tokens per attention block (default `64`).
    pub block_size: usize,
    /// Radius in blocks of the fully active local diagonal band.
    pub local_window_blocks: usize,
    /// Number of radial distance bands (capped internally at 64).
    pub num_bands: usize,
    /// Geometric radius growth factor across bands (default `2.0` -> dyadic `1, 2, 4, 8, ...`).
    pub decay_factor: f32,
    /// Always attend to blocks intersecting frame 0 (symmetric sink rows/columns).
    pub protect_first_frame: bool,
}

impl Default for RadialAttnConfig {
    fn default() -> Self {
        Self {
            num_frames: 1,
            frame_tokens: 1024,
            block_size: 64,
            local_window_blocks: 1,
            num_bands: 4,
            decay_factor: 2.0,
            protect_first_frame: true,
        }
    }
}

impl RadialAttnConfig {
    /// Create a configuration for `num_frames` frames with `frame_tokens` tokens each using
    /// `block_size = 64` and sensible radial defaults.
    pub fn new(num_frames: usize, frame_tokens: usize) -> Self {
        Self {
            num_frames,
            frame_tokens,
            ..Self::default()
        }
    }

    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }

    pub fn with_local_window_blocks(mut self, local_window_blocks: usize) -> Self {
        self.local_window_blocks = local_window_blocks;
        self
    }

    pub fn with_num_bands(mut self, num_bands: usize) -> Self {
        self.num_bands = num_bands;
        self
    }

    pub fn with_decay_factor(mut self, decay_factor: f32) -> Self {
        self.decay_factor = decay_factor;
        self
    }

    pub fn with_protect_first_frame(mut self, protect_first_frame: bool) -> Self {
        self.protect_first_frame = protect_first_frame;
        self
    }
}

#[derive(Debug, Clone, Copy)]
struct RadialAttnGeometry {
    total_tokens: usize,
    num_blocks: usize,
    frame0_blocks: usize,
}

fn compute_geometry(config: &RadialAttnConfig) -> Result<RadialAttnGeometry> {
    ensure!(config.num_frames > 0, "num_frames must be > 0");
    ensure!(config.frame_tokens > 0, "frame_tokens must be > 0");
    ensure!(config.block_size > 0, "block_size must be > 0");
    ensure!(
        config.decay_factor.is_finite() && config.decay_factor > 0.0,
        "decay_factor must be finite and > 0"
    );

    let total_tokens = config
        .num_frames
        .checked_mul(config.frame_tokens)
        .ok_or_else(|| anyhow!("radial attention total_tokens overflow"))?;
    ensure!(total_tokens > 0, "total_tokens must be > 0");

    let padded_tokens = total_tokens
        .checked_add(config.block_size - 1)
        .ok_or_else(|| anyhow!("radial attention num_blocks overflow"))?;
    let num_blocks = padded_tokens / config.block_size;
    ensure!(num_blocks > 0, "num_blocks must be > 0");

    let total_bits = num_blocks
        .checked_mul(num_blocks)
        .ok_or_else(|| anyhow!("radial attention bitmap bit count overflow"))?;
    ensure!(
        total_bits <= MAX_RADIAL_ATTN_BITMAP_BITS,
        "radial attention bitmap of {total_bits} bits exceeds cap {MAX_RADIAL_ATTN_BITMAP_BITS}"
    );
    let _word_count = total_bits
        .checked_add(63)
        .ok_or_else(|| anyhow!("radial attention bitmap word count overflow"))?
        / 64;

    let blocks_per_frame = config
        .frame_tokens
        .checked_add(config.block_size - 1)
        .ok_or_else(|| anyhow!("radial attention blocks_per_frame overflow"))?
        / config.block_size;
    let frame0_blocks = blocks_per_frame.min(num_blocks);

    Ok(RadialAttnGeometry {
        total_tokens,
        num_blocks,
        frame0_blocks,
    })
}

fn set_active_bit(
    bitmap: &mut [u64],
    num_blocks: usize,
    q_block: usize,
    k_block: usize,
) -> Result<()> {
    let row_base = q_block
        .checked_mul(num_blocks)
        .ok_or_else(|| anyhow!("radial attention row index overflow"))?;
    let bit_idx = row_base
        .checked_add(k_block)
        .ok_or_else(|| anyhow!("radial attention bit index overflow"))?;
    let word_idx = bit_idx >> 6;
    let Some(word) = bitmap.get_mut(word_idx) else {
        return Err(anyhow!(
            "radial attention bit index {bit_idx} out of bounds for {} words",
            bitmap.len()
        ));
    };
    *word |= 1u64 << (bit_idx & 63);
    Ok(())
}

fn compute_ring_distances(config: &RadialAttnConfig, num_blocks: usize) -> (usize, Vec<usize>) {
    let max_distance = num_blocks.saturating_sub(1);
    let local_limit = config.local_window_blocks.min(max_distance);
    let mut ring_distances = Vec::new();
    let max_bands = config.num_bands.min(64);
    for band in 0..max_bands {
        if max_distance == 0 {
            break;
        }
        let radius = if config.decay_factor == 2.0 {
            (1usize.checked_shl(band as u32).unwrap_or(max_distance)).min(max_distance)
        } else {
            let raw = (config.decay_factor as f64).powi(band as i32).round();
            if !raw.is_finite() || raw < 1.0 {
                break;
            }
            if raw >= max_distance as f64 {
                max_distance
            } else {
                raw as usize
            }
        };
        if radius > local_limit && !ring_distances.contains(&radius) {
            ring_distances.push(radius);
        }
        if radius >= max_distance {
            break;
        }
    }
    (local_limit, ring_distances)
}

/// Half-open contiguous range `[start, end)` of active KV blocks for one query block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RadialBlockSpan {
    pub start: usize,
    pub end: usize,
}

/// Exact block-skip plan for a radial attention configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadialBlockSchedule {
    pub num_frames: usize,
    pub frame_tokens: usize,
    pub block_size: usize,
    pub total_tokens: usize,
    pub num_blocks: usize,
    pub total_blocks: usize,
    pub active_blocks: usize,
    pub density: f64,
    pub theoretical_speedup: f64,
    pub frame0_blocks: usize,
    pub ring_distances: Vec<usize>,
    /// Per-query active KV block ranges in query-major order (`q_block -> ranges`).
    pub query_active_ranges: Vec<Vec<RadialBlockSpan>>,
}

impl RadialBlockSchedule {
    pub fn query_active_ranges(&self, q_block: usize) -> &[RadialBlockSpan] {
        self.query_active_ranges
            .get(q_block)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn active_kv_blocks(&self, q_block: usize) -> usize {
        self.query_active_ranges(q_block)
            .iter()
            .map(|span| span.end.saturating_sub(span.start))
            .sum()
    }

    /// Pack per-query active KV spans into flat CSR `u32` arrays `(offsets, starts, ends)`
    /// suitable for GPU upload.
    pub fn to_csr_spans(&self) -> Result<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let mut offsets = Vec::with_capacity(self.num_blocks + 1);
        let mut starts = Vec::new();
        let mut ends = Vec::new();
        offsets.push(0u32);
        for qb in 0..self.num_blocks {
            for span in self.query_active_ranges(qb) {
                let s = u32::try_from(span.start)
                    .map_err(|_| anyhow!("radial span start {} exceeds u32", span.start))?;
                let e = u32::try_from(span.end)
                    .map_err(|_| anyhow!("radial span end {} exceeds u32", span.end))?;
                starts.push(s);
                ends.push(e);
            }
            let off = u32::try_from(starts.len())
                .map_err(|_| anyhow!("radial CSR offset {} exceeds u32", starts.len()))?;
            offsets.push(off);
        }
        Ok((offsets, starts, ends))
    }
}

/// CPU reference for block-sparse radial bidirectional attention matching the GPU kernel.
///
/// Supports optional joint `[prefix, video]` sequences via `prefix_tokens`.
#[allow(clippy::too_many_arguments)]
pub fn radial_bidirectional_attention_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    m_q: usize,
    m_kv: usize,
    prefix_tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    schedule: &RadialBlockSchedule,
) -> Result<Vec<f32>> {
    ensure!(
        n_heads > 0 && n_kv_heads > 0 && n_heads.is_multiple_of(n_kv_heads),
        "n_heads ({n_heads}) must be a positive multiple of n_kv_heads ({n_kv_heads})"
    );
    ensure!(
        q.len() == m_q * n_heads * head_dim,
        "q len mismatch ({} != {})",
        q.len(),
        m_q * n_heads * head_dim
    );
    ensure!(
        k.len() == m_kv * n_kv_heads * head_dim && v.len() == k.len(),
        "k/v len mismatch"
    );
    let prefix = prefix_tokens.min(m_q).min(m_kv);
    let gqa = n_heads / n_kv_heads;
    let kv_row_stride = n_kv_heads * head_dim;
    let mut out = vec![0.0f32; m_q * n_heads * head_dim];
    let bs = schedule.block_size.max(1);
    let video_kv_len = m_kv.saturating_sub(prefix);

    for qi in 0..m_q {
        for h in 0..n_heads {
            let kvh = h / gqa;
            let q_base = (qi * n_heads + h) * head_dim;
            let q_row = &q[q_base..q_base + head_dim];
            let mut m_run = f32::NEG_INFINITY;
            let mut l_run = 0.0f32;
            let acc = &mut out[q_base..q_base + head_dim];

            let mut visit_kv = |kvi: usize| {
                let k_base = kvi * kv_row_stride + kvh * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q_row[d] * k[k_base + d];
                }
                let s = dot * scale;
                let m_new = m_run.max(s);
                let alpha = (m_run - m_new).exp();
                let p = (s - m_new).exp();
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + p * v[k_base + d];
                }
                l_run = l_run * alpha + p;
                m_run = m_new;
            };

            let dense_end = if qi < prefix { m_kv } else { prefix };
            for kvi in 0..dense_end {
                visit_kv(kvi);
            }
            if qi >= prefix {
                let qb = (qi - prefix) / bs;
                for span in schedule.query_active_ranges(qb) {
                    let start = span.start.saturating_mul(bs);
                    let end = span.end.saturating_mul(bs).min(video_kv_len);
                    for vk in start..end {
                        visit_kv(prefix + vk);
                    }
                }
            }
            if l_run > 0.0 {
                let inv = l_run.recip();
                for v_out in acc.iter_mut() {
                    *v_out *= inv;
                }
            }
        }
    }
    Ok(out)
}

/// Compact sparse block-list radial attention mask.
///
/// Frame-0 dense sink rows/columns are represented implicitly and only non-frame-0
/// query rows materialize their local + radial ring block list. This avoids an
/// `O(num_blocks^2)` bitmap allocation and popcount while remaining bit-exact with
/// [`RadialAttnMask`].
#[derive(Debug, Clone)]
pub struct RadialAttnSparseMask {
    config: RadialAttnConfig,
    total_tokens: usize,
    num_blocks: usize,
    frame0_blocks: usize,
    ring_distances: Vec<usize>,
    row_offsets: Vec<usize>,
    row_points: Vec<u32>,
    active_blocks: usize,
}

impl RadialAttnSparseMask {
    /// Build the compact sparse mask without allocating an `O(N^2)` dense bitmap.
    pub fn generate(config: &RadialAttnConfig) -> Result<Self> {
        let geometry = compute_geometry(config)?;
        let num_blocks = geometry.num_blocks;
        let (local_limit, ring_distances) = compute_ring_distances(config, num_blocks);
        let frame0_blocks = if config.protect_first_frame {
            geometry.frame0_blocks
        } else {
            0
        };
        let max_distance = num_blocks - 1;

        let mut row_offsets = Vec::with_capacity(num_blocks + 1);
        row_offsets.push(0);
        let mut row_points: Vec<u32> = Vec::new();
        let mut active_blocks = 0usize;
        let mut scratch: Vec<usize> = Vec::new();
        for q in 0..num_blocks {
            if frame0_blocks > 0 && q < frame0_blocks {
                // Frame-0 sink rows are dense implicitly.
                active_blocks = active_blocks
                    .checked_add(num_blocks)
                    .ok_or_else(|| anyhow!("radial attention active block count overflow"))?;
            } else {
                scratch.clear();
                let local_start = q.saturating_sub(local_limit).max(frame0_blocks);
                let local_end = q.saturating_add(local_limit).min(max_distance);
                if local_start <= local_end {
                    scratch.extend(local_start..=local_end);
                }
                for &distance in &ring_distances {
                    if let Some(k) = q.checked_sub(distance)
                        && k >= frame0_blocks
                    {
                        scratch.push(k);
                    }
                    if let Some(k) = q.checked_add(distance)
                        && k < num_blocks
                        && k >= frame0_blocks
                    {
                        scratch.push(k);
                    }
                }
                scratch.sort_unstable();
                scratch.dedup();
                let prefix_blocks = frame0_blocks.min(num_blocks);
                active_blocks = active_blocks
                    .checked_add(prefix_blocks)
                    .and_then(|v| v.checked_add(scratch.len()))
                    .ok_or_else(|| anyhow!("radial attention active block count overflow"))?;
                row_points.extend(scratch.iter().map(|&k| k as u32));
            }
            row_offsets.push(row_points.len());
        }

        Ok(Self {
            config: *config,
            total_tokens: geometry.total_tokens,
            num_blocks,
            frame0_blocks,
            ring_distances,
            row_offsets,
            row_points,
            active_blocks,
        })
    }

    pub fn config(&self) -> &RadialAttnConfig {
        &self.config
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn frame0_blocks(&self) -> usize {
        self.frame0_blocks
    }

    pub fn ring_distances(&self) -> &[usize] {
        &self.ring_distances
    }

    pub fn active_block_count(&self) -> usize {
        self.active_blocks
    }

    /// Whether block pair `(q_block, k_block)` is active. Out-of-range indices are inactive.
    pub fn is_active(&self, q_block: usize, k_block: usize) -> bool {
        if q_block >= self.num_blocks || k_block >= self.num_blocks {
            return false;
        }
        if self.frame0_blocks > 0 && (q_block < self.frame0_blocks || k_block < self.frame0_blocks)
        {
            return true;
        }
        let Some(start) = self.row_offsets.get(q_block).copied() else {
            return false;
        };
        let Some(end) = self.row_offsets.get(q_block + 1).copied() else {
            return false;
        };
        let Ok(key) = u32::try_from(k_block) else {
            return false;
        };
        self.row_points[start..end].binary_search(&key).is_ok()
    }

    /// Count active key blocks in query row `q_block`.
    pub fn row_active_blocks(&self, q_block: usize) -> usize {
        if q_block >= self.num_blocks {
            return 0;
        }
        if self.frame0_blocks > 0 && q_block < self.frame0_blocks {
            return self.num_blocks;
        }
        let Some(start) = self.row_offsets.get(q_block).copied() else {
            return 0;
        };
        let Some(end) = self.row_offsets.get(q_block + 1).copied() else {
            return 0;
        };
        self.frame0_blocks.min(self.num_blocks) + (end - start)
    }

    /// Materialize the active key block list for a single query row (query-major).
    pub fn row_active_blocks_list(&self, q_block: usize) -> Vec<usize> {
        if q_block >= self.num_blocks {
            return Vec::new();
        }
        if self.frame0_blocks > 0 && q_block < self.frame0_blocks {
            return (0..self.num_blocks).collect();
        }
        let start = self.row_offsets[q_block];
        let end = self.row_offsets[q_block + 1];
        let mut out = Vec::with_capacity(self.frame0_blocks + (end - start));
        out.extend(0..self.frame0_blocks.min(self.num_blocks));
        out.extend(self.row_points[start..end].iter().map(|&k| k as usize));
        out
    }

    /// Active contiguous KV block spans for a query row.
    pub fn row_active_ranges(&self, q_block: usize) -> Vec<RadialBlockSpan> {
        if q_block >= self.num_blocks {
            return Vec::new();
        }
        if self.frame0_blocks > 0 && q_block < self.frame0_blocks {
            return vec![RadialBlockSpan {
                start: 0,
                end: self.num_blocks,
            }];
        }
        let mut ranges = Vec::new();
        let prefix = self.frame0_blocks.min(self.num_blocks);
        if prefix > 0 {
            ranges.push(RadialBlockSpan {
                start: 0,
                end: prefix,
            });
        }
        let start = self.row_offsets[q_block];
        let end = self.row_offsets[q_block + 1];
        for &point in &self.row_points[start..end] {
            let k = point as usize;
            if let Some(last) = ranges.last_mut()
                && last.end == k
            {
                last.end = k + 1;
            } else {
                ranges.push(RadialBlockSpan {
                    start: k,
                    end: k + 1,
                });
            }
        }
        ranges
    }

    pub fn density(&self) -> f64 {
        let Some(pairs) = self.num_blocks.checked_mul(self.num_blocks) else {
            return 0.0;
        };
        if pairs == 0 {
            return 0.0;
        }
        self.active_blocks as f64 / pairs as f64
    }

    pub fn theoretical_speedup(&self) -> f64 {
        let density = self.density();
        if density > 0.0 { 1.0 / density } else { 0.0 }
    }

    /// Expand the compact sparse mask into the exact dense bit-packed mask.
    pub fn to_dense_mask(&self) -> Result<RadialAttnMask> {
        let total_bits = self
            .num_blocks
            .checked_mul(self.num_blocks)
            .ok_or_else(|| anyhow!("radial attention bitmap bit count overflow"))?;
        ensure!(
            total_bits <= MAX_RADIAL_ATTN_BITMAP_BITS,
            "radial attention bitmap of {total_bits} bits exceeds cap {MAX_RADIAL_ATTN_BITMAP_BITS}"
        );
        let word_count = total_bits
            .checked_add(63)
            .ok_or_else(|| anyhow!("radial attention bitmap word count overflow"))?
            / 64;
        let mut bitmap = vec![0u64; word_count];
        for q in 0..self.num_blocks {
            if self.frame0_blocks > 0 && q < self.frame0_blocks {
                for k in 0..self.num_blocks {
                    set_active_bit(&mut bitmap, self.num_blocks, q, k)?;
                }
            } else {
                for k in 0..self.frame0_blocks.min(self.num_blocks) {
                    set_active_bit(&mut bitmap, self.num_blocks, q, k)?;
                }
                let start = self.row_offsets[q];
                let end = self.row_offsets[q + 1];
                for &point in &self.row_points[start..end] {
                    set_active_bit(&mut bitmap, self.num_blocks, q, point as usize)?;
                }
            }
        }
        Ok(RadialAttnMask {
            config: self.config,
            total_tokens: self.total_tokens,
            num_blocks: self.num_blocks,
            frame0_blocks: self.frame0_blocks,
            ring_distances: self.ring_distances.clone(),
            bitmap,
            active_blocks: self.active_blocks,
        })
    }
}

/// Plan exact radial block-skip metrics and per-query active KV block ranges.
pub fn plan_radial_block_schedule(config: &RadialAttnConfig) -> Result<RadialBlockSchedule> {
    let sparse = RadialAttnSparseMask::generate(config)?;
    let num_blocks = sparse.num_blocks();
    let total_blocks = num_blocks
        .checked_mul(num_blocks)
        .ok_or_else(|| anyhow!("radial attention total block count overflow"))?;
    let query_active_ranges = (0..num_blocks)
        .map(|q| sparse.row_active_ranges(q))
        .collect();
    Ok(RadialBlockSchedule {
        num_frames: config.num_frames,
        frame_tokens: config.frame_tokens,
        block_size: config.block_size,
        total_tokens: sparse.total_tokens(),
        num_blocks,
        total_blocks,
        active_blocks: sparse.active_block_count(),
        density: sparse.density(),
        theoretical_speedup: sparse.theoretical_speedup(),
        frame0_blocks: sparse.frame0_blocks(),
        ring_distances: sparse.ring_distances().to_vec(),
        query_active_ranges,
    })
}

/// Generated bit-packed radial attention mask with query-major rows.
#[derive(Debug, Clone)]
pub struct RadialAttnMask {
    config: RadialAttnConfig,
    total_tokens: usize,
    num_blocks: usize,
    frame0_blocks: usize,
    ring_distances: Vec<usize>,
    bitmap: Vec<u64>,
    active_blocks: usize,
}

impl RadialAttnMask {
    /// Generate a block-sparse radial attention mask from `config`.
    pub fn generate(config: &RadialAttnConfig) -> Result<Self> {
        RadialAttnSparseMask::generate(config)?.to_dense_mask()
    }

    /// Generate the compact sparse block-list representation directly, avoiding the
    /// `O(num_blocks^2)` bitmap allocation.
    pub fn generate_sparse(config: &RadialAttnConfig) -> Result<RadialAttnSparseMask> {
        RadialAttnSparseMask::generate(config)
    }

    /// Alias for [`RadialAttnMask::generate`].
    pub fn new(config: &RadialAttnConfig) -> Result<Self> {
        Self::generate(config)
    }

    pub fn config(&self) -> &RadialAttnConfig {
        &self.config
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn frame0_blocks(&self) -> usize {
        self.frame0_blocks
    }

    pub fn ring_distances(&self) -> &[usize] {
        &self.ring_distances
    }

    /// Raw bit-packed mask rows (`1` bit per `(q_block, k_block)` pair, query-major).
    pub fn bitmap(&self) -> &[u64] {
        &self.bitmap
    }

    pub fn active_block_count(&self) -> usize {
        self.active_blocks
    }

    /// Whether block pair `(q_block, k_block)` is active. Out-of-range indices are inactive.
    pub fn is_active(&self, q_block: usize, k_block: usize) -> bool {
        if q_block >= self.num_blocks || k_block >= self.num_blocks {
            return false;
        }
        let Some(row_base) = q_block.checked_mul(self.num_blocks) else {
            return false;
        };
        let Some(bit_idx) = row_base.checked_add(k_block) else {
            return false;
        };
        let word_idx = bit_idx >> 6;
        let Some(&word) = self.bitmap.get(word_idx) else {
            return false;
        };
        ((word >> (bit_idx & 63)) & 1) != 0
    }

    /// Count active key blocks in query row `q_block`.
    pub fn row_active_blocks(&self, q_block: usize) -> usize {
        if q_block >= self.num_blocks {
            return 0;
        }
        let Some(row_base) = q_block.checked_mul(self.num_blocks) else {
            return 0;
        };
        let Some(row_end) = row_base.checked_add(self.num_blocks) else {
            return 0;
        };
        let start_word = row_base >> 6;
        let end_word = (row_end - 1) >> 6;
        let mut count = 0usize;
        for (offset, &raw_word) in self.bitmap[start_word..=end_word].iter().enumerate() {
            let word_idx = start_word + offset;
            let word_start = word_idx.saturating_mul(64);
            let mut word = raw_word;
            if row_base > word_start {
                let shift = row_base - word_start;
                word &= u64::MAX << shift;
            }
            let word_end = word_start.saturating_add(64);
            if row_end < word_end {
                let keep = row_end - word_start;
                if keep == 0 {
                    word = 0;
                } else if keep < 64 {
                    word &= (1u64 << keep) - 1;
                }
            }
            count += word.count_ones() as usize;
        }
        count
    }

    /// Fraction of block pairs that remain active (`active_blocks / num_blocks^2`).
    pub fn density(&self) -> f64 {
        let Some(pairs) = self.num_blocks.checked_mul(self.num_blocks) else {
            return 0.0;
        };
        if pairs == 0 {
            return 0.0;
        }
        self.active_blocks as f64 / pairs as f64
    }

    /// Theoretical dense/linear-attention speedup `1 / density`.
    pub fn theoretical_speedup(&self) -> f64 {
        let density = self.density();
        if density > 0.0 { 1.0 / density } else { 0.0 }
    }

    /// This generator always constructs a symmetric mask (`is_active(q, k) == is_active(k, q)`).
    pub fn is_symmetric(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn total_popcount(mask: &RadialAttnMask) -> usize {
        mask.bitmap()
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    #[test]
    fn diagonal_and_local_blocks_are_fully_active() {
        let cfg = RadialAttnConfig::new(4, 256)
            .with_block_size(64)
            .with_local_window_blocks(2)
            .with_num_bands(3)
            .with_protect_first_frame(false);
        let mask = RadialAttnMask::generate(&cfg).unwrap();
        assert_eq!(mask.num_blocks(), 16);
        assert_eq!(mask.total_tokens(), 1024);
        for q in 0..mask.num_blocks() {
            for k in 0..mask.num_blocks() {
                let distance = q.abs_diff(k);
                if distance <= 2 {
                    assert!(
                        mask.is_active(q, k),
                        "local pair ({q}, {k}) distance={distance} must be active"
                    );
                }
            }
            assert!(
                mask.is_active(q, q),
                "diagonal block ({q}, {q}) must be active"
            );
        }
        // Far corners beyond the radial ring set must be skipped.
        assert!(!mask.is_active(0, 15));
        assert!(!mask.is_active(15, 0));
    }

    #[test]
    fn frame_zero_sink_is_preserved_symmetrically() {
        let cfg = RadialAttnConfig::new(8, 256)
            .with_block_size(64)
            .with_local_window_blocks(1)
            .with_num_bands(2)
            .with_protect_first_frame(true);
        let mask = RadialAttnMask::generate(&cfg).unwrap();
        assert_eq!(mask.num_blocks(), 32);
        let frame0 = mask.frame0_blocks();
        assert_eq!(frame0, 4);
        for q in 0..mask.num_blocks() {
            for k in 0..frame0 {
                assert!(
                    mask.is_active(q, k),
                    "query {q} must attend to frame-0 block {k}"
                );
                assert!(
                    mask.is_active(k, q),
                    "frame-0 block {k} must keep symmetry with {q}"
                );
            }
        }
        // Frame-0 rows are dense sink rows; non-frame-0 rows remain sparse.
        assert_eq!(mask.row_active_blocks(0), mask.num_blocks());
        assert!(mask.row_active_blocks(mask.num_blocks() - 1) < mask.num_blocks());
    }

    #[test]
    fn density_scales_sub_quadratically_from_4_to_16_to_64_frames() {
        let make = |frames: usize| {
            RadialAttnConfig::new(frames, 256)
                .with_block_size(64)
                .with_local_window_blocks(1)
                .with_num_bands(4)
                .with_decay_factor(2.0)
                .with_protect_first_frame(true)
        };
        let d4 = RadialAttnMask::generate(&make(4)).unwrap();
        let d16 = RadialAttnMask::generate(&make(16)).unwrap();
        let d64 = RadialAttnMask::generate(&make(64)).unwrap();
        let (a, b, c) = (d4.density(), d16.density(), d64.density());
        assert!(
            c < b && b < a,
            "density must shrink with frames: 4={a:.4}, 16={b:.4}, 64={c:.4}"
        );
        assert!(
            a > 4.0 * c,
            "expected sharp sub-quadratic density drop: 4={a:.4}, 64={c:.4}"
        );
        assert_eq!(d4.ring_distances(), &[2, 4, 8]);
        assert!(d64.theoretical_speedup() > 10.0);
    }

    #[test]
    fn dyadic_ring_distances_are_bounded_by_max_distance() {
        let cfg = RadialAttnConfig::new(6, 64)
            .with_block_size(64)
            .with_local_window_blocks(1)
            .with_num_bands(4)
            .with_protect_first_frame(false);
        let mask = RadialAttnMask::generate(&cfg).unwrap();
        assert_eq!(mask.num_blocks(), 6);
        let max_distance = mask.num_blocks() - 1;
        assert_eq!(max_distance, 5);
        assert!(
            mask.ring_distances().iter().all(|&d| d <= max_distance),
            "ring distances {:?} exceed max_distance {max_distance}",
            mask.ring_distances()
        );
        assert_eq!(mask.ring_distances(), &[2, 4, 5]);
    }

    #[test]
    fn bitmap_is_exact_symmetric_and_handles_unaligned_total_tokens() {
        let cfg = RadialAttnConfig::new(3, 70)
            .with_block_size(64)
            .with_local_window_blocks(1)
            .with_num_bands(3)
            .with_protect_first_frame(true);
        let mask = RadialAttnMask::generate(&cfg).unwrap();
        // 3 * 70 = 210 tokens -> 4 blocks, exercising partial final block.
        assert_eq!(mask.total_tokens(), 210);
        assert_eq!(mask.num_blocks(), 4);
        assert_eq!(mask.bitmap().len(), 1);
        assert_eq!(mask.bitmap().len(), mask.num_blocks().pow(2).div_ceil(64));
        // Padding bits past num_blocks^2 must stay zero.
        let total_bits = mask.num_blocks() * mask.num_blocks();
        let used_mask = if total_bits.is_multiple_of(64) {
            u64::MAX
        } else {
            (1u64 << (total_bits % 64)) - 1
        };
        assert_eq!(mask.bitmap()[0] & !used_mask, 0);

        let mut manual = 0usize;
        for q in 0..mask.num_blocks() {
            let mut row_count = 0usize;
            for k in 0..mask.num_blocks() {
                let active = mask.is_active(q, k);
                assert_eq!(active, mask.is_active(k, q), "asymmetry at ({q}, {k})");
                let bit_idx = q * mask.num_blocks() + k;
                let raw_bit = ((mask.bitmap()[bit_idx / 64] >> (bit_idx % 64)) & 1) != 0;
                assert_eq!(active, raw_bit, "bitmap mismatch at ({q}, {k})");
                if active {
                    manual += 1;
                    row_count += 1;
                }
                if q == k {
                    assert!(active, "diagonal block ({q}, {q}) must be active");
                }
            }
            assert_eq!(mask.row_active_blocks(q), row_count);
        }
        assert_eq!(mask.active_block_count(), manual);
        assert_eq!(mask.active_block_count(), total_popcount(&mask));
        assert!(mask.is_symmetric());
        assert!(!mask.is_active(0, 4));
        assert!(!mask.is_active(4, 0));
        assert_eq!(mask.row_active_blocks(99), 0);
    }

    #[test]
    fn sparse_mask_matches_dense_reference_exactly_and_ranges_are_exact() {
        let configs = [
            RadialAttnConfig::new(4, 256)
                .with_block_size(64)
                .with_local_window_blocks(1)
                .with_num_bands(4)
                .with_protect_first_frame(true),
            RadialAttnConfig::new(3, 70)
                .with_block_size(64)
                .with_local_window_blocks(2)
                .with_num_bands(3)
                .with_decay_factor(1.6)
                .with_protect_first_frame(false),
            RadialAttnConfig::new(1, 1).with_block_size(64),
        ];
        for cfg in configs {
            let dense = RadialAttnMask::generate(&cfg).unwrap();
            let sparse = RadialAttnSparseMask::generate(&cfg).unwrap();
            assert_eq!(sparse.total_tokens(), dense.total_tokens());
            assert_eq!(sparse.num_blocks(), dense.num_blocks());
            assert_eq!(sparse.frame0_blocks(), dense.frame0_blocks());
            assert_eq!(sparse.ring_distances(), dense.ring_distances());
            assert_eq!(sparse.active_block_count(), dense.active_block_count());
            assert_eq!(sparse.density(), dense.density());
            for q in 0..dense.num_blocks() {
                let ranges = sparse.row_active_ranges(q);
                let list = sparse.row_active_blocks_list(q);
                let mut from_ranges = Vec::new();
                for span in &ranges {
                    assert!(span.start < span.end);
                    from_ranges.extend(span.start..span.end);
                }
                assert_eq!(from_ranges, list, "range/list mismatch on row {q}");
                assert_eq!(list.len(), sparse.row_active_blocks(q));
                for k in 0..dense.num_blocks() {
                    let active = dense.is_active(q, k);
                    assert_eq!(sparse.is_active(q, k), active, "sparse mismatch ({q},{k})");
                    assert_eq!(list.contains(&k), active, "list mismatch ({q},{k})");
                }
            }
        }
    }

    #[test]
    fn schedule_plan_reports_exact_blocks_density_speedup_and_query_ranges() {
        let cfg = RadialAttnConfig::new(16, 256)
            .with_block_size(64)
            .with_local_window_blocks(1)
            .with_num_bands(4)
            .with_protect_first_frame(true);
        let dense = RadialAttnMask::generate(&cfg).unwrap();
        let plan = plan_radial_block_schedule(&cfg).unwrap();
        assert_eq!(plan.num_blocks, dense.num_blocks());
        assert_eq!(plan.total_blocks, dense.num_blocks() * dense.num_blocks());
        assert_eq!(plan.active_blocks, dense.active_block_count());
        assert_eq!(plan.density, dense.density());
        assert_eq!(plan.theoretical_speedup, dense.theoretical_speedup());
        assert_eq!(plan.query_active_ranges.len(), plan.num_blocks);
        let mut summed = 0usize;
        for q in 0..plan.num_blocks {
            let row_active = plan.active_kv_blocks(q);
            assert_eq!(row_active, dense.row_active_blocks(q));
            summed += row_active;
            let mut reconstructed = Vec::new();
            for span in plan.query_active_ranges(q) {
                reconstructed.extend(span.start..span.end);
            }
            reconstructed.sort_unstable();
            reconstructed.dedup();
            let mut expected = Vec::new();
            for k in 0..plan.num_blocks {
                if dense.is_active(q, k) {
                    expected.push(k);
                }
            }
            assert_eq!(reconstructed, expected, "range set mismatch on query {q}");
        }
        assert_eq!(summed, plan.active_blocks);
        assert!(
            (plan.theoretical_speedup - 1.0 / plan.density).abs() < 1e-9,
            "speedup must equal 1/density"
        );
    }

    #[test]
    fn large_grid_sparse_construction_stays_compact_and_exact() {
        let cfg = RadialAttnConfig::new(64, 1024)
            .with_block_size(64)
            .with_local_window_blocks(1)
            .with_num_bands(4)
            .with_protect_first_frame(true);
        let sparse = RadialAttnMask::generate_sparse(&cfg).unwrap();
        assert_eq!(sparse.num_blocks(), 1024);
        assert_eq!(sparse.frame0_blocks(), 16);
        let total_pairs = sparse.num_blocks() * sparse.num_blocks();
        assert!(
            sparse.active_block_count() < total_pairs / 4,
            "sparse mask must skip most blocks"
        );
        let plan = plan_radial_block_schedule(&cfg).unwrap();
        assert_eq!(plan.active_blocks, sparse.active_block_count());
        assert!(plan.theoretical_speedup > 4.0);
        assert!(sparse.is_active(899, 900));
        assert!(!sparse.is_active(899, 500));
        assert!(sparse.is_active(999, 0));
    }

    #[test]
    fn rejects_zero_dimensions_overflow_and_oversized_bitmaps() {
        assert!(RadialAttnMask::generate(&RadialAttnConfig::new(0, 64)).is_err());
        assert!(RadialAttnMask::generate(&RadialAttnConfig::new(4, 0)).is_err());
        assert!(
            RadialAttnMask::generate(&RadialAttnConfig::new(4, 64).with_block_size(0)).is_err()
        );
        assert!(
            RadialAttnMask::generate(&RadialAttnConfig::new(1, 64).with_decay_factor(f32::NAN))
                .is_err()
        );
        assert!(
            RadialAttnMask::generate(&RadialAttnConfig::new(usize::MAX, 1)).is_err(),
            "dimension multiplication overflow must be rejected"
        );
        assert!(
            RadialAttnMask::generate(&RadialAttnConfig::new(40_000, 1).with_block_size(1)).is_err(),
            "absurd bitmap must exceed the sanity cap"
        );
        // boundary: num_blocks=1 still valid
        let single =
            RadialAttnMask::generate(&RadialAttnConfig::new(1, 1).with_block_size(64)).unwrap();
        assert_eq!(single.num_blocks(), 1);
        assert!(single.is_active(0, 0));
        assert_eq!(single.density(), 1.0);
        assert_eq!(single.theoretical_speedup(), 1.0);
    }

    #[test]
    fn csr_spans_and_radial_cpu_attention_match_dense_and_skip_inactive() {
        let cfg = RadialAttnConfig::new(4, 16)
            .with_block_size(16)
            .with_local_window_blocks(4)
            .with_protect_first_frame(true);
        let sched = plan_radial_block_schedule(&cfg).unwrap();
        let (offsets, starts, ends) = sched.to_csr_spans().unwrap();
        assert_eq!(offsets.len(), sched.num_blocks + 1);
        assert_eq!(starts.len(), ends.len());
        assert_eq!(*offsets.last().unwrap() as usize, starts.len());

        // Full-density radial attention matches naive dense attention with prefix tokens.
        let prefix = 4usize;
        let seq = prefix + sched.total_tokens;
        let n_heads = 2usize;
        let n_kv = 2usize;
        let hd = 8usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..seq * n_heads * hd)
            .map(|i| ((i as f32) * 0.17).sin() * 0.3)
            .collect();
        let k: Vec<f32> = (0..seq * n_kv * hd)
            .map(|i| ((i as f32) * 0.23).cos() * 0.3)
            .collect();
        let v: Vec<f32> = (0..seq * n_kv * hd)
            .map(|i| ((i as f32) * 0.31).sin() * 0.5)
            .collect();

        let rad_out = radial_bidirectional_attention_cpu(
            &q, &k, &v, seq, seq, prefix, n_heads, n_kv, hd, scale, &sched,
        )
        .unwrap();
        let dense_out =
            crate::models::diffusion::ops::single_stream_attention(&q, &k, &v, seq, n_heads, hd)
                .unwrap();
        let max_diff = rad_out
            .iter()
            .zip(dense_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "full-density radial vs dense diff={max_diff}"
        );
    }
}
