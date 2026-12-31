use super::*;

/// Magic header for RAM-safe block-32 rotated Hessian archives (`block32_hessians.dubu-b32`).
pub const BLOCK32_HESSIAN_MAGIC: &[u8; 8] = b"DUBUHB32";

/// Number of upper-triangular entries in a symmetric `32 x 32` matrix (`32 * 33 / 2`).
pub const BLOCK32_UPPER_ELEMS: usize = 528;

/// Conditioned block-diagonal `32 x 32` FWHT-rotated input Hessian for a linear projection.
///
/// Stores `cols / 32` independent symmetric `32 x 32` upper-triangular blocks in `f32`
/// (`528` floats = `2112` bytes per block): only `355 KiB` for `cols = 5376` and `1.42 MiB` for
/// `cols = 21504`, vs `1.8–3.7 GiB` for a dense `cols x cols` matrix.
#[derive(Debug, Clone)]
pub struct Block32RotatedHessian {
    pub cols: usize,
    pub token_count: f32,
    /// Packed upper-triangular `32 x 32` symmetric blocks (`(cols / 32) * 528` entries).
    pub upper_blocks: Vec<f32>,
}

impl Block32RotatedHessian {
    pub fn n_blocks(&self) -> usize {
        self.cols / 32
    }

    pub fn byte_len(&self) -> usize {
        self.upper_blocks.len() * std::mem::size_of::<f32>()
    }

    /// Expand block `b` into a dense row-major `32 x 32` symmetric matrix.
    pub fn expand_block_f32(&self, b: usize) -> [f32; 1024] {
        let mut out = [0.0f32; 1024];
        let src = &self.upper_blocks[b * BLOCK32_UPPER_ELEMS..(b + 1) * BLOCK32_UPPER_ELEMS];
        let mut idx = 0usize;
        for i in 0..32 {
            for j in i..32 {
                let v = src[idx];
                out[i * 32 + j] = v;
                out[j * 32 + i] = v;
                idx += 1;
            }
        }
        out
    }

    /// Slice a column-sharded sub-range `[col_start .. col_start + shard_cols]` (both multiples of 32).
    pub fn slice_col_blocks(&self, col_start: usize, shard_cols: usize) -> Option<Self> {
        if !col_start.is_multiple_of(32)
            || !shard_cols.is_multiple_of(32)
            || col_start + shard_cols > self.cols
        {
            return None;
        }
        let b0 = col_start / 32;
        let nb = shard_cols / 32;
        let off = b0 * BLOCK32_UPPER_ELEMS;
        let len = nb * BLOCK32_UPPER_ELEMS;
        Some(Self {
            cols: shard_cols,
            token_count: self.token_count,
            upper_blocks: self.upper_blocks[off..off + len].to_vec(),
        })
    }
}

/// On-disk & in-memory archive of conditioned [`Block32RotatedHessian`] entries (`DUBUHB32`).
#[derive(Debug, Clone, Default)]
pub struct Block32HessianArchive {
    entries: BTreeMap<String, Block32RotatedHessian>,
}

impl Block32HessianArchive {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn insert(&mut self, name: String, hessian: Block32RotatedHessian) -> Result<()> {
        if hessian.cols == 0
            || !hessian.cols.is_multiple_of(32)
            || hessian.upper_blocks.len() != (hessian.cols / 32) * BLOCK32_UPPER_ELEMS
        {
            bail!(
                "invalid Block32RotatedHessian shape for {name}: cols={}, upper_len={}",
                hessian.cols,
                hessian.upper_blocks.len()
            );
        }
        self.entries.insert(name, hessian);
        Ok(())
    }

    /// Resolve a block-32 rotated Hessian for tensor `name` with input dimension `cols`.
    ///
    /// Checks exact name (`name` / base without `.weight`), then shared pre-projection norm keys
    /// (`blk.{l}.attn_in` for `attn_q/k/v/qkv`, `blk.{l}.ffn_in` for `ffn_gate/up`).
    pub fn get_for_tensor(&self, name: &str, cols: usize) -> Option<&Block32RotatedHessian> {
        let base = normalize_base_name(name);
        if let Some(h) = self
            .entries
            .get(name)
            .or_else(|| self.entries.get(&base))
            .filter(|h| h.cols == cols)
        {
            return Some(h);
        }
        let layer_idx = parse_layer_idx(&base)?;
        let shared_key = if base.ends_with(".attn_q")
            || base.ends_with(".attn_k")
            || base.ends_with(".attn_v")
            || base.ends_with(".attn_qkv")
        {
            format!("blk.{layer_idx}.attn_in")
        } else if base.ends_with(".ffn_gate")
            || base.ends_with(".ffn_up")
            || base.ends_with(".ffn_gate_exps")
            || base.ends_with(".ffn_up_exps")
            || base.ends_with(".ffn_gate_up_exps")
        {
            format!("blk.{layer_idx}.ffn_in")
        } else {
            return None;
        };
        self.entries.get(&shared_key).filter(|h| h.cols == cols)
    }

    pub fn write_to(&self, path: &Path) -> Result<()> {
        let mut f = std::fs::File::create(path).with_context(|| {
            format!(
                "failed to create block-32 Hessian archive {}",
                path.display()
            )
        })?;
        f.write_all(BLOCK32_HESSIAN_MAGIC)?;
        f.write_all(&1u32.to_le_bytes())?;
        f.write_all(&(self.entries.len() as u32).to_le_bytes())?;
        for (name, h) in &self.entries {
            let nb = name.as_bytes();
            f.write_all(&(nb.len() as u32).to_le_bytes())?;
            f.write_all(nb)?;
            f.write_all(&(h.cols as u32).to_le_bytes())?;
            f.write_all(&h.token_count.to_le_bytes())?;
            f.write_all(bytemuck::cast_slice(&h.upper_blocks))?;
        }
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut f = std::fs::File::open(path).with_context(|| {
            format!("failed to open block-32 Hessian archive {}", path.display())
        })?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != BLOCK32_HESSIAN_MAGIC {
            bail!("invalid block-32 Hessian magic in {}", path.display());
        }
        let mut u32_buf = [0u8; 4];
        f.read_exact(&mut u32_buf)?;
        let version = u32::from_le_bytes(u32_buf);
        if version != 1 {
            bail!(
                "unsupported block-32 Hessian archive version {version} in {}",
                path.display()
            );
        }
        f.read_exact(&mut u32_buf)?;
        let count = u32::from_le_bytes(u32_buf) as usize;
        let mut entries = BTreeMap::new();
        for _ in 0..count {
            f.read_exact(&mut u32_buf)?;
            let name_len = u32::from_le_bytes(u32_buf) as usize;
            let mut name_bytes = vec![0u8; name_len];
            f.read_exact(&mut name_bytes)?;
            let name = String::from_utf8(name_bytes)
                .context("invalid UTF-8 tensor name in block-32 Hessian archive")?;
            f.read_exact(&mut u32_buf)?;
            let cols = u32::from_le_bytes(u32_buf) as usize;
            if cols == 0 || !cols.is_multiple_of(32) {
                bail!("invalid cols {cols} for {name} in {}", path.display());
            }
            f.read_exact(&mut u32_buf)?;
            let token_count = f32::from_le_bytes(u32_buf);
            let n_floats = (cols / 32) * BLOCK32_UPPER_ELEMS;
            let mut raw = vec![0u8; n_floats * 4];
            f.read_exact(&mut raw)?;
            let upper_blocks: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            entries.insert(
                name,
                Block32RotatedHessian {
                    cols,
                    token_count,
                    upper_blocks,
                },
            );
        }
        Ok(Self { entries })
    }

    /// Return true if `path` starts with [`BLOCK32_HESSIAN_MAGIC`].
    pub fn has_magic(path: &Path) -> bool {
        let Ok(mut f) = std::fs::File::open(path) else {
            return false;
        };
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic).is_ok() && &magic == BLOCK32_HESSIAN_MAGIC
    }
}

/// Online `f64` accumulator for block-diagonal `32 x 32` FWHT-rotated covariances.
#[derive(Debug, Clone)]
pub(crate) struct Block32HessianAccum {
    pub(super) cols: usize,
    pub(super) token_count: f64,
    pub(super) upper_sum: Vec<f64>,
}

impl Block32HessianAccum {
    pub(crate) fn new(cols: usize) -> Self {
        let n_blocks = cols / 32;
        Self {
            cols,
            token_count: 0.0,
            upper_sum: vec![0.0f64; n_blocks * BLOCK32_UPPER_ELEMS],
        }
    }

    /// Rotate `x` per 32-element block via `FWHT_32` and accumulate `z_b * z_b^T`.
    pub(crate) fn accumulate_vector_spatial(&mut self, x: &[f32]) {
        if x.len() != self.cols || !self.cols.is_multiple_of(32) {
            return;
        }
        let n_blocks = self.cols / 32;
        let mut z = [0.0f32; 32];
        for b in 0..n_blocks {
            let src = &x[b * 32..(b + 1) * 32];
            for k in 0..32 {
                let v = src[k];
                z[k] = if v.is_finite() { v } else { 0.0 };
            }
            fwht_block32_inplace(&mut z);
            let dst = &mut self.upper_sum[b * BLOCK32_UPPER_ELEMS..(b + 1) * BLOCK32_UPPER_ELEMS];
            let mut idx = 0usize;
            for i in 0..32 {
                let zi = z[i] as f64;
                for &zj in &z[i..32] {
                    dst[idx] += zi * (zj as f64);
                    idx += 1;
                }
            }
        }
        self.token_count += 1.0;
    }

    /// Normalize, adaptively shrink toward identity for low sample counts, clamp diagonal
    /// ratios via PSD-preserving congruence to `[0.1, 32.0]`, and apply a small ridge `+0.02 I`.
    pub(crate) fn finalize_conditioned(&self) -> Block32RotatedHessian {
        let n_blocks = self.cols / 32;
        let mut upper_blocks = vec![0.0f32; n_blocks * BLOCK32_UPPER_ELEMS];
        let n_tok = self.token_count.max(1.0);
        // Smoothly shrink toward I_32 when sample count is small relative to block size 32,
        // preserving sharp off-diagonal covariance once multi-token counts reach ~128-192+.
        let shrink = (12.0 / (n_tok + 12.0)).clamp(0.03, 0.92);

        for b in 0..n_blocks {
            let src = &self.upper_sum[b * BLOCK32_UPPER_ELEMS..(b + 1) * BLOCK32_UPPER_ELEMS];
            let dst = &mut upper_blocks[b * BLOCK32_UPPER_ELEMS..(b + 1) * BLOCK32_UPPER_ELEMS];

            let mut mat = [0.0f64; 1024];
            let mut idx = 0usize;
            let mut trace = 0.0f64;
            for i in 0..32 {
                for j in i..32 {
                    let v = src[idx] / n_tok;
                    let vf = if v.is_finite() { v } else { 0.0 };
                    mat[i * 32 + j] = vf;
                    mat[j * 32 + i] = vf;
                    if i == j {
                        trace += vf.max(0.0);
                    }
                    idx += 1;
                }
            }

            let mean_diag = trace / 32.0;
            if !mean_diag.is_finite() || mean_diag <= 1e-12 {
                // Degenerate zero block -> isotropic identity.
                let mut w = 0usize;
                for i in 0..32 {
                    for j in i..32 {
                        dst[w] = if i == j { 1.0 } else { 0.0 };
                        w += 1;
                    }
                }
                continue;
            }

            // Rescale to unit mean diagonal and apply sample-count-adaptive shrinkage toward I_32.
            let inv_mean = 1.0 / mean_diag;
            for i in 0..32 {
                for j in 0..32 {
                    let scaled = mat[i * 32 + j] * inv_mean;
                    mat[i * 32 + j] = (1.0 - shrink) * scaled + if i == j { shrink } else { 0.0 };
                }
            }

            // PSD-preserving diagonal congruence clamping diagonal entries into [0.1, 32.0].
            let mut scale_diag = [1.0f64; 32];
            for i in 0..32 {
                let d = mat[i * 32 + i].max(1e-6);
                let d_clamped = d.clamp(0.1, 32.0);
                scale_diag[i] = (d_clamped / d).sqrt();
            }

            let mut w = 0usize;
            for i in 0..32 {
                for j in i..32 {
                    let mut val = mat[i * 32 + j] * scale_diag[i] * scale_diag[j];
                    if i == j {
                        val += 0.01;
                    }
                    dst[w] = if val.is_finite() { val as f32 } else { 0.0 };
                    w += 1;
                }
            }
        }

        Block32RotatedHessian {
            cols: self.cols,
            token_count: self.token_count as f32,
            upper_blocks,
        }
    }
}
