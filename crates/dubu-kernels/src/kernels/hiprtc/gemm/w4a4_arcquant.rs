use super::super::*;
use dubu_core::core::DType;
use half::f16;
use std::time::Instant;

/// K-group size promoted once from `i32` -> `f32` per W4A4 K-group (two 16-wide WMMA steps).
pub const W4A4_GROUP_SIZE: usize = 32;
/// Native gfx1151/gfx11 INT4 WMMA K tile.
pub const W4A4_WMMA_K: usize = 16;
/// Offset applied to unsigned `iu4` values `[0, 15]` when encoded as signed nibbles
/// `[u - 8]` for `v_wmma_i32_16x16x16_iu4`.
pub const IU4_OFFSET: i32 = 8;
/// Kernel name compiled from `17_w4a4_arcquant.hip` (large-M / high-reuse tile).
pub const W4A4_ARCQUANT_KERNEL: &str = "gemm_w4a4_arcquant_64x128_bk64";
/// Small-M / wide-N,K kernel name compiled from `17_w4a4_arcquant.hip` (saturates 40 CUs on gfx1151).
pub const W4A4_ARCQUANT_SMALL_KERNEL: &str = "gemm_w4a4_arcquant_32x64_bk64";

/// Tile variant for W4A4 + ARCQuant FP16 residual GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum W4a4KernelVariant {
    Tile64x128,
    Tile32x64,
}

impl W4a4KernelVariant {
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::Tile64x128 => W4A4_ARCQUANT_KERNEL,
            Self::Tile32x64 => W4A4_ARCQUANT_SMALL_KERNEL,
        }
    }

    pub const fn block_threads(self) -> u32 {
        match self {
            Self::Tile64x128 => 256,
            Self::Tile32x64 => 128,
        }
    }

    pub const fn tile_m(self) -> usize {
        match self {
            Self::Tile64x128 => 64,
            Self::Tile32x64 => 32,
        }
    }

    pub const fn tile_n(self) -> usize {
        match self {
            Self::Tile64x128 => 128,
            Self::Tile32x64 => 64,
        }
    }
}

/// Select the W4A4 tile variant maximizing CU saturation for `(m, n, k)`.
///
/// On 40-CU `gfx1151`, `64x128` leaves CUs idle when `M <= 64` and `N = 4096`
/// (`32` CTAs < `40` CUs). Switching to `32x64` yields `64..=128` CTAs with
/// lower VGPR pressure and 12 KiB LDS while keeping `64x128` for larger grids.
pub const fn select_w4a4_kernel_variant(
    m: usize,
    n: usize,
    _k: usize,
    cu_count: u32,
) -> W4a4KernelVariant {
    let cus = if cu_count == 0 { 40 } else { cu_count as usize };
    let grid_large = m.div_ceil(64).saturating_mul(n.div_ceil(128));
    if m <= 64 && grid_large < cus.saturating_mul(2) {
        W4a4KernelVariant::Tile32x64
    } else {
        W4a4KernelVariant::Tile64x128
    }
}

/// Validated ARCQuant residual channel rank (`r in {32, 64}`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArcQuantResidualRank {
    R32 = 32,
    R64 = 64,
}

impl ArcQuantResidualRank {
    pub const ALL: [Self; 2] = [Self::R32, Self::R64];

    /// Validate a channel count selector.
    pub const fn from_channels(channels: usize) -> Option<Self> {
        match channels {
            32 => Some(Self::R32),
            64 => Some(Self::R64),
            _ => None,
        }
    }

    /// Validate a raw numeric selector (`32` or `64`).
    pub const fn from_selector(selector: u32) -> Option<Self> {
        match selector {
            32 => Some(Self::R32),
            64 => Some(Self::R64),
            _ => None,
        }
    }

    pub const fn channels(self) -> usize {
        self as usize
    }

    pub const fn selector(self) -> u32 {
        self as u32
    }
}

impl TryFrom<usize> for ArcQuantResidualRank {
    type Error = ();

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        Self::from_channels(value).ok_or(())
    }
}

/// Integer encoding used by the INT4 main path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Int4Encoding {
    /// Signed two's-complement nibbles in `[-8, +7]`; zero-point offset is `0`.
    SignedSymmetric,
    /// Unsigned `[0, 15]` values encoded as signed nibbles `s = u - 8` so the
    /// signed hardware WMMA can recover the exact unsigned dot product with an
    /// `i32` bias correction. Nibble `0x8` represents unsigned zero.
    OffsetUnsigned,
}

impl Int4Encoding {
    /// Kernel zero-point offset parameter for `iu4` bias correction.
    pub const fn kernel_offset(self) -> i32 {
        match self {
            Self::SignedSymmetric => 0,
            Self::OffsetUnsigned => IU4_OFFSET,
        }
    }
}

#[inline]
pub fn sign_extend_int4_nibble(nibble: u8) -> i8 {
    let v = (nibble & 0x0F) as i8;
    if v >= 8 { v - 16 } else { v }
}

/// Pack signed int4 values in `[-8, +7]` into low-nibble-first bytes.
///
/// The low nibble holds the even element and the high nibble holds the odd
/// element (zero-padded on odd lengths). Returns `None` if any input is out of
/// the signed 4-bit range.
pub fn pack_signed_int4(values: &[i8]) -> Option<Vec<u8>> {
    if values.iter().any(|&v| !(-8..=7).contains(&v)) {
        return None;
    }
    let mut packed = vec![0u8; values.len().div_ceil(2)];
    for (i, &v) in values.iter().enumerate() {
        let nib = (v as u8) & 0x0F;
        if i & 1 == 0 {
            packed[i >> 1] |= nib;
        } else {
            packed[i >> 1] |= nib << 4;
        }
    }
    Some(packed)
}

/// Unpack low-nibble-first signed int4 bytes into `[-8, +7]` values.
pub fn unpack_signed_int4(packed: &[u8], len: usize) -> Option<Vec<i8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    if packed.len() < len.div_ceil(2) {
        return None;
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let byte = packed[i >> 1];
        let nib = if i & 1 == 0 { byte & 0x0F } else { byte >> 4 };
        out.push(sign_extend_int4_nibble(nib));
    }
    Some(out)
}

/// Encode unsigned `iu4` values `[0, 15]` as signed nibbles `s = u - 8`
/// matching the kernel's offset-adjusted signed WMMA path.
pub fn pack_offset_iu4(values: &[u8]) -> Option<Vec<u8>> {
    if values.iter().any(|&v| v > 15) {
        return None;
    }
    let signed: Vec<i8> = values.iter().map(|&u| (u as i8) - 8).collect();
    pack_signed_int4(&signed)
}

/// Decode offset `iu4` bytes back to unsigned values `[0, 15]`.
pub fn unpack_offset_iu4(packed: &[u8], len: usize) -> Option<Vec<u8>> {
    let signed = unpack_signed_int4(packed, len)?;
    Some(signed.into_iter().map(|s| (s + 8) as u8).collect())
}

/// Exact `i32` zero-point bias correction applied once per K-group before the
/// single `i32 -> f32` promote.
///
/// `signed_acc = sum(s_a * s_b)` where `s_a`, `s_b` are the signed nibble values
/// stored for WMMA. With `u_a = s_a + offset_a` and `u_b = s_b + offset_b`:
/// `sum(u_a * u_b) = signed_acc + offset_b * sum(s_a) + offset_a * sum(s_b) + group_len * offset_a * offset_b`.
#[inline]
pub fn iu4_zero_point_bias_correction(
    signed_acc: i32,
    sum_a_signed: i32,
    sum_b_signed: i32,
    group_len: usize,
    offset_a: i32,
    offset_b: i32,
) -> Option<i32> {
    let off_a = i64::from(offset_a);
    let off_b = i64::from(offset_b);
    let corrected = i64::from(signed_acc)
        .checked_add(off_b.checked_mul(i64::from(sum_a_signed))?)?
        .checked_add(off_a.checked_mul(i64::from(sum_b_signed))?)?
        .checked_add((group_len as i64).checked_mul(off_a)?.checked_mul(off_b)?)?;
    i32::try_from(corrected).ok()
}

/// Naive scalar `i32` dot product over equal-length signed slices.
pub fn scalar_i32_dot(a: &[i8], b: &[i8]) -> Option<i32> {
    if a.len() != b.len() {
        return None;
    }
    let mut acc = 0i32;
    for (&av, &bv) in a.iter().zip(b) {
        acc = acc.checked_add(i32::from(av).checked_mul(i32::from(bv))?)?;
    }
    Some(acc)
}

/// Simulates one `16x16x16` `iu4` WMMA tile dot product plus its `i32` bias
/// correction before the `f32` promote.
pub fn iu4_wmma_tile_oracle(
    a_signed: &[i8],
    b_signed: &[i8],
    offset_a: i32,
    offset_b: i32,
) -> Option<i32> {
    if a_signed.len() != W4A4_WMMA_K || b_signed.len() != W4A4_WMMA_K {
        return None;
    }
    let signed_acc = scalar_i32_dot(a_signed, b_signed)?;
    let sum_a: i32 = a_signed.iter().map(|&v| i32::from(v)).sum();
    let sum_b: i32 = b_signed.iter().map(|&v| i32::from(v)).sum();
    iu4_zero_point_bias_correction(signed_acc, sum_a, sum_b, W4A4_WMMA_K, offset_a, offset_b)
}

/// Quantized INT4 matrix in the exact layout consumed by the kernel.
#[derive(Clone, Debug)]
pub struct PackedInt4Matrix {
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub n_groups: usize,
    pub encoding: Int4Encoding,
    /// Packed rows, each `cols.div_ceil(2)` bytes, low nibble = even K.
    pub packed: Vec<u8>,
    /// Per-row, per-K-group scale (`rows * n_groups`).
    pub scales: Vec<f32>,
    /// Per-row, per-K-group sum of stored signed nibbles over actual elements
    /// (`rows * n_groups`).
    pub group_sums: Vec<i32>,
}

impl PackedInt4Matrix {
    pub fn row_stride_bytes(&self) -> usize {
        self.cols.div_ceil(2)
    }

    pub fn packed_words(&self) -> usize {
        self.packed.len().div_ceil(4)
    }

    pub fn unpack_row(&self, row: usize) -> Option<Vec<i8>> {
        if row >= self.rows {
            return None;
        }
        let stride = self.row_stride_bytes();
        let start = row.checked_mul(stride)?;
        let end = start.checked_add(stride)?;
        let bytes = self.packed.get(start..end)?;
        unpack_signed_int4(bytes, self.cols)
    }

    /// Dequantize the main INT4 matrix with its per-group scales.
    pub fn dequantize(&self) -> Option<Vec<f32>> {
        let total = self.rows.checked_mul(self.cols)?;
        let mut out = vec![0.0f32; total];
        let offset = match self.encoding {
            Int4Encoding::SignedSymmetric => 0.0f32,
            Int4Encoding::OffsetUnsigned => IU4_OFFSET as f32,
        };
        for row in 0..self.rows {
            let q = self.unpack_row(row)?;
            for (k, &qv) in q.iter().enumerate() {
                let group = k / self.group_size;
                let scale = *self
                    .scales
                    .get(row.checked_mul(self.n_groups)?.checked_add(group)?)?;
                out[row * self.cols + k] = (f32::from(qv) + offset) * scale;
            }
        }
        Some(out)
    }
}

/// Quantize a row-major `f32` matrix into signed symmetric INT4 `[-7, +7]`
/// per-group scales. `group_size` must be `W4A4_GROUP_SIZE` (32).
pub fn quantize_symmetric_int4_matrix(
    values: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Option<PackedInt4Matrix> {
    if group_size != W4A4_GROUP_SIZE || rows == 0 || cols == 0 {
        return None;
    }
    if values.len() != rows.checked_mul(cols)? {
        return None;
    }
    let n_groups = cols.div_ceil(group_size);
    let row_stride = cols.div_ceil(2);
    let packed_len = rows.checked_mul(row_stride)?;
    let mut packed = vec![0u8; packed_len];
    let mut scales = vec![0.0f32; rows.checked_mul(n_groups)?];
    let mut group_sums = vec![0i32; rows.checked_mul(n_groups)?];

    for row in 0..rows {
        let row_base = row * cols;
        let pack_base = row * row_stride;
        let meta_base = row * n_groups;
        for g in 0..n_groups {
            let start = g * group_size;
            let end = (start + group_size).min(cols);
            let mut amax = 0.0f32;
            for &v in &values[row_base + start..row_base + end] {
                amax = amax.max(v.abs());
            }
            let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
            let mut sum = 0i32;
            for k in start..end {
                let v = values[row_base + k];
                let q = if scale > 0.0 {
                    (v / scale).round_ties_even().clamp(-7.0, 7.0) as i8
                } else {
                    0
                };
                sum = sum.checked_add(i32::from(q))?;
                let nib = (q as u8) & 0x0F;
                let packed_idx = pack_base + (k >> 1);
                if k & 1 == 0 {
                    packed[packed_idx] |= nib;
                } else {
                    packed[packed_idx] |= nib << 4;
                }
            }
            scales[meta_base + g] = scale;
            group_sums[meta_base + g] = sum;
        }
    }

    Some(PackedInt4Matrix {
        rows,
        cols,
        group_size,
        n_groups,
        encoding: Int4Encoding::SignedSymmetric,
        packed,
        scales,
        group_sums,
    })
}

fn unpack_matrix_rows(matrix: &PackedInt4Matrix) -> Option<Vec<i8>> {
    let total = matrix.rows.checked_mul(matrix.cols)?;
    let mut out = Vec::with_capacity(total);
    for row in 0..matrix.rows {
        out.extend(matrix.unpack_row(row)?);
    }
    Some(out)
}

/// Pure-Rust oracle for the packed W4A4 main GEMM (signed symmetric path).
/// Mirrors the kernel: per-K-group `i32` dot, bias correction, single promote
/// and `fmaf(i32, scale_x * scale_w, acc)`.
pub fn packed_gemm_reference(
    x: &PackedInt4Matrix,
    w: &PackedInt4Matrix,
    m: usize,
    n: usize,
    k: usize,
) -> Option<Vec<f32>> {
    if x.rows != m
        || w.rows != n
        || x.cols != k
        || w.cols != k
        || x.group_size != W4A4_GROUP_SIZE
        || w.group_size != W4A4_GROUP_SIZE
        || x.n_groups != w.n_groups
    {
        return None;
    }
    let xq = unpack_matrix_rows(x)?;
    let wq = unpack_matrix_rows(w)?;
    let n_groups = x.n_groups;
    let mut out = vec![0.0f32; m.checked_mul(n)?];

    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for g in 0..n_groups {
                let start = g * W4A4_GROUP_SIZE;
                let end = (start + W4A4_GROUP_SIZE).min(k);
                let mut signed_acc = 0i32;
                for kk in start..end {
                    let a = i32::from(xq[row * k + kk]);
                    let b = i32::from(wq[col * k + kk]);
                    signed_acc = signed_acc.checked_add(a.checked_mul(b)?)?;
                }
                let sum_a = *x.group_sums.get(row * n_groups + g)?;
                let sum_b = *w.group_sums.get(col * n_groups + g)?;
                let corrected = iu4_zero_point_bias_correction(
                    signed_acc,
                    sum_a,
                    sum_b,
                    end - start,
                    x.encoding.kernel_offset(),
                    w.encoding.kernel_offset(),
                )?;
                let sx = *x.scales.get(row * n_groups + g)?;
                let sw = *w.scales.get(col * n_groups + g)?;
                acc = (corrected as f32).mul_add(sx * sw, acc);
            }
            out[row * n + col] = acc;
        }
    }
    Some(out)
}

/// Pure-Rust W4A4 reference GEMM from dense `f32` inputs (no residual stage).
pub fn w4a4_reference_gemm(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Option<Vec<f32>> {
    if x.len() != m.checked_mul(k)? || w.len() != n.checked_mul(k)? {
        return None;
    }
    let qx = quantize_symmetric_int4_matrix(x, m, k, W4A4_GROUP_SIZE)?;
    let qw = quantize_symmetric_int4_matrix(w, n, k, W4A4_GROUP_SIZE)?;
    packed_gemm_reference(&qx, &qw, m, n, k)
}

/// Select the top-`r` residual K channels by normalized activation + weight
/// energy: `sum_m x[m, k]^2 / m + sum_n w[n, k]^2 / n`. Ties prefer the lower
/// channel index. Returned indices are ordered by descending energy.
pub fn select_residual_channels(
    x: &[f32],
    w: &[f32],
    m: usize,
    n: usize,
    k: usize,
    rank: ArcQuantResidualRank,
) -> Option<Vec<usize>> {
    if m == 0 || n == 0 || k == 0 || x.len() != m.checked_mul(k)? || w.len() != n.checked_mul(k)? {
        return None;
    }
    let mut scored: Vec<(f64, usize)> = Vec::with_capacity(k);
    for channel in 0..k {
        let mut x_energy = 0.0f64;
        for row in 0..m {
            let v = f64::from(x[row * k + channel]);
            x_energy += v * v;
        }
        let mut w_energy = 0.0f64;
        for row in 0..n {
            let v = f64::from(w[row * k + channel]);
            w_energy += v * v;
        }
        let score = x_energy / m as f64 + w_energy / n as f64;
        scored.push((score, channel));
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    scored.truncate(rank.channels());
    Some(scored.into_iter().map(|(_, ch)| ch).collect())
}

/// Zero-double-counting ARCQuant split: residual channels are removed from the
/// main `f32` matrices (so their quantized INT4 contribution is exactly zero)
/// and gathered verbatim into compact FP16 residual matrices `[rows, r]`.
#[derive(Clone, Debug)]
pub struct ArcQuantResidualSplit {
    pub rank: ArcQuantResidualRank,
    /// Selected residual K channel indices (descending energy, unique).
    pub residual_channels: Vec<usize>,
    /// `[m, k]` main activations with residual channels zeroed.
    pub x_main: Vec<f32>,
    /// `[n, k]` main weights with residual channels zeroed.
    pub w_main: Vec<f32>,
    /// `[m, r]` compact FP16 residual activations for selected channels.
    pub x_residual_f16: Vec<f16>,
    /// `[n, r]` compact FP16 residual weights for selected channels.
    pub w_residual_f16: Vec<f16>,
}

/// Build the zero-double-counting ARCQuant split for the selected top-`r`
/// residual channels. Residual arrays are always padded to `rank.channels()`
/// columns (zeros beyond `min(r, k)`) so they match the kernel's fixed stride.
pub fn split_arcquant_residual(
    x: &[f32],
    w: &[f32],
    m: usize,
    n: usize,
    k: usize,
    rank: ArcQuantResidualRank,
) -> Option<ArcQuantResidualSplit> {
    let residual_channels = select_residual_channels(x, w, m, n, k, rank)?;
    let rank_cols = rank.channels();
    let mut x_main = x.to_vec();
    let mut w_main = w.to_vec();
    for &channel in &residual_channels {
        for row in 0..m {
            x_main[row * k + channel] = 0.0;
        }
        for row in 0..n {
            w_main[row * k + channel] = 0.0;
        }
    }
    let mut x_residual_f16 = vec![f16::from_f32(0.0); m.checked_mul(rank_cols)?];
    let mut w_residual_f16 = vec![f16::from_f32(0.0); n.checked_mul(rank_cols)?];
    let used = residual_channels.len().min(rank_cols);
    for row in 0..m {
        for j in 0..used {
            let channel = residual_channels[j];
            x_residual_f16[row * rank_cols + j] = f16::from_f32(x[row * k + channel]);
        }
    }
    for row in 0..n {
        for j in 0..used {
            let channel = residual_channels[j];
            w_residual_f16[row * rank_cols + j] = f16::from_f32(w[row * k + channel]);
        }
    }
    Some(ArcQuantResidualSplit {
        rank,
        residual_channels,
        x_main,
        w_main,
        x_residual_f16,
        w_residual_f16,
    })
}

/// Pure-Rust ARCQuant reference GEMM: W4A4 INT4 main path on zeroed residual
/// channels + FP16 residual-channel accumulation on the disjoint residual set.
pub fn arcquant_reference_gemm(
    x: &[f32],
    w: &[f32],
    m: usize,
    n: usize,
    k: usize,
    rank: ArcQuantResidualRank,
) -> Option<Vec<f32>> {
    let split = split_arcquant_residual(x, w, m, n, k, rank)?;
    let qx = quantize_symmetric_int4_matrix(&split.x_main, m, k, W4A4_GROUP_SIZE)?;
    let qw = quantize_symmetric_int4_matrix(&split.w_main, n, k, W4A4_GROUP_SIZE)?;
    let mut out = packed_gemm_reference(&qx, &qw, m, n, k)?;
    let rank_cols = rank.channels();
    for row in 0..m {
        for col in 0..n {
            let idx = row * n + col;
            let mut acc = out[idx];
            for j in 0..rank_cols {
                let xv = split.x_residual_f16[row * rank_cols + j].to_f32();
                let wv = split.w_residual_f16[col * rank_cols + j].to_f32();
                acc = xv.mul_add(wv, acc);
            }
            out[idx] = acc;
        }
    }
    Some(out)
}

/// Checked launch metadata shared by the HIP wrapper and host tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W4a4LaunchShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub row_groups: usize,
    pub x_stride_bytes: usize,
    pub w_stride_bytes: usize,
    pub x_packed_words: usize,
    pub w_packed_words: usize,
    pub x_scale_words: usize,
    pub w_scale_words: usize,
    pub x_sum_words: usize,
    pub w_sum_words: usize,
    pub x_residual_words: usize,
    pub w_residual_words: usize,
    pub out_words: usize,
    pub grid_x: u32,
}

/// Validate dimensions and compute checked buffer/grid sizes for the W4A4
/// ARCQuant launch using the specified tile variant.
pub fn w4a4_launch_shape_for_variant(
    m: usize,
    n: usize,
    k: usize,
    rank: ArcQuantResidualRank,
    variant: W4a4KernelVariant,
) -> Option<W4a4LaunchShape> {
    if m == 0 || n == 0 || k == 0 {
        return None;
    }
    let bm = variant.tile_m();
    let bn = variant.tile_n();
    i32::try_from(m).ok()?;
    i32::try_from(n).ok()?;
    i32::try_from(k).ok()?;
    i32::try_from(m.checked_add(bm - 1)?).ok()?;
    i32::try_from(n.checked_add(bn - 1)?).ok()?;
    i32::try_from(k.checked_add(64)?).ok()?;
    let row_groups = k.div_ceil(W4A4_GROUP_SIZE);
    i32::try_from(row_groups).ok()?;
    let stride_bytes = k.div_ceil(2);
    i32::try_from(stride_bytes).ok()?;
    let x_packed_bytes = m.checked_mul(stride_bytes)?;
    let w_packed_bytes = n.checked_mul(stride_bytes)?;
    let x_packed_words = x_packed_bytes.div_ceil(4);
    let w_packed_words = w_packed_bytes.div_ceil(4);
    let x_scale_words = m.checked_mul(row_groups)?;
    let w_scale_words = n.checked_mul(row_groups)?;
    let x_sum_words = m.checked_mul(row_groups)?;
    let w_sum_words = n.checked_mul(row_groups)?;
    let rank_cols = rank.channels();
    let x_residual_bytes = m.checked_mul(rank_cols)?.checked_mul(2)?;
    let w_residual_bytes = n.checked_mul(rank_cols)?.checked_mul(2)?;
    let x_residual_words = x_residual_bytes.div_ceil(4);
    let w_residual_words = w_residual_bytes.div_ceil(4);
    let out_words = m.checked_mul(n)?;
    let blocks_m = m.div_ceil(bm);
    let blocks_n = n.div_ceil(bn);
    let grid_x = u32::try_from(blocks_m.checked_mul(blocks_n)?).ok()?;
    Some(W4a4LaunchShape {
        m,
        n,
        k,
        row_groups,
        x_stride_bytes: stride_bytes,
        w_stride_bytes: stride_bytes,
        x_packed_words,
        w_packed_words,
        x_scale_words,
        w_scale_words,
        x_sum_words,
        w_sum_words,
        x_residual_words,
        w_residual_words,
        out_words,
        grid_x,
    })
}

/// Validate dimensions and compute checked buffer/grid sizes for the W4A4
/// ARCQuant launch (`64x128` tile). Non-multiple M/N/K shapes are accepted;
/// the kernel guards every tile load/store and uses `G_eff` for partial K-groups.
pub fn w4a4_launch_shape(
    m: usize,
    n: usize,
    k: usize,
    rank: ArcQuantResidualRank,
) -> Option<W4a4LaunchShape> {
    w4a4_launch_shape_for_variant(m, n, k, rank, W4a4KernelVariant::Tile64x128)
}

/// Byte-range and dtype description of one W4A4 kernel operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W4a4BufferCheck {
    pub dtype: DType,
    pub words: usize,
    pub allocation_id: u64,
    pub byte_start: u64,
    pub byte_end: u64,
}

impl W4a4BufferCheck {
    fn overlaps(&self, other: &Self) -> bool {
        self.allocation_id == other.allocation_id
            && self.byte_start < other.byte_end
            && other.byte_start < self.byte_end
    }

    fn aligned(&self, align: u64) -> bool {
        self.byte_start.is_multiple_of(align)
    }
}

/// Operator set checked before dispatching [`try_gemm_w4a4_arcquant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W4a4LaunchBuffers {
    pub x_packed: W4a4BufferCheck,
    pub x_scales: W4a4BufferCheck,
    pub x_sums: W4a4BufferCheck,
    pub w_packed: W4a4BufferCheck,
    pub w_scales: W4a4BufferCheck,
    pub w_sums: W4a4BufferCheck,
    pub x_residual_f16: W4a4BufferCheck,
    pub w_residual_f16: W4a4BufferCheck,
    pub out: W4a4BufferCheck,
}

/// Required alignment for the compact FP16 residual buffers (`uint4` loads in HIPRTC).
pub const W4A4_RESIDUAL_ALIGN_BYTES: u64 = 16;

/// Validate operand dtypes, lengths, residual alignment and output aliasing.
pub fn w4a4_validate_buffers(shape: &W4a4LaunchShape, buffers: &W4a4LaunchBuffers) -> bool {
    let expected = [
        (buffers.x_packed, shape.x_packed_words),
        (buffers.x_scales, shape.x_scale_words),
        (buffers.x_sums, shape.x_sum_words),
        (buffers.w_packed, shape.w_packed_words),
        (buffers.w_scales, shape.w_scale_words),
        (buffers.w_sums, shape.w_sum_words),
        (buffers.x_residual_f16, shape.x_residual_words),
        (buffers.w_residual_f16, shape.w_residual_words),
        (buffers.out, shape.out_words),
    ];
    for (buf, min_words) in expected {
        if buf.dtype != DType::F32 || buf.words < min_words {
            return false;
        }
        let Some(span) = buf.byte_end.checked_sub(buf.byte_start) else {
            return false;
        };
        let Some(min_bytes) = u64::try_from(min_words)
            .ok()
            .and_then(|words| words.checked_mul(4))
        else {
            return false;
        };
        if span < min_bytes {
            return false;
        }
    }
    if !buffers.x_residual_f16.aligned(W4A4_RESIDUAL_ALIGN_BYTES)
        || !buffers.w_residual_f16.aligned(W4A4_RESIDUAL_ALIGN_BYTES)
    {
        return false;
    }
    let inputs = [
        buffers.x_packed,
        buffers.x_scales,
        buffers.x_sums,
        buffers.w_packed,
        buffers.w_scales,
        buffers.w_sums,
        buffers.x_residual_f16,
        buffers.w_residual_f16,
    ];
    !inputs.iter().any(|inp| inp.overlaps(&buffers.out))
}

#[derive(Clone, Copy)]
struct ResolvedHipFn(HipFunction);

// SAFETY: resolved HIP function handles are immutable module descriptors owned by the
// process-lifetime HIPRTC runtime singleton.
unsafe impl Send for ResolvedHipFn {}
unsafe impl Sync for ResolvedHipFn {}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn resolve_w4a4_arcquant_fn(
    rt: &'static HiprtcRuntime,
    variant: W4a4KernelVariant,
) -> Option<ResolvedHipFn> {
    let kname = variant.kernel_name();
    if let Some(&f) = rt.funcs.get(kname) {
        return Some(ResolvedHipFn(f));
    }
    static SLOT_LARGE: OnceLock<Option<usize>> = OnceLock::new();
    static SLOT_SMALL: OnceLock<Option<usize>> = OnceLock::new();
    let slot = match variant {
        W4a4KernelVariant::Tile64x128 => &SLOT_LARGE,
        W4a4KernelVariant::Tile32x64 => &SLOT_SMALL,
    };
    let ptr = *slot.get_or_init(|| {
        let cname = CString::new(kname).ok()?;
        let mut f: HipFunction = std::ptr::null_mut();
        let rc = unsafe { (rt.api.hip_module_get_function)(&mut f, rt._module, cname.as_ptr()) };
        if rc == HIP_SUCCESS && !f.is_null() {
            Some(f as usize)
        } else {
            None
        }
    });
    ptr.map(|p| ResolvedHipFn(p as HipFunction))
}

/// Safe host launch wrapper for the gfx1151 W4A4 + ARCQuant dual-stage kernel.
///
/// Buffers use the exact packed layout from [`PackedInt4Matrix`] and
/// [`ArcQuantResidualSplit`] (see [`w4a4_launch_shape`] for checked word
/// counts). Non-multiple M/N/K shapes are supported symmetrically with guarded
/// loads/stores. Returns `false` if the runtime, arch, buffers, or kernel are
/// unavailable so callers can fall back.
#[cfg(all(feature = "hip", target_os = "linux"))]
fn w4a4_buffer_check(buf: &GpuBuffer) -> W4a4BufferCheck {
    let h = &buf.handle;
    W4a4BufferCheck {
        dtype: buf.dtype,
        words: buf.len,
        allocation_id: h.memory.descriptor().id().value as u64,
        byte_start: h.offset_start.unwrap_or(0),
        byte_end: h.size.saturating_sub(h.offset_end.unwrap_or(0)),
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_w4a4_arcquant(
    dev: &Device,
    x_packed: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    w_packed: &GpuBuffer,
    w_scales: &GpuBuffer,
    w_sums: &GpuBuffer,
    x_residual_f16: &GpuBuffer,
    w_residual_f16: &GpuBuffer,
    out: &GpuBuffer,
    m: usize,
    n: usize,
    k: usize,
    rank: ArcQuantResidualRank,
    encoding: Int4Encoding,
) -> bool {
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || std::env::var_os("DUBU_DEV_NO_W4A4_ARCQUANT").is_some()
    {
        return false;
    }
    let cu_count = super::detect_cu_count().unwrap_or(dev.profile.estimated_compute_units);
    let variant = select_w4a4_kernel_variant(m, n, k, cu_count);
    let Some(shape) = w4a4_launch_shape_for_variant(m, n, k, rank, variant) else {
        return false;
    };
    let buffers = W4a4LaunchBuffers {
        x_packed: w4a4_buffer_check(x_packed),
        x_scales: w4a4_buffer_check(x_scales),
        x_sums: w4a4_buffer_check(x_sums),
        w_packed: w4a4_buffer_check(w_packed),
        w_scales: w4a4_buffer_check(w_scales),
        w_sums: w4a4_buffer_check(w_sums),
        x_residual_f16: w4a4_buffer_check(x_residual_f16),
        w_residual_f16: w4a4_buffer_check(w_residual_f16),
        out: w4a4_buffer_check(out),
    };
    if !w4a4_validate_buffers(&shape, &buffers) {
        return false;
    }
    let Some(rt) = runtime() else {
        return false;
    };
    if !rt.is_gfx11 {
        return false;
    }
    let (resolved_variant, Some(func)) = (variant, resolve_w4a4_arcquant_fn(rt, variant)) else {
        return false;
    };
    let inputs = [
        x_packed.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
        w_packed.handle.clone(),
        w_scales.handle.clone(),
        w_sums.handle.clone(),
        x_residual_f16.handle.clone(),
        w_residual_f16.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let offset = encoding.kernel_offset();
    let func_ptr = func.0 as usize;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let [p_xq, p_xs, p_xsum, p_wq, p_ws, p_wsum, p_xres, p_wres] = ins;
            let [p_y] = outs;
            let mut p_xq = p_xq;
            let mut p_xs = p_xs;
            let mut p_xsum = p_xsum;
            let mut p_wq = p_wq;
            let mut p_ws = p_ws;
            let mut p_wsum = p_wsum;
            let mut p_xres = p_xres;
            let mut p_wres = p_wres;
            let mut p_y = p_y;
            let mut p_m = shape.m as c_int;
            let mut p_n = shape.n as c_int;
            let mut p_k = shape.k as c_int;
            let mut p_xstride = shape.x_stride_bytes as c_int;
            let mut p_wstride = shape.w_stride_bytes as c_int;
            let mut p_groups = shape.row_groups as c_int;
            let mut p_rank = rank.channels() as c_int;
            let mut p_off_a = offset as c_int;
            let mut p_off_b = offset as c_int;
            let mut params: [*mut c_void; 18] = [
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_wq as *mut HipDevicePtr).cast(),
                (&mut p_ws as *mut HipDevicePtr).cast(),
                (&mut p_wsum as *mut HipDevicePtr).cast(),
                (&mut p_xres as *mut HipDevicePtr).cast(),
                (&mut p_wres as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_xstride as *mut c_int).cast(),
                (&mut p_wstride as *mut c_int).cast(),
                (&mut p_groups as *mut c_int).cast(),
                (&mut p_rank as *mut c_int).cast(),
                (&mut p_off_a as *mut c_int).cast(),
                (&mut p_off_b as *mut c_int).cast(),
            ];
            let rc = unsafe {
                (rt.api.hip_module_launch_kernel)(
                    func_ptr as HipFunction,
                    shape.grid_x as c_uint,
                    1,
                    1,
                    resolved_variant.block_threads(),
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if rc == HIP_SUCCESS {
                Ok(())
            } else {
                let kname = resolved_variant.kernel_name();
                tracing::warn!("hipModuleLaunchKernel({kname}) failed ({rc})");
                Err(hiprtc_err("hiprtc gemm_w4a4_arcquant failed"))
            }
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Synthetic dense `pp512` prefill shape (`512` tokens, `512x512x512` dense projection).
pub const PP512_M: usize = 512;
pub const PP512_N: usize = 512;
pub const PP512_K: usize = 512;

/// Host-only synthetic dense `pp512` W4A4 microbenchmark metrics.
/// Explicitly CPU/host side: the live GPU path is [`try_gemm_w4a4_arcquant`].
#[derive(Clone, Copy, Debug)]
pub struct HostPp512Microbench {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub tiles_executed: usize,
    pub total_dense_tiles: usize,
    pub host_elapsed_us: f64,
    pub per_tile_us: f64,
    pub extrapolated_full_dense_us: f64,
    pub host_only: bool,
    pub note: &'static str,
}

/// Synthetic dense `pp512` host-only microbenchmark helper. It executes
/// `tiles_to_run` representative `64x128x512` INT4 tile dot-product passes on
/// the CPU and reports host timings plus a full-dense-extrapolated estimate.
/// It never launches GPU work.
pub fn host_only_pp512_w4a4_microbench(tiles_to_run: usize) -> Option<HostPp512Microbench> {
    let m = PP512_M;
    let n = PP512_N;
    let k = PP512_K;
    let tile_m = 64usize;
    let tile_n = 128usize;
    let total_dense_tiles = (m / tile_m).checked_mul(n / tile_n)?;
    if total_dense_tiles == 0 {
        return None;
    }
    let run_tiles = tiles_to_run.clamp(1, total_dense_tiles);

    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_nibble = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((state >> 32) & 0x0F) as i8) - 8
    };
    let x_len = tile_m.checked_mul(k)?;
    let w_len = tile_n.checked_mul(k)?;
    let x: Vec<i8> = (0..x_len).map(|_| next_nibble()).collect();
    let w: Vec<i8> = (0..w_len).map(|_| next_nibble()).collect();

    let start = Instant::now();
    for _ in 0..run_tiles {
        let mut sink = 0i32;
        for om in 0..tile_m {
            let x_row = &x[om * k..(om + 1) * k];
            for on in 0..tile_n {
                let w_row = &w[on * k..(on + 1) * k];
                let mut acc = 0i32;
                for kk in 0..k {
                    acc = acc.wrapping_add(i32::from(x_row[kk]).wrapping_mul(i32::from(w_row[kk])));
                }
                sink = sink.wrapping_add(acc);
            }
        }
        std::hint::black_box(sink);
    }
    let elapsed_us = start.elapsed().as_secs_f64() * 1.0e6;
    let per_tile_us = elapsed_us / run_tiles as f64;
    Some(HostPp512Microbench {
        m,
        n,
        k,
        tiles_executed: run_tiles,
        total_dense_tiles,
        host_elapsed_us: elapsed_us,
        per_tile_us,
        extrapolated_full_dense_us: per_tile_us * total_dense_tiles as f64,
        host_only: true,
        note: "host-only CPU synthetic pp512 W4A4 microbench; live GPU dispatch is try_gemm_w4a4_arcquant",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    fn synthetic_matrix(
        rows: usize,
        cols: usize,
        outlier_channels: &[usize],
        outlier_scale: f32,
        seed: u64,
    ) -> Vec<f32> {
        let mut state = seed;
        let mut out = vec![0.0f32; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                let u = lcg_next(&mut state) as f32 / u32::MAX as f32;
                let mut v = (u * 2.0 - 1.0) * 1.5;
                if outlier_channels.contains(&col) {
                    let sign = if lcg_next(&mut state) & 1 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    v = sign * outlier_scale * (0.75 + 0.25 * u);
                }
                out[row * cols + col] = v;
            }
        }
        out
    }

    fn exact_matmul(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc = x[row * k + kk].mul_add(w[col * k + kk], acc);
                }
                out[row * n + col] = acc;
            }
        }
        out
    }

    fn max_abs_err(got: &[f32], exp: &[f32]) -> f32 {
        got.iter()
            .zip(exp)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    }

    fn relative_l1_err(got: &[f32], exp: &[f32]) -> f32 {
        let num: f32 = got.iter().zip(exp).map(|(&a, &b)| (a - b).abs()).sum();
        let den: f32 = exp.iter().map(|&b| b.abs()).sum::<f32>().max(1.0e-6);
        num / den
    }

    #[test]
    fn arcquant_residual_rank_validation() {
        assert_eq!(
            ArcQuantResidualRank::from_channels(32),
            Some(ArcQuantResidualRank::R32)
        );
        assert_eq!(
            ArcQuantResidualRank::from_channels(64),
            Some(ArcQuantResidualRank::R64)
        );
        assert_eq!(ArcQuantResidualRank::from_channels(16), None);
        assert_eq!(ArcQuantResidualRank::from_channels(128), None);
        assert_eq!(
            ArcQuantResidualRank::from_selector(32),
            Some(ArcQuantResidualRank::R32)
        );
        assert_eq!(
            ArcQuantResidualRank::from_selector(64),
            Some(ArcQuantResidualRank::R64)
        );
        assert_eq!(ArcQuantResidualRank::from_selector(48), None);
        assert_eq!(ArcQuantResidualRank::R32.channels(), 32);
        assert_eq!(ArcQuantResidualRank::R64.selector(), 64);
        assert_eq!(
            ArcQuantResidualRank::try_from(32).ok(),
            Some(ArcQuantResidualRank::R32)
        );
        assert!(ArcQuantResidualRank::try_from(33).is_err());
    }

    #[test]
    fn int4_pack_unpack_round_trip_full_signed_range() {
        let all: Vec<i8> = (-8..=7).collect();
        assert_eq!(all.len(), 16);
        let packed = pack_signed_int4(&all).unwrap();
        assert_eq!(packed.len(), 8);
        // Low nibble holds even element, high nibble holds odd element.
        assert_eq!(packed[0] & 0x0F, 0x08); // -8 two's complement low nibble
        assert_eq!(packed[0] >> 4, 0x09); // -7
        assert_eq!(packed[7] >> 4, 0x07); // +7
        assert_eq!(unpack_signed_int4(&packed, all.len()).unwrap(), all);

        // Round-trip each value through odd and even positions.
        for v in -8i8..=7 {
            let p = pack_signed_int4(&[v]).unwrap();
            assert_eq!(p.len(), 1);
            assert_eq!(p[0] >> 4, 0, "odd-length high nibble must be zero padded");
            assert_eq!(unpack_signed_int4(&p, 1).unwrap(), vec![v]);
        }
        assert!(pack_signed_int4(&[8]).is_none());
        assert!(pack_signed_int4(&[-9]).is_none());

        let odd = [-8i8, 7, 0, -1, 5];
        let packed_odd = pack_signed_int4(&odd).unwrap();
        assert_eq!(packed_odd.len(), 3);
        assert_eq!(packed_odd[2] >> 4, 0);
        assert_eq!(unpack_signed_int4(&packed_odd, odd.len()).unwrap(), odd);
        assert_eq!(
            unpack_signed_int4(&packed_odd, 6).unwrap().last(),
            Some(&0i8)
        );
        assert!(unpack_signed_int4(&packed_odd, 7).is_none());
    }

    #[test]
    fn offset_iu4_pack_unpack_matches_kernel_encoding() {
        let all: Vec<u8> = (0..=15).collect();
        let packed = pack_offset_iu4(&all).unwrap();
        // u=0 encodes signed s=-8 => nibble 0x8; u=8 -> s=0 => 0x0.
        assert_eq!(packed[0] & 0x0F, 0x08);
        assert_eq!(packed[0] >> 4, 0x09); // u=1 -> s=-7
        assert_eq!(packed[4] & 0x0F, 0x00); // u=8 -> s=0
        assert_eq!(packed[7] >> 4, 0x07); // u=15 -> s=7
        assert_eq!(unpack_offset_iu4(&packed, all.len()).unwrap(), all);
        assert!(pack_offset_iu4(&[16]).is_none());
    }

    #[test]
    fn offset_unsigned_dequant_uses_offset_and_signed_round_trip() {
        let scale = 0.5f32;
        let values: Vec<u8> = (0..=15).collect();
        let packed = pack_offset_iu4(&values).unwrap();
        let matrix = PackedInt4Matrix {
            rows: 1,
            cols: values.len(),
            group_size: W4A4_GROUP_SIZE,
            n_groups: 1,
            encoding: Int4Encoding::OffsetUnsigned,
            packed,
            scales: vec![scale],
            group_sums: vec![values.iter().map(|&u| i32::from(u) - 8).sum()],
        };
        let deq = matrix.dequantize().unwrap();
        for (i, &u) in values.iter().enumerate() {
            let expected = f32::from(u) * scale;
            assert_eq!(deq[i], expected, "offset dequant mismatch at u={u}");
        }

        // Signed symmetric [-8, +7] round-trip keeps the raw signed value.
        let signed_values: Vec<i8> = (-8..=7).collect();
        let signed_packed = pack_signed_int4(&signed_values).unwrap();
        let signed_matrix = PackedInt4Matrix {
            rows: 1,
            cols: signed_values.len(),
            group_size: W4A4_GROUP_SIZE,
            n_groups: 1,
            encoding: Int4Encoding::SignedSymmetric,
            packed: signed_packed,
            scales: vec![scale],
            group_sums: vec![signed_values.iter().map(|&v| i32::from(v)).sum()],
        };
        let signed_deq = signed_matrix.dequantize().unwrap();
        for (i, &v) in signed_values.iter().enumerate() {
            assert_eq!(signed_deq[i], f32::from(v) * scale);
        }
        assert_eq!(
            unpack_signed_int4(&signed_matrix.packed, 16).unwrap(),
            signed_values
        );
    }

    #[test]
    fn iu4_16x16x16_offset_bias_correction_zero_bit_delta() {
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        for case in 0..64 {
            let ua: Vec<u8> = (0..16)
                .map(|_| (lcg_next(&mut state) & 0x0F) as u8)
                .collect();
            let ub: Vec<u8> = (0..16)
                .map(|_| (lcg_next(&mut state) & 0x0F) as u8)
                .collect();
            let sa: Vec<i8> = ua.iter().map(|&u| u as i8 - 8).collect();
            let sb: Vec<i8> = ub.iter().map(|&u| u as i8 - 8).collect();

            // Hardware signed 16x16x16 dot + i32 zero-point correction.
            let corrected = iu4_wmma_tile_oracle(&sa, &sb, 8, 8).unwrap();
            // Naive scalar dot in the unsigned domain.
            let naive: i32 = ua
                .iter()
                .zip(&ub)
                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                .sum();
            assert_eq!(
                corrected, naive,
                "case {case}: i32 bias correction must be exact"
            );

            // Symmetric signed path (offset 0) also matches the scalar signed dot.
            let sa2: Vec<i8> = (0..16)
                .map(|_| sign_extend_int4_nibble((lcg_next(&mut state) & 0x0F) as u8))
                .collect();
            let sb2: Vec<i8> = (0..16)
                .map(|_| sign_extend_int4_nibble((lcg_next(&mut state) & 0x0F) as u8))
                .collect();
            let signed_oracle = iu4_wmma_tile_oracle(&sa2, &sb2, 0, 0).unwrap();
            assert_eq!(signed_oracle, scalar_i32_dot(&sa2, &sb2).unwrap());

            // Mixed offset (A offset 8, B symmetric 0) for offset-adjusted correctness.
            let mixed = iu4_wmma_tile_oracle(&sa, &sb2, 8, 0).unwrap();
            let mixed_naive: i32 = ua
                .iter()
                .zip(&sb2)
                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                .sum();
            assert_eq!(
                mixed, mixed_naive,
                "case {case}: mixed offset delta must be zero bits"
            );
        }
    }

    #[test]
    fn iu4_partial_group_bias_correction_matches_scalar() {
        // Last K-group can be shorter than 32; G_eff must make padding zero-valued.
        for group_len in [1usize, 7, 15, 16, 17, 31, 32] {
            let mut state = 0xCAFE_BABE_1234_5678u64;
            let ua: Vec<u8> = (0..group_len)
                .map(|_| (lcg_next(&mut state) & 0x0F) as u8)
                .collect();
            let ub: Vec<u8> = (0..group_len)
                .map(|_| (lcg_next(&mut state) & 0x0F) as u8)
                .collect();
            let sa: Vec<i8> = ua.iter().map(|&u| u as i8 - 8).collect();
            let sb: Vec<i8> = ub.iter().map(|&u| u as i8 - 8).collect();
            // Pad signed nibbles to full 32 as kernel's zeroed packed buffer would.
            let mut sa_pad = sa.clone();
            let mut sb_pad = sb.clone();
            sa_pad.resize(32, 0);
            sb_pad.resize(32, 0);
            let signed_acc = scalar_i32_dot(&sa_pad, &sb_pad).unwrap();
            let sum_a: i32 = sa.iter().map(|&v| i32::from(v)).sum();
            let sum_b: i32 = sb.iter().map(|&v| i32::from(v)).sum();
            let corrected =
                iu4_zero_point_bias_correction(signed_acc, sum_a, sum_b, group_len, 8, 8).unwrap();
            let naive: i32 = ua
                .iter()
                .zip(&ub)
                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                .sum();
            assert_eq!(corrected, naive, "group_len {group_len}");
        }
    }

    #[test]
    fn arcquant_r32_r64_reduce_error_and_do_not_double_count() {
        let m = 16usize;
        let n = 16usize;
        let k = 128usize;
        let outliers = [5usize, 17, 40, 103];
        let x = synthetic_matrix(m, k, &outliers, 40.0, 0xA11CE);
        let w = synthetic_matrix(n, k, &outliers, 40.0, 0xBEEF);
        let exact = exact_matmul(&x, &w, m, n, k);

        let pure = w4a4_reference_gemm(&x, &w, m, n, k).unwrap();
        let pure_max = max_abs_err(&pure, &exact);
        let pure_rel = relative_l1_err(&pure, &exact);

        let arc32 = arcquant_reference_gemm(&x, &w, m, n, k, ArcQuantResidualRank::R32).unwrap();
        let arc64 = arcquant_reference_gemm(&x, &w, m, n, k, ArcQuantResidualRank::R64).unwrap();
        let arc32_max = max_abs_err(&arc32, &exact);
        let arc64_max = max_abs_err(&arc64, &exact);
        let arc32_rel = relative_l1_err(&arc32, &exact);
        let arc64_rel = relative_l1_err(&arc64, &exact);

        assert!(
            arc32_max < pure_max * 0.5,
            "r=32 max abs error {arc32_max} should beat pure W4A4 {pure_max}"
        );
        assert!(
            arc64_max <= arc32_max * 1.05,
            "r=64 max abs error {arc64_max} should not regress vs r=32 {arc32_max}"
        );
        assert!(
            arc64_max < pure_max * 0.5,
            "r=64 max abs error {arc64_max} should beat pure W4A4 {pure_max}"
        );
        assert!(
            arc32_rel < pure_rel * 0.5,
            "r=32 relative error {arc32_rel} should beat pure W4A4 {pure_rel}"
        );
        assert!(
            arc64_rel < pure_rel * 0.5,
            "r=64 relative error {arc64_rel} should beat pure W4A4 {pure_rel}"
        );

        // Zero-double-counting split + decomposition check for both ranks.
        for rank in [ArcQuantResidualRank::R32, ArcQuantResidualRank::R64] {
            let split = split_arcquant_residual(&x, &w, m, n, k, rank).unwrap();
            assert_eq!(split.residual_channels.len(), rank.channels());
            for &ch in &outliers {
                assert!(split.residual_channels.contains(&ch));
            }
            // Residual lanes are exactly zeroed in the INT4 main matrices.
            for &ch in &split.residual_channels {
                for row in 0..m {
                    assert_eq!(split.x_main[row * k + ch], 0.0);
                }
                for row in 0..n {
                    assert_eq!(split.w_main[row * k + ch], 0.0);
                }
            }
            // Residual FP16 buffers hold exactly the original channel values.
            let rank_cols = rank.channels();
            for (j, &ch) in split.residual_channels.iter().enumerate() {
                for row in 0..m {
                    let expected = f16::from_f32(x[row * k + ch]).to_f32();
                    assert_eq!(split.x_residual_f16[row * rank_cols + j].to_f32(), expected);
                }
                for row in 0..n {
                    let expected = f16::from_f32(w[row * k + ch]).to_f32();
                    assert_eq!(split.w_residual_f16[row * rank_cols + j].to_f32(), expected);
                }
            }
            // ARCQuant reference accumulates residual lanes into the main result in order.
            let qx = quantize_symmetric_int4_matrix(&split.x_main, m, k, W4A4_GROUP_SIZE).unwrap();
            let qw = quantize_symmetric_int4_matrix(&split.w_main, n, k, W4A4_GROUP_SIZE).unwrap();
            let main = packed_gemm_reference(&qx, &qw, m, n, k).unwrap();
            let arc = arcquant_reference_gemm(&x, &w, m, n, k, rank).unwrap();
            for row in 0..m {
                for col in 0..n {
                    let mut decomposed = main[row * n + col];
                    for j in 0..rank_cols {
                        let xv = split.x_residual_f16[row * rank_cols + j].to_f32();
                        let wv = split.w_residual_f16[col * rank_cols + j].to_f32();
                        decomposed = xv.mul_add(wv, decomposed);
                    }
                    assert_eq!(arc[row * n + col], decomposed, "[{row},{col}]");
                }
            }
        }
    }

    #[test]
    fn non_multiple_m_n_k_bounds_and_packing() {
        let m = 7usize;
        let n = 5usize;
        let k = 17usize;
        let x = synthetic_matrix(m, k, &[3], 10.0, 0x123);
        let w = synthetic_matrix(n, k, &[3], 10.0, 0x456);

        let qx = quantize_symmetric_int4_matrix(&x, m, k, W4A4_GROUP_SIZE).unwrap();
        let qw = quantize_symmetric_int4_matrix(&w, n, k, W4A4_GROUP_SIZE).unwrap();
        assert_eq!(qx.n_groups, 1);
        assert_eq!(qw.n_groups, 1);
        assert_eq!(qx.row_stride_bytes(), 9);
        assert_eq!(qx.packed.len(), m * 9);
        assert_eq!(qw.packed.len(), n * 9);
        assert_eq!(qx.scales.len(), m);
        assert_eq!(qx.group_sums.len(), m);
        // Odd-K padding nibble in each row is zero.
        for row in 0..m {
            assert_eq!(qx.packed[row * 9 + 8] >> 4, 0);
        }
        let deq = qx.dequantize().unwrap();
        assert_eq!(deq.len(), m * k);

        let out = w4a4_reference_gemm(&x, &w, m, n, k).unwrap();
        assert_eq!(out.len(), m * n);
        assert!(out.iter().all(|v| v.is_finite()));

        let split = split_arcquant_residual(&x, &w, m, n, k, ArcQuantResidualRank::R32).unwrap();
        // k < r: residual arrays are padded to rank=32 with zeros.
        assert_eq!(split.x_residual_f16.len(), m * 32);
        assert_eq!(split.w_residual_f16.len(), n * 32);
        assert!(split.residual_channels.len() <= k);
        let arc = arcquant_reference_gemm(&x, &w, m, n, k, ArcQuantResidualRank::R64).unwrap();
        assert_eq!(arc.len(), m * n);

        let shape = w4a4_launch_shape(m, n, k, ArcQuantResidualRank::R32).unwrap();
        assert_eq!(shape.x_stride_bytes, 9);
        assert_eq!(shape.w_stride_bytes, 9);
        assert_eq!(shape.row_groups, 1);
        assert_eq!(shape.x_packed_words, (m * 9usize).div_ceil(4));
        assert_eq!(shape.w_packed_words, (n * 9usize).div_ceil(4));
        assert_eq!(shape.x_scale_words, m);
        assert_eq!(shape.w_scale_words, n);
        assert_eq!(shape.x_residual_words, (m * 32 * 2usize).div_ceil(4));
        assert_eq!(shape.out_words, m * n);
        assert_eq!(shape.grid_x, 1);

        // Non-multiple tile grid bounds.
        let big = w4a4_launch_shape(129, 130, 65, ArcQuantResidualRank::R64).unwrap();
        assert_eq!(big.row_groups, 3);
        assert_eq!(big.grid_x, 3 * 2);
        assert_eq!(big.x_stride_bytes, 33);
        // Reject zero shapes and checked-overflow shapes.
        assert!(w4a4_launch_shape(0, 4, 4, ArcQuantResidualRank::R32).is_none());
        assert!(w4a4_launch_shape(4, 0, 4, ArcQuantResidualRank::R32).is_none());
        assert!(w4a4_launch_shape(4, 4, 0, ArcQuantResidualRank::R32).is_none());
        assert!(w4a4_launch_shape(usize::MAX, 2, 2, ArcQuantResidualRank::R32).is_none());
        assert!(quantize_symmetric_int4_matrix(&x, m, k, 16).is_none());
    }

    #[test]
    fn w4a4_launch_validation_rejects_invalid_buffers() {
        let shape = w4a4_launch_shape(64, 128, 64, ArcQuantResidualRank::R32).unwrap();
        let buffer = |words: usize, allocation_id: u64| W4a4BufferCheck {
            dtype: DType::F32,
            words,
            allocation_id,
            byte_start: 0,
            byte_end: (words as u64) * 4,
        };
        let valid = W4a4LaunchBuffers {
            x_packed: buffer(shape.x_packed_words, 1),
            x_scales: buffer(shape.x_scale_words, 2),
            x_sums: buffer(shape.x_sum_words, 3),
            w_packed: buffer(shape.w_packed_words, 4),
            w_scales: buffer(shape.w_scale_words, 5),
            w_sums: buffer(shape.w_sum_words, 6),
            x_residual_f16: buffer(shape.x_residual_words, 7),
            w_residual_f16: buffer(shape.w_residual_words, 8),
            out: buffer(shape.out_words, 9),
        };
        assert!(w4a4_validate_buffers(&shape, &valid));

        // Wrong dtype on each operand.
        for idx in 0..9 {
            let mut bad = valid;
            let slot = match idx {
                0 => &mut bad.x_packed,
                1 => &mut bad.x_scales,
                2 => &mut bad.x_sums,
                3 => &mut bad.w_packed,
                4 => &mut bad.w_scales,
                5 => &mut bad.w_sums,
                6 => &mut bad.x_residual_f16,
                7 => &mut bad.w_residual_f16,
                _ => &mut bad.out,
            };
            slot.dtype = DType::F16;
            assert!(!w4a4_validate_buffers(&shape, &bad), "dtype slot {idx}");
        }

        // Overlapping output and input byte ranges (same allocation).
        let mut bad = valid;
        bad.out.allocation_id = bad.x_packed.allocation_id;
        bad.out.byte_start = 0;
        bad.out.byte_end = bad.x_packed.byte_end;
        assert!(!w4a4_validate_buffers(&shape, &bad));

        let mut bad = valid;
        bad.out.allocation_id = bad.w_residual_f16.allocation_id;
        bad.out.byte_start = 8;
        bad.out.byte_end = bad.w_residual_f16.byte_end;
        assert!(!w4a4_validate_buffers(&shape, &bad));

        // Residual buffers require 16-byte-aligned subview starts.
        let mut bad = valid;
        bad.x_residual_f16.byte_start = 8;
        bad.x_residual_f16.byte_end += 8;
        assert!(!w4a4_validate_buffers(&shape, &bad));

        let mut bad = valid;
        bad.w_residual_f16.byte_start = 4;
        bad.w_residual_f16.byte_end += 4;
        assert!(!w4a4_validate_buffers(&shape, &bad));

        let mut aligned = valid;
        aligned.x_residual_f16.byte_start = 16;
        aligned.x_residual_f16.byte_end += 16;
        assert!(w4a4_validate_buffers(&shape, &aligned));

        // Undersized output buffer.
        let mut bad = valid;
        bad.out.words = shape.out_words - 1;
        assert!(!w4a4_validate_buffers(&shape, &bad));

        // Inconsistent byte descriptors cannot bypass overlap detection or the
        // minimum span check even when `words` is sufficient.
        let mut bad = valid;
        bad.out.byte_start = 32;
        bad.out.byte_end = 32;
        assert!(!w4a4_validate_buffers(&shape, &bad));

        let mut bad = valid;
        bad.out.byte_start = 64;
        bad.out.byte_end = 32;
        assert!(!w4a4_validate_buffers(&shape, &bad));

        let mut bad = valid;
        bad.out.byte_start = 0;
        bad.out.byte_end = (shape.out_words as u64) * 4 - 1;
        assert!(!w4a4_validate_buffers(&shape, &bad));

        let mut overflow_shape = shape;
        overflow_shape.out_words = usize::MAX / 4 + 1;
        let mut overflow = valid;
        overflow.out.words = overflow_shape.out_words;
        overflow.out.byte_start = 0;
        overflow.out.byte_end = u64::MAX;
        assert!(!w4a4_validate_buffers(&overflow_shape, &overflow));
    }

    #[test]
    fn w4a4_launch_shape_rejects_hip_int_indexing_overflow() {
        let imax = i32::MAX as usize;
        assert!(w4a4_launch_shape(imax - 62, 2, 2, ArcQuantResidualRank::R32).is_none());
        assert!(w4a4_launch_shape(2, imax - 126, 2, ArcQuantResidualRank::R32).is_none());
        assert!(w4a4_launch_shape(2, 2, imax - 63, ArcQuantResidualRank::R32).is_none());
        assert!(w4a4_launch_shape(imax - 63, 2, 2, ArcQuantResidualRank::R32).is_some());
        assert!(w4a4_launch_shape(2, imax - 127, 2, ArcQuantResidualRank::R32).is_some());
        assert!(w4a4_launch_shape(2, 2, imax - 64, ArcQuantResidualRank::R32).is_some());
    }

    #[test]
    fn synthetic_dense_pp512_host_microbench_helper() {
        let result = host_only_pp512_w4a4_microbench(1).unwrap();
        assert_eq!(result.m, PP512_M);
        assert_eq!(result.n, PP512_N);
        assert_eq!(result.k, PP512_K);
        assert_eq!(result.total_dense_tiles, 32);
        assert_eq!(result.tiles_executed, 1);
        assert!(result.host_only);
        assert!(result.note.contains("host-only"));
        assert!(result.note.contains("try_gemm_w4a4_arcquant"));
        assert!(result.host_elapsed_us.is_finite() && result.host_elapsed_us >= 0.0);
        assert!(result.per_tile_us.is_finite() && result.per_tile_us >= 0.0);
        assert!(
            result.extrapolated_full_dense_us.is_finite()
                && result.extrapolated_full_dense_us >= result.per_tile_us
        );
    }

    #[test]
    #[cfg(all(feature = "hip", target_os = "linux"))]
    #[ignore = "live gpu01 HIP benchmark; run with --ignored --nocapture --test-threads=1"]
    fn live_gpu_w4a4_arcquant_pp512_benchmark() {
        use crate::kernels::gemm as kernel_gemm;
        use crate::kernels::{BackendPreference, Device};

        let dev = Device::init(BackendPreference::Hip).expect("HIP device init failed");
        let (m, n, k) = (PP512_M, PP512_N, PP512_K);
        let outlier_channels = [13usize, 77, 201];
        let x = synthetic_matrix(m, k, &outlier_channels, 4.0, 0x1234);
        let w = synthetic_matrix(n, k, &outlier_channels, 4.0, 0x5678);

        let bench_ms = |warmup: usize, iters: usize, run: &dyn Fn()| -> f64 {
            for _ in 0..warmup {
                run();
            }
            dev.sync().expect("warmup sync failed");
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                run();
                dev.sync().expect("iter sync failed");
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            samples[samples.len() / 2]
        };

        // FP16 WMMA baseline on the same dense pp512 operands.
        let mut w_f16_words = Vec::with_capacity(n * k / 2);
        for pair in w.as_chunks::<2>().0 {
            let h0 = half::f16::from_f32(pair[0]).to_bits() as u32;
            let h1 = half::f16::from_f32(pair[1]).to_bits() as u32;
            w_f16_words.push(h0 | (h1 << 16));
        }
        let g_x = dev.create_f32(&x);
        let g_w16 = dev.create_u32(&w_f16_words);
        let g_out16 = dev.empty_f32(m * n);
        let fp16_run = || {
            kernel_gemm::gemm_f16_packed(&dev, &g_w16, &g_x, &g_out16, m, n, k);
        };
        let fp16_ms = bench_ms(2, 8, &fp16_run);
        let fp16_tflops = 2.0 * (m as f64) * (n as f64) * (k as f64) / (fp16_ms * 1.0e9);

        for rank in ArcQuantResidualRank::ALL {
            let split = split_arcquant_residual(&x, &w, m, n, k, rank).unwrap();
            let qx = quantize_symmetric_int4_matrix(&split.x_main, m, k, W4A4_GROUP_SIZE).unwrap();
            let qw = quantize_symmetric_int4_matrix(&split.w_main, n, k, W4A4_GROUP_SIZE).unwrap();
            let shape = w4a4_launch_shape(m, n, k, rank).unwrap();

            let x_res_bytes: Vec<u8> = split
                .x_residual_f16
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let w_res_bytes: Vec<u8> = split
                .w_residual_f16
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();

            let g_xq = dev.create_u32_from_bytes(&qx.packed);
            let g_xs = dev.create_f32(&qx.scales);
            let g_xsum = dev.create_u32_from_bytes(bytemuck::cast_slice(&qx.group_sums));
            let g_wq = dev.create_u32_from_bytes(&qw.packed);
            let g_ws = dev.create_f32(&qw.scales);
            let g_wsum = dev.create_u32_from_bytes(bytemuck::cast_slice(&qw.group_sums));
            let g_xres = dev.create_u32_from_bytes(&x_res_bytes);
            let g_wres = dev.create_u32_from_bytes(&w_res_bytes);
            let g_out = dev.empty_f32(m * n);

            assert_eq!(g_xq.len, shape.x_packed_words);
            assert_eq!(g_wq.len, shape.w_packed_words);
            assert_eq!(g_xs.len, shape.x_scale_words);
            assert_eq!(g_ws.len, shape.w_scale_words);
            assert_eq!(g_xsum.len, shape.x_sum_words);
            assert_eq!(g_wsum.len, shape.w_sum_words);
            assert_eq!(g_xres.len, shape.x_residual_words);
            assert_eq!(g_wres.len, shape.w_residual_words);
            assert_eq!(g_out.len, shape.out_words);

            let encoding = Int4Encoding::SignedSymmetric;
            let run_w4a4 = || {
                assert!(
                    try_gemm_w4a4_arcquant(
                        &dev, &g_xq, &g_xs, &g_xsum, &g_wq, &g_ws, &g_wsum, &g_xres, &g_wres,
                        &g_out, m, n, k, rank, encoding,
                    ),
                    "live W4A4 ARCQuant launch rejected on gpu01 (r={})",
                    rank.channels()
                );
            };
            let w4a4_ms = bench_ms(2, 8, &run_w4a4);
            let w4a4_tflops = 2.0 * (m as f64) * (n as f64) * (k as f64) / (w4a4_ms * 1.0e9);
            let got = dev.read_f32(&g_out).unwrap();
            assert!(got.iter().all(|v| v.is_finite()));
            let expected = arcquant_reference_gemm(&x, &w, m, n, k, rank).unwrap();
            let max_abs_err = max_abs_err(&got, &expected);
            let rel_err = relative_l1_err(&got, &expected);
            let speedup = fp16_ms / w4a4_ms;
            println!(
                "{{\"M\":{m},\"N\":{n},\"K\":{k},\"r\":{},\"w4a4_ms\":{w4a4_ms:.4},\"w4a4_tflops\":{w4a4_tflops:.3},\"fp16_ms\":{fp16_ms:.4},\"fp16_tflops\":{fp16_tflops:.3},\"speedup\":{speedup:.3},\"max_abs_err\":{max_abs_err:.6},\"rel_err\":{rel_err:.6}}}",
                rank.channels()
            );
        }
    }

    #[test]
    fn w4a4_variant_selection_saturates_40_cus_at_4k_shapes() {
        // M=32, N=4096, K=4096: 64x128 gives only 32 CTAs (< 40 CUs); 32x64 gives 64 CTAs.
        let v32 = select_w4a4_kernel_variant(32, 4096, 4096, 40);
        assert_eq!(v32, W4a4KernelVariant::Tile32x64);
        let s32 =
            w4a4_launch_shape_for_variant(32, 4096, 4096, ArcQuantResidualRank::R64, v32).unwrap();
        assert_eq!(s32.grid_x, 64);

        // M=64, N=4096, K=4096: 64x128 gives 32 CTAs; 32x64 gives 128 CTAs (3.2 waves on 40 CUs).
        let v64 = select_w4a4_kernel_variant(64, 4096, 4096, 40);
        assert_eq!(v64, W4a4KernelVariant::Tile32x64);
        let s64 =
            w4a4_launch_shape_for_variant(64, 4096, 4096, ArcQuantResidualRank::R32, v64).unwrap();
        assert_eq!(s64.grid_x, 128);

        // M=512, N=4096, K=4096: 64x128 gives 256 CTAs (6.4 waves on 40 CUs).
        let v512 = select_w4a4_kernel_variant(512, 4096, 4096, 40);
        assert_eq!(v512, W4a4KernelVariant::Tile64x128);
        let s512 = w4a4_launch_shape_for_variant(512, 4096, 4096, ArcQuantResidualRank::R64, v512)
            .unwrap();
        assert_eq!(s512.grid_x, 256);

        // M=128, N=8192, K=4096: 64x128 gives 128 CTAs (3.2 waves on 40 CUs).
        let v8k = select_w4a4_kernel_variant(128, 8192, 4096, 40);
        assert_eq!(v8k, W4a4KernelVariant::Tile64x128);
        let s8k =
            w4a4_launch_shape_for_variant(128, 8192, 4096, ArcQuantResidualRank::R64, v8k).unwrap();
        assert_eq!(s8k.grid_x, 128);
    }
}
