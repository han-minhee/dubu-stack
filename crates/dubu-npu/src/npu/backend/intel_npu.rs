use std::path::{Path, PathBuf};

use dubu_core::core::f16_bits_to_f32;

use crate::npu::error::{NpuError, Result};

/// Standard static sequence-length buckets for Intel NPU (Level Zero / OpenVINO) graph compilation.
pub const INTEL_NPU_STATIC_BUCKETS: &[usize] = &[1, 32, 64, 128, 256];

/// Required byte alignment for Intel Level Zero USM host/shared buffers (`zeMemAllocHost` / `zeMemAllocShared`).
pub const INTEL_NPU_USM_ALIGN_BYTES: usize = 64;

/// Level Zero graph extension format constants (`ze_graph_format_t`).
pub const ZE_GRAPH_FORMAT_NGRAPH_LITE: u32 = 1;
pub const ZE_GRAPH_FORMAT_NATIVE: u32 = 2;

/// Linux `DRM_IOCTL_BASE` (`'d'`) for `drivers/accel/ivpu` (`intel_vpu`).
pub const IVPU_DRM_IOCTL_BASE: u8 = b'd';

/// Select the smallest static Intel NPU prefill/decode bucket `>= seq_len`.
pub fn select_intel_bucket(seq_len: usize) -> Option<usize> {
    INTEL_NPU_STATIC_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= seq_len)
}

/// Canonical small static K/N slice size compiled for Intel NPU 5000.
pub const INTEL_STATIC_TILE_SMALL: usize = 2048;
/// Canonical large static K/N slice size compiled for Intel NPU 5000.
pub const INTEL_STATIC_TILE_LARGE: usize = 4096;
/// Legacy direct dispatch cap kept only behind `DUBU_INTEL_TILE_MODE=legacy5376` for A/B
/// wrapper-overhead and throughput benchmarks against the old 5376-dim path.
pub const INTEL_LEGACY_TILE_DIM: usize = 5376;

/// K/N tiling strategy selectable via `DUBU_INTEL_TILE_MODE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntelTileMode {
    /// Default: greedy 2048/4096 static slices, remainder promoted to the next canonical static size.
    Auto,
    /// Force every static slice to 2048.
    Static2048,
    /// Force every static slice to 4096.
    Static4096,
    /// Legacy 5376 balanced tiling (benchmark A/B only).
    Legacy5376,
}

impl IntelTileMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "2048" => Some(Self::Static2048),
            "4096" => Some(Self::Static4096),
            "legacy5376" => Some(Self::Legacy5376),
            _ => None,
        }
    }
}

pub fn intel_tile_mode_from_val(val: Option<&str>) -> IntelTileMode {
    val.and_then(IntelTileMode::parse)
        .unwrap_or(IntelTileMode::Auto)
}

pub fn intel_tile_mode() -> IntelTileMode {
    static MODE: std::sync::OnceLock<IntelTileMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        intel_tile_mode_from_val(std::env::var("DUBU_INTEL_TILE_MODE").ok().as_deref())
    })
}

/// One K or N slice: `offset..offset+len` in the logical matrix, executed on a compiled static
/// graph dimension `static_dim` (always 2048 or 4096 unless legacy mode is selected).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntelSlice {
    pub offset: usize,
    pub len: usize,
    pub static_dim: usize,
}

impl IntelSlice {
    pub fn end(&self) -> usize {
        self.offset + self.len
    }

    #[inline]
    pub fn is_identity_static(&self) -> bool {
        self.len == self.static_dim
    }
}

/// Complete K/N slicing plan for an Intel NPU matmul.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelKnTilePlan {
    pub mode: IntelTileMode,
    pub k: usize,
    pub n: usize,
    pub k_slices: Vec<IntelSlice>,
    pub n_slices: Vec<IntelSlice>,
}

impl IntelKnTilePlan {
    #[inline]
    pub fn is_identity_single(&self) -> bool {
        self.k_slices.len() == 1
            && self.n_slices.len() == 1
            && self.k_slices[0].offset == 0
            && self.n_slices[0].offset == 0
            && self.k_slices[0].is_identity_static()
            && self.n_slices[0].is_identity_static()
    }

    pub fn total_tiles(&self) -> usize {
        self.k_slices.len().saturating_mul(self.n_slices.len())
    }

    pub fn max_static_k(&self) -> usize {
        self.k_slices
            .iter()
            .map(|s| s.static_dim)
            .max()
            .unwrap_or(0)
    }

    pub fn max_static_n(&self) -> usize {
        self.n_slices
            .iter()
            .map(|s| s.static_dim)
            .max()
            .unwrap_or(0)
    }
}

fn slices_for_static_chunk(dim: usize, chunk: usize, static_dim: usize) -> Vec<IntelSlice> {
    if dim == 0 {
        return Vec::new();
    }
    let chunk = chunk.max(1);
    let mut out = Vec::with_capacity(dim.div_ceil(chunk));
    let mut off = 0usize;
    while off < dim {
        let len = (dim - off).min(chunk);
        out.push(IntelSlice {
            offset: off,
            len,
            static_dim: static_dim.max(len),
        });
        off += len;
    }
    out
}

/// Decompose one K or N dimension into static slices for the selected tile mode.
pub fn plan_intel_dim_tiles(dim: usize, mode: IntelTileMode) -> Vec<IntelSlice> {
    if dim == 0 {
        return Vec::new();
    }
    match mode {
        IntelTileMode::Static2048 => {
            slices_for_static_chunk(dim, INTEL_STATIC_TILE_SMALL, INTEL_STATIC_TILE_SMALL)
        }
        IntelTileMode::Static4096 => {
            slices_for_static_chunk(dim, INTEL_STATIC_TILE_LARGE, INTEL_STATIC_TILE_LARGE)
        }
        IntelTileMode::Auto => {
            let mut out = Vec::new();
            let mut off = 0usize;
            let mut rem = dim;
            while rem > INTEL_STATIC_TILE_LARGE {
                out.push(IntelSlice {
                    offset: off,
                    len: INTEL_STATIC_TILE_LARGE,
                    static_dim: INTEL_STATIC_TILE_LARGE,
                });
                off += INTEL_STATIC_TILE_LARGE;
                rem -= INTEL_STATIC_TILE_LARGE;
            }
            if rem > 0 {
                let static_dim = if rem <= INTEL_STATIC_TILE_SMALL {
                    INTEL_STATIC_TILE_SMALL
                } else {
                    INTEL_STATIC_TILE_LARGE
                };
                out.push(IntelSlice {
                    offset: off,
                    len: rem,
                    static_dim,
                });
            }
            out
        }
        IntelTileMode::Legacy5376 => {
            let ranges = if dim <= INTEL_LEGACY_TILE_DIM {
                vec![(0usize, dim)]
            } else {
                crate::npu::backend::balanced_tile_ranges(dim, INTEL_LEGACY_TILE_DIM)
            };
            let static_dim = ranges.iter().map(|&(_, len)| len).max().unwrap_or(dim);
            ranges
                .into_iter()
                .map(|(offset, len)| IntelSlice {
                    offset,
                    len,
                    static_dim: static_dim.max(len),
                })
                .collect()
        }
    }
}

/// Plan canonical static K/N slices for arbitrary Intel NPU matmul dimensions using the active
/// `DUBU_INTEL_TILE_MODE` (default `auto` -> 2048/4096 static shapes).
pub fn plan_intel_kn_tiles(k: usize, n: usize) -> IntelKnTilePlan {
    plan_intel_kn_tiles_with_mode(k, n, intel_tile_mode())
}

pub fn plan_intel_kn_tiles_with_mode(k: usize, n: usize, mode: IntelTileMode) -> IntelKnTilePlan {
    IntelKnTilePlan {
        mode,
        k,
        n,
        k_slices: plan_intel_dim_tiles(k, mode),
        n_slices: plan_intel_dim_tiles(n, mode),
    }
}

/// Lightweight OpenVINO wrapper overhead counters: host pack/copy time, `ov_infer_request_infer`
/// wall time, unpack/stitch/readback time, call count, and tiles dispatched.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OvWrapperOverheadStats {
    pub calls: u64,
    pub tiles: u64,
    pub pack_ns: u64,
    pub infer_ns: u64,
    pub unpack_ns: u64,
}

impl OvWrapperOverheadStats {
    pub fn record_tile(&mut self, pack_ns: u64, infer_ns: u64, unpack_ns: u64) {
        self.calls = self.calls.saturating_add(1);
        self.tiles = self.tiles.saturating_add(1);
        self.pack_ns = self.pack_ns.saturating_add(pack_ns);
        self.infer_ns = self.infer_ns.saturating_add(infer_ns);
        self.unpack_ns = self.unpack_ns.saturating_add(unpack_ns);
    }

    pub fn add_pack_ns(&mut self, ns: u64) {
        self.pack_ns = self.pack_ns.saturating_add(ns);
    }

    pub fn add_unpack_ns(&mut self, ns: u64) {
        self.unpack_ns = self.unpack_ns.saturating_add(ns);
    }

    pub fn wrapper_ns(&self) -> u64 {
        self.pack_ns.saturating_add(self.unpack_ns)
    }

    pub fn total_ns(&self) -> u64 {
        self.wrapper_ns().saturating_add(self.infer_ns)
    }

    pub fn wrapper_fraction(&self) -> f64 {
        let total = self.total_ns();
        if total == 0 {
            0.0
        } else {
            self.wrapper_ns() as f64 / total as f64
        }
    }

    pub fn telemetry_line(&self) -> String {
        format!(
            "[dubu-npu-profile] intel_npu wrapper calls={} tiles={} pack_us={} infer_us={} unpack_us={} wrapper_us={} wrapper_pct={:.2}",
            self.calls,
            self.tiles,
            self.pack_ns / 1_000,
            self.infer_ns / 1_000,
            self.unpack_ns / 1_000,
            self.wrapper_ns() / 1_000,
            self.wrapper_fraction() * 100.0
        )
    }
}

/// Align byte size up to Intel NPU Level Zero USM 64-byte alignment.
pub fn intel_usm_aligned_bytes(bytes: usize) -> usize {
    let rem = bytes % INTEL_NPU_USM_ALIGN_BYTES;
    if rem == 0 {
        bytes.max(INTEL_NPU_USM_ALIGN_BYTES)
    } else {
        bytes + (INTEL_NPU_USM_ALIGN_BYTES - rem)
    }
}

/// Symmetric INT8 weights + `f16` / `f32` per-block-32 scales formatted for Intel NPU Level Zero / OpenVINO.
#[derive(Debug, Clone, PartialEq)]
pub struct IntelPackedW8 {
    pub rows: usize,
    pub cols: usize,
    pub weights_i8: Vec<i8>,
    pub block_scales_f16: Vec<u16>,
    pub block_scales_f32: Vec<f32>,
}

/// Symmetric INT4 packed nibbles (2 weights per byte, zero-point 0 / signed `-8..=7` via `0..15` bias)
/// + per-block-32 scales formatted for Intel NPU (`I4` weight compression).
#[derive(Debug, Clone, PartialEq)]
pub struct IntelPackedW4 {
    pub rows: usize,
    pub cols: usize,
    pub nibbles_u8: Vec<u8>,
    pub block_scales_f16: Vec<u16>,
    pub block_scales_f32: Vec<f32>,
}

/// Repack DUBU `Q8_0SoA` into contiguous row-major `i8` + block-32 scales for Intel NPU execution.
pub fn pack_q8_0_for_intel_npu(
    qs_u32: &[u32],
    scales_u32: &[u32],
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> Result<IntelPackedW8> {
    if !cols.is_multiple_of(32) {
        return Err(NpuError::ShapeMismatch(format!(
            "Intel NPU Q8_0 pack requires cols divisible by 32, got {cols}"
        )));
    }
    let blocks_per_row = cols / 32;
    if qs_row_stride_u32 < blocks_per_row * 8
        || scales_per_row_u32 < blocks_per_row.div_ceil(2)
        || qs_u32.len() < rows * qs_row_stride_u32
        || scales_u32.len() < rows * scales_per_row_u32
    {
        return Err(NpuError::ShapeMismatch(
            "Q8_0SoA buffer smaller than declared matrix dimensions".into(),
        ));
    }

    let mut weights_i8 = Vec::with_capacity(rows * cols);
    let mut block_scales_f16 = Vec::with_capacity(rows * blocks_per_row);
    let mut block_scales_f32 = Vec::with_capacity(rows * blocks_per_row);

    for r in 0..rows {
        let q_row = &qs_u32[r * qs_row_stride_u32..];
        let s_row = &scales_u32[r * scales_per_row_u32..];
        for b in 0..blocks_per_row {
            let sw = s_row[b / 2];
            let s_bits = if b % 2 == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            block_scales_f16.push(s_bits);
            block_scales_f32.push(f16_bits_to_f32(s_bits));
            for w in 0..8 {
                let bytes = q_row[b * 8 + w].to_le_bytes();
                for byte in bytes {
                    weights_i8.push(byte as i8);
                }
            }
        }
    }

    Ok(IntelPackedW8 {
        rows,
        cols,
        weights_i8,
        block_scales_f16,
        block_scales_f32,
    })
}

/// Repack DUBU `Q4_0SoA` split-half nibbles into sequential `(2k, 2k+1)` packed INT4 bytes + block-32
/// scales for Intel NPU (`NPU_COMPILER_TYPE=DRIVER` / OpenVINO `SYM_INT4` group-32).
pub fn pack_q4_0_for_intel_npu(
    qs_u32: &[u32],
    scales_u32: &[u32],
    rows: usize,
    cols: usize,
    scales_per_row_u32: usize,
) -> Result<IntelPackedW4> {
    if !cols.is_multiple_of(32) {
        return Err(NpuError::ShapeMismatch(format!(
            "Intel NPU Q4_0 pack requires cols divisible by 32, got {cols}"
        )));
    }
    let blocks_per_row = cols / 32;
    if scales_per_row_u32 < blocks_per_row.div_ceil(2)
        || qs_u32.len() < rows * blocks_per_row * 4
        || scales_u32.len() < rows * scales_per_row_u32
    {
        return Err(NpuError::ShapeMismatch(
            "Q4_0SoA buffer smaller than declared matrix dimensions".into(),
        ));
    }

    let mut nibbles_u8 = vec![0u8; rows * (cols / 2)];
    let mut block_scales_f16 = Vec::with_capacity(rows * blocks_per_row);
    let mut block_scales_f32 = Vec::with_capacity(rows * blocks_per_row);

    for r in 0..rows {
        let q_row = &qs_u32[r * blocks_per_row * 4..];
        let s_row = &scales_u32[r * scales_per_row_u32..];
        let dst_row = &mut nibbles_u8[r * (cols / 2)..(r + 1) * (cols / 2)];
        for b in 0..blocks_per_row {
            let sw = s_row[b / 2];
            let s_bits = if b % 2 == 0 {
                (sw & 0xFFFF) as u16
            } else {
                (sw >> 16) as u16
            };
            block_scales_f16.push(s_bits);
            block_scales_f32.push(f16_bits_to_f32(s_bits));

            let mut vals = [0u8; 32];
            for w in 0..4 {
                let bytes = q_row[b * 4 + w].to_le_bytes();
                for (j, byte) in bytes.into_iter().enumerate() {
                    let idx = w * 4 + j;
                    vals[idx] = byte & 0x0F;
                    vals[idx + 16] = byte >> 4;
                }
            }
            let dst_blk = &mut dst_row[b * 16..(b + 1) * 16];
            for k in 0..16 {
                dst_blk[k] = (vals[k * 2] & 0x0F) | ((vals[k * 2 + 1] & 0x0F) << 4);
            }
        }
    }

    Ok(IntelPackedW4 {
        rows,
        cols,
        nibbles_u8,
        block_scales_f16,
        block_scales_f32,
    })
}

/// Probed OpenVINO `"NPU"` device properties reported by `openvino_c`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelOpenVinoDeviceInfo {
    pub full_device_name: String,
    pub driver_version: Option<String>,
    pub total_mem_bytes: Option<u64>,
    /// `true` when the loaded OpenVINO C library exposes Level Zero USM remote-context symbols.
    pub has_remote_context_usm: bool,
}

/// Reusable host FP16 scratch buffers shared across Intel NPU calls to eliminate per-matmul heap churn.
#[allow(dead_code)]
#[derive(Default)]
struct IntelScratchBuffers {
    x_f16: Vec<u16>,
    x_padded: Vec<u16>,
    y_f16: Vec<u16>,
    x_tile_f16: Vec<u16>,
    w_tile_f16: Vec<u16>,
}

#[allow(dead_code)]
impl IntelScratchBuffers {
    fn ensure_x_f16(&mut self, len: usize) -> &mut [u16] {
        if self.x_f16.len() < len {
            self.x_f16.resize(len, 0);
        }
        &mut self.x_f16[..len]
    }

    fn ensure_x_padded(&mut self, len: usize) -> &mut [u16] {
        if self.x_padded.len() < len {
            self.x_padded.resize(len, 0);
        }
        &mut self.x_padded[..len]
    }

    fn ensure_y_f16(&mut self, len: usize) -> &mut [u16] {
        if self.y_f16.len() < len {
            self.y_f16.resize(len, 0);
        }
        &mut self.y_f16[..len]
    }

    fn ensure_x_tile_f16(&mut self, len: usize) -> &mut [u16] {
        if self.x_tile_f16.len() < len {
            self.x_tile_f16.resize(len, 0);
        }
        &mut self.x_tile_f16[..len]
    }

    fn ensure_w_tile_f16(&mut self, len: usize) -> &mut [u16] {
        if self.w_tile_f16.len() < len {
            self.w_tile_f16.resize(len, 0);
        }
        &mut self.w_tile_f16[..len]
    }
}

#[allow(dead_code)]
pub fn quant_graphs_enabled_from_val(val: Option<&str>) -> bool {
    val != Some("0")
}

#[allow(dead_code)]
pub fn quant_graphs_enabled() -> bool {
    quant_graphs_enabled_from_val(std::env::var("DUBU_NPU_QUANT_GRAPHS").ok().as_deref())
}

/// Unpack offset-8 sequential 4-bit weights `[rows, k_blocks, block_bytes]` and scales `[rows, k_blocks]`
/// into transposed `W4A16` OpenVINO `DequantizeLinear(axis=0)` inputs `W_q: i8 [cols, rows]` and
/// `W_scale: f16 [k_blocks, rows]`.
#[allow(dead_code)]
pub fn unpack_q4_to_w4a16_kn(
    w_q4_packed: &[u8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Result<(Vec<i8>, Vec<u16>)> {
    let bs = block_size.max(16);
    let k_blocks = cols.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let need_w = rows
        .checked_mul(k_blocks)
        .and_then(|v| v.checked_mul(block_bytes))
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(k_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 scale buffer size overflow".into()))?;
    if w_q4_packed.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q4 buffer too small for [{rows}x{cols}] block_size={bs}: got w={} (need {need_w}), s={} (need {need_s})",
            w_q4_packed.len(),
            w_scales_f16.len()
        )));
    }

    let mut w_q_kn = vec![0i8; cols * rows];
    let mut w_scale_kn = vec![0u16; k_blocks * rows];
    for r in 0..rows {
        for blk in 0..k_blocks {
            w_scale_kn[blk * rows + r] = w_scales_f16[r * k_blocks + blk];
            let k_start = blk * bs;
            let k_end = (k_start + bs).min(cols);
            for (within, c) in (k_start..k_end).enumerate() {
                let byte = w_q4_packed[(r * k_blocks + blk) * block_bytes + (within / 2)];
                let nib = if (within & 1) == 0 {
                    byte & 0x0F
                } else {
                    byte >> 4
                };
                w_q_kn[c * rows + r] = (nib as i32 - 8) as i8;
            }
        }
    }
    Ok((w_q_kn, w_scale_kn))
}

#[allow(dead_code)]
pub fn dequant_q4_packed_to_f16_kn(
    w_q4_packed: &[u8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Result<Vec<u16>> {
    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let block_bytes = (bs * 4).div_ceil(8);
    let need_w = rows
        .checked_mul(n_blocks)
        .and_then(|v| v.checked_mul(block_bytes))
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q4 scale buffer size overflow".into()))?;
    if w_q4_packed.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q4 buffer too small for [{rows}x{cols}] block_size={bs}"
        )));
    }

    let w_kn = crate::npu::backend::dequant_q4_packed_to_f16_kn_tiled(
        w_q4_packed,
        w_scales_f16,
        cols,
        rows,
        bs,
    );
    Ok(w_kn)
}

#[allow(dead_code)]
pub fn dequant_q8_to_f16_kn(
    w_q8: &[i8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Result<Vec<u16>> {
    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let need_w = rows
        .checked_mul(cols)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 scale buffer size overflow".into()))?;
    if w_q8.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q8 buffer too small for [{rows}x{cols}] block_size={bs}"
        )));
    }

    let w_kn = crate::npu::backend::dequant_q8_to_f16_kn_tiled(w_q8, w_scales_f16, cols, rows, bs);
    Ok(w_kn)
}

#[allow(dead_code)]
pub fn pack_w8_weights_per_channel_kn(
    w_q8: &[i8],
    w_scales_f16: &[u16],
    cols: usize,
    rows: usize,
    block_size: usize,
) -> Result<(Vec<i8>, Vec<u16>)> {
    use dubu_core::core::f32_to_f16_bits;

    let bs = block_size.max(16);
    let n_blocks = cols.div_ceil(bs);
    let need_w = rows
        .checked_mul(cols)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 weight buffer size overflow".into()))?;
    let need_s = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| NpuError::ShapeMismatch("Q8 scale buffer size overflow".into()))?;
    if w_q8.len() < need_w || w_scales_f16.len() < need_s {
        return Err(NpuError::ShapeMismatch(format!(
            "Q8 buffer too small for [{rows}x{cols}] block_size={bs}"
        )));
    }

    let mut w_q_kn = vec![0i8; cols * rows];
    let mut w_scale_n = vec![0u16; rows];
    if n_blocks == 1 {
        for r in 0..rows {
            w_scale_n[r] = w_scales_f16[r];
            let src_row = &w_q8[r * cols..(r + 1) * cols];
            for c in 0..cols {
                w_q_kn[c * rows + r] = src_row[c];
            }
        }
    } else {
        // Requantize block-scaled rows into per-output-channel INT8 for `DequantizeLinear(axis=1)`.
        for r in 0..rows {
            let src_row = &w_q8[r * cols..(r + 1) * cols];
            let s_row = &w_scales_f16[r * n_blocks..(r + 1) * n_blocks];
            let mut max_abs = 0.0f32;
            for (c, &q) in src_row.iter().enumerate() {
                let d = f16_bits_to_f32(s_row[c / bs]);
                max_abs = max_abs.max((d * (q as f32)).abs());
            }
            if max_abs > 0.0 && max_abs.is_finite() {
                let s_bits = f32_to_f16_bits(max_abs / 127.0).clamp(1, 0x7BFF);
                let inv = 1.0 / f16_bits_to_f32(s_bits);
                w_scale_n[r] = s_bits;
                for (c, &q) in src_row.iter().enumerate() {
                    let v = f16_bits_to_f32(s_row[c / bs]) * (q as f32);
                    w_q_kn[c * rows + r] = (v * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
    }
    Ok((w_q_kn, w_scale_n))
}

#[allow(dead_code)]
pub fn quantize_activations_per_row_i8(
    x_f32: &[f32],
    m: usize,
    bucket_m: usize,
    k: usize,
) -> (Vec<i8>, Vec<u16>) {
    use dubu_core::core::f32_to_f16_bits;

    let mut x_q = vec![0i8; bucket_m * k];
    let mut x_scale = vec![0u16; bucket_m];
    for r in 0..m {
        let src = &x_f32[r * k..(r + 1) * k];
        let max_abs = src.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        if max_abs > 0.0 && max_abs.is_finite() {
            let s_bits = f32_to_f16_bits(max_abs / 127.0).clamp(1, 0x7BFF);
            let inv = 1.0 / f16_bits_to_f32(s_bits);
            x_scale[r] = s_bits;
            let dst = &mut x_q[r * k..(r + 1) * k];
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    (x_q, x_scale)
}

/// Discover a dynamically loadable OpenVINO C runtime (`openvino_c.dll` on Windows,
/// `libopenvino_c.so` on Linux) from standard environment variables and install locations.
pub fn discover_openvino_c_lib() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        discover_openvino_c_lib_windows()
    }
    #[cfg(target_os = "linux")]
    {
        discover_openvino_c_lib_linux()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        None
    }
}

#[cfg(target_os = "windows")]
fn normalize_win_path(path: &Path) -> PathBuf {
    // `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR)` rejects forward slashes on Windows.
    PathBuf::from(path.to_string_lossy().replace('/', "\\"))
}

#[cfg(target_os = "windows")]
fn discover_openvino_c_lib_windows() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for env_key in ["DUBU_OPENVINO_C_DLL", "DUBU_OPENVINO_C_LIB"] {
        if let Ok(val) = std::env::var(env_key)
            && !val.is_empty()
        {
            candidates.push(normalize_win_path(Path::new(&val)));
        }
    }
    for dir in crate::npu::deps::npu_runtime_search_dirs(dubu_core::core::NpuVendor::IntelNpu) {
        let d = normalize_win_path(&dir);
        candidates.push(d.join("openvino_c.dll"));
        candidates.push(d.join(r"runtime\bin\intel64\Release\openvino_c.dll"));
    }
    if let Ok(ov_dir) = std::env::var("OPENVINO_DIR")
        && !ov_dir.is_empty()
    {
        let root = normalize_win_path(Path::new(&ov_dir));
        for sub in [
            r"runtime\bin\intel64\Release\openvino_c.dll",
            r"runtime\bin\intel64\openvino_c.dll",
            r"bin\intel64\Release\openvino_c.dll",
            r"bin\openvino_c.dll",
            "openvino_c.dll",
        ] {
            candidates.push(root.join(sub));
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("openvino_c.dll"));
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let p = dir.join("openvino_c.dll");
            if p.is_file() {
                candidates.push(p);
            }
        }
    }
    for base in [
        PathBuf::from(r"C:\Program Files (x86)\Intel"),
        PathBuf::from(r"C:\Program Files\Intel"),
    ] {
        if let Ok(entries) = std::fs::read_dir(&base) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_dir()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.to_ascii_lowercase().contains("openvino"))
                })
                .collect();
            dirs.sort();
            dirs.reverse();
            for d in dirs {
                candidates.push(d.join(r"runtime\bin\intel64\Release\openvino_c.dll"));
                candidates.push(d.join(r"bin\openvino_c.dll"));
            }
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.is_empty()
    {
        let local_p = PathBuf::from(&local);
        candidates.push(local_p.join(r"dubu\openvino\runtime\bin\intel64\Release\openvino_c.dll"));
        candidates
            .push(local_p.join(r"Programs\OpenVINO\runtime\bin\intel64\Release\openvino_c.dll"));
        let py_base = local_p.join(r"Programs\Python");
        if let Ok(entries) = std::fs::read_dir(&py_base) {
            for e in entries.filter_map(|e| e.ok()) {
                candidates.push(
                    e.path()
                        .join(r"Lib\site-packages\openvino\libs\openvino_c.dll"),
                );
            }
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[cfg(target_os = "linux")]
fn discover_openvino_c_lib_linux() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for env_key in ["DUBU_OPENVINO_C_LIB", "DUBU_OPENVINO_C_DLL"] {
        if let Ok(val) = std::env::var(env_key)
            && !val.is_empty()
        {
            candidates.push(PathBuf::from(val));
        }
    }
    for dir in crate::npu::deps::npu_runtime_search_dirs(dubu_core::core::NpuVendor::IntelNpu) {
        candidates.push(dir.join("libopenvino_c.so"));
        candidates.push(dir.join("runtime/lib/intel64/libopenvino_c.so"));
    }
    if let Ok(ov_dir) = std::env::var("OPENVINO_DIR")
        && !ov_dir.is_empty()
    {
        let root = PathBuf::from(ov_dir);
        for sub in [
            "runtime/lib/intel64/libopenvino_c.so",
            "lib/intel64/libopenvino_c.so",
            "lib/libopenvino_c.so",
            "libopenvino_c.so",
        ] {
            candidates.push(root.join(sub));
        }
    }
    for sys in [
        "/opt/intel/openvino/runtime/lib/intel64/libopenvino_c.so",
        "/usr/lib/x86_64-linux-gnu/libopenvino_c.so",
        "/usr/lib64/libopenvino_c.so",
        "/usr/local/lib/libopenvino_c.so",
    ] {
        candidates.push(PathBuf::from(sys));
    }
    if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
        return Some(found);
    }
    // Check default dynamic linker search path for system-installed `libopenvino_c.so`.
    for soname in [
        "libopenvino_c.so",
        "libopenvino_c.so.2026",
        "libopenvino_c.so.2025",
    ] {
        if let Ok(cstr) = std::ffi::CString::new(soname) {
            // SAFETY: `cstr` is a valid NUL-terminated library name.
            let h = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
            if !h.is_null() {
                unsafe {
                    libc::dlclose(h);
                }
                return Some(PathBuf::from(soname));
            }
        }
    }
    None
}

/// Probe whether `lib_path` exposes a live OpenVINO `"NPU"` device. Never panics.
pub fn probe_openvino_npu_device(lib_path: &Path) -> Option<IntelOpenVinoDeviceInfo> {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        openvino_npu::probe_live_npu_device(lib_path)
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = lib_path;
        None
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use openvino_npu::IntelOpenVinoNpuExecutor;

#[cfg(any(target_os = "windows", target_os = "linux"))]
mod openvino_npu {
    use std::collections::HashMap;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use rayon::prelude::*;

    use super::{
        INTEL_STATIC_TILE_LARGE, IntelOpenVinoDeviceInfo, IntelScratchBuffers,
        OvWrapperOverheadStats, dequant_q4_packed_to_f16_kn, dequant_q8_to_f16_kn,
        discover_openvino_c_lib, pack_w8_weights_per_channel_kn, plan_intel_kn_tiles,
        quant_graphs_enabled, quantize_activations_per_row_i8, unpack_q4_to_w4a16_kn,
    };
    use crate::npu::backend::GemmExecutor;
    use crate::npu::cache::{ArtifactCache, ArtifactKey, CompiledArtifact};
    use crate::npu::error::{NpuError, Result};
    use crate::npu::onnx_proto::{
        build_fp16_dual_matmul_model, build_fp16_matmul_model, build_w4a16_dequant_matmul_model,
        build_w8a8_matmul_model,
    };
    use dubu_core::core::{DType, f16_bits_to_f32, f32_to_f16_bits};

    const OV_STATUS_OK: c_int = 0;
    const OV_ELEMENT_F16: c_int = 3;
    const OV_ELEMENT_I8: c_int = 7;

    const INTEL_MATMUL_BUCKETS: &[usize] = &[32, 64, 128, 256];

    /// Direct graph dispatch is only used when the planner resolves a single exact static slice
    /// (2048/4096 in default auto mode, or the legacy <=5376 exact shape behind `legacy5376`).
    #[inline]
    fn can_run_direct(k: usize, n: usize) -> bool {
        plan_intel_kn_tiles(k, n).is_identity_single()
    }

    /// Accumulate a deterministic f32 tile into `acc` in fixed row/column order.
    #[inline]
    fn accumulate_f16_tile_into_f32(
        y_tile: &[u16],
        y_stride: usize,
        acc: &mut [f32],
        acc_stride: usize,
        row0: usize,
        col0: usize,
        rows: usize,
        cols: usize,
    ) {
        for r in 0..rows {
            let src = &y_tile[r * y_stride..r * y_stride + cols];
            let dst =
                &mut acc[(row0 + r) * acc_stride + col0..(row0 + r) * acc_stride + col0 + cols];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += f16_bits_to_f32(s);
            }
        }
    }

    #[allow(dead_code)]
    const _: () = assert!(INTEL_STATIC_TILE_LARGE <= 4096);

    #[inline]
    fn current_power_profile_id() -> u8 {
        match crate::npu::backend::active_npu_power_profile() {
            dubu_core::core::NpuPowerProfile::Eco => 0,
            dubu_core::core::NpuPowerProfile::MaxEfficiency => 1,
            dubu_core::core::NpuPowerProfile::Balanced => 2,
            dubu_core::core::NpuPowerProfile::MaxPerf => 3,
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct OvShape {
        rank: i64,
        dims: *mut i64,
    }

    #[repr(C)]
    struct OvAvailableDevices {
        devices: *mut *mut c_char,
        size: usize,
    }

    #[repr(C)]
    struct OvProperty {
        key: *const c_char,
        value: *const c_char,
    }

    type OvCoreCreateFn = unsafe extern "C" fn(core: *mut *mut c_void) -> c_int;
    type OvCoreFreeFn = unsafe extern "C" fn(core: *mut c_void);
    type OvCoreGetAvailableDevicesFn =
        unsafe extern "C" fn(core: *const c_void, devices: *mut OvAvailableDevices) -> c_int;
    type OvAvailableDevicesFreeFn = unsafe extern "C" fn(devices: *mut OvAvailableDevices);
    type OvCoreGetPropertyFn = unsafe extern "C" fn(
        core: *const c_void,
        device_name: *const c_char,
        property_key: *const c_char,
        property_value: *mut *mut c_char,
    ) -> c_int;
    type OvFreeFn = unsafe extern "C" fn(content: *const c_char);
    type OvGetErrorInfoFn = unsafe extern "C" fn(status: c_int) -> *const c_char;
    type OvGetLastErrMsgFn = unsafe extern "C" fn() -> *const c_char;
    type OvCoreReadModelFromMemoryBufferFn = unsafe extern "C" fn(
        core: *const c_void,
        model_str: *const c_char,
        str_len: usize,
        weights: *const c_void,
        model: *mut *mut c_void,
    ) -> c_int;
    type OvModelFreeFn = unsafe extern "C" fn(model: *mut c_void);
    type OvCoreCompileModelZeroPropsFn = unsafe extern "C" fn(
        core: *const c_void,
        model: *const c_void,
        device_name: *const c_char,
        property_args_size: usize,
        compiled_model: *mut *mut c_void,
    ) -> c_int;
    type OvCoreCompileModelPropsFn = unsafe extern "C" fn(
        core: *const c_void,
        model: *const c_void,
        device_name: *const c_char,
        num_properties: usize,
        properties: *const OvProperty,
        compiled_model: *mut *mut c_void,
    ) -> c_int;
    type OvCompiledModelExportFn = unsafe extern "C" fn(
        compiled_model: *const c_void,
        export_model_path: *const c_char,
    ) -> c_int;
    type OvCoreImportModelFn = unsafe extern "C" fn(
        core: *const c_void,
        content: *const c_char,
        content_size: usize,
        device_name: *const c_char,
        compiled_model: *mut *mut c_void,
    ) -> c_int;
    type OvCompiledModelFreeFn = unsafe extern "C" fn(compiled_model: *mut c_void);
    type OvCompiledModelCreateInferRequestFn = unsafe extern "C" fn(
        compiled_model: *const c_void,
        infer_request: *mut *mut c_void,
    ) -> c_int;
    type OvInferRequestFreeFn = unsafe extern "C" fn(infer_request: *mut c_void);
    type OvInferRequestSetInputTensorByIndexFn = unsafe extern "C" fn(
        infer_request: *mut c_void,
        idx: usize,
        tensor: *const c_void,
    ) -> c_int;
    type OvInferRequestSetOutputTensorByIndexFn = unsafe extern "C" fn(
        infer_request: *mut c_void,
        idx: usize,
        tensor: *const c_void,
    ) -> c_int;
    type OvInferRequestGetOutputTensorByIndexFn = unsafe extern "C" fn(
        infer_request: *const c_void,
        idx: usize,
        tensor: *mut *mut c_void,
    ) -> c_int;
    type OvInferRequestInferFn = unsafe extern "C" fn(infer_request: *mut c_void) -> c_int;
    type OvTensorCreateFromHostPtrFn = unsafe extern "C" fn(
        elem_type: c_int,
        shape: OvShape,
        host_ptr: *mut c_void,
        tensor: *mut *mut c_void,
    ) -> c_int;
    type OvTensorDataFn =
        unsafe extern "C" fn(tensor: *const c_void, data: *mut *mut c_void) -> c_int;
    type OvTensorFreeFn = unsafe extern "C" fn(tensor: *mut c_void);

    #[cfg(target_os = "windows")]
    struct DynLib {
        dll: crate::npu::win_dll::WinDll,
        _dep_dlls: Vec<crate::npu::win_dll::WinDll>,
    }

    #[cfg(target_os = "windows")]
    impl DynLib {
        fn open(path: &Path) -> Result<Self> {
            let norm_path = super::normalize_win_path(path);
            // Preload sibling Intel TBB (`tbb12.dll`) and core `openvino.dll` when loading from
            // an extracted OpenVINO toolkit tree without requiring PATH edits.
            let mut dep_dlls = Vec::new();
            if let Some(bin_dir) = norm_path.parent() {
                let mut tbb_candidates = vec![bin_dir.join("tbb12.dll")];
                if let Some(rt_dir) = bin_dir
                    .parent()
                    .and_then(Path::parent)
                    .and_then(Path::parent)
                {
                    tbb_candidates.push(rt_dir.join(r"3rdparty\tbb\bin\tbb12.dll"));
                }
                for cand in tbb_candidates {
                    if cand.is_file()
                        && let Ok(dep) = crate::npu::win_dll::WinDll::open(&cand, true)
                    {
                        dep_dlls.push(dep);
                        break;
                    }
                }
                let core_dll = bin_dir.join("openvino.dll");
                if core_dll.is_file()
                    && let Ok(dep) = crate::npu::win_dll::WinDll::open(&core_dll, true)
                {
                    dep_dlls.push(dep);
                }
            }
            let dll = crate::npu::win_dll::WinDll::open(&norm_path, true).map_err(|code| {
                NpuError::RuntimeLoad(format!(
                    "failed to load {} (Win32 error {code})",
                    norm_path.display()
                ))
            })?;
            Ok(Self {
                dll,
                _dep_dlls: dep_dlls,
            })
        }

        fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
            self.dll.symbol(name)
        }
    }

    #[cfg(target_os = "linux")]
    struct DynLib {
        handle: *mut c_void,
    }

    #[cfg(target_os = "linux")]
    impl DynLib {
        fn open(path: &Path) -> Result<Self> {
            let cstr = CString::new(path.to_string_lossy().as_bytes())
                .map_err(|_| NpuError::RuntimeLoad("invalid library path".into()))?;
            // SAFETY: `cstr` is a valid NUL-terminated path/soname.
            let handle = unsafe { libc::dlopen(cstr.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if handle.is_null() {
                let msg = unsafe {
                    let err = libc::dlerror();
                    if err.is_null() {
                        "dlopen failed".to_owned()
                    } else {
                        CStr::from_ptr(err).to_string_lossy().into_owned()
                    }
                };
                return Err(NpuError::RuntimeLoad(format!(
                    "failed to load {}: {msg}",
                    path.display()
                )));
            }
            Ok(Self { handle })
        }

        fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
            // SAFETY: `self.handle` is a valid dlopen handle and `name` is NUL-terminated.
            let sym = unsafe { libc::dlsym(self.handle, name.as_ptr()) };
            (!sym.is_null()).then_some(sym)
        }
    }

    #[cfg(target_os = "linux")]
    impl Drop for DynLib {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    libc::dlclose(self.handle);
                }
            }
        }
    }

    // SAFETY: dynamic library handle and resolved OpenVINO C entrypoints are process-global immutable.
    unsafe impl Send for DynLib {}
    unsafe impl Sync for DynLib {}

    struct OvFns {
        _lib: DynLib,
        core_create: OvCoreCreateFn,
        core_free: OvCoreFreeFn,
        get_available_devices: OvCoreGetAvailableDevicesFn,
        available_devices_free: OvAvailableDevicesFreeFn,
        get_property: Option<OvCoreGetPropertyFn>,
        ov_free: Option<OvFreeFn>,
        get_error_info: Option<OvGetErrorInfoFn>,
        get_last_err_msg: Option<OvGetLastErrMsgFn>,
        read_model_from_memory_buffer: OvCoreReadModelFromMemoryBufferFn,
        model_free: OvModelFreeFn,
        compile_model_zero_props: OvCoreCompileModelZeroPropsFn,
        compile_model_props: Option<OvCoreCompileModelPropsFn>,
        export_model: Option<OvCompiledModelExportFn>,
        import_model: Option<OvCoreImportModelFn>,
        compiled_model_free: OvCompiledModelFreeFn,
        create_infer_request: OvCompiledModelCreateInferRequestFn,
        infer_request_free: OvInferRequestFreeFn,
        set_input_tensor_by_index: OvInferRequestSetInputTensorByIndexFn,
        set_output_tensor_by_index: Option<OvInferRequestSetOutputTensorByIndexFn>,
        get_output_tensor_by_index: OvInferRequestGetOutputTensorByIndexFn,
        infer: OvInferRequestInferFn,
        tensor_create_from_host_ptr: OvTensorCreateFromHostPtrFn,
        tensor_data: OvTensorDataFn,
        tensor_free: OvTensorFreeFn,
        has_remote_context_usm: bool,
    }

    // SAFETY: OpenVINO C API function pointers are process-global immutable entrypoints.
    unsafe impl Send for OvFns {}
    unsafe impl Sync for OvFns {}

    impl OvFns {
        fn load(path: &Path) -> Result<Self> {
            let lib = DynLib::open(path)?;

            unsafe fn req<T: Copy>(lib: &DynLib, name: &CStr) -> Result<T> {
                let p = lib.symbol(name).ok_or_else(|| {
                    NpuError::RuntimeLoad(format!(
                        "OpenVINO C symbol {} missing",
                        name.to_string_lossy()
                    ))
                })?;
                Ok(unsafe { core::mem::transmute_copy(&p) })
            }

            unsafe fn opt<T: Copy>(lib: &DynLib, name: &CStr) -> Option<T> {
                lib.symbol(name)
                    .map(|p| unsafe { core::mem::transmute_copy(&p) })
            }

            unsafe {
                Ok(Self {
                    core_create: req(&lib, c"ov_core_create")?,
                    core_free: req(&lib, c"ov_core_free")?,
                    get_available_devices: req(&lib, c"ov_core_get_available_devices")?,
                    available_devices_free: req(&lib, c"ov_available_devices_free")?,
                    get_property: opt(&lib, c"ov_core_get_property"),
                    ov_free: opt(&lib, c"ov_free"),
                    get_error_info: opt(&lib, c"ov_get_error_info"),
                    get_last_err_msg: opt(&lib, c"ov_get_last_err_msg"),
                    read_model_from_memory_buffer: req(
                        &lib,
                        c"ov_core_read_model_from_memory_buffer",
                    )?,
                    model_free: req(&lib, c"ov_model_free")?,
                    compile_model_zero_props: req(&lib, c"ov_core_compile_model")?,
                    compile_model_props: opt(&lib, c"ov_core_compile_model_props"),
                    export_model: opt(&lib, c"ov_compiled_model_export_model"),
                    import_model: opt(&lib, c"ov_core_import_model"),
                    compiled_model_free: req(&lib, c"ov_compiled_model_free")?,
                    create_infer_request: req(&lib, c"ov_compiled_model_create_infer_request")?,
                    infer_request_free: req(&lib, c"ov_infer_request_free")?,
                    set_input_tensor_by_index: req(
                        &lib,
                        c"ov_infer_request_set_input_tensor_by_index",
                    )?,
                    set_output_tensor_by_index: opt(
                        &lib,
                        c"ov_infer_request_set_output_tensor_by_index",
                    ),
                    get_output_tensor_by_index: req(
                        &lib,
                        c"ov_infer_request_get_output_tensor_by_index",
                    )?,
                    infer: req(&lib, c"ov_infer_request_infer")?,
                    tensor_create_from_host_ptr: req(&lib, c"ov_tensor_create_from_host_ptr")?,
                    tensor_data: req(&lib, c"ov_tensor_data")?,
                    tensor_free: req(&lib, c"ov_tensor_free")?,
                    has_remote_context_usm: lib.symbol(c"ov_core_create_context").is_some()
                        && lib.symbol(c"ov_remote_context_create_tensor").is_some(),
                    _lib: lib,
                })
            }
        }

        fn check(&self, status: c_int, context: &str) -> Result<()> {
            if status == OV_STATUS_OK {
                return Ok(());
            }
            let code_str = self
                .get_error_info
                .and_then(|f| {
                    let p = unsafe { f(status) };
                    (!p.is_null())
                        .then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
                })
                .unwrap_or_else(|| format!("status={status}"));
            let detail = self
                .get_last_err_msg
                .and_then(|f| {
                    let p = unsafe { f() };
                    (!p.is_null())
                        .then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
                })
                .unwrap_or_default();
            if detail.is_empty() {
                Err(NpuError::ExecutionFailed(format!("{context}: {code_str}")))
            } else {
                Err(NpuError::ExecutionFailed(format!(
                    "{context}: {code_str} ({detail})"
                )))
            }
        }

        fn query_npu_info(&self, core: *mut c_void) -> Option<IntelOpenVinoDeviceInfo> {
            let mut devs = OvAvailableDevices {
                devices: core::ptr::null_mut(),
                size: 0,
            };
            let rc = unsafe { (self.get_available_devices)(core, &raw mut devs) };
            if rc != OV_STATUS_OK {
                return None;
            }
            let mut has_npu = false;
            if !devs.devices.is_null() {
                for i in 0..devs.size {
                    let ptr = unsafe { *devs.devices.add(i) };
                    if !ptr.is_null() {
                        let name = unsafe { CStr::from_ptr(ptr) }.to_string_lossy();
                        if name == "NPU" || name.starts_with("NPU.") {
                            has_npu = true;
                            break;
                        }
                    }
                }
            }
            unsafe { (self.available_devices_free)(&raw mut devs) };
            if !has_npu {
                return None;
            }

            let get_prop = |key: &CStr| -> Option<String> {
                let get_fn = self.get_property?;
                let mut val: *mut c_char = core::ptr::null_mut();
                let rc = unsafe { get_fn(core, c"NPU".as_ptr(), key.as_ptr(), &raw mut val) };
                if rc != OV_STATUS_OK || val.is_null() {
                    return None;
                }
                let s = unsafe { CStr::from_ptr(val) }
                    .to_string_lossy()
                    .trim()
                    .to_owned();
                if let Some(free_fn) = self.ov_free {
                    unsafe { free_fn(val) };
                }
                (!s.is_empty()).then_some(s)
            };

            let full_device_name =
                get_prop(c"FULL_DEVICE_NAME").unwrap_or_else(|| "Intel NPU".to_owned());
            let driver_version = get_prop(c"NPU_DRIVER_VERSION");
            let total_mem_bytes =
                get_prop(c"NPU_DEVICE_TOTAL_MEM_SIZE").and_then(|s| s.parse::<u64>().ok());

            Some(IntelOpenVinoDeviceInfo {
                full_device_name,
                driver_version,
                total_mem_bytes,
                has_remote_context_usm: self.has_remote_context_usm,
            })
        }
    }

    struct OvCoreHandle {
        core: *mut c_void,
        fns: Arc<OvFns>,
    }

    unsafe impl Send for OvCoreHandle {}
    unsafe impl Sync for OvCoreHandle {}

    impl Drop for OvCoreHandle {
        fn drop(&mut self) {
            if !self.core.is_null() {
                unsafe { (self.fns.core_free)(self.core) };
            }
        }
    }

    struct OvCompiledModelHandle {
        compiled: *mut c_void,
        fns: Arc<OvFns>,
    }

    unsafe impl Send for OvCompiledModelHandle {}
    unsafe impl Sync for OvCompiledModelHandle {}

    impl Drop for OvCompiledModelHandle {
        fn drop(&mut self) {
            if !self.compiled.is_null() {
                unsafe { (self.fns.compiled_model_free)(self.compiled) };
            }
        }
    }

    struct OvInferRequestHandle {
        req: *mut c_void,
        fns: Arc<OvFns>,
    }

    unsafe impl Send for OvInferRequestHandle {}
    unsafe impl Sync for OvInferRequestHandle {}

    impl Drop for OvInferRequestHandle {
        fn drop(&mut self) {
            if !self.req.is_null() {
                unsafe { (self.fns.infer_request_free)(self.req) };
            }
        }
    }

    /// Owns a stable heap-allocated FP16 buffer and its pre-bound `ov_tensor_t`.
    /// Field drop order is load-bearing: `tensor` drops (`ov_tensor_free`) BEFORE `backing` frees!
    struct BoundF16HostTensor {
        tensor: OvTensorGuard,
        backing: Box<[u16]>,
    }

    // SAFETY: only accessed under `OvCompiledSession::state` Mutex; `backing` is a heap Box whose
    // address stays fixed and outlives `tensor` by Rust declaration-order drop semantics.
    unsafe impl Send for BoundF16HostTensor {}

    impl BoundF16HostTensor {
        fn new(fns: &Arc<OvFns>, rows: usize, cols: usize) -> Result<Self> {
            let mut backing = vec![0u16; rows * cols].into_boxed_slice();
            let mut dims = [rows as i64, cols as i64];
            let shape = OvShape {
                rank: 2,
                dims: dims.as_mut_ptr(),
            };
            let mut raw: *mut c_void = core::ptr::null_mut();
            let rc = unsafe {
                (fns.tensor_create_from_host_ptr)(
                    OV_ELEMENT_F16,
                    shape,
                    backing.as_mut_ptr().cast::<c_void>(),
                    &raw mut raw,
                )
            };
            fns.check(rc, "ov_tensor_create_from_host_ptr(bound)")?;
            if raw.is_null() {
                return Err(NpuError::ExecutionFailed(
                    "ov_tensor_create_from_host_ptr returned null".into(),
                ));
            }
            Ok(Self {
                tensor: OvTensorGuard {
                    tensor: raw,
                    fns: Arc::clone(fns),
                },
                backing,
            })
        }
    }

    struct SessionHostBuffers {
        x: BoundF16HostTensor,
        w0: BoundF16HostTensor,
        w1: Option<BoundF16HostTensor>,
        y0: Option<BoundF16HostTensor>,
        y1: Option<BoundF16HostTensor>,
    }

    /// Field order is load-bearing: `infer_req` drops BEFORE `host_bufs` frees bound tensors and backings.
    struct OvCompiledSessionState {
        infer_req: OvInferRequestHandle,
        host_bufs: Option<SessionHostBuffers>,
    }

    /// Cached OpenVINO compiled model + reusable infer request + persistent pre-bound host buffers.
    /// Field order is load-bearing: `state` drops BEFORE `_compiled`.
    struct OvCompiledSession {
        state: Mutex<OvCompiledSessionState>,
        _compiled: OvCompiledModelHandle,
    }

    struct OvTensorGuard {
        tensor: *mut c_void,
        fns: Arc<OvFns>,
    }

    impl Drop for OvTensorGuard {
        fn drop(&mut self) {
            if !self.tensor.is_null() {
                unsafe { (self.fns.tensor_free)(self.tensor) };
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    enum SessionKind {
        Single,
        Dual,
        Q4A16 { block_size: usize },
        W8A8,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct SessionKey {
        kind: SessionKind,
        m: usize,
        k: usize,
        n: usize,
        perf_profile: u8,
    }

    static SHARED_OV_FNS: OnceLock<Arc<OvFns>> = OnceLock::new();
    static SHARED_OV_CORE: OnceLock<Arc<OvCoreHandle>> = OnceLock::new();
    static SHARED_OV_INFO: OnceLock<IntelOpenVinoDeviceInfo> = OnceLock::new();
    static EXPORT_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    pub(super) fn probe_live_npu_device(lib_path: &Path) -> Option<IntelOpenVinoDeviceInfo> {
        if let Some(info) = SHARED_OV_INFO.get() {
            return Some(info.clone());
        }
        let fns = if let Some(existing) = SHARED_OV_FNS.get() {
            Arc::clone(existing)
        } else {
            Arc::new(OvFns::load(lib_path).ok()?)
        };
        let core_handle = if let Some(existing) = SHARED_OV_CORE.get() {
            Arc::clone(existing)
        } else {
            let mut core: *mut c_void = core::ptr::null_mut();
            if unsafe { (fns.core_create)(&raw mut core) } != OV_STATUS_OK || core.is_null() {
                return None;
            }
            Arc::new(OvCoreHandle {
                core,
                fns: Arc::clone(&fns),
            })
        };
        let info = fns.query_npu_info(core_handle.core)?;
        if SHARED_OV_INFO.set(info.clone()).is_ok() {
            tracing::info!(
                device = %info.full_device_name,
                driver = ?info.driver_version,
                mem_bytes = ?info.total_mem_bytes,
                has_remote_context_usm = info.has_remote_context_usm,
                "probed Intel OpenVINO NPU device"
            );
        }
        let _ = SHARED_OV_FNS.set(fns);
        let _ = SHARED_OV_CORE.set(core_handle);
        Some(info)
    }

    /// Live Intel NPU GEMM executor backed by dynamically loaded OpenVINO C runtime (`openvino_c`).
    ///
    /// Compiles pure-Rust ONNX IR v9 / opset 19 FP16 single and dual MatMul graphs directly onto
    /// OpenVINO `"NPU"` (with `PERFORMANCE_HINT=LATENCY`, `NPU_TURBO=YES`), persists compiled blobs
    /// in [`ArtifactCache`], and tiles large LLM FFN dimensions cleanly onto canonical static shapes.
    ///
    /// Note: Field order is load-bearing — `sessions` MUST drop BEFORE `core`, which drops BEFORE `fns`.
    pub struct IntelOpenVinoNpuExecutor {
        sessions: Mutex<HashMap<SessionKey, Arc<OvCompiledSession>>>,
        scratch: Mutex<IntelScratchBuffers>,
        overhead: Mutex<OvWrapperOverheadStats>,
        core: Arc<OvCoreHandle>,
        fns: Arc<OvFns>,
        device_info: IntelOpenVinoDeviceInfo,
        hw_fingerprint: String,
        cache: ArtifactCache,
        quant_q4_unsupported: AtomicBool,
        quant_q8_unsupported: AtomicBool,
    }

    impl IntelOpenVinoNpuExecutor {
        pub fn try_new(
            lib_hint: Option<&Path>,
            hw_fingerprint: Option<String>,
            cache_dir: Option<PathBuf>,
        ) -> Result<Self> {
            let fns = if let Some(existing) = SHARED_OV_FNS.get() {
                Arc::clone(existing)
            } else {
                let lib_path = lib_hint
                    .filter(|p| p.is_file())
                    .map(Path::to_path_buf)
                    .or_else(discover_openvino_c_lib)
                    .ok_or_else(|| {
                        NpuError::RuntimeLoad(
                            "OpenVINO C runtime (openvino_c.dll / libopenvino_c.so) not found; set OPENVINO_DIR"
                                .into(),
                        )
                    })?;
                let loaded = Arc::new(OvFns::load(&lib_path)?);
                let _ = SHARED_OV_FNS.set(Arc::clone(&loaded));
                SHARED_OV_FNS.get().map(Arc::clone).unwrap_or(loaded)
            };

            let core = if let Some(existing) = SHARED_OV_CORE.get() {
                Arc::clone(existing)
            } else {
                let mut raw_core: *mut c_void = core::ptr::null_mut();
                let rc = unsafe { (fns.core_create)(&raw mut raw_core) };
                fns.check(rc, "ov_core_create")?;
                if raw_core.is_null() {
                    return Err(NpuError::RuntimeLoad(
                        "ov_core_create returned null core handle".into(),
                    ));
                }
                let handle = Arc::new(OvCoreHandle {
                    core: raw_core,
                    fns: Arc::clone(&fns),
                });
                let _ = SHARED_OV_CORE.set(Arc::clone(&handle));
                SHARED_OV_CORE.get().map(Arc::clone).unwrap_or(handle)
            };

            let device_info = if let Some(existing) = SHARED_OV_INFO.get() {
                existing.clone()
            } else {
                let probed = fns.query_npu_info(core.core).ok_or_else(|| {
                    NpuError::Unavailable(
                        "OpenVINO runtime loaded, but no live \"NPU\" device is available".into(),
                    )
                })?;
                if SHARED_OV_INFO.set(probed.clone()).is_ok() {
                    tracing::info!(
                        device = %probed.full_device_name,
                        driver = ?probed.driver_version,
                        mem_bytes = ?probed.total_mem_bytes,
                        has_remote_context_usm = probed.has_remote_context_usm,
                        "probed Intel OpenVINO NPU device"
                    );
                }
                probed
            };

            let resolved_fp = hw_fingerprint.unwrap_or_else(|| {
                format!(
                    "intel-ov-npu-{}-{}",
                    device_info.full_device_name,
                    device_info.driver_version.as_deref().unwrap_or("unknown")
                )
            });
            let resolved_cache_dir = cache_dir.unwrap_or_else(ArtifactCache::default_cache_dir);

            Ok(Self {
                sessions: Mutex::new(HashMap::new()),
                scratch: Mutex::new(IntelScratchBuffers::default()),
                overhead: Mutex::new(OvWrapperOverheadStats::default()),
                core,
                fns,
                device_info,
                hw_fingerprint: resolved_fp,
                cache: ArtifactCache::new(resolved_cache_dir),
                quant_q4_unsupported: AtomicBool::new(false),
                quant_q8_unsupported: AtomicBool::new(false),
            })
        }

        pub fn device_info(&self) -> &IntelOpenVinoDeviceInfo {
            &self.device_info
        }

        /// Cumulative OpenVINO wrapper overhead counters (pack/copy, infer, unpack/stitch).
        pub fn ov_wrapper_overhead_stats(&self) -> OvWrapperOverheadStats {
            *self
                .overhead
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        /// Reset wrapper overhead counters for a clean benchmark window on win02.
        pub fn reset_ov_wrapper_overhead_stats(&self) {
            *self
                .overhead
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                OvWrapperOverheadStats::default();
        }

        /// Formatted wrapper overhead telemetry line (also emitted under `DUBU_NPU_PROFILE=1`).
        pub fn ov_wrapper_overhead_telemetry(&self) -> String {
            self.ov_wrapper_overhead_stats().telemetry_line()
        }

        fn record_ov_tile(&self, pack_ns: u64, infer_ns: u64, unpack_ns: u64) {
            self.overhead
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .record_tile(pack_ns, infer_ns, unpack_ns);
        }

        fn add_ov_pack_ns(&self, ns: u64) {
            self.overhead
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .add_pack_ns(ns);
        }

        fn add_ov_unpack_ns(&self, ns: u64) {
            self.overhead
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .add_unpack_ns(ns);
        }

        fn select_m_bucket(m: usize) -> usize {
            INTEL_MATMUL_BUCKETS
                .iter()
                .copied()
                .find(|&b| b >= m)
                .unwrap_or(256)
        }

        fn artifact_key(&self, key: SessionKey) -> ArtifactKey {
            let ptag = match key.perf_profile {
                0 => "eco",
                1 => "maxeff",
                3 => "maxperf",
                _ => "balanced",
            };
            let (model_sha256, quant_tag) = match key.kind {
                SessionKind::Single => (
                    format!("intel_ov_mm_{ptag}_m{}_k{}_n{}", key.m, key.k, key.n),
                    "f16",
                ),
                SessionKind::Dual => (
                    format!("intel_ov_dual_{ptag}_m{}_k{}_n{}", key.m, key.k, key.n),
                    "f16",
                ),
                SessionKind::Q4A16 { block_size } => (
                    format!(
                        "intel_ov_q4a16_{ptag}_bs{block_size}_m{}_k{}_n{}",
                        key.m, key.k, key.n
                    ),
                    "q4a16",
                ),
                SessionKind::W8A8 => (
                    format!("intel_ov_w8a8_{ptag}_m{}_k{}_n{}", key.m, key.k, key.n),
                    "w8a8",
                ),
            };
            ArtifactKey {
                model_sha256,
                hw_fingerprint: self.hw_fingerprint.clone(),
                shape_bucket: format!("m{}_k{}_n{}", key.m, key.k, key.n),
                quant_tag: quant_tag.to_owned(),
            }
        }

        fn try_import_cached(&self, art_key: &ArtifactKey) -> Option<OvCompiledModelHandle> {
            let import_fn = self.fns.import_model?;
            let artifact = self.cache.get(art_key).ok()??;
            if artifact.payload.is_empty() {
                return None;
            }
            let mut compiled: *mut c_void = core::ptr::null_mut();
            let rc = unsafe {
                import_fn(
                    self.core.core,
                    artifact.payload.as_ptr().cast::<c_char>(),
                    artifact.payload.len(),
                    c"NPU".as_ptr(),
                    &raw mut compiled,
                )
            };
            if rc == OV_STATUS_OK && !compiled.is_null() {
                Some(OvCompiledModelHandle {
                    compiled,
                    fns: Arc::clone(&self.fns),
                })
            } else {
                None
            }
        }

        fn try_export_to_cache(&self, compiled: *mut c_void, art_key: &ArtifactKey) {
            let Some(export_fn) = self.fns.export_model else {
                return;
            };
            let seq = EXPORT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let tmp_path = std::env::temp_dir().join(format!(
                "dubu_ov_npu_{}_{}.blob",
                std::process::id(),
                seq
            ));
            let Ok(tmp_c) = CString::new(tmp_path.to_string_lossy().as_bytes()) else {
                return;
            };
            let rc = unsafe { export_fn(compiled, tmp_c.as_ptr()) };
            if rc == OV_STATUS_OK
                && let Ok(payload) = std::fs::read(&tmp_path)
                && !payload.is_empty()
            {
                let _ = self.cache.put(&CompiledArtifact {
                    key: art_key.clone(),
                    payload,
                });
            }
            let _ = std::fs::remove_file(&tmp_path);
        }

        fn compile_graph(&self, key: SessionKey) -> Result<OvCompiledModelHandle> {
            let art_key = self.artifact_key(key);
            if let Some(imported) = self.try_import_cached(&art_key) {
                return Ok(imported);
            }

            let model_bytes = match key.kind {
                SessionKind::Single => build_fp16_matmul_model(key.m, key.k, key.n),
                SessionKind::Dual => build_fp16_dual_matmul_model(key.m, key.k, key.n),
                SessionKind::Q4A16 { block_size } => {
                    build_w4a16_dequant_matmul_model(key.m, key.k, key.n, block_size)
                }
                SessionKind::W8A8 => build_w8a8_matmul_model(key.m, key.k, key.n),
            };

            let mut raw_model: *mut c_void = core::ptr::null_mut();
            let rc_read = unsafe {
                (self.fns.read_model_from_memory_buffer)(
                    self.core.core,
                    model_bytes.as_ptr().cast::<c_char>(),
                    model_bytes.len(),
                    core::ptr::null(),
                    &raw mut raw_model,
                )
            };
            self.fns
                .check(rc_read, "ov_core_read_model_from_memory_buffer")?;
            if raw_model.is_null() {
                return Err(NpuError::CompileFailed(
                    "OpenVINO returned null ov_model_t".into(),
                ));
            }

            let mut compiled: *mut c_void = core::ptr::null_mut();
            let rc_compile = if let Some(compile_props) = self.fns.compile_model_props {
                let (perf_hint, npu_turbo) = match crate::npu::backend::active_npu_power_profile() {
                    dubu_core::core::NpuPowerProfile::Eco
                    | dubu_core::core::NpuPowerProfile::MaxEfficiency => {
                        (c"CUMULATIVE_THROUGHPUT".as_ptr(), c"NO".as_ptr())
                    }
                    dubu_core::core::NpuPowerProfile::Balanced => {
                        (c"LATENCY".as_ptr(), c"NO".as_ptr())
                    }
                    dubu_core::core::NpuPowerProfile::MaxPerf => {
                        (c"LATENCY".as_ptr(), c"YES".as_ptr())
                    }
                };
                let props = [
                    OvProperty {
                        key: c"PERFORMANCE_HINT".as_ptr(),
                        value: perf_hint,
                    },
                    OvProperty {
                        key: c"NPU_TURBO".as_ptr(),
                        value: npu_turbo,
                    },
                ];
                let rc1 = unsafe {
                    compile_props(
                        self.core.core,
                        raw_model,
                        c"NPU".as_ptr(),
                        props.len(),
                        props.as_ptr(),
                        &raw mut compiled,
                    )
                };
                if rc1 == OV_STATUS_OK && !compiled.is_null() {
                    rc1
                } else {
                    compiled = core::ptr::null_mut();
                    unsafe {
                        compile_props(
                            self.core.core,
                            raw_model,
                            c"NPU".as_ptr(),
                            0,
                            core::ptr::null(),
                            &raw mut compiled,
                        )
                    }
                }
            } else {
                unsafe {
                    (self.fns.compile_model_zero_props)(
                        self.core.core,
                        raw_model,
                        c"NPU".as_ptr(),
                        0,
                        &raw mut compiled,
                    )
                }
            };

            unsafe { (self.fns.model_free)(raw_model) };
            self.fns.check(rc_compile, "ov_core_compile_model(NPU)")?;
            if compiled.is_null() {
                return Err(NpuError::CompileFailed(
                    "OpenVINO returned null ov_compiled_model_t".into(),
                ));
            }

            self.try_export_to_cache(compiled, &art_key);
            Ok(OvCompiledModelHandle {
                compiled,
                fns: Arc::clone(&self.fns),
            })
        }

        fn try_bind_fp16_host_buffers(
            &self,
            req: *mut c_void,
            key: SessionKey,
        ) -> Option<SessionHostBuffers> {
            let is_dual = match key.kind {
                SessionKind::Single => false,
                SessionKind::Dual => true,
                SessionKind::Q4A16 { .. } | SessionKind::W8A8 => return None,
            };
            let x = BoundF16HostTensor::new(&self.fns, key.m, key.k).ok()?;
            let w0 = BoundF16HostTensor::new(&self.fns, key.k, key.n).ok()?;
            let w1 = if is_dual {
                Some(BoundF16HostTensor::new(&self.fns, key.k, key.n).ok()?)
            } else {
                None
            };

            if unsafe { (self.fns.set_input_tensor_by_index)(req, 0, x.tensor.tensor) }
                != OV_STATUS_OK
                || unsafe { (self.fns.set_input_tensor_by_index)(req, 1, w0.tensor.tensor) }
                    != OV_STATUS_OK
            {
                return None;
            }
            if let Some(ref w1_buf) = w1
                && unsafe { (self.fns.set_input_tensor_by_index)(req, 2, w1_buf.tensor.tensor) }
                    != OV_STATUS_OK
            {
                return None;
            }

            let mut y0 = None;
            let mut y1 = None;
            if let Some(set_out) = self.fns.set_output_tensor_by_index
                && let Ok(y0_buf) = BoundF16HostTensor::new(&self.fns, key.m, key.n)
                && unsafe { set_out(req, 0, y0_buf.tensor.tensor) } == OV_STATUS_OK
            {
                y0 = Some(y0_buf);
                if is_dual
                    && let Ok(y1_buf) = BoundF16HostTensor::new(&self.fns, key.m, key.n)
                    && unsafe { set_out(req, 1, y1_buf.tensor.tensor) } == OV_STATUS_OK
                {
                    y1 = Some(y1_buf);
                }
            }

            Some(SessionHostBuffers { x, w0, w1, y0, y1 })
        }

        fn get_or_compile_session(&self, key: SessionKey) -> Result<Arc<OvCompiledSession>> {
            {
                let guard = self
                    .sessions
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(sess) = guard.get(&key) {
                    return Ok(Arc::clone(sess));
                }
            }

            let compiled = self.compile_graph(key)?;
            let mut raw_req: *mut c_void = core::ptr::null_mut();
            let rc =
                unsafe { (self.fns.create_infer_request)(compiled.compiled, &raw mut raw_req) };
            self.fns
                .check(rc, "ov_compiled_model_create_infer_request")?;
            if raw_req.is_null() {
                return Err(NpuError::CompileFailed(
                    "OpenVINO returned null ov_infer_request_t".into(),
                ));
            }

            let host_bufs = self.try_bind_fp16_host_buffers(raw_req, key);
            let session = Arc::new(OvCompiledSession {
                state: Mutex::new(OvCompiledSessionState {
                    infer_req: OvInferRequestHandle {
                        req: raw_req,
                        fns: Arc::clone(&self.fns),
                    },
                    host_bufs,
                }),
                _compiled: compiled,
            });
            let mut guard = self
                .sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = guard.entry(key).or_insert_with(|| Arc::clone(&session));
            Ok(Arc::clone(entry))
        }

        fn wrap_host_tensor(
            &self,
            elem_type: c_int,
            ptr: *mut c_void,
            dims: &mut [i64],
        ) -> Result<OvTensorGuard> {
            let mut raw: *mut c_void = core::ptr::null_mut();
            let shape = OvShape {
                rank: dims.len() as i64,
                dims: dims.as_mut_ptr(),
            };
            let rc = unsafe {
                (self.fns.tensor_create_from_host_ptr)(elem_type, shape, ptr, &raw mut raw)
            };
            self.fns.check(rc, "ov_tensor_create_from_host_ptr")?;
            if raw.is_null() {
                return Err(NpuError::ExecutionFailed(
                    "ov_tensor_create_from_host_ptr returned null".into(),
                ));
            }
            Ok(OvTensorGuard {
                tensor: raw,
                fns: Arc::clone(&self.fns),
            })
        }

        fn wrap_f16_host_tensor(&self, data: &[u16], dims: &mut [i64; 2]) -> Result<OvTensorGuard> {
            self.wrap_host_tensor(OV_ELEMENT_F16, data.as_ptr() as *mut c_void, dims)
        }

        fn read_output_f16_with<R>(
            &self,
            req: *mut c_void,
            output_idx: usize,
            elems: usize,
            f: impl FnOnce(&[u16]) -> R,
        ) -> Result<R> {
            let mut raw_out: *mut c_void = core::ptr::null_mut();
            let rc =
                unsafe { (self.fns.get_output_tensor_by_index)(req, output_idx, &raw mut raw_out) };
            self.fns
                .check(rc, "ov_infer_request_get_output_tensor_by_index")?;
            if raw_out.is_null() {
                return Err(NpuError::ExecutionFailed(
                    "OpenVINO returned null output tensor".into(),
                ));
            }
            let out_guard = OvTensorGuard {
                tensor: raw_out,
                fns: Arc::clone(&self.fns),
            };
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc_ptr = unsafe { (self.fns.tensor_data)(out_guard.tensor, &raw mut ptr) };
            self.fns.check(rc_ptr, "ov_tensor_data")?;
            if ptr.is_null() {
                return Err(NpuError::ExecutionFailed(
                    "ov_tensor_data returned null pointer".into(),
                ));
            }
            // SAFETY: OpenVINO guarantees output buffer has at least `bucket_m * n >= m * n` FP16 elements.
            let slice = unsafe { core::slice::from_raw_parts(ptr.cast::<u16>(), elems) };
            Ok(f(slice))
        }

        fn read_output_f16(
            &self,
            req: *mut c_void,
            output_idx: usize,
            elems: usize,
        ) -> Result<Vec<u16>> {
            self.read_output_f16_with(req, output_idx, elems, |slice| slice.to_vec())
        }

        #[allow(clippy::too_many_arguments)]
        fn run_single_bucket_f16_with<R>(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
            x_padded_buf: &mut Vec<u16>,
            consume: impl FnOnce(&[u16]) -> R,
        ) -> Result<R> {
            let bucket_m = Self::select_m_bucket(m);
            let sess = self.get_or_compile_session(SessionKey {
                kind: SessionKind::Single,
                m: bucket_m,
                k,
                n,
                perf_profile: current_power_profile_id(),
            })?;

            let mut state = sess
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let req_ptr = state.infer_req.req;
            if let Some(ref mut bufs) = state.host_bufs {
                let t_pack = std::time::Instant::now();
                bufs.x.backing[..m * k].copy_from_slice(&x_f16[..m * k]);
                if m < bucket_m {
                    bufs.x.backing[m * k..].fill(0);
                }
                bufs.w0.backing[..k * n].copy_from_slice(&w_kn_f16[..k * n]);
                let pack_ns = t_pack.elapsed().as_nanos() as u64;
                let t_infer = std::time::Instant::now();
                let rc_run = unsafe { (self.fns.infer)(req_ptr) };
                let infer_ns = t_infer.elapsed().as_nanos() as u64;
                self.fns
                    .check(rc_run, "ov_infer_request_infer(NPU MatMul)")?;
                let t_unpack = std::time::Instant::now();
                let out = if let Some(ref y0) = bufs.y0 {
                    Ok(consume(&y0.backing[..m * n]))
                } else {
                    self.read_output_f16_with(req_ptr, 0, m * n, consume)
                };
                let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
                self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
                if crate::npu::backend::npu_profile_enabled() {
                    let us = infer_ns / 1_000;
                    let gf =
                        (2.0 * (m as f64) * (k as f64) * (n as f64)) / ((us.max(1) as f64) * 1.0e3);
                    eprintln!(
                        "[dubu-npu-profile] intel_npu op=single bucket_m={bucket_m} [{m}x{k}x{n}] pack_us={} exec={us}us unpack_us={} tflops={:.2}",
                        pack_ns / 1_000,
                        unpack_ns / 1_000,
                        gf / 1000.0
                    );
                }
                return out;
            }

            let t_pack = std::time::Instant::now();
            let mut x_dims = [bucket_m as i64, k as i64];
            let mut w_dims = [k as i64, n as i64];
            let tx = if m == bucket_m {
                self.wrap_f16_host_tensor(&x_f16[..m * k], &mut x_dims)?
            } else {
                let need = bucket_m * k;
                if x_padded_buf.len() < need {
                    x_padded_buf.resize(need, 0);
                }
                x_padded_buf[..m * k].copy_from_slice(&x_f16[..m * k]);
                x_padded_buf[m * k..need].fill(0);
                self.wrap_f16_host_tensor(&x_padded_buf[..need], &mut x_dims)?
            };
            let tw = self.wrap_f16_host_tensor(&w_kn_f16[..k * n], &mut w_dims)?;

            let rc0 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 0, tx.tensor) };
            self.fns
                .check(rc0, "ov_infer_request_set_input_tensor(0)")?;
            let rc1 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 1, tw.tensor) };
            self.fns
                .check(rc1, "ov_infer_request_set_input_tensor(1)")?;
            let pack_ns = t_pack.elapsed().as_nanos() as u64;
            let t_infer = std::time::Instant::now();
            let rc_run = unsafe { (self.fns.infer)(state.infer_req.req) };
            let infer_ns = t_infer.elapsed().as_nanos() as u64;
            self.fns
                .check(rc_run, "ov_infer_request_infer(NPU MatMul)")?;

            let t_unpack = std::time::Instant::now();
            let out = self.read_output_f16_with(state.infer_req.req, 0, m * n, consume)?;
            let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
            self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
            if crate::npu::backend::npu_profile_enabled() {
                let us = infer_ns / 1_000;
                let gf =
                    (2.0 * (m as f64) * (k as f64) * (n as f64)) / ((us.max(1) as f64) * 1.0e3);
                eprintln!(
                    "[dubu-npu-profile] intel_npu op=single_unbound bucket_m={bucket_m} [{m}x{k}x{n}] pack_us={} exec={us}us unpack_us={} tflops={:.2}",
                    pack_ns / 1_000,
                    unpack_ns / 1_000,
                    gf / 1000.0
                );
            }
            drop(state);
            drop(tw);
            drop(tx);
            Ok(out)
        }

        fn run_single_bucket_f16(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
            x_padded_buf: &mut Vec<u16>,
        ) -> Result<Vec<u16>> {
            self.run_single_bucket_f16_with(x_f16, w_kn_f16, m, k, n, x_padded_buf, |s| s.to_vec())
        }

        #[allow(clippy::too_many_arguments)]
        fn run_dual_bucket_f16_with<R>(
            &self,
            x_f16: &[u16],
            w0_kn_f16: &[u16],
            w1_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
            x_padded_buf: &mut Vec<u16>,
            consume: impl FnOnce(&[u16], &[u16]) -> R,
        ) -> Result<R> {
            let bucket_m = Self::select_m_bucket(m);
            let sess = self.get_or_compile_session(SessionKey {
                kind: SessionKind::Dual,
                m: bucket_m,
                k,
                n,
                perf_profile: current_power_profile_id(),
            })?;

            let mut state = sess
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let req_ptr = state.infer_req.req;
            if let Some(ref mut bufs) = state.host_bufs
                && let Some(ref mut w1_buf) = bufs.w1
            {
                let t_pack = std::time::Instant::now();
                bufs.x.backing[..m * k].copy_from_slice(&x_f16[..m * k]);
                if m < bucket_m {
                    bufs.x.backing[m * k..].fill(0);
                }
                bufs.w0.backing[..k * n].copy_from_slice(&w0_kn_f16[..k * n]);
                w1_buf.backing[..k * n].copy_from_slice(&w1_kn_f16[..k * n]);
                let pack_ns = t_pack.elapsed().as_nanos() as u64;
                let t_infer = std::time::Instant::now();
                let rc_run = unsafe { (self.fns.infer)(req_ptr) };
                let infer_ns = t_infer.elapsed().as_nanos() as u64;
                self.fns
                    .check(rc_run, "ov_infer_request_infer(NPU DualMatMul)")?;
                let t_unpack = std::time::Instant::now();
                let out = if let (Some(y0), Some(y1)) = (bufs.y0.as_ref(), bufs.y1.as_ref()) {
                    Ok(consume(&y0.backing[..m * n], &y1.backing[..m * n]))
                } else {
                    let y0 = self.read_output_f16(req_ptr, 0, m * n)?;
                    let y1 = self.read_output_f16(req_ptr, 1, m * n)?;
                    Ok(consume(&y0, &y1))
                };
                let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
                self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
                if crate::npu::backend::npu_profile_enabled() {
                    eprintln!(
                        "[dubu-npu-profile] intel_npu op=dual bucket_m={bucket_m} [{m}x{k}x{n}] pack_us={} exec={}us unpack_us={}",
                        pack_ns / 1_000,
                        infer_ns / 1_000,
                        unpack_ns / 1_000
                    );
                }
                return out;
            }

            let t_pack = std::time::Instant::now();
            let mut x_dims = [bucket_m as i64, k as i64];
            let mut w0_dims = [k as i64, n as i64];
            let mut w1_dims = [k as i64, n as i64];
            let tx = if m == bucket_m {
                self.wrap_f16_host_tensor(&x_f16[..m * k], &mut x_dims)?
            } else {
                let need = bucket_m * k;
                if x_padded_buf.len() < need {
                    x_padded_buf.resize(need, 0);
                }
                x_padded_buf[..m * k].copy_from_slice(&x_f16[..m * k]);
                x_padded_buf[m * k..need].fill(0);
                self.wrap_f16_host_tensor(&x_padded_buf[..need], &mut x_dims)?
            };
            let tw0 = self.wrap_f16_host_tensor(&w0_kn_f16[..k * n], &mut w0_dims)?;
            let tw1 = self.wrap_f16_host_tensor(&w1_kn_f16[..k * n], &mut w1_dims)?;

            let rc0 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 0, tx.tensor) };
            self.fns
                .check(rc0, "ov_infer_request_set_input_tensor(0)")?;
            let rc1 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 1, tw0.tensor) };
            self.fns
                .check(rc1, "ov_infer_request_set_input_tensor(1)")?;
            let rc2 =
                unsafe { (self.fns.set_input_tensor_by_index)(state.infer_req.req, 2, tw1.tensor) };
            self.fns
                .check(rc2, "ov_infer_request_set_input_tensor(2)")?;
            let pack_ns = t_pack.elapsed().as_nanos() as u64;
            let t_infer = std::time::Instant::now();
            let rc_run = unsafe { (self.fns.infer)(state.infer_req.req) };
            let infer_ns = t_infer.elapsed().as_nanos() as u64;
            self.fns
                .check(rc_run, "ov_infer_request_infer(NPU DualMatMul)")?;

            let t_unpack = std::time::Instant::now();
            let y0 = self.read_output_f16(state.infer_req.req, 0, m * n)?;
            let y1 = self.read_output_f16(state.infer_req.req, 1, m * n)?;
            let out = consume(&y0, &y1);
            let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
            self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
            if crate::npu::backend::npu_profile_enabled() {
                eprintln!(
                    "[dubu-npu-profile] intel_npu op=dual_unbound bucket_m={bucket_m} [{m}x{k}x{n}] pack_us={} exec={}us unpack_us={}",
                    pack_ns / 1_000,
                    infer_ns / 1_000,
                    unpack_ns / 1_000
                );
            }
            drop(state);
            drop(tw1);
            drop(tw0);
            drop(tx);
            Ok(out)
        }

        #[allow(clippy::too_many_arguments)]
        fn try_run_q4a16(
            &self,
            x_f32: &[f32],
            w_q4_packed: &[u8],
            w_scales_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
            bs: usize,
        ) -> Result<Vec<f32>> {
            let (w_q_kn, w_scale_kn) = unpack_q4_to_w4a16_kn(w_q4_packed, w_scales_f16, k, n, bs)?;
            let k_blocks = k.div_ceil(bs);
            let mut out_f32 = vec![0.0f32; m * n];
            let mut row = 0;
            while row < m {
                let cm = (m - row).min(256);
                let bucket_m = Self::select_m_bucket(cm);
                let sess = self.get_or_compile_session(SessionKey {
                    kind: SessionKind::Q4A16 { block_size: bs },
                    m: bucket_m,
                    k,
                    n,
                    perf_profile: current_power_profile_id(),
                })?;

                let t_pack = std::time::Instant::now();
                let mut scratch = self
                    .scratch
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let x_pad = scratch.ensure_x_padded(bucket_m * k);
                x_pad[..cm * k]
                    .par_iter_mut()
                    .zip(x_f32[row * k..(row + cm) * k].par_iter())
                    .for_each(|(d, &v)| *d = f32_to_f16_bits(v));
                if cm < bucket_m {
                    x_pad[cm * k..].fill(0);
                }

                let mut x_dims = [bucket_m as i64, k as i64];
                let mut wq_dims = [k as i64, n as i64];
                let mut ws_dims = [k_blocks as i64, n as i64];
                let tx = self.wrap_host_tensor(
                    OV_ELEMENT_F16,
                    x_pad.as_ptr() as *mut c_void,
                    &mut x_dims,
                )?;
                let twq = self.wrap_host_tensor(
                    OV_ELEMENT_I8,
                    w_q_kn.as_ptr() as *mut c_void,
                    &mut wq_dims,
                )?;
                let tws = self.wrap_host_tensor(
                    OV_ELEMENT_F16,
                    w_scale_kn.as_ptr() as *mut c_void,
                    &mut ws_dims,
                )?;

                let state = sess
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let rc0 = unsafe {
                    (self.fns.set_input_tensor_by_index)(state.infer_req.req, 0, tx.tensor)
                };
                self.fns
                    .check(rc0, "ov_infer_request_set_input_tensor(Q4 X)")?;
                let rc1 = unsafe {
                    (self.fns.set_input_tensor_by_index)(state.infer_req.req, 1, twq.tensor)
                };
                self.fns
                    .check(rc1, "ov_infer_request_set_input_tensor(Q4 W_q)")?;
                let rc2 = unsafe {
                    (self.fns.set_input_tensor_by_index)(state.infer_req.req, 2, tws.tensor)
                };
                self.fns
                    .check(rc2, "ov_infer_request_set_input_tensor(Q4 W_scale)")?;
                let pack_ns = t_pack.elapsed().as_nanos() as u64;
                let t_infer = std::time::Instant::now();
                let rc_run = unsafe { (self.fns.infer)(state.infer_req.req) };
                let infer_ns = t_infer.elapsed().as_nanos() as u64;
                self.fns
                    .check(rc_run, "ov_infer_request_infer(NPU W4A16)")?;
                let t_unpack = std::time::Instant::now();
                self.read_output_f16_with(state.infer_req.req, 0, cm * n, |y_slice| {
                    out_f32[row * n..(row + cm) * n]
                        .par_iter_mut()
                        .zip(y_slice.par_iter())
                        .for_each(|(d, &b)| *d = f16_bits_to_f32(b));
                })?;
                let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
                self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
                drop(state);
                drop(tws);
                drop(twq);
                drop(tx);
                drop(scratch);
                row += cm;
            }
            Ok(out_f32)
        }

        #[allow(clippy::too_many_arguments)]
        fn try_run_w8a8(
            &self,
            x_f32: &[f32],
            w_q8: &[i8],
            w_scales_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
            bs: usize,
        ) -> Result<Vec<f32>> {
            let (w_q_kn, w_scale_n) = pack_w8_weights_per_channel_kn(w_q8, w_scales_f16, k, n, bs)?;
            let mut out_f32 = vec![0.0f32; m * n];
            let mut row = 0;
            while row < m {
                let cm = (m - row).min(256);
                let bucket_m = Self::select_m_bucket(cm);
                let sess = self.get_or_compile_session(SessionKey {
                    kind: SessionKind::W8A8,
                    m: bucket_m,
                    k,
                    n,
                    perf_profile: current_power_profile_id(),
                })?;
                let t_pack = std::time::Instant::now();
                let (x_q, x_scale) = quantize_activations_per_row_i8(
                    &x_f32[row * k..(row + cm) * k],
                    cm,
                    bucket_m,
                    k,
                );

                let mut xq_dims = [bucket_m as i64, k as i64];
                let mut xs_dims = [bucket_m as i64];
                let mut wq_dims = [k as i64, n as i64];
                let mut ws_dims = [n as i64];
                let txq = self.wrap_host_tensor(
                    OV_ELEMENT_I8,
                    x_q.as_ptr() as *mut c_void,
                    &mut xq_dims,
                )?;
                let txs = self.wrap_host_tensor(
                    OV_ELEMENT_F16,
                    x_scale.as_ptr() as *mut c_void,
                    &mut xs_dims,
                )?;
                let twq = self.wrap_host_tensor(
                    OV_ELEMENT_I8,
                    w_q_kn.as_ptr() as *mut c_void,
                    &mut wq_dims,
                )?;
                let tws = self.wrap_host_tensor(
                    OV_ELEMENT_F16,
                    w_scale_n.as_ptr() as *mut c_void,
                    &mut ws_dims,
                )?;

                let state = sess
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let rc0 = unsafe {
                    (self.fns.set_input_tensor_by_index)(state.infer_req.req, 0, txq.tensor)
                };
                self.fns
                    .check(rc0, "ov_infer_request_set_input_tensor(W8A8 X_q)")?;
                let rc1 = unsafe {
                    (self.fns.set_input_tensor_by_index)(state.infer_req.req, 1, txs.tensor)
                };
                self.fns
                    .check(rc1, "ov_infer_request_set_input_tensor(W8A8 X_scale)")?;
                let rc2 = unsafe {
                    (self.fns.set_input_tensor_by_index)(state.infer_req.req, 2, twq.tensor)
                };
                self.fns
                    .check(rc2, "ov_infer_request_set_input_tensor(W8A8 W_q)")?;
                let rc3 = unsafe {
                    (self.fns.set_input_tensor_by_index)(state.infer_req.req, 3, tws.tensor)
                };
                self.fns
                    .check(rc3, "ov_infer_request_set_input_tensor(W8A8 W_scale)")?;
                let pack_ns = t_pack.elapsed().as_nanos() as u64;
                let t_infer = std::time::Instant::now();
                let rc_run = unsafe { (self.fns.infer)(state.infer_req.req) };
                let infer_ns = t_infer.elapsed().as_nanos() as u64;
                self.fns.check(rc_run, "ov_infer_request_infer(NPU W8A8)")?;
                let t_unpack = std::time::Instant::now();
                self.read_output_f16_with(state.infer_req.req, 0, cm * n, |y_slice| {
                    out_f32[row * n..(row + cm) * n]
                        .par_iter_mut()
                        .zip(y_slice.par_iter())
                        .for_each(|(d, &b)| *d = f16_bits_to_f32(b));
                })?;
                let unpack_ns = t_unpack.elapsed().as_nanos() as u64;
                self.record_ov_tile(pack_ns, infer_ns, unpack_ns);
                drop(state);
                drop(tws);
                drop(twq);
                drop(txs);
                drop(txq);
                row += cm;
            }
            Ok(out_f32)
        }

        #[allow(clippy::too_many_arguments)]
        fn execute_f16_inner(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
            x_padded_buf: &mut Vec<u16>,
            x_tile_buf: &mut Vec<u16>,
            w_tile_buf: &mut Vec<u16>,
        ) -> Result<Vec<u16>> {
            if x_f16.len() < m * k || w_kn_f16.len() < k * n {
                return Err(NpuError::ShapeMismatch(format!(
                    "Intel NPU f16 input len mismatch for [{m}x{k}x{n}]"
                )));
            }
            if m == 0 || k == 0 || n == 0 {
                return Ok(Vec::new());
            }

            let plan = plan_intel_kn_tiles(k, n);
            if plan.is_identity_single() {
                if m <= 256 {
                    return self.run_single_bucket_f16(x_f16, w_kn_f16, m, k, n, x_padded_buf);
                }
                let mut out = Vec::with_capacity(m * n);
                let mut row = 0;
                while row < m {
                    let chunk = (m - row).min(256);
                    let y = self.run_single_bucket_f16(
                        &x_f16[row * k..(row + chunk) * k],
                        w_kn_f16,
                        chunk,
                        k,
                        n,
                        x_padded_buf,
                    )?;
                    out.extend_from_slice(&y);
                    row += chunk;
                }
                return Ok(out);
            }

            // Canonical static 2048/4096 K/N slice tiling: pack each slice into a zero-padded
            // static-shaped scratch tile, execute on a canonical compiled graph, and stitch the
            // partial results in deterministic f32 order (n_slices outer, k_slices inner).
            let max_k_static = plan.max_static_k().max(1);
            let max_n_static = plan.max_static_n().max(1);
            let x_tile_len = 256usize.saturating_mul(max_k_static);
            if x_tile_buf.len() < x_tile_len {
                x_tile_buf.resize(x_tile_len, 0);
            }
            let w_tile_len = max_k_static.saturating_mul(max_n_static);
            if w_tile_buf.len() < w_tile_len {
                w_tile_buf.resize(w_tile_len, 0);
            }

            let mut acc_f32 = vec![0.0f32; m * n];
            let mut pack_extra_ns = 0u64;
            let mut unpack_extra_ns = 0u64;

            let mut m0 = 0;
            while m0 < m {
                let cm = (m - m0).min(256);
                for ns in &plan.n_slices {
                    let n_static = ns.static_dim;
                    for ks in &plan.k_slices {
                        let k_static = ks.static_dim;
                        let t_pack = std::time::Instant::now();
                        {
                            let x_slice = &mut x_tile_buf[..cm * k_static];
                            for r in 0..cm {
                                let dst = &mut x_slice[r * k_static..(r + 1) * k_static];
                                let src = &x_f16
                                    [(m0 + r) * k + ks.offset..(m0 + r) * k + ks.offset + ks.len];
                                dst[..ks.len].copy_from_slice(src);
                                if ks.len < k_static {
                                    dst[ks.len..].fill(0);
                                }
                            }
                        }
                        {
                            let w_slice = &mut w_tile_buf[..k_static * n_static];
                            for kr in 0..k_static {
                                let dst = &mut w_slice[kr * n_static..(kr + 1) * n_static];
                                if kr < ks.len {
                                    let src = &w_kn_f16[(ks.offset + kr) * n + ns.offset
                                        ..(ks.offset + kr) * n + ns.offset + ns.len];
                                    dst[..ns.len].copy_from_slice(src);
                                    if ns.len < n_static {
                                        dst[ns.len..].fill(0);
                                    }
                                } else {
                                    dst.fill(0);
                                }
                            }
                        }
                        pack_extra_ns += t_pack.elapsed().as_nanos() as u64;

                        let y_tile = self.run_single_bucket_f16(
                            &x_tile_buf[..cm * k_static],
                            &w_tile_buf[..k_static * n_static],
                            cm,
                            k_static,
                            n_static,
                            x_padded_buf,
                        )?;
                        let t_acc = std::time::Instant::now();
                        accumulate_f16_tile_into_f32(
                            &y_tile,
                            n_static,
                            &mut acc_f32,
                            n,
                            m0,
                            ns.offset,
                            cm,
                            ns.len,
                        );
                        unpack_extra_ns += t_acc.elapsed().as_nanos() as u64;
                    }
                }
                m0 += cm;
            }

            let t_conv = std::time::Instant::now();
            let out: Vec<u16> = acc_f32.par_iter().map(|&v| f32_to_f16_bits(v)).collect();
            unpack_extra_ns += t_conv.elapsed().as_nanos() as u64;
            self.add_ov_pack_ns(pack_extra_ns);
            self.add_ov_unpack_ns(unpack_extra_ns);
            if crate::npu::backend::npu_profile_enabled() {
                eprintln!(
                    "[dubu-npu-profile] intel_npu tiled shape=[{m}x{k}x{n}] mode={:?} k_tiles={} n_tiles={} tiles={} pack_us={} unpack_us={}",
                    plan.mode,
                    plan.k_slices.len(),
                    plan.n_slices.len(),
                    plan.total_tiles(),
                    pack_extra_ns / 1_000,
                    unpack_extra_ns / 1_000
                );
                eprintln!("{}", self.ov_wrapper_overhead_telemetry());
            }
            Ok(out)
        }

        /// Execute `out_f16[m, n] = x_f16[m, k] * w_kn_f16[k, n]`, tiling `M > 256` and arbitrary
        /// `K/N` onto canonical static 2048/4096 Intel NPU slices.
        pub fn execute_f16(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<Vec<u16>> {
            let mut scratch = self
                .scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let IntelScratchBuffers {
                x_padded,
                x_tile_f16,
                w_tile_f16,
                ..
            } = &mut *scratch;
            self.execute_f16_inner(x_f16, w_kn_f16, m, k, n, x_padded, x_tile_f16, w_tile_f16)
        }
    }

    impl GemmExecutor for IntelOpenVinoNpuExecutor {
        fn name(&self) -> &'static str {
            "intel-openvino-npu"
        }

        fn supports_dtype(&self, dtype: DType) -> bool {
            matches!(dtype, DType::F16 | DType::Q8_0 | DType::Q4_0)
        }

        fn supports_f16_gemm(&self) -> bool {
            true
        }

        fn supports_quantized_gemm(&self, dtype: DType) -> bool {
            if !quant_graphs_enabled() {
                return false;
            }
            match dtype {
                DType::Q4_0 => !self.quant_q4_unsupported.load(Ordering::Relaxed),
                DType::Q8_0 => !self.quant_q8_unsupported.load(Ordering::Relaxed),
                _ => false,
            }
        }

        fn gemm_f32_with_q4_weights(
            &self,
            x_f32: &[f32],
            w_q4_packed: &[u8],
            w_scales_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
            block_size: usize,
        ) -> Result<Vec<f32>> {
            if x_f32.len() < batch * cols {
                return Err(NpuError::ShapeMismatch(format!(
                    "x_f32 len {} < batch*cols ({batch}*{cols})",
                    x_f32.len()
                )));
            }
            if batch == 0 || cols == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            let bs = block_size.max(16);
            let n_blocks = cols.div_ceil(bs);
            let block_bytes = (bs * 4).div_ceil(8);
            if w_q4_packed.len() < rows * n_blocks * block_bytes
                || w_scales_f16.len() < rows * n_blocks
            {
                return Err(NpuError::ShapeMismatch(format!(
                    "Q4 weight/scale buffer too small for [{rows}x{cols}] block_size={bs}"
                )));
            }
            if quant_graphs_enabled() && !self.quant_q4_unsupported.load(Ordering::Relaxed) {
                match self.try_run_q4a16(x_f32, w_q4_packed, w_scales_f16, batch, cols, rows, bs) {
                    Ok(out) => return Ok(out),
                    Err(e @ NpuError::ShapeMismatch(_)) => return Err(e),
                    Err(e) => {
                        if !self.quant_q4_unsupported.swap(true, Ordering::Relaxed) {
                            tracing::warn!(
                                "Intel OpenVINO NPU rejected W4A16 DequantizeLinear graph ({e}); falling back to FP16 dequant path"
                            );
                        }
                    }
                }
            }
            let w_kn = dequant_q4_packed_to_f16_kn(w_q4_packed, w_scales_f16, cols, rows, bs)?;
            self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
        }

        fn gemm_f32_with_q8_weights(
            &self,
            x_f32: &[f32],
            w_q8: &[i8],
            w_scales_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
            block_size: usize,
        ) -> Result<Vec<f32>> {
            if x_f32.len() < batch * cols {
                return Err(NpuError::ShapeMismatch(format!(
                    "x_f32 len {} < batch*cols ({batch}*{cols})",
                    x_f32.len()
                )));
            }
            if batch == 0 || cols == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            let bs = block_size.max(16);
            let n_blocks = cols.div_ceil(bs);
            if w_q8.len() < rows * cols || w_scales_f16.len() < rows * n_blocks {
                return Err(NpuError::ShapeMismatch(format!(
                    "Q8 weight/scale buffer too small for [{rows}x{cols}] block_size={bs}"
                )));
            }
            // `build_w8a8_matmul_model` uses per-channel (`axis=1`) weight scales; bypass lossy
            // requantization for block-quantized inputs (`n_blocks > 1`) to preserve exact parity.
            if n_blocks == 1
                && quant_graphs_enabled()
                && !self.quant_q8_unsupported.load(Ordering::Relaxed)
            {
                match self.try_run_w8a8(x_f32, w_q8, w_scales_f16, batch, cols, rows, bs) {
                    Ok(out) => return Ok(out),
                    Err(e @ NpuError::ShapeMismatch(_)) => return Err(e),
                    Err(e) => {
                        if !self.quant_q8_unsupported.swap(true, Ordering::Relaxed) {
                            tracing::warn!(
                                "Intel OpenVINO NPU rejected W8A8 DequantizeLinear graph ({e}); falling back to FP16 dequant path"
                            );
                        }
                    }
                }
            }
            let w_kn = dequant_q8_to_f16_kn(w_q8, w_scales_f16, cols, rows, bs)?;
            self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
        }

        fn gemm_f16(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<u16>> {
            self.execute_f16(x_f16, w_kn_f16, batch, cols, rows)
        }

        fn gemm_f32_with_f16_weights(
            &self,
            x_f32: &[f32],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<f32>> {
            let need = batch * cols;
            if x_f32.len() < need {
                return Err(NpuError::ShapeMismatch(format!(
                    "x_f32 len {} < batch*cols ({batch}*{cols})",
                    x_f32.len()
                )));
            }
            if need == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            let mut scratch = self
                .scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let s = &mut *scratch;
            if s.x_f16.len() < need {
                s.x_f16.resize(need, 0);
            }
            let x_f16 = &mut s.x_f16[..need];
            if need >= 32_768 {
                x_f16
                    .par_iter_mut()
                    .zip(x_f32[..need].par_iter())
                    .for_each(|(d, &v)| *d = f32_to_f16_bits(v));
            } else {
                for (d, &v) in x_f16.iter_mut().zip(&x_f32[..need]) {
                    *d = f32_to_f16_bits(v);
                }
            }

            if batch <= 256 && can_run_direct(cols, rows) {
                return self.run_single_bucket_f16_with(
                    x_f16,
                    w_kn_f16,
                    batch,
                    cols,
                    rows,
                    &mut s.x_padded,
                    |y_slice| y_slice.par_iter().map(|&b| f16_bits_to_f32(b)).collect(),
                );
            }
            let y_f16 = self.execute_f16_inner(
                x_f16,
                w_kn_f16,
                batch,
                cols,
                rows,
                &mut s.x_padded,
                &mut s.x_tile_f16,
                &mut s.w_tile_f16,
            )?;
            Ok(y_f16.par_iter().map(|&b| f16_bits_to_f32(b)).collect())
        }

        fn gemm_dual_f32_with_f16_weights(
            &self,
            x_f32: &[f32],
            w0_kn_f16: &[u16],
            w1_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<(Vec<f32>, Vec<f32>)> {
            if batch <= 256 && can_run_direct(cols, rows) {
                let need = batch * cols;
                if x_f32.len() < need
                    || w0_kn_f16.len() < cols * rows
                    || w1_kn_f16.len() < cols * rows
                {
                    return Err(NpuError::ShapeMismatch(
                        "dual Intel NPU GEMM buffer too small".into(),
                    ));
                }
                if need == 0 || rows == 0 {
                    return Ok((Vec::new(), Vec::new()));
                }
                let mut scratch = self
                    .scratch
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let s = &mut *scratch;
                if s.x_f16.len() < need {
                    s.x_f16.resize(need, 0);
                }
                let x_f16 = &mut s.x_f16[..need];
                if need >= 32_768 {
                    x_f16
                        .par_iter_mut()
                        .zip(x_f32[..need].par_iter())
                        .for_each(|(d, &v)| *d = f32_to_f16_bits(v));
                } else {
                    for (d, &v) in x_f16.iter_mut().zip(&x_f32[..need]) {
                        *d = f32_to_f16_bits(v);
                    }
                }
                return self.run_dual_bucket_f16_with(
                    x_f16,
                    w0_kn_f16,
                    w1_kn_f16,
                    batch,
                    cols,
                    rows,
                    &mut s.x_padded,
                    |y0_h, y1_h| {
                        let y0 = y0_h.par_iter().map(|&b| f16_bits_to_f32(b)).collect();
                        let y1 = y1_h.par_iter().map(|&b| f16_bits_to_f32(b)).collect();
                        (y0, y1)
                    },
                );
            }
            let y0 = self.gemm_f32_with_f16_weights(x_f32, w0_kn_f16, batch, cols, rows)?;
            let y1 = self.gemm_f32_with_f16_weights(x_f32, w1_kn_f16, batch, cols, rows)?;
            Ok((y0, y1))
        }

        fn gemm_q8_0_soa(
            &self,
            qs_u32: &[u32],
            scales_u32: &[u32],
            x_f32: &[f32],
            batch: usize,
            rows: usize,
            cols: usize,
            qs_row_stride_u32: usize,
            scales_per_row_u32: usize,
        ) -> Result<Vec<f32>> {
            if !cols.is_multiple_of(32) {
                return Err(NpuError::ShapeMismatch(format!(
                    "Q8_0 cols must be divisible by 32, got {cols}"
                )));
            }
            let blocks_per_row = cols / 32;
            if qs_row_stride_u32 < blocks_per_row * 8
                || scales_per_row_u32 < blocks_per_row.div_ceil(2)
                || qs_u32.len() < rows * qs_row_stride_u32
                || scales_u32.len() < rows * scales_per_row_u32
            {
                return Err(NpuError::ShapeMismatch(
                    "Q8_0SoA buffer smaller than declared matrix".into(),
                ));
            }
            let mut w_kn = vec![0u16; cols * rows];
            w_kn.par_chunks_mut(rows)
                .enumerate()
                .for_each(|(c, dst_row)| {
                    let blk = c / 32;
                    let within = c % 32;
                    let word_idx = blk * 8 + (within / 4);
                    let byte_shift = (within % 4) * 8;
                    for (r, dst) in dst_row.iter_mut().enumerate() {
                        let sw = scales_u32[r * scales_per_row_u32 + (blk / 2)];
                        let s_bits = if blk % 2 == 0 {
                            (sw & 0xFFFF) as u16
                        } else {
                            (sw >> 16) as u16
                        };
                        let d = f16_bits_to_f32(s_bits);
                        let q_word = qs_u32[r * qs_row_stride_u32 + word_idx];
                        let q = ((q_word >> byte_shift) as u8) as i8;
                        *dst = f32_to_f16_bits(d * (q as f32));
                    }
                });
            self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
        }

        fn gemm_q4_0_soa(
            &self,
            qs_u32: &[u32],
            scales_u32: &[u32],
            x_f32: &[f32],
            batch: usize,
            rows: usize,
            cols: usize,
            scales_per_row_u32: usize,
        ) -> Result<Vec<f32>> {
            if !cols.is_multiple_of(32) {
                return Err(NpuError::ShapeMismatch(format!(
                    "Q4_0 cols must be divisible by 32, got {cols}"
                )));
            }
            let blocks_per_row = cols / 32;
            if scales_per_row_u32 < blocks_per_row.div_ceil(2)
                || qs_u32.len() < rows * blocks_per_row * 4
                || scales_u32.len() < rows * scales_per_row_u32
            {
                return Err(NpuError::ShapeMismatch(
                    "Q4_0SoA buffer smaller than declared matrix".into(),
                ));
            }
            let mut w_kn = vec![0u16; cols * rows];
            w_kn.par_chunks_mut(rows)
                .enumerate()
                .for_each(|(c, dst_row)| {
                    let blk = c / 32;
                    let within = c % 32;
                    let half_idx = within & 15;
                    let word_idx = blk * 4 + (half_idx / 4);
                    let byte_shift = (half_idx % 4) * 8;
                    let hi_nibble = within >= 16;
                    for (r, dst) in dst_row.iter_mut().enumerate() {
                        let sw = scales_u32[r * scales_per_row_u32 + (blk / 2)];
                        let s_bits = if blk % 2 == 0 {
                            (sw & 0xFFFF) as u16
                        } else {
                            (sw >> 16) as u16
                        };
                        let d = f16_bits_to_f32(s_bits);
                        let byte = ((qs_u32[r * blocks_per_row * 4 + word_idx] >> byte_shift)
                            & 0xFF) as u8;
                        let nib = if hi_nibble { byte >> 4 } else { byte & 0x0F };
                        *dst = f32_to_f16_bits(d * ((nib as i32 - 8) as f32));
                    }
                });
            self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::core::{
        f32_to_f16_bits, quantize_q4_0_row, quantize_q8_0_row, repack_q4_0, repack_q8_0,
    };

    #[test]
    fn intel_npu_buckets_usm_alignment_and_packing() {
        assert_eq!(select_intel_bucket(1), Some(1));
        assert_eq!(select_intel_bucket(24), Some(32));
        assert_eq!(select_intel_bucket(128), Some(128));
        assert_eq!(select_intel_bucket(300), None);

        assert_eq!(intel_usm_aligned_bytes(1), 64);
        assert_eq!(intel_usm_aligned_bytes(64), 64);
        assert_eq!(intel_usm_aligned_bytes(65), 128);

        let src: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.1).collect();
        let raw_q8 = quantize_q8_0_row(&src).unwrap();
        let rep_q8 = repack_q8_0(&raw_q8, 1, 64).unwrap();
        let packed_w8 = pack_q8_0_for_intel_npu(
            &rep_q8.qs,
            &rep_q8.scales,
            1,
            64,
            16,
            rep_q8.scales_per_row_u32,
        )
        .unwrap();
        assert_eq!(packed_w8.weights_i8.len(), 64);
        assert_eq!(packed_w8.block_scales_f16.len(), 2);
        assert_eq!(packed_w8.block_scales_f32.len(), 2);

        let raw_q4 = quantize_q4_0_row(&src).unwrap();
        let rep_q4 = repack_q4_0(&raw_q4, 1, 64).unwrap();
        let packed_w4 =
            pack_q4_0_for_intel_npu(&rep_q4.qs, &rep_q4.scales, 1, 64, rep_q4.scales_per_row_u32)
                .unwrap();
        assert_eq!(packed_w4.nibbles_u8.len(), 32);
        assert_eq!(packed_w4.block_scales_f16.len(), 2);
    }

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[test]
    fn intel_openvino_npu_live_f16_single_dual_tiled_and_cache_parity() {
        use crate::npu::backend::GemmExecutor;
        use crate::npu::cache::ArtifactCache;

        let require_live = std::env::var("DUBU_REQUIRE_NPU_TESTS")
            .or_else(|_| std::env::var("DUBU_REQUIRE_GPU_TESTS"))
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        let tmp = tempfile::tempdir().unwrap();
        let exec = match IntelOpenVinoNpuExecutor::try_new(
            None,
            Some("test-intel-ov-npu".to_owned()),
            Some(tmp.path().to_path_buf()),
        ) {
            Ok(e) => e,
            Err(err) => {
                assert!(
                    !require_live,
                    "Intel OpenVINO NPU required by DUBU_REQUIRE_GPU_TESTS/DUBU_REQUIRE_NPU_TESTS but failed: {err}"
                );
                eprintln!("[intel-npu-parity] skipped (no live Intel OpenVINO NPU on host: {err})");
                return;
            }
        };

        let info = exec.device_info();
        eprintln!(
            "[intel-npu-parity] device=\"{}\" driver={:?} mem_bytes={:?} usm={} backend={}",
            info.full_device_name,
            info.driver_version,
            info.total_mem_bytes,
            info.has_remote_context_usm,
            exec.name()
        );

        let ref_matmul_f64 =
            |x_f32: &[f32], w_kn_f16: &[u16], m: usize, k: usize, n: usize| -> Vec<f32> {
                let mut out = vec![0.0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0.0f64;
                        for p in 0..k {
                            let xv = f16_bits_to_f32(f32_to_f16_bits(x_f32[i * k + p])) as f64;
                            let wv = f16_bits_to_f32(w_kn_f16[p * n + j]) as f64;
                            acc += xv * wv;
                        }
                        out[i * n + j] = acc as f32;
                    }
                }
                out
            };

        // 1. Single FP16 MatMul [64, 512] x [512, 512]
        let (m, k, n) = (64usize, 512usize, 512usize);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.025)
            .collect();
        let w0: Vec<u16> = (0..k * n)
            .map(|i| f32_to_f16_bits((((i * 13 + 5) % 31) as f32 - 15.0) * 0.02))
            .collect();
        let w1: Vec<u16> = (0..k * n)
            .map(|i| f32_to_f16_bits((((i * 19 + 7) % 27) as f32 - 13.0) * 0.02))
            .collect();

        let y0 = exec.gemm_f32_with_f16_weights(&x, &w0, m, k, n).unwrap();
        let ref0 = ref_matmul_f64(&x, &w0, m, k, n);
        let err_single = y0
            .iter()
            .zip(ref0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_single < 1e-2,
            "single FP16 MatMul max_abs_err={err_single:.5} >= 1e-2"
        );

        // 2. Dual FP16 MatMul [64, 512] x ([512, 512], [512, 512])
        let (dy0, dy1) = exec
            .gemm_dual_f32_with_f16_weights(&x, &w0, &w1, m, k, n)
            .unwrap();
        let ref1 = ref_matmul_f64(&x, &w1, m, k, n);
        let err_dual0 = dy0
            .iter()
            .zip(ref0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let err_dual1 = dy1
            .iter()
            .zip(ref1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_dual0 < 1e-2 && err_dual1 < 1e-2,
            "dual FP16 MatMul max_abs_err=({err_dual0:.5}, {err_dual1:.5}) >= 1e-2"
        );

        // 3. M-chunked MatMul (M=300 > 256)
        let m_big = 300usize;
        let x_big: Vec<f32> = (0..m_big * 128)
            .map(|i| (((i * 11 + 1) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let w_big: Vec<u16> = (0..128 * 128)
            .map(|i| f32_to_f16_bits((((i * 7 + 3) % 19) as f32 - 9.0) * 0.03))
            .collect();
        let y_big = exec
            .gemm_f32_with_f16_weights(&x_big, &w_big, m_big, 128, 128)
            .unwrap();
        let ref_big = ref_matmul_f64(&x_big, &w_big, m_big, 128, 128);
        let err_big = y_big
            .iter()
            .zip(ref_big.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_big < 1e-2,
            "M=300 tiled FP16 MatMul max_abs_err={err_big:.5} >= 1e-2"
        );

        // 4. Warm ArtifactCache reload (.dubu-npu persisted & re-imported via ov_core_import_model)
        let cache = ArtifactCache::new(tmp.path());
        assert!(
            cache.total_bytes() > 0,
            "expected compiled Intel NPU blob persisted in ArtifactCache"
        );
        let exec2 = IntelOpenVinoNpuExecutor::try_new(
            None,
            Some("test-intel-ov-npu".to_owned()),
            Some(tmp.path().to_path_buf()),
        )
        .unwrap();
        let y0_warm = exec2.gemm_f32_with_f16_weights(&x, &w0, m, k, n).unwrap();
        let err_warm = y0_warm
            .iter()
            .zip(ref0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            err_warm < 1e-2,
            "warm cached FP16 MatMul max_abs_err={err_warm:.5} >= 1e-2"
        );

        eprintln!(
            "[intel-npu-parity] PASS single={err_single:.5} dual=({err_dual0:.5},{err_dual1:.5}) tiled_m300={err_big:.5} warm_cache={err_warm:.5} cache_bytes={}",
            cache.total_bytes()
        );
    }

    #[test]
    fn intel_scratch_buffers_reuse_capacity() {
        let mut scratch = IntelScratchBuffers::default();
        let x_ptr = scratch.ensure_x_f16(1024).as_ptr();
        let xp_ptr = scratch.ensure_x_padded(2048).as_ptr();
        let y_ptr = scratch.ensure_y_f16(512).as_ptr();
        assert_eq!(scratch.x_f16.capacity(), 1024);
        assert_eq!(scratch.x_padded.capacity(), 2048);
        assert_eq!(scratch.y_f16.capacity(), 512);

        // Smaller requests must reuse the exact same backing allocations without reallocating.
        assert_eq!(scratch.ensure_x_f16(256).as_ptr(), x_ptr);
        assert_eq!(scratch.ensure_x_padded(512).as_ptr(), xp_ptr);
        assert_eq!(scratch.ensure_y_f16(128).as_ptr(), y_ptr);
        assert_eq!(scratch.x_f16.len(), 1024);
        assert_eq!(scratch.ensure_x_f16(256).len(), 256);
    }

    #[test]
    fn intel_quant_env_var_and_q4_q8_dequant_fallback_parity() {
        assert!(quant_graphs_enabled_from_val(None));
        assert!(quant_graphs_enabled_from_val(Some("1")));
        assert!(!quant_graphs_enabled_from_val(Some("0")));

        let (m, k, n, bs) = (4usize, 64usize, 8usize, 32usize);
        let k_blocks = k.div_ceil(bs);
        let block_bytes = (bs * 4).div_ceil(8);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.04)
            .collect();

        // Q4_0 W4A16 unpack vs FP16 dequant fallback parity.
        let mut w_q4_packed = vec![0u8; n * k_blocks * block_bytes];
        let mut w_q4_scales = vec![0u16; n * k_blocks];
        let mut w4_ref = vec![0.0f64; k * n];
        for r in 0..n {
            for b in 0..k_blocks {
                let s_bits = f32_to_f16_bits(0.025 + ((r + b * 3) % 5) as f32 * 0.005);
                let s_f32 = f16_bits_to_f32(s_bits);
                w_q4_scales[r * k_blocks + b] = s_bits;
                for i in 0..bs {
                    let q_u4 = ((r * 7 + b * 5 + i * 3) % 16) as u8;
                    let idx = (r * k_blocks + b) * block_bytes + (i / 2);
                    if i % 2 == 0 {
                        w_q4_packed[idx] |= q_u4;
                    } else {
                        w_q4_packed[idx] |= q_u4 << 4;
                    }
                    w4_ref[(b * bs + i) * n + r] = (s_f32 * ((q_u4 as i32 - 8) as f32)) as f64;
                }
            }
        }
        let (wq_i8, ws_kn) = unpack_q4_to_w4a16_kn(&w_q4_packed, &w_q4_scales, k, n, bs).unwrap();
        let w4_f16 = dequant_q4_packed_to_f16_kn(&w_q4_packed, &w_q4_scales, k, n, bs).unwrap();
        for c in 0..k {
            for r in 0..n {
                let d_w4 = f16_bits_to_f32(ws_kn[(c / bs) * n + r]) * wq_i8[c * n + r] as f32;
                let d_f16 = f16_bits_to_f32(w4_f16[c * n + r]);
                assert!(
                    (d_w4 - d_f16).abs() < 1e-3,
                    "W4A16 vs FP16 fallback mismatch at ({c},{r}): {d_w4} vs {d_f16}"
                );
            }
        }

        // Q8_0 dequant fallback + W8A8 packing math parity.
        let mut w_q8 = vec![0i8; n * k];
        let mut w_q8_scales = vec![0u16; n * k_blocks];
        let mut w8_ref = vec![0.0f64; k * n];
        for r in 0..n {
            for b in 0..k_blocks {
                let s_bits = f32_to_f16_bits(0.015 + ((r * 3 + b) % 5) as f32 * 0.004);
                let s_f32 = f16_bits_to_f32(s_bits);
                w_q8_scales[r * k_blocks + b] = s_bits;
                for i in 0..bs {
                    let q = (((r * 13 + b * 17 + i * 5) % 127) as i32 - 63) as i8;
                    w_q8[r * k + b * bs + i] = q;
                    w8_ref[(b * bs + i) * n + r] = (s_f32 * q as f32) as f64;
                }
            }
        }
        let w8_f16 = dequant_q8_to_f16_kn(&w_q8, &w_q8_scales, k, n, bs).unwrap();
        let (x_q, x_s) = quantize_activations_per_row_i8(&x, m, 32, k);
        let (w_q_kn, w_s_n) =
            pack_w8_weights_per_channel_kn(&w_q8, &w_q8_scales, k, n, bs).unwrap();

        for i in 0..m {
            let sx = f16_bits_to_f32(x_s[i]) as f64;
            for j in 0..n {
                let sw = f16_bits_to_f32(w_s_n[j]) as f64;
                let mut acc_ref = 0.0f64;
                let mut acc_f16 = 0.0f64;
                let mut acc_w8 = 0.0f64;
                for c in 0..k {
                    acc_ref += x[i * k + c] as f64 * w8_ref[c * n + j];
                    acc_f16 += x[i * k + c] as f64 * f16_bits_to_f32(w8_f16[c * n + j]) as f64;
                    acc_w8 += (x_q[i * k + c] as f64 * sx) * (w_q_kn[c * n + j] as f64 * sw);
                }
                assert!(
                    (acc_ref - acc_f16).abs() < 2e-3,
                    "Q8 FP16 fallback mismatch at ({i},{j}): ref={acc_ref} got={acc_f16}"
                );
                assert!(
                    (acc_ref - acc_w8).abs() < 0.15,
                    "Q8 W8A8 mismatch at ({i},{j}): ref={acc_ref} got={acc_w8}"
                );
            }
        }
        assert!(x_s[m..].iter().all(|&s| s == 0));
    }

    fn assert_axis_plan(dim: usize, slices: &[IntelSlice], canonical: bool, max_allowed: usize) {
        assert!(!slices.is_empty(), "dim {dim} had no slices");
        let mut cursor = 0usize;
        for s in slices {
            assert_eq!(s.offset, cursor, "gap/overlap at dim {dim}: {slices:?}");
            assert!(s.len > 0, "empty slice at dim {dim}");
            assert!(s.len <= s.static_dim, "slice len > static_dim at dim {dim}");
            assert!(
                s.static_dim <= max_allowed,
                "tile {} exceeds {max_allowed} at dim {dim}",
                s.static_dim
            );
            assert!(s.len <= INTEL_STATIC_TILE_LARGE.max(INTEL_LEGACY_TILE_DIM));
            if canonical {
                assert!(
                    s.static_dim == INTEL_STATIC_TILE_SMALL
                        || s.static_dim == INTEL_STATIC_TILE_LARGE,
                    "non-canonical static_dim {} at dim {dim}",
                    s.static_dim
                );
            }
            cursor += s.len;
        }
        assert_eq!(cursor, dim, "incomplete coverage at dim {dim}: {slices:?}");
    }

    #[test]
    fn intel_kn_tile_planner_covers_all_dims_with_canonical_static_slices() {
        let dims = [
            512usize, 2048, 3072, 4096, 5000, 5376, 6144, 8192, 9728, 12288, 14336,
        ];
        for dim in dims {
            for mode in [
                IntelTileMode::Auto,
                IntelTileMode::Static2048,
                IntelTileMode::Static4096,
            ] {
                let slices = plan_intel_dim_tiles(dim, mode);
                assert_axis_plan(dim, &slices, true, INTEL_STATIC_TILE_LARGE);
                let distinct: std::collections::BTreeSet<usize> =
                    slices.iter().map(|s| s.static_dim).collect();
                assert!(
                    distinct.len() <= 2,
                    "mode {mode:?} dim {dim} has too many static shapes: {distinct:?}"
                );
            }
            let legacy = plan_intel_dim_tiles(dim, IntelTileMode::Legacy5376);
            assert_axis_plan(dim, &legacy, false, INTEL_LEGACY_TILE_DIM);
        }

        // Spot-check auto decomposition:
        // 5376 -> 4096 + 1280(pad 2048), 6144 -> 4096 + 2048, 8192 -> 2 x 4096.
        let p5376 = plan_intel_kn_tiles_with_mode(5376, 5376, IntelTileMode::Auto);
        assert_eq!(p5376.k_slices.len(), 2);
        assert_eq!((p5376.k_slices[0].offset, p5376.k_slices[0].len), (0, 4096));
        assert_eq!(
            (p5376.k_slices[1].offset, p5376.k_slices[1].len),
            (4096, 1280)
        );
        assert_eq!(p5376.k_slices[1].static_dim, 2048);
        assert!(!p5376.is_identity_single());

        let p6144 = plan_intel_kn_tiles_with_mode(6144, 6144, IntelTileMode::Auto);
        assert_eq!(p6144.k_slices.len(), 2);
        assert_eq!(
            p6144.k_slices[1],
            IntelSlice {
                offset: 4096,
                len: 2048,
                static_dim: 2048
            }
        );

        let p8192 = plan_intel_kn_tiles_with_mode(8192, 8192, IntelTileMode::Auto);
        assert_eq!(p8192.k_slices.len(), 2);
        assert!(
            p8192
                .k_slices
                .iter()
                .all(|s| s.static_dim == 4096 && s.len == 4096)
        );

        let p9728 = plan_intel_kn_tiles_with_mode(9728, 9728, IntelTileMode::Auto);
        assert_eq!(p9728.k_slices.len(), 3);
        assert_eq!(p9728.k_slices[2].len, 1536);
        assert_eq!(p9728.k_slices[2].static_dim, 2048);

        let p14336 = plan_intel_kn_tiles_with_mode(14336, 14336, IntelTileMode::Auto);
        assert_eq!(p14336.k_slices.len(), 4);
        assert_eq!(
            p14336.k_slices[3],
            IntelSlice {
                offset: 12288,
                len: 2048,
                static_dim: 2048
            }
        );
        assert!(p14336.total_tiles() <= 16);

        // Default `plan_intel_kn_tiles` must match the active default mode (auto in clean env).
        let active = plan_intel_kn_tiles(5376, 9728);
        let expected = plan_intel_kn_tiles_with_mode(5376, 9728, active.mode);
        assert_eq!(active, expected);
    }

    #[test]
    fn intel_tile_mode_env_parsing_and_wrapper_overhead_stats() {
        assert_eq!(intel_tile_mode_from_val(None), IntelTileMode::Auto);
        assert_eq!(intel_tile_mode_from_val(Some("")), IntelTileMode::Auto);
        assert_eq!(intel_tile_mode_from_val(Some("auto")), IntelTileMode::Auto);
        assert_eq!(
            intel_tile_mode_from_val(Some("2048")),
            IntelTileMode::Static2048
        );
        assert_eq!(
            intel_tile_mode_from_val(Some("4096")),
            IntelTileMode::Static4096
        );
        assert_eq!(
            intel_tile_mode_from_val(Some("legacy5376")),
            IntelTileMode::Legacy5376
        );
        assert_eq!(
            intel_tile_mode_from_val(Some(" LEGACY5376 ")),
            IntelTileMode::Legacy5376
        );
        assert_eq!(intel_tile_mode_from_val(Some("bogus")), IntelTileMode::Auto);

        let mut stats = OvWrapperOverheadStats::default();
        stats.record_tile(100, 1_000, 50);
        stats.record_tile(200, 2_000, 150);
        assert_eq!(stats.calls, 2);
        assert_eq!(stats.tiles, 2);
        assert_eq!(stats.pack_ns, 300);
        assert_eq!(stats.infer_ns, 3_000);
        assert_eq!(stats.unpack_ns, 200);
        assert_eq!(stats.wrapper_ns(), 500);
        assert_eq!(stats.total_ns(), 3_500);
        assert!((stats.wrapper_fraction() - 500.0 / 3500.0).abs() < 1e-9);
        stats.add_pack_ns(50);
        stats.add_unpack_ns(25);
        assert_eq!(stats.pack_ns, 350);
        assert_eq!(stats.unpack_ns, 225);
        let line = stats.telemetry_line();
        assert!(line.contains("[dubu-npu-profile] intel_npu wrapper"));
        assert!(line.contains("calls=2"));
        assert!(line.contains("tiles=2"));
        assert!(line.contains("pack_us="));
        assert!(line.contains("infer_us="));
        assert!(line.contains("unpack_us="));
    }

    #[test]
    fn intel_tile_scratch_buffers_reuse_without_reallocation() {
        let mut scratch = IntelScratchBuffers::default();
        let x_ptr = scratch.ensure_x_tile_f16(4096).as_ptr();
        let w_ptr = scratch.ensure_w_tile_f16(2048).as_ptr();
        assert_eq!(scratch.ensure_x_tile_f16(1024).as_ptr(), x_ptr);
        assert_eq!(scratch.ensure_w_tile_f16(512).as_ptr(), w_ptr);
        assert_eq!(scratch.x_tile_f16.len(), 4096);
        assert_eq!(scratch.w_tile_f16.len(), 2048);
    }
}
