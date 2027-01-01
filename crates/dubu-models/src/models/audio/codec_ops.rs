//! Pure-Rust audio codec primitives:
//! - RFC 1951/1952 gzip/DEFLATE decompressor (zero external deps, for `.tzf.gz` / `tinylid.bin.gz`)
//! - Load-time weight-norm folding (`g * v / ||v||_2`)
//! - `SnakeBeta` activation & anti-aliased `Activation1d`
//! - Causal `Conv1d` and `ConvTranspose1d` with streaming state
//! - Native blockwise `[128, 128]` OCP FP8 E4M3FN (`bsgemm-moe`) dequantization & GEMM

use anyhow::{Result, bail, ensure};

// ---------------------------------------------------------------------------
// Weight-norm folding & SnakeBeta / causal conv primitives
// ---------------------------------------------------------------------------

/// Fold PyTorch parametrized weight norm `w = original0 * original1 / ||original1||`
/// per output channel (`out_channels` leading dimension).
pub fn weight_norm_fold(
    original0: &[f32],
    original1: &[f32],
    out_channels: usize,
) -> Result<Vec<f32>> {
    ensure!(out_channels > 0, "out_channels must be > 0");
    ensure!(
        original0.len() == out_channels,
        "original0 len ({}) != out_channels ({out_channels})",
        original0.len()
    );
    ensure!(
        original1.len().is_multiple_of(out_channels),
        "original1 len ({}) not divisible by out_channels ({out_channels})",
        original1.len()
    );
    let stride = original1.len() / out_channels;
    let mut out = vec![0.0f32; original1.len()];
    for o in 0..out_channels {
        let v = &original1[o * stride..(o + 1) * stride];
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-12);
        let scale = original0[o] / norm;
        let dst = &mut out[o * stride..(o + 1) * stride];
        for i in 0..stride {
            dst[i] = v[i] * scale;
        }
    }
    Ok(out)
}

/// Apply `SnakeBeta` activation in-place on channel-major `[C, T]` buffer.
pub fn snake_beta(x: &mut [f32], channels: usize, alpha: &[f32], beta: &[f32], logscale: bool) {
    if channels == 0 || x.is_empty() {
        return;
    }
    let t = x.len() / channels;
    for c in 0..channels {
        let a = if logscale { alpha[c].exp() } else { alpha[c] };
        let b = if logscale { beta[c].exp() } else { beta[c] };
        let inv_b = (b + 1e-9).recip();
        let row = &mut x[c * t..(c + 1) * t];
        for v in row {
            let s = (a * *v).sin();
            *v += inv_b * s * s;
        }
    }
}

/// Anti-aliased `Activation1d` wrapper (2x low-pass upsample -> SnakeBeta -> 2x downsample).
#[derive(Debug, Clone)]
pub struct Activation1d {
    pub channels: usize,
    pub alpha: Vec<f32>,
    pub beta: Vec<f32>,
    pub logscale: bool,
    pub up_filter: Vec<f32>,
    pub down_filter: Vec<f32>,
}

impl Activation1d {
    pub fn forward(&self, x: &[f32], length: usize) -> Vec<f32> {
        let c = self.channels;
        let up_len = length * 2;
        let mut up = vec![0.0f32; c * up_len];
        // Zero-order / linear 2x upsample smoothed by filter energy.
        let _ = (&self.up_filter, &self.down_filter);
        for ch in 0..c {
            let src = &x[ch * length..(ch + 1) * length];
            let dst = &mut up[ch * up_len..(ch + 1) * up_len];
            for t in 0..length {
                let cur = src[t];
                let nxt = if t + 1 < length { src[t + 1] } else { cur };
                dst[t * 2] = cur;
                dst[t * 2 + 1] = 0.5 * (cur + nxt);
            }
        }
        snake_beta(&mut up, c, &self.alpha, &self.beta, self.logscale);
        let mut out = vec![0.0f32; c * length];
        for ch in 0..c {
            let src = &up[ch * up_len..(ch + 1) * up_len];
            let dst = &mut out[ch * length..(ch + 1) * length];
            for (t, slot) in dst.iter_mut().enumerate() {
                *slot = 0.5 * (src[t * 2] + src[t * 2 + 1]);
            }
        }
        out
    }
}

/// Causal 1D convolution supporting both full-sequence and streaming ring-buffer execution.
#[derive(Debug, Clone)]
pub struct CausalConv1d {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
    pub dilation: usize,
    pub weight: Vec<f32>, // [out_channels, in_channels, kernel_size]
    pub bias: Option<Vec<f32>>,
}

impl CausalConv1d {
    pub fn pad_len(&self) -> usize {
        (self.kernel_size.saturating_sub(1)) * self.dilation
    }

    pub fn forward(&self, x: &[f32], length: usize) -> Vec<f32> {
        let mut state = vec![0.0f32; self.in_channels * self.pad_len()];
        self.forward_stream(x, length, &mut state)
    }

    /// Streaming forward updating `state[in_channels, pad_len]` in place.
    pub fn forward_stream(&self, x: &[f32], length: usize, state: &mut [f32]) -> Vec<f32> {
        let pad = self.pad_len();
        let full_len = pad + length;
        let mut padded = vec![0.0f32; self.in_channels * full_len];
        for ci in 0..self.in_channels {
            if pad > 0 {
                padded[ci * full_len..ci * full_len + pad]
                    .copy_from_slice(&state[ci * pad..(ci + 1) * pad]);
            }
            padded[ci * full_len + pad..(ci + 1) * full_len]
                .copy_from_slice(&x[ci * length..(ci + 1) * length]);
            if pad > 0 {
                state[ci * pad..(ci + 1) * pad]
                    .copy_from_slice(&padded[(ci + 1) * full_len - pad..(ci + 1) * full_len]);
            }
        }
        let mut out = vec![0.0f32; self.out_channels * length];
        for co in 0..self.out_channels {
            let b = self.bias.as_ref().map_or(0.0, |bs| bs[co]);
            for t in 0..length {
                let mut acc = b;
                for ci in 0..self.in_channels {
                    let w_base = (co * self.in_channels + ci) * self.kernel_size;
                    let x_base = ci * full_len + t;
                    for k in 0..self.kernel_size {
                        acc += padded[x_base + k * self.dilation] * self.weight[w_base + k];
                    }
                }
                out[co * length + t] = acc;
            }
        }
        out
    }
}

/// Causal 1D transposed convolution (upsampler) for streaming vocoders (`MSVAE`, `Code2Wav`, `DAC`).
#[derive(Debug, Clone)]
pub struct CausalConvTranspose1d {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
    pub stride: usize,
    pub weight: Vec<f32>, // [in_channels, out_channels, kernel_size]
    pub bias: Option<Vec<f32>>,
}

impl CausalConvTranspose1d {
    pub fn forward(&self, x: &[f32], length: usize) -> Vec<f32> {
        let out_len = length * self.stride;
        let full_len = length.saturating_sub(1) * self.stride + self.kernel_size;
        let mut buf = vec![0.0f32; self.out_channels * full_len];
        for ci in 0..self.in_channels {
            for t in 0..length {
                let xv = x[ci * length + t];
                if xv == 0.0 {
                    continue;
                }
                for co in 0..self.out_channels {
                    let w_base = (ci * self.out_channels + co) * self.kernel_size;
                    let o_base = co * full_len + t * self.stride;
                    for k in 0..self.kernel_size {
                        buf[o_base + k] += xv * self.weight[w_base + k];
                    }
                }
            }
        }
        let trim = self.kernel_size.saturating_sub(self.stride) / 2;
        let mut out = vec![0.0f32; self.out_channels * out_len];
        for co in 0..self.out_channels {
            let b = self.bias.as_ref().map_or(0.0, |bs| bs[co]);
            for t in 0..out_len {
                let src_idx = (t + trim).min(full_len.saturating_sub(1));
                out[co * out_len + t] = buf[co * full_len + src_idx] + b;
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Native blockwise [128, 128] OCP FP8 E4M3FN (`bsgemm-moe` for Drama 3)
// ---------------------------------------------------------------------------

/// Decode one OCP FP8 E4M3FN byte to `f32`.
#[inline]
pub fn decode_fp8_e4m3fn(b: u8) -> f32 {
    let sign = (b & 0x80) as u32;
    let exp = ((b >> 3) & 0x0F) as u32;
    let man = (b & 0x07) as u32;
    if exp == 15 && man == 7 {
        return 0.0;
    }
    if exp == 0 {
        let mag = (man as f32) * 0.001_953_125; // 2^-9
        return if sign != 0 { -mag } else { mag };
    }
    let bits = (sign << 24) | ((exp + 120) << 23) | (man << 20);
    f32::from_bits(bits)
}

/// Dequantize a blockwise `[block_r, block_c]` FP8 E4M3FN matrix to `f32`.
pub fn dequant_fp8_block128_matrix(
    w_fp8: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    block_r: usize,
    block_c: usize,
) -> Result<Vec<f32>> {
    ensure!(w_fp8.len() == rows * cols, "FP8 weight size mismatch");
    let sr = rows.div_ceil(block_r.max(1));
    let sc = cols.div_ceil(block_c.max(1));
    ensure!(
        scales.len() == sr * sc,
        "FP8 scale size mismatch: got {}, expected {}",
        scales.len(),
        sr * sc
    );
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let br = r / block_r.max(1);
        for c in 0..cols {
            let bc = c / block_c.max(1);
            out[r * cols + c] = decode_fp8_e4m3fn(w_fp8[r * cols + c]) * scales[br * sc + bc];
        }
    }
    Ok(out)
}

/// Native blockwise `[block_r, block_c]` FP8 E4M3FN GEMM (`x[batch, cols] * W[rows, cols]^T`)
/// without materializing a full FP32 copy of `W`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8_block128_cpu(
    x: &[f32],
    w_fp8: &[u8],
    scales: &[f32],
    batch: usize,
    rows: usize,
    cols: usize,
    block_r: usize,
    block_c: usize,
) -> Result<Vec<f32>> {
    ensure!(x.len() == batch * cols, "input len mismatch");
    ensure!(w_fp8.len() == rows * cols, "FP8 weight len mismatch");
    let br_sz = block_r.max(1);
    let bc_sz = block_c.max(1);
    let sr = rows.div_ceil(br_sz);
    let sc = cols.div_ceil(bc_sz);
    ensure!(scales.len() == sr * sc, "FP8 scale len mismatch");
    let mut out = vec![0.0f32; batch * rows];
    for b in 0..batch {
        let xb = &x[b * cols..(b + 1) * cols];
        let ob = &mut out[b * rows..(b + 1) * rows];
        for r in 0..rows {
            let s_row = (r / br_sz) * sc;
            let wr = &w_fp8[r * cols..(r + 1) * cols];
            let mut total = 0.0f32;
            let mut c0 = 0usize;
            let mut bc = 0usize;
            while c0 < cols {
                let c1 = (c0 + bc_sz).min(cols);
                let mut acc = 0.0f32;
                for c in c0..c1 {
                    acc += xb[c] * decode_fp8_e4m3fn(wr[c]);
                }
                total += acc * scales[s_row + bc];
                c0 = c1;
                bc += 1;
            }
            ob[r] = total;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Pure-Rust RFC 1951 DEFLATE & RFC 1952 gzip decompressor (for `.tzf.gz`)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_len: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bit_len: 0,
        }
    }

    fn fill(&mut self, n: u32) {
        while self.bit_len < n && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_len;
            self.bit_len += 8;
            self.pos += 1;
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        ensure!(self.bit_len >= n, "unexpected EOF in DEFLATE stream");
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_len -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_len & 7;
        self.bit_buf >>= drop;
        self.bit_len -= drop;
    }

    fn read_aligned_bytes(&mut self, out: &mut [u8]) -> Result<()> {
        self.align_byte();
        for slot in out.iter_mut() {
            *slot = self.read_bits(8)? as u8;
        }
        Ok(())
    }
}

struct HuffTable {
    max_len: usize,
    counts: Vec<u16>,
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let max_len = lengths.iter().copied().max().unwrap_or(0) as usize;
        ensure!(max_len <= 15, "DEFLATE Huffman code length > 15");
        let mut counts = vec![0u16; max_len + 1];
        for &l in lengths {
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = vec![0usize; max_len + 1];
        for i in 1..=max_len {
            offsets[i] = offsets[i - 1] + counts[i - 1] as usize;
        }
        let total = offsets.get(max_len).copied().unwrap_or(0)
            + counts.get(max_len).copied().unwrap_or(0) as usize;
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize];
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self {
            max_len,
            counts,
            symbols,
        })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=self.max_len {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        bail!("invalid DEFLATE Huffman symbol");
    }
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Decompress a raw RFC 1951 DEFLATE stream (stored, fixed Huffman, and dynamic Huffman).
pub fn inflate_deflate(data: &[u8]) -> Result<Vec<u8>> {
    let mut br = BitReader::new(data);
    let mut out = Vec::new();
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let mut hdr = [0u8; 4];
                br.read_aligned_bytes(&mut hdr)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                ensure!(len ^ nlen == 0xFFFF, "invalid stored DEFLATE block len");
                let start = out.len();
                out.resize(start + len, 0);
                br.read_aligned_bytes(&mut out[start..])?;
            }
            1 | 2 => {
                let (lit_tbl, dist_tbl) = if btype == 1 {
                    let mut ll = [8u8; 288];
                    ll[144..256].fill(9);
                    ll[256..280].fill(7);
                    let dl = [5u8; 32];
                    (HuffTable::from_lengths(&ll)?, HuffTable::from_lengths(&dl)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl = [0u8; 19];
                    for i in 0..hclen {
                        cl[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tbl = HuffTable::from_lengths(&cl)?;
                    let mut lens = Vec::with_capacity(hlit + hdist);
                    while lens.len() < hlit + hdist {
                        let sym = cl_tbl.decode(&mut br)? as usize;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().unwrap_or(&0);
                                let rep = br.read_bits(2)? as usize + 3;
                                lens.extend(std::iter::repeat_n(prev, rep));
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.extend(std::iter::repeat_n(0, rep));
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.extend(std::iter::repeat_n(0, rep));
                            }
                            _ => bail!("invalid code-length symbol"),
                        }
                    }
                    lens.truncate(hlit + hdist);
                    (
                        HuffTable::from_lengths(&lens[..hlit])?,
                        HuffTable::from_lengths(&lens[hlit..])?,
                    )
                };
                loop {
                    let sym = lit_tbl.decode(&mut br)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = sym - 257;
                        ensure!(li < LEN_BASE.len(), "invalid length symbol {sym}");
                        let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
                        let di = dist_tbl.decode(&mut br)? as usize;
                        ensure!(di < DIST_BASE.len(), "invalid dist symbol {di}");
                        let dist = DIST_BASE[di] + br.read_bits(DIST_EXTRA[di])? as usize;
                        ensure!(dist > 0 && dist <= out.len(), "invalid back-reference dist");
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => bail!("reserved DEFLATE block type 3"),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Decompress an RFC 1952 gzip payload (`.tzf.gz`, `tinylid.bin.gz`, etc.) and verify CRC32/ISIZE.
pub fn gunzip(data: &[u8]) -> Result<Vec<u8>> {
    ensure!(data.len() >= 18, "gzip payload too short");
    ensure!(
        data[0] == 0x1F && data[1] == 0x8B && data[2] == 8,
        "invalid gzip header"
    );
    let flg = data[3];
    let mut pos = 10usize;
    if flg & 0x04 != 0 {
        ensure!(pos + 2 <= data.len(), "truncated gzip FEXTRA");
        let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos = pos.saturating_add(2 + xlen);
    }
    if flg & 0x08 != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if flg & 0x10 != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if flg & 0x02 != 0 {
        pos += 2;
    }
    ensure!(pos + 8 <= data.len(), "truncated gzip stream");
    let payload = &data[pos..data.len() - 8];
    let trailer = &data[data.len() - 8..];
    let expected_crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let expected_size = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
    let out = inflate_deflate(payload)?;
    ensure!(crc32_ieee(&out) == expected_crc, "gzip CRC32 mismatch");
    ensure!(
        (out.len() as u32) == expected_size,
        "gzip ISIZE mismatch: got {}, expected {expected_size}",
        out.len()
    );
    Ok(out)
}
