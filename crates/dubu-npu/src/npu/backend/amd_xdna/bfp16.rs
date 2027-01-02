use crate::npu::error::{NpuError, Result};

// ---------------------------------------------------------------------------
// Pure-Rust bfp16ebs8 block codec & AIE2P (XDNA 2) transaction generator
// ---------------------------------------------------------------------------

pub const BFP16_X_BLOCK_WORDS: usize = 576; // 16 rows × 128 k (2304 B)
pub const BFP16_W_HALF_WORDS: usize = 2336; // 64 cols × 128 k + 64 bf16 bias (9344 B)
pub const BFP16_W_CHUNK_WORDS: usize = 2 * BFP16_W_HALF_WORDS;
pub const BFP16_ROUND_ROWS: usize = 256;
pub const BFP16_BLOCK_COLS: usize = 1024;
pub const BFP16_COLUMNS: usize = 8;
pub const BFP16_CORE_ROWS: usize = 4;
pub const BFP16_MAX_ROUNDS: usize = 31;
pub(super) const BFP16_KC_DOUBLE: u32 = 12;
pub(super) const BFP16_KC_SINGLE: u32 = 24;
pub(super) const BFP16_CT_RTP_ADDR: u32 = 58_112;
pub(super) const BFP16_MT_BD_BASE: u32 = 0xA_0000;
pub(super) const BFP16_MT_BD_STRIDE: u32 = 0x20;
pub(super) const BFP16_MT_LOCK_BASE: u32 = 0xC_0000;
pub(super) const BFP16_MT_LOCK_STRIDE: u32 = 0x10;
pub(super) const BFP16_MT_OWN_WORDS: u32 = 0x8_0000 / 4;
pub(super) const BFP16_MT_OWN_LOCK: u32 = 64;
pub(super) const BFP16_MT_PANEL_ADDR: [u32; 2] = [65_536, 294_912];
pub(super) const BFP16_MT_S2MM0_BD: [u32; 2] = [20, 21];
pub(super) const BFP16_MT_LO_BD: [u32; 2] = [22, 23];
pub(super) const BFP16_MT_HI_BD: [u32; 2] = [44, 45];
pub(super) const BFP16_MT_PANEL_PROD: [u32; 2] = [8, 9];
pub(super) const BFP16_MT_PANEL_CONS: [u32; 2] = [10, 11];
pub(super) const BFP16_MT_S2MM0_QUEUE: u32 = 0xA_0604;
pub(super) const BFP16_MT_MM2S0_QUEUE: u32 = 0xA_0634;
pub(super) const BFP16_MT_MM2S1_QUEUE: u32 = 0xA_063C;
pub(super) const BFP16_MT_RING_FREE: u32 = 8;
pub(super) const BFP16_MT_RING_LO: u32 = 10;
pub(super) const BFP16_MT_RING_HI: u32 = 11;
pub(super) const BFP16_MT_CHUNK_LO: [u32; 2] = [8, 9];
pub(super) const BFP16_MT_CHUNK_HI: [u32; 2] = [10, 11];
pub(super) const BFP16_MT_LO_PANEL_BD: [u32; 2] = [18, 19];
pub(super) const BFP16_MT_HI_PANEL_BD: [u32; 2] = [46, 47];

#[inline]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let u = v.to_bits();
    ((u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Scale-invariant guard against `bfp16ebs8` 8-element shared-exponent underflow/non-finite values.
///
/// Rejects inputs with any non-finite element or when more than `BFP16_MAX_CLIPPED_RATIO` of
/// nonzero lanes fall below `block_max / 128` inside their 8-element block (such as unrotated LLM
/// outlier channels), allowing `NpuSession` to fall back cleanly to the GPU.
pub const BFP16_MAX_CLIPPED_RATIO: f32 = 0.02;

pub fn check_bfp16_activation_range(x: &[f32]) -> Result<()> {
    if x.is_empty() {
        return Ok(());
    }
    let mut clipped = 0usize;
    let mut nonzero = 0usize;
    for blk in x.chunks(8) {
        let mut bmax = 0.0f32;
        for &v in blk {
            if !v.is_finite() {
                return Err(NpuError::ExecutionFailed(
                    "XDNA2 bfp16ebs8 guard: non-finite activation".into(),
                ));
            }
            let av = v.abs();
            if av > bmax {
                bmax = av;
            }
            if v != 0.0 {
                nonzero += 1;
            }
        }
        if bmax > 0.0 {
            let thr = bmax / 128.0;
            for &v in blk {
                if v != 0.0 && v.abs() < thr {
                    clipped += 1;
                }
            }
        }
    }
    if nonzero > 0 && (clipped as f32) > BFP16_MAX_CLIPPED_RATIO * (nonzero as f32) {
        return Err(NpuError::ExecutionFailed(format!(
            "XDNA2 bfp16ebs8 guard: {clipped}/{nonzero} ({:.2}%) lanes clip below block_max/128",
            (clipped as f32) * 100.0 / (nonzero as f32)
        )));
    }
    Ok(())
}

/// Encode 8 `bf16` values into a 9-byte `bfp16ebs8` block (shared exp + 8 signed `i8` mantissas).
/// Matches the AIE2P hardware `conv_even` rounding (`value = mantissa * 2^(exp - 133)`).
#[inline]
pub fn encode_bfp16_block(out: &mut [u8; 9], vals: &[u16; 8]) {
    let mut ex = [0i32; 8];
    let mut mx = 0i32;
    for i in 0..8 {
        let e = ((vals[i] >> 7) & 0xFF) as i32;
        ex[i] = e;
        if e > mx {
            mx = e;
        }
    }
    out[0] = mx as u8;
    for i in 0..8 {
        let mut mag = ((vals[i] & 0x7F) as i32) << 16;
        if ex[i] != 0 {
            mag |= 0x0080_0000;
        }
        let s = if (vals[i] & 0x8000) != 0 { -mag } else { mag };
        let sh = (17 + mx - ex[i]).min(31) as u32;
        let mut q = s >> sh;
        let rem = s.wrapping_sub(((q as u32).wrapping_shl(sh)) as i32);
        let half = 1i32.wrapping_shl(sh.saturating_sub(1));
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        if q > 127 {
            q = 127;
        }
        out[1 + i] = q as i8 as u8;
    }
}

/// Decode a 9-byte `bfp16ebs8` block back to 8 FP32 values.
#[inline]
pub fn decode_bfp16_block(blk: &[u8; 9]) -> [f32; 8] {
    let scale = 2.0f32.powi((blk[0] as i32) - 133);
    let mut out = [0.0f32; 8];
    for i in 0..8 {
        out[i] = (blk[1 + i] as i8 as f32) * scale;
    }
    out
}

#[inline]
pub fn bfp16_x_bytes(m_pad: usize, k_pad: usize) -> usize {
    (m_pad / 16) * (k_pad / 128) * BFP16_X_BLOCK_WORDS * 4
}

#[inline]
pub fn bfp16_w_bytes(n_pad: usize, k_pad: usize) -> usize {
    (n_pad / 128) * (k_pad / 128) * BFP16_W_CHUNK_WORDS * 4
}

/// Pack row-major `x[m, k]` (converted from `f32` via RNE `bf16`) into XDNA 2 `bfp16ebs8` X layout.
pub fn pack_x_bfp16_from_f32(
    dst: &mut [u8],
    x: &[f32],
    m: usize,
    k: usize,
    m_pad: usize,
    k_pad: usize,
) {
    use rayon::prelude::*;
    let kc = k_pad / 128;
    let k8_pad = k_pad / 8;
    let x_blk_bytes = BFP16_X_BLOCK_WORDS * 4;
    let row_blk_stride = kc * x_blk_bytes;
    dst.par_chunks_mut(row_blk_stride)
        .enumerate()
        .for_each(|(r_blk, blk_dst)| {
            let r_start = r_blk * 16;
            for r_local in 0..16 {
                let r = r_start + r_local;
                let r_half = r_local / 8;
                let r_sub = r_local % 8;
                for k8 in 0..k8_pad {
                    let kc_i = k8 / 16;
                    let kt = k8 % 16;
                    let off = kc_i * x_blk_bytes + kt * 144 + r_half * 72 + r_sub * 9;
                    if r < m && k8 * 8 < k {
                        let mut vals = [0u16; 8];
                        let row_off = r * k + k8 * 8;
                        for (i, slot) in vals.iter_mut().enumerate() {
                            if k8 * 8 + i < k {
                                *slot = f32_to_bf16_rne(x[row_off + i]);
                            }
                        }
                        let mut blk = [0u8; 9];
                        encode_bfp16_block(&mut blk, &vals);
                        blk_dst[off..off + 9].copy_from_slice(&blk);
                    } else {
                        blk_dst[off..off + 9].fill(0);
                    }
                }
            }
        });
    let _ = m_pad;
}

/// CPU pack matching [`pack_x_bfp16_from_f32`] layout and `dubu_xdna_pack_x_f32_to_bfp16ebs8`
/// semantics (RNE `bf16`, non-finite sanitization, and `[clipped, nonzero, nonfinite]` counters).
pub fn pack_x_bfp16_from_f32_with_stats(
    dst: &mut [u8],
    x: &[f32],
    m: usize,
    k: usize,
    m_pad: usize,
    k_pad: usize,
    stats: Option<&mut [u32; 4]>,
) {
    use rayon::prelude::*;
    let kc = k_pad / 128;
    let k8_pad = k_pad / 8;
    let x_blk_bytes = BFP16_X_BLOCK_WORDS * 4;
    let row_blk_stride = kc * x_blk_bytes;
    let want_stats = stats.is_some();

    #[inline]
    fn pack_block_scalar(
        row: &[f32],
        k_off: usize,
        k: usize,
        want_stats: bool,
    ) -> ([u8; 9], [u32; 3]) {
        let mut vals = [0u16; 8];
        let mut abs_v = [0.0f32; 8];
        let mut nonfinite = 0u32;
        let mut blk_max = 0.0f32;
        for i in 0..8 {
            let mut fv = if k_off + i < k { row[k_off + i] } else { 0.0 };
            if !fv.is_finite() {
                nonfinite = 1;
                fv = 0.0;
            }
            let a = fv.abs();
            abs_v[i] = a;
            if a > blk_max {
                blk_max = a;
            }
            vals[i] = f32_to_bf16_rne(fv);
        }
        let mut counts = [0u32; 3];
        if want_stats && (blk_max > 0.0 || nonfinite != 0) {
            let thr = blk_max * (1.0f32 / 128.0f32);
            counts[2] = nonfinite;
            for a in abs_v {
                if a > 0.0 {
                    counts[1] += 1;
                    if a < thr {
                        counts[0] += 1;
                    }
                }
            }
        }
        let mut blk = [0u8; 9];
        encode_bfp16_block(&mut blk, &vals);
        (blk, counts)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn pack_block_avx512f(
        row_ptr: *const f32,
        k_off: usize,
        k: usize,
        want_stats: bool,
    ) -> ([u8; 9], [u32; 3]) {
        use core::arch::x86_64::*;
        let rem = k.saturating_sub(k_off);
        let active_mask: __mmask16 = if rem >= 8 {
            0x00FF
        } else {
            ((1u32 << rem) - 1) as __mmask16
        };
        let v = unsafe { _mm512_maskz_loadu_ps(active_mask, row_ptr.add(k_off)) };
        let bits = _mm512_castps_si512(v);
        let exp_mask = _mm512_set1_epi32(0x7F80_0000u32 as i32);
        let nf_mask =
            active_mask & _mm512_cmpeq_epi32_mask(_mm512_and_si512(bits, exp_mask), exp_mask);
        let finite_mask = active_mask & !nf_mask;
        let sanitized_bits = _mm512_maskz_mov_epi32(finite_mask, bits);
        let abs_bits = _mm512_and_si512(sanitized_bits, _mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
        let abs_f = _mm512_castsi512_ps(abs_bits);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(sanitized_bits, 16), _mm512_set1_epi32(1));
        let rounded = _mm512_srli_epi32(
            _mm512_add_epi32(
                _mm512_add_epi32(sanitized_bits, _mm512_set1_epi32(0x7FFF)),
                lsb,
            ),
            16,
        );
        let mut r_arr = [0u32; 16];
        let mut a_arr = [0.0f32; 16];
        unsafe {
            _mm512_storeu_si512(r_arr.as_mut_ptr().cast(), rounded);
            _mm512_storeu_ps(a_arr.as_mut_ptr(), abs_f);
        }
        let mut vals = [0u16; 8];
        let mut blk_max = 0.0f32;
        for i in 0..8 {
            vals[i] = r_arr[i] as u16;
            if a_arr[i] > blk_max {
                blk_max = a_arr[i];
            }
        }
        let mut counts = [0u32; 3];
        if want_stats && (blk_max > 0.0 || nf_mask != 0) {
            let thr = blk_max * (1.0f32 / 128.0f32);
            let nz = finite_mask & _mm512_cmp_ps_mask(abs_f, _mm512_setzero_ps(), _CMP_GT_OQ);
            let clip = nz & _mm512_cmp_ps_mask(abs_f, _mm512_set1_ps(thr), _CMP_LT_OQ);
            counts[0] = clip.count_ones();
            counts[1] = nz.count_ones();
            counts[2] = u32::from(nf_mask != 0);
        }
        let mut blk = [0u8; 9];
        encode_bfp16_block(&mut blk, &vals);
        (blk, counts)
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = {
        static HAS_AVX512F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS_AVX512F.get_or_init(|| std::is_x86_feature_detected!("avx512f"))
    };

    let totals = dst
        .par_chunks_mut(row_blk_stride)
        .enumerate()
        .map(|(r_blk, blk_dst)| {
            let r_start = r_blk * 16;
            let mut local = [0u32; 3];
            for r_local in 0..16 {
                let r = r_start + r_local;
                let r_half = r_local / 8;
                let r_sub = r_local % 8;
                for k8 in 0..k8_pad {
                    let kc_i = k8 / 16;
                    let kt = k8 % 16;
                    let off = kc_i * x_blk_bytes + kt * 144 + r_half * 72 + r_sub * 9;
                    if r < m && k8 * 8 < k {
                        let row = &x[r * k..(r + 1) * k];
                        #[cfg(target_arch = "x86_64")]
                        let (blk, c) = if use_avx512 {
                            // SAFETY: `use_avx512` checked runtime feature flag; `k8 * 8 < k`.
                            unsafe { pack_block_avx512f(row.as_ptr(), k8 * 8, k, want_stats) }
                        } else {
                            pack_block_scalar(row, k8 * 8, k, want_stats)
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let (blk, c) = pack_block_scalar(row, k8 * 8, k, want_stats);
                        blk_dst[off..off + 9].copy_from_slice(&blk);
                        local[0] += c[0];
                        local[1] += c[1];
                        local[2] += c[2];
                    } else {
                        blk_dst[off..off + 9].fill(0);
                    }
                }
            }
            local
        })
        .reduce(|| [0u32; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);

    if let Some(s) = stats {
        s[0] = totals[0];
        s[1] = totals[1];
        s[2] = totals[2];
        s[3] = 0;
    }
    let _ = m_pad;
}

/// Pack `[k, n]` `f16` weights (DUBU `GemmExecutor` layout: `W[cols, rows]`) into transposed
/// XDNA 2 `bfp16ebs8` W layout `[n_pad, k_pad]` with zero bias.
pub fn pack_w_bfp16_from_kn_f16(
    dst: &mut [u8],
    w_kn_f16: &[u16],
    k: usize,
    n: usize,
    k_pad: usize,
    _n_pad: usize,
) {
    use rayon::prelude::*;
    let kc = k_pad / 128;
    let half_bytes = BFP16_W_HALF_WORDS * 4;
    let nb_bytes = 8 * kc * 2 * half_bytes;
    dst.par_chunks_mut(nb_bytes)
        .enumerate()
        .for_each(|(nb, nb_dst)| {
            nb_dst.fill(0);
            let n_start = nb * 1024;
            let n_end = (n_start + 1024).min(n);
            for col_n in n_start..n_end {
                let col = (col_n / 128) % 8;
                let h = (col_n / 64) % 2;
                let jp = (col_n / 16) % 4;
                let j = (col_n / 8) % 2;
                let c8 = col_n % 8;
                for kc_i in 0..kc {
                    let chunk_off = ((col * kc + kc_i) * 2 + h) * half_bytes;
                    for kt in 0..16 {
                        let k_base = kc_i * 128 + kt * 8;
                        if k_base >= k {
                            break;
                        }
                        let mut vals = [0u16; 8];
                        for (i, slot) in vals.iter_mut().enumerate() {
                            if k_base + i < k {
                                let fv = half::f16::from_bits(w_kn_f16[(k_base + i) * n + col_n])
                                    .to_f32();
                                *slot = f32_to_bf16_rne(fv);
                            }
                        }
                        let mut blk = [0u8; 9];
                        encode_bfp16_block(&mut blk, &vals);
                        let boff = chunk_off + ((jp * 16 + kt) * 2 + j) * 72 + c8 * 9;
                        nb_dst[boff..boff + 9].copy_from_slice(&blk);
                    }
                }
            }
        });
}

#[cfg(any(test, all(target_os = "linux", feature = "hip")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MappedBoKind {
    DmaBuf,
    HostRegister,
    PinnedHipStage,
}

#[cfg(any(test, target_os = "linux"))]
#[inline]
pub const fn bfp16_k_pad(cols: usize) -> usize {
    if cols > 3072 {
        cols.div_ceil(512) * 512
    } else {
        cols.div_ceil(128) * 128
    }
}

#[cfg(any(test, target_os = "linux"))]
#[inline]
pub fn bfp16_max_chunk_rows(k_pad: usize) -> usize {
    let kc = (k_pad / 128) as u32;
    if k_pad > 3072 {
        ((256 / kc.max(1)) as usize).clamp(1, BFP16_MAX_ROUNDS) * BFP16_ROUND_ROWS
    } else {
        BFP16_MAX_ROUNDS * BFP16_ROUND_ROWS
    }
}

#[cfg(any(test, all(target_os = "linux", feature = "hip")))]
#[inline]
pub fn bfp16_chunk_m_pad(batch: usize, max_chunk_rows: usize) -> usize {
    let rounded = batch.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
    max_chunk_rows.min(rounded)
}

#[cfg(any(test, all(target_os = "linux", feature = "hip")))]
#[inline]
pub const fn mapped_bo_is_valid_for(
    dev_ptr: u64,
    mapped_bytes: usize,
    kind: MappedBoKind,
    cached_host_ptr: usize,
    current_host_ptr: usize,
    needed_bytes: usize,
) -> bool {
    if dev_ptr == 0 || needed_bytes == 0 || mapped_bytes < needed_bytes {
        return false;
    }
    match kind {
        MappedBoKind::DmaBuf => true,
        MappedBoKind::HostRegister => cached_host_ptr == current_host_ptr,
        MappedBoKind::PinnedHipStage => cached_host_ptr != 0,
    }
}

#[cfg(any(test, all(target_os = "linux", feature = "hip")))]
#[inline]
pub fn outlier_stats_rejected(counts: [u32; 4]) -> bool {
    counts[2] > 0
        || (counts[1] > 0 && (counts[0] as f32) > BFP16_MAX_CLIPPED_RATIO * (counts[1] as f32))
}
