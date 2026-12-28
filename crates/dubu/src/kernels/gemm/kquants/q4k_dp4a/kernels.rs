//! CubeCL Q4_K SoA x Q8_1 DP4A prefill tile kernels (`64x64`, `64x32`, `32x64`, `128x64`)
//! plus adaptive dual-level (`Q8_hi + Q8_lo`) F32-input DP4A kernel for outlier-heavy models.

use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::gemm::pack_f32_vec4;
use crate::kernels::q4k_scales::decode_q4k_compact_words;
use cubecl::prelude::*;

/// Unpack low and high 4-bit nibbles of a `vec4<u32>` into two `vec4<u32>` words where each
/// byte holds a `0..=15` signed-safe `i8` lane ready for back-to-back `dp4a` (`dot4I8Packed`).
#[cube]
fn unpack_q4k_vec4_lo_hi(
    qv: Vector<u32, Const<4>>,
) -> (Vector<u32, Const<4>>, Vector<u32, Const<4>>) {
    let mask = Vector::<u32, Const<4>>::new(0x0F0F_0F0Fu32);
    let lo = qv & mask;
    let hi = (qv >> Vector::<u32, Const<4>>::new(4u32)) & mask;
    (lo, hi)
}

/// Sign-extend the low 8 bits of `v` into `f32` (`-128.0..=127.0`).
#[cube]
fn i8_byte_to_f32(v: u32) -> f32 {
    let b = v & 0xFFu32;
    let signed = select(b >= 128u32, i32::cast_from(b) - 256i32, i32::cast_from(b));
    f32::cast_from(signed)
}

/// Shared Q4_K x Q8_1 DP4A tile body (`CubeDim = 128` or `256`, 16 or 8 row-groups x 4 rows,
/// 8 or 16 token-groups x `tok_pt` tokens). One 64-K Q4_K chunk (`BK_STEP = 2` legacy
/// 32-K blocks) per loop iteration, two `sync_cube()` per chunk.
///
/// Pre-unpacks low/high 4-bit weight nibbles ONCE during LDS staging into `vec4<u32>` buffers
/// (`sh_wlo`, `sh_whi`) and splits the compute loop into two register-light passes (lo-32 then
/// hi-32), eliminating redundant shift/mask ops across all `tok_pt` tokens and replacing 32
/// scalar LDS weight loads with 8 `vec4` loads per pass.
#[cube]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_q8_1_dp4a_tile_body(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] rows_tile: usize,
    #[comptime] tokens_tile: usize,
    #[comptime] cube_dim: usize,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let r_base = (CUBE_POS_X as usize) * rows_tile;
    let b_base = (CUBE_POS_Y as usize) * tokens_tile;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let qk_blocks = cols_u / 256usize;
    let x_blocks = cols_u / 32usize;
    let k_chunks = qk_blocks * 4usize;
    let chunks_per_split = k_chunks.div_ceil(ks);
    let c_start = split_id * chunks_per_split;
    let c_end_raw = c_start + chunks_per_split;
    let c_end = select(c_end_raw < k_chunks, c_end_raw, k_chunks);
    let qs_vec4_stride = qk_blocks * 8usize;
    let x_vec4_stride = x_blocks * 2usize;

    let tr_count = comptime!(rows_tile / 4usize);
    let tg_count = comptime!(cube_dim / tr_count);
    let tok_pt = comptime!(tokens_tile / tg_count);
    let x_passes = comptime!((tokens_tile * 4usize) / cube_dim);
    let acc_len = comptime!(4usize * tok_pt);

    // Pre-unpacked transposed weight layout `[half 0..2][row]` (vec4<u32>) gives conflict-free
    // 128-bit LDS reads across `tr` and zero nibble shifting/masking in the inner token loop.
    let mut sh_wlo = Shared::<[Vector<u32, Const<4>>]>::new_slice(comptime!(rows_tile * 2usize));
    let mut sh_whi = Shared::<[Vector<u32, Const<4>>]>::new_slice(comptime!(rows_tile * 2usize));
    let mut sh_wdm = Shared::<[Vector<f32, Const<4>>]>::new_slice(comptime!(rows_tile));
    let mut sh_xq = Shared::<[Vector<u32, Const<4>>]>::new_slice(comptime!(tokens_tile * 4usize));
    let mut sh_xds = Shared::<[Vector<f32, Const<4>>]>::new_slice(comptime!(tokens_tile));

    let tr = tid % tr_count;
    let tg = tid / tr_count;

    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..acc_len {
        acc[i] = 0.0f32;
    }

    if c_start < c_end {
        for cc in c_start..c_end {
            let sb = cc / 4usize;
            let chunk = cc % 4usize;

            // Weight qwords: one vec4 per thread (64-row tiles: 128 threads; 32-row: 64; 128-row: 256).
            if tid < rows_tile * 2usize {
                let lrow = tid / 2usize;
                let half = tid % 2usize;
                let gr = r_base + lrow;
                let qv = if gr < rows_u {
                    qs[gr * qs_vec4_stride + sb * 8usize + chunk * 2usize + half]
                } else {
                    Vector::new(0u32)
                };
                let (wlo, whi) = unpack_q4k_vec4_lo_hi(qv);
                sh_wlo[half * rows_tile + lrow] = wlo;
                sh_whi[half * rows_tile + lrow] = whi;
            }
            // Weight scales: `(d1, m1, d2, m2)` per row per chunk.
            if tid < rows_tile {
                let lrow = tid;
                let gr = r_base + lrow;
                let (d1, m1, d2, m2) = if gr < rows_u {
                    if compact {
                        let rec = gr * (qk_blocks * 5usize) + sb * 5usize;
                        decode_q4k_compact_words(
                            scales_mins[rec],
                            scales_mins[rec + 1usize + chunk],
                        )
                    } else {
                        let sm_base = gr * (qk_blocks * 8usize) + sb * 8usize + chunk * 2usize;
                        let sm0 = scales_mins[sm_base];
                        let sm1 = scales_mins[sm_base + 1usize];
                        (
                            unpack_f16_lo(sm0),
                            unpack_f16_hi(sm0),
                            unpack_f16_lo(sm1),
                            unpack_f16_hi(sm1),
                        )
                    }
                } else {
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                };
                sh_wdm[tid] = pack_f32_vec4(d1, m1, d2, m2);
            }
            // Activation qwords: 4 vec4 per token (2 Q8_1 blocks: lo 32 values, hi 32 values).
            #[unroll]
            for pass in 0..x_passes {
                let idx = tid + pass * cube_dim;
                let tok_loc = idx / 4usize;
                let qidx = idx % 4usize;
                let gt = b_base + tok_loc;
                sh_xq[qidx * tokens_tile + tok_loc] = if gt < batch_u {
                    x_q8_qs[gt * x_vec4_stride + sb * 16usize + chunk * 4usize + qidx]
                } else {
                    Vector::new(0u32)
                };
            }
            // Activation scales + folded `x_scale * sum(q)` for both Q8_1 blocks.
            if tid < tokens_tile {
                let tok_loc = tid;
                let gt = b_base + tok_loc;
                let (xs_lo, xs_hi, xs_sum_lo, xs_sum_hi) = if gt < batch_u {
                    let blk = sb * 8usize + chunk * 2usize;
                    let sc_off = gt * x_blocks + blk;
                    let s_lo = x_q8_scales[sc_off];
                    let s_hi = x_q8_scales[sc_off + 1usize];
                    let sum_lo = f32::cast_from(i32::reinterpret(x_q8_sums[sc_off]));
                    let sum_hi = f32::cast_from(i32::reinterpret(x_q8_sums[sc_off + 1usize]));
                    (s_lo, s_hi, s_lo * sum_lo, s_hi * sum_hi)
                } else {
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                };
                sh_xds[tid] = pack_f32_vec4(xs_lo, xs_hi, xs_sum_lo, xs_sum_hi);
            }
            sync_cube();

            let mut wds = Array::<Vector<f32, Const<4>>>::new(4usize);
            #[unroll]
            for r in 0..4usize {
                wds[r] = sh_wdm[tr + r * tr_count];
            }

            // Pass 0: lo-32 sub-block (8 vec4 LDS loads, back-to-back dp4a with zero masks/shifts).
            let mut w0_v = Array::<Vector<u32, Const<4>>>::new(4usize);
            let mut w1_v = Array::<Vector<u32, Const<4>>>::new(4usize);
            #[unroll]
            for r in 0..4usize {
                let rl = tr + r * tr_count;
                w0_v[r] = sh_wlo[rl];
                w1_v[r] = sh_wlo[rows_tile + rl];
            }
            #[unroll]
            for t in 0..tok_pt {
                let tl = tg + t * tg_count;
                let xl0 = sh_xq[tl];
                let xl1 = sh_xq[tokens_tile + tl];
                let xd = sh_xds[tl];
                let xs_lo = xd.extract(0usize);
                let xs_sum_lo = xd.extract(2usize);
                #[unroll]
                for r in 0..4usize {
                    let wa = w0_v[r];
                    let wb = w1_v[r];
                    let mut s_lo = 0i32;
                    #[unroll]
                    for wi in 0..4usize {
                        s_lo = dp4a(
                            i32::reinterpret(wa.extract(wi)),
                            i32::reinterpret(xl0.extract(wi)),
                            s_lo,
                        );
                    }
                    #[unroll]
                    for wi in 0..4usize {
                        s_lo = dp4a(
                            i32::reinterpret(wb.extract(wi)),
                            i32::reinterpret(xl1.extract(wi)),
                            s_lo,
                        );
                    }
                    let wd = wds[r];
                    let ai = r * tok_pt + t;
                    let mut a = acc[ai];
                    a = fma(xs_lo * wd.extract(0usize), f32::cast_from(s_lo), a);
                    a = fma(-wd.extract(1usize), xs_sum_lo, a);
                    acc[ai] = a;
                }
            }

            // Pass 1: hi-32 sub-block.
            #[unroll]
            for r in 0..4usize {
                let rl = tr + r * tr_count;
                w0_v[r] = sh_whi[rl];
                w1_v[r] = sh_whi[rows_tile + rl];
            }
            #[unroll]
            for t in 0..tok_pt {
                let tl = tg + t * tg_count;
                let xh0 = sh_xq[2usize * tokens_tile + tl];
                let xh1 = sh_xq[3usize * tokens_tile + tl];
                let xd = sh_xds[tl];
                let xs_hi = xd.extract(1usize);
                let xs_sum_hi = xd.extract(3usize);
                #[unroll]
                for r in 0..4usize {
                    let wa = w0_v[r];
                    let wb = w1_v[r];
                    let mut s_hi = 0i32;
                    #[unroll]
                    for wi in 0..4usize {
                        s_hi = dp4a(
                            i32::reinterpret(wa.extract(wi)),
                            i32::reinterpret(xh0.extract(wi)),
                            s_hi,
                        );
                    }
                    #[unroll]
                    for wi in 0..4usize {
                        s_hi = dp4a(
                            i32::reinterpret(wb.extract(wi)),
                            i32::reinterpret(xh1.extract(wi)),
                            s_hi,
                        );
                    }
                    let wd = wds[r];
                    let ai = r * tok_pt + t;
                    let mut a = acc[ai];
                    a = fma(xs_hi * wd.extract(2usize), f32::cast_from(s_hi), a);
                    a = fma(-wd.extract(3usize), xs_sum_hi, a);
                    acc[ai] = a;
                }
            }
            sync_cube();
        }
    }

    let out_base = split_id * batch_u * rows_u;
    #[unroll]
    for r in 0..4usize {
        let gr = r_base + tr + r * tr_count;
        if gr < rows_u {
            #[unroll]
            for t in 0..tok_pt {
                let gt = b_base + tg + t * tg_count;
                if gt < batch_u {
                    out[out_base + gt * rows_u + gr] = acc[r * tok_pt + t];
                }
            }
        }
    }
}

/// Pre-quantize `f32` activations `[total_blocks * 32]` into adaptive dual-level `Q8_1`:
/// - Always writes primary `(x_qs_hi, x_scales_hi, x_sums_hi)`.
/// - On outlier sub-blocks (`amax^2 > outlier_ratio_sq * mean_sq`), also quantizes the exact
///   residual `r_i = x_i - d_hi * q_hi[i]` into `(x_qs_lo, x_scales_lo, x_sums_lo)` for 15-bit
///   effective precision (`<= amax / 32,258`, better than FP16).
/// - On normal sub-blocks, sets `x_scales_lo = 0.0` and skips writing `x_qs_lo`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_f32_to_q8_1_adaptive_kernel(
    x: &[Vector<f32, Const<4>>],
    x_qs_hi: &mut [Vector<u32, Const<4>>],
    x_scales_hi: &mut [f32],
    x_sums_hi: &mut [i32],
    x_qs_lo: &mut [Vector<u32, Const<4>>],
    x_scales_lo: &mut [f32],
    x_sums_lo: &mut [i32],
    total_blocks: u32,
    outlier_ratio_sq: f32,
) {
    let blk = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if blk < (total_blocks as usize) {
        let mut xv = Array::<Vector<f32, Const<4>>>::new(8usize);
        let mut amax = 0.0f32;
        let mut sum_sq = 0.0f32;
        #[unroll]
        for i in 0..8usize {
            let v = x[blk * 8usize + i];
            xv[i] = v;
            #[unroll]
            for c in 0..4usize {
                let vc = v.extract(c);
                amax = f32::max(amax, f32::abs(vc));
                sum_sq = fma(vc, vc, sum_sq);
            }
        }
        let d_hi = amax * (1.0f32 / 127.0f32);
        let inv_d_hi = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        x_scales_hi[blk] = d_hi;
        let mut qsum_hi = 0i32;
        let mut qh0 = Vector::<u32, Const<4>>::empty();
        let mut qh1 = Vector::<u32, Const<4>>::empty();
        #[unroll]
        for i in 0..8usize {
            let v = xv[i];
            let q0 = i32::cast_from(f32::clamp(
                f32::round(v.extract(0usize) * inv_d_hi),
                -127.0f32,
                127.0f32,
            ));
            let q1 = i32::cast_from(f32::clamp(
                f32::round(v.extract(1usize) * inv_d_hi),
                -127.0f32,
                127.0f32,
            ));
            let q2 = i32::cast_from(f32::clamp(
                f32::round(v.extract(2usize) * inv_d_hi),
                -127.0f32,
                127.0f32,
            ));
            let q3 = i32::cast_from(f32::clamp(
                f32::round(v.extract(3usize) * inv_d_hi),
                -127.0f32,
                127.0f32,
            ));
            qsum_hi += q0 + q1 + q2 + q3;
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            if i < 4usize {
                qh0.insert(i, packed);
            } else {
                qh1.insert(i - 4usize, packed);
            }
        }
        x_qs_hi[blk * 2usize] = qh0;
        x_qs_hi[blk * 2usize + 1usize] = qh1;
        x_sums_hi[blk] = qsum_hi;

        let is_outlier = amax > 0.0f32 && (amax * amax > outlier_ratio_sq * (sum_sq * 0.03125f32));
        if is_outlier {
            let mut rmax = 0.0f32;
            let mut rv = Array::<Vector<f32, Const<4>>>::new(8usize);
            #[unroll]
            for i in 0..8usize {
                let v = xv[i];
                let pw = if i < 4usize {
                    qh0.extract(i)
                } else {
                    qh1.extract(i - 4usize)
                };
                let r0 = fma(-d_hi, i8_byte_to_f32(pw), v.extract(0usize));
                let r1 = fma(-d_hi, i8_byte_to_f32(pw >> 8u32), v.extract(1usize));
                let r2 = fma(-d_hi, i8_byte_to_f32(pw >> 16u32), v.extract(2usize));
                let r3 = fma(-d_hi, i8_byte_to_f32(pw >> 24u32), v.extract(3usize));
                rmax = f32::max(rmax, f32::abs(r0));
                rmax = f32::max(rmax, f32::abs(r1));
                rmax = f32::max(rmax, f32::abs(r2));
                rmax = f32::max(rmax, f32::abs(r3));
                rv[i] = pack_f32_vec4(r0, r1, r2, r3);
            }
            let d_lo = rmax * (1.0f32 / 127.0f32);
            let inv_d_lo = select(rmax > 0.0f32, 127.0f32 / rmax, 0.0f32);
            let mut qsum_lo = 0i32;
            let mut ql0 = Vector::<u32, Const<4>>::empty();
            let mut ql1 = Vector::<u32, Const<4>>::empty();
            #[unroll]
            for i in 0..8usize {
                let r = rv[i];
                let q0 = i32::cast_from(f32::clamp(
                    f32::round(r.extract(0usize) * inv_d_lo),
                    -127.0f32,
                    127.0f32,
                ));
                let q1 = i32::cast_from(f32::clamp(
                    f32::round(r.extract(1usize) * inv_d_lo),
                    -127.0f32,
                    127.0f32,
                ));
                let q2 = i32::cast_from(f32::clamp(
                    f32::round(r.extract(2usize) * inv_d_lo),
                    -127.0f32,
                    127.0f32,
                ));
                let q3 = i32::cast_from(f32::clamp(
                    f32::round(r.extract(3usize) * inv_d_lo),
                    -127.0f32,
                    127.0f32,
                ));
                qsum_lo += q0 + q1 + q2 + q3;
                let packed = (u32::reinterpret(q0) & 0xFFu32)
                    | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                    | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                    | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
                if i < 4usize {
                    ql0.insert(i, packed);
                } else {
                    ql1.insert(i - 4usize, packed);
                }
            }
            x_qs_lo[blk * 2usize] = ql0;
            x_qs_lo[blk * 2usize + 1usize] = ql1;
            x_scales_lo[blk] = d_lo;
            x_sums_lo[blk] = qsum_lo;
        } else {
            x_scales_lo[blk] = 0.0f32;
            x_sums_lo[blk] = 0i32;
        }
    }
}

/// Adaptive dual-level (`Q8_hi + sparse Q8_lo`) `64x64` Q4_K SoA DP4A prefill kernel
/// (`11.0 KiB` shared, `CubeDim = 128`). Consumes pre-quantized `(hi, lo)` activation buffers
/// so quantization runs ONCE per projection (not per row tile), keeping full Wave64 occupancy
/// while reading `x_q8_qs_lo` from L2/AHPM ONLY for sparse outlier tokens (`xs_lo > 0.0`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_adaptive_64x64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs_hi: &[Vector<u32, Const<4>>],
    x_q8_scales_hi: &[f32],
    x_q8_sums_hi: &[u32],
    x_q8_qs_lo: &[Vector<u32, Const<4>>],
    x_q8_scales_lo: &[f32],
    x_q8_sums_lo: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;
    let b_base = (CUBE_POS_Y as usize) * 64usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let qk_blocks = cols_u / 256usize;
    let x_blocks = cols_u / 32usize;
    let k_chunks = qk_blocks * 4usize;
    let qs_vec4_stride = qk_blocks * 8usize;
    let x_vec4_stride = x_blocks * 2usize;

    // 11.0 KiB shared memory total (matches single-level tile occupancy, zero residual LDS buffer).
    let mut sh_wlo = Shared::<[Vector<u32, Const<4>>]>::new_slice(128usize);
    let mut sh_whi = Shared::<[Vector<u32, Const<4>>]>::new_slice(128usize);
    let mut sh_wdm = Shared::<[Vector<f32, Const<4>>]>::new_slice(64usize);
    let mut sh_xq = Shared::<[Vector<u32, Const<4>>]>::new_slice(256usize);
    let mut sh_xds_hi = Shared::<[Vector<f32, Const<4>>]>::new_slice(64usize);
    let mut sh_xds_lo = Shared::<[Vector<f32, Const<4>>]>::new_slice(64usize);

    let tr = tid % 16usize;
    let tg = tid / 16usize;

    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        acc[i] = 0.0f32;
    }

    let lrow = tid / 2usize;
    let w_half = tid % 2usize;
    let gr_w = r_base + lrow;

    for cc in 0..k_chunks {
        let sb = cc / 4usize;
        let chunk = cc % 4usize;

        let qv = if gr_w < rows_u {
            qs[gr_w * qs_vec4_stride + sb * 8usize + chunk * 2usize + w_half]
        } else {
            Vector::new(0u32)
        };
        let (wlo, whi) = unpack_q4k_vec4_lo_hi(qv);
        sh_wlo[w_half * 64usize + lrow] = wlo;
        sh_whi[w_half * 64usize + lrow] = whi;

        if tid < 64usize {
            let gr = r_base + tid;
            let (d1, m1, d2, m2) = if gr < rows_u {
                if compact {
                    let rec = gr * (qk_blocks * 5usize) + sb * 5usize;
                    decode_q4k_compact_words(scales_mins[rec], scales_mins[rec + 1usize + chunk])
                } else {
                    let sm_base = gr * (qk_blocks * 8usize) + sb * 8usize + chunk * 2usize;
                    let sm0 = scales_mins[sm_base];
                    let sm1 = scales_mins[sm_base + 1usize];
                    (
                        unpack_f16_lo(sm0),
                        unpack_f16_hi(sm0),
                        unpack_f16_lo(sm1),
                        unpack_f16_hi(sm1),
                    )
                }
            } else {
                (0.0f32, 0.0f32, 0.0f32, 0.0f32)
            };
            sh_wdm[tid] = pack_f32_vec4(d1, m1, d2, m2);
        }

        #[unroll]
        for pass in 0..2usize {
            let idx = tid + pass * 128usize;
            let tok_loc = idx / 4usize;
            let qidx = idx % 4usize;
            let gt = b_base + tok_loc;
            sh_xq[qidx * 64usize + tok_loc] = if gt < batch_u {
                x_q8_qs_hi[gt * x_vec4_stride + sb * 16usize + chunk * 4usize + qidx]
            } else {
                Vector::new(0u32)
            };
        }

        if tid < 64usize {
            let gt = b_base + tid;
            if gt < batch_u {
                let blk = sb * 8usize + chunk * 2usize;
                let sc_off = gt * x_blocks + blk;
                let sh0 = x_q8_scales_hi[sc_off];
                let sh1 = x_q8_scales_hi[sc_off + 1usize];
                let sum_h0 = f32::cast_from(i32::reinterpret(x_q8_sums_hi[sc_off]));
                let sum_h1 = f32::cast_from(i32::reinterpret(x_q8_sums_hi[sc_off + 1usize]));
                sh_xds_hi[tid] = pack_f32_vec4(sh0, sh1, sh0 * sum_h0, sh1 * sum_h1);

                let sl0 = x_q8_scales_lo[sc_off];
                let sl1 = x_q8_scales_lo[sc_off + 1usize];
                let sum_l0 = f32::cast_from(i32::reinterpret(x_q8_sums_lo[sc_off]));
                let sum_l1 = f32::cast_from(i32::reinterpret(x_q8_sums_lo[sc_off + 1usize]));
                sh_xds_lo[tid] = pack_f32_vec4(sl0, sl1, sl0 * sum_l0, sl1 * sum_l1);
            } else {
                sh_xds_hi[tid] = Vector::new(0.0f32);
                sh_xds_lo[tid] = Vector::new(0.0f32);
            }
        }
        sync_cube();

        let mut wds = Array::<Vector<f32, Const<4>>>::new(4usize);
        #[unroll]
        for r in 0..4usize {
            wds[r] = sh_wdm[tr + r * 16usize];
        }
        let x_chunk_off = sb * 16usize + chunk * 4usize;

        // Pass 0: lo-32 sub-block (`Q8_hi` + sparse L2/AHPM `Q8_lo` residual).
        let mut w0_v = Array::<Vector<u32, Const<4>>>::new(4usize);
        let mut w1_v = Array::<Vector<u32, Const<4>>>::new(4usize);
        #[unroll]
        for r in 0..4usize {
            let rl = tr + r * 16usize;
            w0_v[r] = sh_wlo[rl];
            w1_v[r] = sh_wlo[64usize + rl];
        }
        #[unroll]
        for t in 0..8usize {
            let tl = tg + t * 8usize;
            let x0 = sh_xq[tl];
            let x1 = sh_xq[64usize + tl];
            let xd_h = sh_xds_hi[tl];
            let xs_h = xd_h.extract(0usize);
            let xsum_h = xd_h.extract(2usize);
            #[unroll]
            for r in 0..4usize {
                let wa = w0_v[r];
                let wb = w1_v[r];
                let mut s = 0i32;
                #[unroll]
                for wi in 0..4usize {
                    s = dp4a(
                        i32::reinterpret(wa.extract(wi)),
                        i32::reinterpret(x0.extract(wi)),
                        s,
                    );
                }
                #[unroll]
                for wi in 0..4usize {
                    s = dp4a(
                        i32::reinterpret(wb.extract(wi)),
                        i32::reinterpret(x1.extract(wi)),
                        s,
                    );
                }
                let wd = wds[r];
                let ai = r * 8usize + t;
                let mut a = acc[ai];
                a = fma(xs_h * wd.extract(0usize), f32::cast_from(s), a);
                a = fma(-wd.extract(1usize), xsum_h, a);
                acc[ai] = a;
            }
            let xd_l = sh_xds_lo[tl];
            let xs_l = xd_l.extract(0usize);
            if xs_l > 0.0f32 {
                let gt = b_base + tl;
                let lo_off = gt * x_vec4_stride + x_chunk_off;
                let xr0 = x_q8_qs_lo[lo_off];
                let xr1 = x_q8_qs_lo[lo_off + 1usize];
                let xsum_l = xd_l.extract(2usize);
                #[unroll]
                for r in 0..4usize {
                    let wa = w0_v[r];
                    let wb = w1_v[r];
                    let mut s = 0i32;
                    #[unroll]
                    for wi in 0..4usize {
                        s = dp4a(
                            i32::reinterpret(wa.extract(wi)),
                            i32::reinterpret(xr0.extract(wi)),
                            s,
                        );
                    }
                    #[unroll]
                    for wi in 0..4usize {
                        s = dp4a(
                            i32::reinterpret(wb.extract(wi)),
                            i32::reinterpret(xr1.extract(wi)),
                            s,
                        );
                    }
                    let wd = wds[r];
                    let ai = r * 8usize + t;
                    let mut a = acc[ai];
                    a = fma(xs_l * wd.extract(0usize), f32::cast_from(s), a);
                    a = fma(-wd.extract(1usize), xsum_l, a);
                    acc[ai] = a;
                }
            }
        }

        // Pass 1: hi-32 sub-block (`Q8_hi` + sparse L2/AHPM `Q8_lo` residual).
        #[unroll]
        for r in 0..4usize {
            let rl = tr + r * 16usize;
            w0_v[r] = sh_whi[rl];
            w1_v[r] = sh_whi[64usize + rl];
        }
        #[unroll]
        for t in 0..8usize {
            let tl = tg + t * 8usize;
            let x0 = sh_xq[128usize + tl];
            let x1 = sh_xq[192usize + tl];
            let xd_h = sh_xds_hi[tl];
            let xs_h = xd_h.extract(1usize);
            let xsum_h = xd_h.extract(3usize);
            #[unroll]
            for r in 0..4usize {
                let wa = w0_v[r];
                let wb = w1_v[r];
                let mut s = 0i32;
                #[unroll]
                for wi in 0..4usize {
                    s = dp4a(
                        i32::reinterpret(wa.extract(wi)),
                        i32::reinterpret(x0.extract(wi)),
                        s,
                    );
                }
                #[unroll]
                for wi in 0..4usize {
                    s = dp4a(
                        i32::reinterpret(wb.extract(wi)),
                        i32::reinterpret(x1.extract(wi)),
                        s,
                    );
                }
                let wd = wds[r];
                let ai = r * 8usize + t;
                let mut a = acc[ai];
                a = fma(xs_h * wd.extract(2usize), f32::cast_from(s), a);
                a = fma(-wd.extract(3usize), xsum_h, a);
                acc[ai] = a;
            }
            let xd_l = sh_xds_lo[tl];
            let xs_l = xd_l.extract(1usize);
            if xs_l > 0.0f32 {
                let gt = b_base + tl;
                let lo_off = gt * x_vec4_stride + x_chunk_off + 2usize;
                let xr0 = x_q8_qs_lo[lo_off];
                let xr1 = x_q8_qs_lo[lo_off + 1usize];
                let xsum_l = xd_l.extract(3usize);
                #[unroll]
                for r in 0..4usize {
                    let wa = w0_v[r];
                    let wb = w1_v[r];
                    let mut s = 0i32;
                    #[unroll]
                    for wi in 0..4usize {
                        s = dp4a(
                            i32::reinterpret(wa.extract(wi)),
                            i32::reinterpret(xr0.extract(wi)),
                            s,
                        );
                    }
                    #[unroll]
                    for wi in 0..4usize {
                        s = dp4a(
                            i32::reinterpret(wb.extract(wi)),
                            i32::reinterpret(xr1.extract(wi)),
                            s,
                        );
                    }
                    let wd = wds[r];
                    let ai = r * 8usize + t;
                    let mut a = acc[ai];
                    a = fma(xs_l * wd.extract(2usize), f32::cast_from(s), a);
                    a = fma(-wd.extract(3usize), xsum_l, a);
                    acc[ai] = a;
                }
            }
        }
        sync_cube();
    }

    #[unroll]
    for r in 0..4usize {
        let gr = r_base + tr + r * 16usize;
        if gr < rows_u {
            #[unroll]
            for t in 0..8usize {
                let gt = b_base + tg + t * 8usize;
                if gt < batch_u {
                    out[gt * rows_u + gr] = acc[r * 8usize + t];
                }
            }
        }
    }
}

/// `64x64` Q4_K SoA x Q8_1 `dp4a` prefill tile (`8 KiB` shared, `CubeDim = 128`,
/// 4 rows x 8 tokens = 32 f32 accumulators per thread).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_64x64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] compact: bool,
) {
    gemm_q4k_q8_1_dp4a_tile_body(
        qs,
        scales_mins,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        batch,
        rows,
        cols,
        k_split,
        64usize,
        64usize,
        128usize,
        compact,
    );
}

/// `64x32` Q4_K SoA x Q8_1 `dp4a` tile for small batches (`5.5 KiB` shared, 4 rows x 4 tokens).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_64x32_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] compact: bool,
) {
    gemm_q4k_q8_1_dp4a_tile_body(
        qs,
        scales_mins,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        batch,
        rows,
        cols,
        k_split,
        64usize,
        32usize,
        128usize,
        compact,
    );
}

/// `32x64` Q4_K SoA x Q8_1 `dp4a` tile for underfilled row grids (`6.5 KiB` shared, 4 rows x 4 tokens).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_32x64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] compact: bool,
) {
    gemm_q4k_q8_1_dp4a_tile_body(
        qs,
        scales_mins,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        batch,
        rows,
        cols,
        k_split,
        32usize,
        64usize,
        128usize,
        compact,
    );
}

/// `128x64` Q4_K SoA x Q8_1 `dp4a` tile (`11 KiB` shared, `CubeDim = 256`,
/// 4 rows x 8 tokens per thread; halves activation global/LDS reads vs `64x64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_128x64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] compact: bool,
) {
    gemm_q4k_q8_1_dp4a_tile_body(
        qs,
        scales_mins,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        batch,
        rows,
        cols,
        k_split,
        128usize,
        64usize,
        256usize,
        compact,
    );
}
