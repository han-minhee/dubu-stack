//! CubeCL Q4_K SoA x Q8_1 DP4A prefill tile kernels (`64x64`, `64x32`, `32x64`).

use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::gemm::pack_f32_vec4;
use crate::kernels::q4k_scales::decode_q4k_compact_words;
use cubecl::prelude::*;

/// Shared Q4_K x Q8_1 DP4A tile body (`CubeDim = 128`, 16 or 8 row-groups x 4 rows,
/// 8 or 16 token-groups x `tok_pt` tokens). One 64-K Q4_K chunk (`BK_STEP = 2` legacy
/// 32-K blocks) per loop iteration, two `sync_cube()` per chunk.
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

    // Transposed weight layout `[qword 0..8][row]` (scalar u32) puts the 16/8 lanes of a
    // wave that differ in `tr` on consecutive words (conflict-free LDS reads); scales stay
    // `sh_wdm[row]` as vec4 over consecutive rows. Activations are stored transposed as
    // `[qidx 0..4][token]` (vec4) so lanes that differ in `tg` hit consecutive vec4s.
    let mut sh_wq = Shared::<[u32]>::new_slice(comptime!(rows_tile * 8usize));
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

            // Weight qwords: one vec4 per thread (64-row tiles: 128 threads; 32-row: 64).
            if tid < rows_tile * 2usize {
                let lrow = tid / 2usize;
                let half = tid % 2usize;
                let gr = r_base + lrow;
                let qv = if gr < rows_u {
                    qs[gr * qs_vec4_stride + sb * 8usize + chunk * 2usize + half]
                } else {
                    Vector::new(0u32)
                };
                #[unroll]
                for i in 0..4usize {
                    sh_wq[(half * 4usize + i) * rows_tile + lrow] = qv.extract(i);
                }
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

            let mut qreg = Array::<u32>::new(32usize);
            let mut wds = Array::<Vector<f32, Const<4>>>::new(4usize);
            #[unroll]
            for r in 0..4usize {
                let rl = tr + r * tr_count;
                wds[r] = sh_wdm[rl];
                #[unroll]
                for j in 0..8usize {
                    qreg[r * 8usize + j] = sh_wq[j * rows_tile + rl];
                }
            }
            #[unroll]
            for t in 0..tok_pt {
                let tl = tg + t * tg_count;
                let xl0 = sh_xq[tl];
                let xl1 = sh_xq[tokens_tile + tl];
                let xh0 = sh_xq[2usize * tokens_tile + tl];
                let xh1 = sh_xq[3usize * tokens_tile + tl];
                let xd = sh_xds[tl];
                let xs_lo = xd.extract(0usize);
                let xs_hi = xd.extract(1usize);
                let xs_sum_lo = xd.extract(2usize);
                let xs_sum_hi = xd.extract(3usize);
                #[unroll]
                for r in 0..4usize {
                    let mut s_lo = 0i32;
                    let mut s_hi = 0i32;
                    #[unroll]
                    for wi in 0..4usize {
                        let q = qreg[r * 8usize + wi];
                        let lo = q & 0x0F0F_0F0Fu32;
                        let hi = (q >> 4u32) & 0x0F0F_0F0Fu32;
                        s_lo = dp4a(
                            i32::reinterpret(lo),
                            i32::reinterpret(xl0.extract(wi)),
                            s_lo,
                        );
                        s_hi = dp4a(
                            i32::reinterpret(hi),
                            i32::reinterpret(xh0.extract(wi)),
                            s_hi,
                        );
                    }
                    #[unroll]
                    for wi in 0..4usize {
                        let q = qreg[r * 8usize + 4usize + wi];
                        let lo = q & 0x0F0F_0F0Fu32;
                        let hi = (q >> 4u32) & 0x0F0F_0F0Fu32;
                        s_lo = dp4a(
                            i32::reinterpret(lo),
                            i32::reinterpret(xl1.extract(wi)),
                            s_lo,
                        );
                        s_hi = dp4a(
                            i32::reinterpret(hi),
                            i32::reinterpret(xh1.extract(wi)),
                            s_hi,
                        );
                    }
                    let wd = wds[r];
                    let d1 = wd.extract(0usize);
                    let m1 = wd.extract(1usize);
                    let d2 = wd.extract(2usize);
                    let m2 = wd.extract(3usize);
                    let ai = r * tok_pt + t;
                    let mut a = acc[ai];
                    a = fma(xs_lo * d1, f32::cast_from(s_lo), a);
                    a = fma(xs_hi * d2, f32::cast_from(s_hi), a);
                    a = fma(-m1, xs_sum_lo, a);
                    a = fma(-m2, xs_sum_hi, a);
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
