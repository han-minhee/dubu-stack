use super::ggml_raw::{
    ggml_raw_fmt_code, moe_k4_sc_min_chunk, moe_load_iq_tables, moe_read_k4_sc_min, moe_read_u8,
    moe_read_u8_u16aligned, moe_read_u16, moe_read_u16_u16aligned, moe_read_u32_u16aligned,
    moe_read_u32_unaligned, moe_unpack_i8_byte, mxfp4_e8m0_half,
};
use super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use dubu_core::core::DType;

/// Quantize `f32` activations `[total_blocks * 32]` to `Q8_1` with integer block sums:
/// `(x_qs: [total_blocks * 8 u32], x_scales: [total_blocks f32], x_sums: [total_blocks i32])`.
#[cube(launch_unchecked)]
pub(super) fn quantize_f32_to_q8_1_sums_kernel(
    x: &[Vector<f32, Const<4>>],
    x_qs: &mut [u32],
    x_scales: &mut [f32],
    x_sums: &mut [i32],
    total_blocks: u32,
) {
    let blk = (CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if blk < (total_blocks as usize) {
        let mut xv = Array::<Vector<f32, Const<4>>>::new(8usize);
        let mut amax = 0.0f32;
        #[unroll]
        for i in 0..8usize {
            let v = x[blk * 8usize + i];
            xv[i] = v;
            #[unroll]
            for c in 0..4usize {
                amax = f32::max(amax, f32::abs(v.extract(c)));
            }
        }
        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        x_scales[blk] = d;
        let mut qsum = 0i32;
        #[unroll]
        for i in 0..8usize {
            let v = xv[i];
            let q0 = i32::cast_from(f32::clamp(
                f32::round(v.extract(0usize) * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q1 = i32::cast_from(f32::clamp(
                f32::round(v.extract(1usize) * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q2 = i32::cast_from(f32::clamp(
                f32::round(v.extract(2usize) * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q3 = i32::cast_from(f32::clamp(
                f32::round(v.extract(3usize) * inv_d),
                -127.0f32,
                127.0f32,
            ));
            qsum += q0 + q1 + q2 + q3;
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            x_qs[blk * 8usize + i] = packed;
        }
        x_sums[blk] = qsum;
    }
}

/// Branchless signed-`i8` encoding of `2 * E2M1(nib)` (exact integer values in `[-24, +24]`).
#[cube]
fn mxfp4_2x_i8_byte(nib: u32) -> u32 {
    let mag = nib & 7u32;
    let abs_2x = select(
        mag < 5u32,
        mag << 1u32,
        select(mag == 5u32, 12u32, select(mag == 6u32, 16u32, 24u32)),
    );
    let signed = select((nib & 8u32) != 0u32, (!abs_2x) + 1u32, abs_2x);
    signed & 0xFFu32
}

/// Dot product of one 32-element sub-block (`sub32`) of a packed GGML MoE row with a
/// `Q8_1` activation sub-block `(xq_lo, xq_hi, xd, xsum)` using hardware `dp4a`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn moe_ggml_sub32_dp4a(
    tables: &Shared<[u32]>,
    raw: &[u32],
    exp_row: usize,
    cols_u: usize,
    sub32: usize,
    xq_lo: Vector<u32, Const<4>>,
    xq_hi: Vector<u32, Const<4>>,
    xd: f32,
    xsum: i32,
    #[comptime] fmt: u32,
) -> f32 {
    let xsum_f = f32::cast_from(xsum);
    if fmt == GGML_FMT_Q4_K {
        let blocks = cols_u / 256usize;
        let sb = sub32 / 8usize;
        let j = sub32 % 8usize;
        let chunk = j / 2usize;
        let is_hi = (j & 1usize) != 0usize;
        let sb_u32 = (exp_row * blocks + sb) * 36usize;
        let hdr = raw[sb_u32];
        let d = unpack_f16_lo(hdr);
        let dmin = unpack_f16_hi(hdr);
        let (sc0, mn0, sc1, mn1) = moe_k4_sc_min_chunk(
            raw[sb_u32 + 1usize],
            raw[sb_u32 + 2usize],
            raw[sb_u32 + 3usize],
            chunk,
        );
        let sc = select(is_hi, sc1, sc0);
        let mn = select(is_hi, mn1, mn0);
        let q_base = sb_u32 + 4usize + chunk * 8usize;
        let mut isum = 0i32;
        #[unroll]
        for wi in 0..4usize {
            let qw0 = raw[q_base + wi];
            let q0 = select(is_hi, qw0 >> 4u32, qw0) & 0x0F0F_0F0Fu32;
            isum = dp4a(
                i32::reinterpret(q0),
                i32::reinterpret(xq_lo.extract(wi)),
                isum,
            );
        }
        #[unroll]
        for wi in 0..4usize {
            let qw1 = raw[q_base + 4usize + wi];
            let q1 = select(is_hi, qw1 >> 4u32, qw1) & 0x0F0F_0F0Fu32;
            isum = dp4a(
                i32::reinterpret(q1),
                i32::reinterpret(xq_hi.extract(wi)),
                isum,
            );
        }
        xd * (d * f32::cast_from(sc) * f32::cast_from(isum) - dmin * f32::cast_from(mn) * xsum_f)
    } else if fmt == GGML_FMT_MXFP4 {
        let blocks32 = cols_u / 32usize;
        let sb_off = (exp_row * blocks32 + sub32) * 17usize;
        let d = mxfp4_e8m0_half(moe_read_u8(raw, sb_off));
        let mut isum = 0i32;
        #[unroll]
        for wi in 0..4usize {
            let p = moe_read_u32_unaligned(raw, sb_off + 1usize + wi * 4usize);
            let b0 = p & 0xFFu32;
            let b1 = (p >> 8u32) & 0xFFu32;
            let b2 = (p >> 16u32) & 0xFFu32;
            let b3 = p >> 24u32;
            let q_lo = mxfp4_2x_i8_byte(b0)
                | (mxfp4_2x_i8_byte(b1) << 8u32)
                | (mxfp4_2x_i8_byte(b2) << 16u32)
                | (mxfp4_2x_i8_byte(b3) << 24u32);
            let q_hi = mxfp4_2x_i8_byte(b0 >> 4u32)
                | (mxfp4_2x_i8_byte(b1 >> 4u32) << 8u32)
                | (mxfp4_2x_i8_byte(b2 >> 4u32) << 16u32)
                | (mxfp4_2x_i8_byte(b3 >> 4u32) << 24u32);
            isum = dp4a(
                i32::reinterpret(q_lo),
                i32::reinterpret(xq_lo.extract(wi)),
                isum,
            );
            isum = dp4a(
                i32::reinterpret(q_hi),
                i32::reinterpret(xq_hi.extract(wi)),
                isum,
            );
        }
        0.5f32 * d * xd * f32::cast_from(isum)
    } else if fmt == GGML_FMT_Q8_0 {
        let blocks32 = cols_u / 32usize;
        let start = (exp_row * blocks32 + sub32) * 17usize;
        let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, start));
        let mut isum = 0i32;
        #[unroll]
        for wi in 0..4usize {
            let w0 = moe_read_u32_u16aligned(raw, start + 1usize + wi * 2usize);
            isum = dp4a(
                i32::reinterpret(w0),
                i32::reinterpret(xq_lo.extract(wi)),
                isum,
            );
        }
        #[unroll]
        for wi in 0..4usize {
            let w1 = moe_read_u32_u16aligned(raw, start + 9usize + wi * 2usize);
            isum = dp4a(
                i32::reinterpret(w1),
                i32::reinterpret(xq_hi.extract(wi)),
                isum,
            );
        }
        d * xd * f32::cast_from(isum)
    } else if fmt == GGML_FMT_Q5_K {
        let blocks = cols_u / 256usize;
        let sb = sub32 / 8usize;
        let j = sub32 % 8usize;
        let chunk = j / 2usize;
        let is_hi = (j & 1usize) != 0usize;
        let sb_off = (exp_row * blocks + sb) * 176usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let dmin = unpack_f16_lo(moe_read_u16(raw, sb_off + 2usize));
        let (sc, mn) = moe_read_k4_sc_min(raw, sb_off + 4usize, j);
        let j_sh = j as u32;
        let mut isum = 0i32;
        #[unroll]
        for wi in 0..4usize {
            let l0 = wi * 4usize;
            let qbw = moe_read_u32_unaligned(raw, sb_off + 48usize + chunk * 32usize + l0);
            let qhw = moe_read_u32_unaligned(raw, sb_off + 16usize + l0);
            let n4 = select(is_hi, qbw >> 4u32, qbw) & 0x0F0F_0F0Fu32;
            let h4 = ((qhw >> j_sh) & 0x0101_0101u32) << 4u32;
            isum = dp4a(
                i32::reinterpret(n4 | h4),
                i32::reinterpret(xq_lo.extract(wi)),
                isum,
            );
        }
        #[unroll]
        for wi in 0..4usize {
            let l0 = 16usize + wi * 4usize;
            let qbw = moe_read_u32_unaligned(raw, sb_off + 48usize + chunk * 32usize + l0);
            let qhw = moe_read_u32_unaligned(raw, sb_off + 16usize + l0);
            let n4 = select(is_hi, qbw >> 4u32, qbw) & 0x0F0F_0F0Fu32;
            let h4 = ((qhw >> j_sh) & 0x0101_0101u32) << 4u32;
            isum = dp4a(
                i32::reinterpret(n4 | h4),
                i32::reinterpret(xq_hi.extract(wi)),
                isum,
            );
        }
        xd * (d * f32::cast_from(sc) * f32::cast_from(isum) - dmin * f32::cast_from(mn) * xsum_f)
    } else if fmt == GGML_FMT_Q6_K {
        let blocks = cols_u / 256usize;
        let sb = sub32 / 8usize;
        let j = sub32 % 8usize;
        let half128 = j / 4usize;
        let q_in = j % 4usize;
        let half_sb = (exp_row * blocks + sb) * 105usize;
        let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, half_sb + 104usize));
        let sc0 = moe_unpack_i8_byte(moe_read_u8_u16aligned(raw, half_sb, 192usize + j * 2usize));
        let sc1 = moe_unpack_i8_byte(moe_read_u8_u16aligned(
            raw,
            half_sb,
            192usize + j * 2usize + 1usize,
        ));
        let ql_off = half128 * 64usize + (q_in & 1usize) * 32usize;
        let qh_off = 128usize + half128 * 32usize;
        let qh_sh = (q_in * 2usize) as u32;
        let is_hi = q_in >= 2usize;
        let ones = 0x0101_0101i32;
        let mut isum0 = 0i32;
        let mut xsum0 = 0i32;
        #[unroll]
        for wi in 0..4usize {
            let l0 = wi * 4usize;
            let qlw = moe_read_u32_u16aligned(raw, half_sb + (ql_off + l0) / 2usize);
            let qhw = moe_read_u32_u16aligned(raw, half_sb + (qh_off + l0) / 2usize);
            let n4 = select(is_hi, qlw >> 4u32, qlw) & 0x0F0F_0F0Fu32;
            let h4 = ((qhw >> qh_sh) & 0x0303_0303u32) << 4u32;
            let xw = i32::reinterpret(xq_lo.extract(wi));
            isum0 = dp4a(i32::reinterpret(n4 | h4), xw, isum0);
            xsum0 = dp4a(ones, xw, xsum0);
        }
        let mut isum1 = 0i32;
        let mut xsum1 = 0i32;
        #[unroll]
        for wi in 0..4usize {
            let l0 = 16usize + wi * 4usize;
            let qlw = moe_read_u32_u16aligned(raw, half_sb + (ql_off + l0) / 2usize);
            let qhw = moe_read_u32_u16aligned(raw, half_sb + (qh_off + l0) / 2usize);
            let n4 = select(is_hi, qlw >> 4u32, qlw) & 0x0F0F_0F0Fu32;
            let h4 = ((qhw >> qh_sh) & 0x0303_0303u32) << 4u32;
            let xw = i32::reinterpret(xq_hi.extract(wi));
            isum1 = dp4a(i32::reinterpret(n4 | h4), xw, isum1);
            xsum1 = dp4a(ones, xw, xsum1);
        }
        let v0 = sc0 * f32::cast_from(isum0 - 32i32 * xsum0);
        let v1 = sc1 * f32::cast_from(isum1 - 32i32 * xsum1);
        d * xd * (v0 + v1)
    } else if fmt == GGML_FMT_Q5_1 {
        let blocks32 = cols_u / 32usize;
        let start = (exp_row * blocks32 + sub32) * 6usize;
        let hdr = raw[start];
        let d = unpack_f16_lo(hdr);
        let m = unpack_f16_hi(hdr);
        let qh = raw[start + 1usize];
        let mut isum = 0i32;
        #[unroll]
        for wi in 0..4usize {
            let p = raw[start + 2usize + wi];
            let sh = (wi * 4usize) as u32;
            let lo_bits = ((qh >> sh) & 1u32)
                | (((qh >> (sh + 1u32)) & 1u32) << 8u32)
                | (((qh >> (sh + 2u32)) & 1u32) << 16u32)
                | (((qh >> (sh + 3u32)) & 1u32) << 24u32);
            let sh_hi = sh + 16u32;
            let hi_bits = ((qh >> sh_hi) & 1u32)
                | (((qh >> (sh_hi + 1u32)) & 1u32) << 8u32)
                | (((qh >> (sh_hi + 2u32)) & 1u32) << 16u32)
                | (((qh >> (sh_hi + 3u32)) & 1u32) << 24u32);
            let q_lo = (p & 0x0F0F_0F0Fu32) | (lo_bits << 4u32);
            let q_hi = ((p >> 4u32) & 0x0F0F_0F0Fu32) | (hi_bits << 4u32);
            isum = dp4a(
                i32::reinterpret(q_lo),
                i32::reinterpret(xq_lo.extract(wi)),
                isum,
            );
            isum = dp4a(
                i32::reinterpret(q_hi),
                i32::reinterpret(xq_hi.extract(wi)),
                isum,
            );
        }
        xd * (d * f32::cast_from(isum) + m * xsum_f)
    } else if fmt == GGML_FMT_Q5_0 {
        let blocks32 = cols_u / 32usize;
        let sb_off = (exp_row * blocks32 + sub32) * 22usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let qh = moe_read_u32_unaligned(raw, sb_off + 2usize);
        let mut isum = 0i32;
        #[unroll]
        for wi in 0..4usize {
            let p = moe_read_u32_unaligned(raw, sb_off + 6usize + wi * 4usize);
            let sh = (wi * 4usize) as u32;
            let lo_bits = ((qh >> sh) & 1u32)
                | (((qh >> (sh + 1u32)) & 1u32) << 8u32)
                | (((qh >> (sh + 2u32)) & 1u32) << 16u32)
                | (((qh >> (sh + 3u32)) & 1u32) << 24u32);
            let sh_hi = sh + 16u32;
            let hi_bits = ((qh >> sh_hi) & 1u32)
                | (((qh >> (sh_hi + 1u32)) & 1u32) << 8u32)
                | (((qh >> (sh_hi + 2u32)) & 1u32) << 16u32)
                | (((qh >> (sh_hi + 3u32)) & 1u32) << 24u32);
            let q_lo = (p & 0x0F0F_0F0Fu32) | (lo_bits << 4u32);
            let q_hi = ((p >> 4u32) & 0x0F0F_0F0Fu32) | (hi_bits << 4u32);
            isum = dp4a(
                i32::reinterpret(q_lo),
                i32::reinterpret(xq_lo.extract(wi)),
                isum,
            );
            isum = dp4a(
                i32::reinterpret(q_hi),
                i32::reinterpret(xq_hi.extract(wi)),
                isum,
            );
        }
        d * xd * (f32::cast_from(isum) - 16.0f32 * xsum_f)
    } else if fmt == GGML_FMT_IQ4_NL {
        let blocks32 = cols_u / 32usize;
        let start = (exp_row * blocks32 + sub32) * 9usize;
        let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, start));
        let mut isum = 0i32;
        #[unroll]
        for wi in 0..4usize {
            let p = moe_read_u32_u16aligned(raw, start + 1usize + wi * 2usize);
            let b0 = p & 0xFFu32;
            let b1 = (p >> 8u32) & 0xFFu32;
            let b2 = (p >> 16u32) & 0xFFu32;
            let b3 = p >> 24u32;
            let q_lo = (tables[256usize + (b0 & 15u32) as usize] & 0xFFu32)
                | ((tables[256usize + (b1 & 15u32) as usize] & 0xFFu32) << 8u32)
                | ((tables[256usize + (b2 & 15u32) as usize] & 0xFFu32) << 16u32)
                | ((tables[256usize + (b3 & 15u32) as usize] & 0xFFu32) << 24u32);
            let q_hi = (tables[256usize + (b0 >> 4u32) as usize] & 0xFFu32)
                | ((tables[256usize + (b1 >> 4u32) as usize] & 0xFFu32) << 8u32)
                | ((tables[256usize + (b2 >> 4u32) as usize] & 0xFFu32) << 16u32)
                | ((tables[256usize + (b3 >> 4u32) as usize] & 0xFFu32) << 24u32);
            isum = dp4a(
                i32::reinterpret(q_lo),
                i32::reinterpret(xq_lo.extract(wi)),
                isum,
            );
            isum = dp4a(
                i32::reinterpret(q_hi),
                i32::reinterpret(xq_hi.extract(wi)),
                isum,
            );
        }
        d * xd * f32::cast_from(isum)
    } else {
        // GGML_FMT_IQ3_XXS
        let blocks = cols_u / 256usize;
        let sb = sub32 / 8usize;
        let oct0 = (sub32 % 8usize) * 4usize;
        let block = (exp_row * blocks + sb) * 49usize;
        let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, block));
        let group = oct0 / 4usize;
        let meta = moe_read_u32_u16aligned(raw, block + 33usize + 2usize * group);
        let scale = d * (0.25f32 + 0.5f32 * f32::cast_from(meta >> 28u32));
        let mut isum = 0i32;
        #[unroll]
        for oi in 0..4usize {
            let octet = oct0 + oi;
            let code = (meta >> ((oi * 7usize) as u32)) & 127u32;
            let folded = code ^ (code >> 4u32);
            let pair = folded ^ (folded >> 2u32);
            let signs = code | (((pair ^ (pair >> 1u32)) & 1u32) << 7u32);
            let indices = moe_read_u16_u16aligned(raw, block + 1usize + octet);
            let low = tables[(indices & 255u32) as usize];
            let high = tables[(indices >> 8u32) as usize];
            let mut s_lo = 0u32;
            let mut s_hi = 0u32;
            #[unroll]
            for j in 0..4usize {
                let sh = (8usize * j) as u32;
                let a = (low >> sh) & 255u32;
                let b = (high >> sh) & 255u32;
                let bits = signs >> (j as u32);
                let sa = select(bits & 1u32 != 0u32, (!a) + 1u32, a) & 255u32;
                let sbv = select(bits & 16u32 != 0u32, (!b) + 1u32, b) & 255u32;
                s_lo |= sa << sh;
                s_hi |= sbv << sh;
            }
            let x_a = if oi < 2usize {
                xq_lo.extract(oi * 2usize)
            } else {
                xq_hi.extract((oi - 2usize) * 2usize)
            };
            let x_b = if oi < 2usize {
                xq_lo.extract(oi * 2usize + 1usize)
            } else {
                xq_hi.extract((oi - 2usize) * 2usize + 1usize)
            };
            isum = dp4a(i32::reinterpret(s_lo), i32::reinterpret(x_a), isum);
            isum = dp4a(i32::reinterpret(s_hi), i32::reinterpret(x_b), isum);
        }
        scale * xd * f32::cast_from(isum)
    }
}

/// Hardware `dp4a` MoE Stage 1 (`Gate + Up + Act`) reading `Q8_1` activations with block sums.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage1_ggml_raw_dp4a_kernel(
    tables: &[u32],
    gate_raw: &[u32],
    up_raw: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[i32],
    top_idx: &[u32],
    out_act: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    clamp_limit: f32,
    #[comptime] gate_fmt: u32,
    #[comptime] up_fmt: u32,
    #[comptime] act_mode: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let bpr = h_u / 32usize;
    let ku = k_used as usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(
        gate_fmt == GGML_FMT_IQ3_XXS
            || gate_fmt == GGML_FMT_IQ4_NL
            || up_fmt == GGML_FMT_IQ3_XXS
            || up_fmt == GGML_FMT_IQ4_NL
    ) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    if row < dff_u {
        let exp_id = top_idx[t * ku + slot] as usize;
        let exp_row = exp_id * dff_u + row;
        let x_blk_base = t * bpr;
        let mut g_acc = 0.0f32;
        let mut u_acc = 0.0f32;
        let mut sub32 = lane;
        while sub32 < bpr {
            let xb = x_blk_base + sub32;
            let xq_lo = x_q8_qs[xb * 2usize];
            let xq_hi = x_q8_qs[xb * 2usize + 1usize];
            let xd = x_q8_scales[xb];
            let xsum = x_q8_sums[xb];
            if comptime!(act_mode == 0u32) {
                g_acc += moe_ggml_sub32_dp4a(
                    &sh_tables, gate_raw, exp_row, h_u, sub32, xq_lo, xq_hi, xd, xsum, gate_fmt,
                );
            }
            u_acc += moe_ggml_sub32_dp4a(
                &sh_tables, up_raw, exp_row, h_u, sub32, xq_lo, xq_hi, xd, xsum, up_fmt,
            );
            sub32 += stride;
        }
        let g_raw = plane_sum(g_acc);
        let u_raw = plane_sum(u_acc);
        if lane == 0usize {
            if comptime!(act_mode == 1u32) {
                out_act[(t * ku + slot) * dff_u + row] =
                    crate::kernels::activation::relu_sqr_tanh_clamp_scalar(u_raw, clamp_limit);
            } else {
                let g_val = select(clamp_limit > 0.0f32, f32::min(g_raw, clamp_limit), g_raw);
                let u_val = select(
                    clamp_limit > 0.0f32,
                    f32::clamp(u_raw, -clamp_limit, clamp_limit),
                    u_raw,
                );
                let silu = g_val / (1.0f32 + f32::exp(-g_val));
                out_act[(t * ku + slot) * dff_u + row] = silu * u_val;
            }
        }
    }
}

/// Hardware `dp4a` MoE Stage 2 (`Down`, split-slot parallelism) reading `Q8_1` activations with block sums.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage2_ggml_raw_dp4a_split_kernel(
    tables: &[u32],
    down_raw: &[u32],
    act_q8_qs: &[Vector<u32, Const<4>>],
    act_q8_scales: &[f32],
    act_q8_sums: &[i32],
    top_idx: &[u32],
    top_w: &[f32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    #[comptime] down_fmt: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let slot = CUBE_POS_Y as usize;
    let t = CUBE_POS_Z as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let bpr = dff_u / 32usize;
    let ku = k_used as usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    if row < h_u {
        let idx = t * ku + slot;
        let w_ex = top_w[idx];
        let mut acc = 0.0f32;
        if w_ex > 0.0f32 {
            let exp_id = top_idx[idx] as usize;
            let exp_row = exp_id * h_u + row;
            let a_blk_base = idx * bpr;
            let mut sub32 = lane;
            while sub32 < bpr {
                let ab = a_blk_base + sub32;
                let xq_lo = act_q8_qs[ab * 2usize];
                let xq_hi = act_q8_qs[ab * 2usize + 1usize];
                let xd = act_q8_scales[ab];
                let xsum = act_q8_sums[ab];
                acc += moe_ggml_sub32_dp4a(
                    &sh_tables, down_raw, exp_row, dff_u, sub32, xq_lo, xq_hi, xd, xsum, down_fmt,
                );
                sub32 += stride;
            }
        }
        let s = plane_sum(acc);
        if lane == 0usize {
            slot_out[idx * h_u + row] = s;
        }
    }
}

/// Returns `true` when hardware `dp4a` `GgmlRaw` MoE decode is enabled and supported.
#[inline]
pub fn moe_ggml_raw_dp4a_eligible(
    dev: &Device,
    batch: usize,
    h: usize,
    d_ff: usize,
    gate_dt: DType,
    up_dt: DType,
    down_dt: DType,
) -> bool {
    let on = crate::kernels::tunables::ggml_raw_dp4a_enabled();
    // Quantizing both the input and the intermediate to Q8_1 can amplify
    // error through the gated product. Keep FP32 activations for these layouts.
    let keep_f32 = matches!(
        (gate_dt, up_dt, down_dt),
        (DType::MXFP4, DType::MXFP4, DType::MXFP4) | (DType::Q5_K, DType::Q5_K, DType::Q6_K)
    );
    on && !keep_f32
        && dev.supports_native_dp4a
        && (1..=4).contains(&batch)
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && h.is_multiple_of(gate_dt.block_size())
        && h.is_multiple_of(up_dt.block_size())
        && d_ff.is_multiple_of(down_dt.block_size())
}

/// Quantize `x` (`[total_blocks * 32]`) to `Q8_1` with integer block sums.
pub fn quantize_f32_to_q8_1_sums(
    dev: &Device,
    x: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    n_elems: usize,
) {
    assert!(n_elems.is_multiple_of(32) && x.len.is_multiple_of(4));
    let total_blocks = n_elems / 32;
    if total_blocks == 0 {
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if crate::kernels::hiprtc::try_quantize_f32_to_q8_1_sums_w32(
        dev,
        x,
        x_qs,
        x_scales,
        x_sums,
        total_blocks,
    ) {
        return;
    }
    unsafe {
        quantize_f32_to_q8_1_sums_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_blocks.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            x.as_vec4_arg(),
            x_qs.as_arg(),
            x_scales.as_arg(),
            x_sums.as_arg(),
            total_blocks as u32,
        );
    }
    dev.record_launch();
}

/// Launch hardware `dp4a` `GgmlRaw` MoE Stage 1 (`Gate + Up + Act -> f32`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_ggml_raw_dp4a(
    dev: &Device,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
    act_mode: u32,
) {
    assert!(
        dev.supports_native_dp4a
            && h.is_multiple_of(32)
            && h.is_multiple_of(gate_dtype.block_size())
            && h.is_multiple_of(up_dtype.block_size())
            && x_q8_qs.len.is_multiple_of(4)
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let gate_fmt = ggml_raw_fmt_code(gate_dtype);
    let up_fmt = ggml_raw_fmt_code(up_dtype);
    unsafe {
        moe_stage1_ggml_raw_dp4a_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            gate_raw.as_arg(),
            up_raw.as_arg(),
            x_q8_qs.as_vec4_arg(),
            x_q8_scales.as_arg(),
            x_q8_sums.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            clamp_limit,
            gate_fmt,
            up_fmt,
            act_mode,
        );
    }
    dev.record_launch();
}

/// Launch hardware `dp4a` `GgmlRaw` MoE Stage 2 (`Down`, split-slot + reduce).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_ggml_raw_dp4a(
    dev: &Device,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    slot_scratch: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    assert!(
        dev.supports_native_dp4a
            && d_ff.is_multiple_of(32)
            && d_ff.is_multiple_of(down_dtype.block_size())
            && act_q8_qs.len.is_multiple_of(4)
            && slot_scratch.len >= batch * k_used * h
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let down_fmt = ggml_raw_fmt_code(down_dtype);
    unsafe {
        moe_stage2_ggml_raw_dp4a_split_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            down_raw.as_arg(),
            act_q8_qs.as_vec4_arg(),
            act_q8_scales.as_arg(),
            act_q8_sums.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            slot_scratch.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            down_fmt,
        );
    }
    dev.record_launch();
    super::router::launch_moe_reduce_slots_with_shared(
        dev,
        slot_scratch,
        top_w,
        out,
        out,
        batch,
        h,
        k_used,
        false,
    );
}
