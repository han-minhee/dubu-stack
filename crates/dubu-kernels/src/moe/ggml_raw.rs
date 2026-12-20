#[allow(unused_imports)]
use super::blocksum::*;
#[allow(unused_imports)]
use super::q8_0_direct::*;
#[allow(unused_imports)]
use super::q8_0_grouped::*;
#[allow(unused_imports)]
use super::q8_0_wmma::*;
#[allow(unused_imports)]
use super::router::*;
#[allow(unused_imports)]
use super::rowquad::*;
#[allow(unused_imports)]
use super::rq_wmma::*;
#[allow(unused_imports)]
use super::uprog24_dp4a::*;
#[allow(unused_imports)]
use super::uprog24_vec::*;
#[allow(unused_imports)]
use super::uprog24_wmma::*;

use crate::activation::tanh_safe;
use crate::backend::{GpuBuffer, UmaDevice};
use crate::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use dubu_core::DType;

#[allow(unused_imports)]
use super::*;

#[cube]
pub(super) fn moe_read_u8(buf: &[u32], byte_off: usize) -> u32 {
    let bo = byte_off as u32;
    let word_idx = (bo >> 2u32) as usize;
    let shift = (bo & 3u32) * 8u32;
    (buf[word_idx] >> shift) & 0xFFu32
}

#[cube]
pub(super) fn moe_read_u16(buf: &[u32], byte_off: usize) -> u32 {
    moe_read_u8(buf, byte_off) | (moe_read_u8(buf, byte_off + 1usize) << 8u32)
}

#[cube]
pub(super) fn moe_read_k4_sc_min(buf: &[u32], sc_off: usize, j: usize) -> (u32, u32) {
    let sc: u32;
    let mn: u32;
    if j < 4usize {
        sc = moe_read_u8(buf, sc_off + j) & 63u32;
        mn = moe_read_u8(buf, sc_off + j + 4usize) & 63u32;
    } else {
        let packed = moe_read_u8(buf, sc_off + j + 4usize);
        sc = (packed & 0x0Fu32) | ((moe_read_u8(buf, sc_off + j - 4usize) >> 6u32) << 4u32);
        mn = (packed >> 4u32) | ((moe_read_u8(buf, sc_off + j) >> 6u32) << 4u32);
    }
    (sc, mn)
}

pub(super) fn ggml_raw_fmt_code(dt: DType) -> u32 {
    match dt {
        DType::Q4_K => GGML_FMT_Q4_K,
        DType::Q5_K => GGML_FMT_Q5_K,
        DType::Q6_K => GGML_FMT_Q6_K,
        DType::Q5_0 => GGML_FMT_Q5_0,
        DType::IQ3_XXS => GGML_FMT_IQ3_XXS,
        DType::IQ4_NL => GGML_FMT_IQ4_NL,
        DType::Q5_1 => GGML_FMT_Q5_1,
        DType::Q8_0 => GGML_FMT_Q8_0,
        DType::MXFP4 => GGML_FMT_MXFP4,
        other => panic!("unsupported GgmlRaw MoE dtype {other:?}"),
    }
}

#[cube]
pub(super) fn moe_read_u32_unaligned(buf: &[u32], byte_off: usize) -> u32 {
    let wi = byte_off >> 2usize;
    let sh = ((byte_off & 3usize) * 8usize) as u32;
    let w0 = buf[wi];
    if sh == 0u32 {
        w0
    } else {
        (w0 >> sh) | (buf[wi + 1usize] << (32u32 - sh))
    }
}

#[cube]
pub(super) fn mxfp4_e8m0_half(e: u32) -> f32 {
    if e == 0u32 {
        f32::reinterpret(0x0020_0000u32)
    } else {
        f32::reinterpret(e << 23u32) * 0.5f32
    }
}

#[cube]
pub(super) fn mxfp4_val(nib: u32) -> f32 {
    let mag = nib & 7u32;
    let abs_v = select(
        mag < 5u32,
        f32::cast_from(mag),
        select(mag == 5u32, 6.0f32, select(mag == 6u32, 8.0f32, 12.0f32)),
    );
    select((nib & 8u32) != 0u32, -abs_v, abs_v)
}

#[cube]
pub(super) fn moe_unpack_i8_byte(b: u32) -> f32 {
    let v = b & 0xFFu32;
    select(v >= 128u32, f32::cast_from(v) - 256.0f32, f32::cast_from(v))
}

#[cube]
pub(super) fn moe_read_u16_u16aligned(buf: &[u32], half_off: usize) -> u32 {
    let w = buf[half_off >> 1usize];
    select((half_off & 1usize) != 0usize, w >> 16u32, w & 0xFFFFu32)
}

#[cube]
pub(super) fn moe_read_u32_u16aligned(buf: &[u32], half_off: usize) -> u32 {
    let wi = half_off >> 1usize;
    let w0 = buf[wi];
    if (half_off & 1usize) != 0usize {
        (w0 >> 16u32) | (buf[wi + 1usize] << 16u32)
    } else {
        w0
    }
}

#[cube]
pub(super) fn moe_read_u8_u16aligned(buf: &[u32], half_sb: usize, byte_in_blk: usize) -> u32 {
    let h_off = half_sb + (byte_in_blk >> 1usize);
    let u16v = moe_read_u16_u16aligned(buf, h_off);
    select(
        (byte_in_blk & 1usize) != 0usize,
        u16v >> 8u32,
        u16v & 0xFFu32,
    )
}

#[cube]
pub(super) fn moe_k4_sc_min_chunk(
    sw0: u32,
    sw1: u32,
    sw2: u32,
    chunk: usize,
) -> (u32, u32, u32, u32) {
    if chunk == 0usize {
        (
            sw0 & 63u32,
            sw1 & 63u32,
            (sw0 >> 8u32) & 63u32,
            (sw1 >> 8u32) & 63u32,
        )
    } else if chunk == 1usize {
        (
            (sw0 >> 16u32) & 63u32,
            (sw1 >> 16u32) & 63u32,
            (sw0 >> 24u32) & 63u32,
            (sw1 >> 24u32) & 63u32,
        )
    } else if chunk == 2usize {
        (
            (sw2 & 0x0Fu32) | (((sw0 >> 6u32) & 3u32) << 4u32),
            ((sw2 >> 4u32) & 0x0Fu32) | (((sw1 >> 6u32) & 3u32) << 4u32),
            ((sw2 >> 8u32) & 0x0Fu32) | (((sw0 >> 14u32) & 3u32) << 4u32),
            ((sw2 >> 12u32) & 0x0Fu32) | (((sw1 >> 14u32) & 3u32) << 4u32),
        )
    } else {
        (
            ((sw2 >> 16u32) & 0x0Fu32) | (((sw0 >> 22u32) & 3u32) << 4u32),
            ((sw2 >> 20u32) & 0x0Fu32) | (((sw1 >> 22u32) & 3u32) << 4u32),
            ((sw2 >> 24u32) & 0x0Fu32) | (((sw0 >> 30u32) & 3u32) << 4u32),
            ((sw2 >> 28u32) & 0x0Fu32) | (((sw1 >> 30u32) & 3u32) << 4u32),
        )
    }
}

#[cube]
pub(super) fn moe_q4k_lane_weights(
    raw: &[u32],
    sb_u32: usize,
    b_idx: usize,
    lane_32: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>, usize) {
    let hdr = raw[sb_u32];
    let d = unpack_f16_lo(hdr);
    let dmin = unpack_f16_hi(hdr);
    let sw0 = raw[sb_u32 + 1usize];
    let sw1 = raw[sb_u32 + 2usize];
    let sw2 = raw[sb_u32 + 3usize];
    let chunk = lane_32 / 8usize;
    let ic = lane_32 % 8usize;
    let (sc0, mn0, sc1, mn1) = moe_k4_sc_min_chunk(sw0, sw1, sw2, chunk);
    let dsc0 = d * f32::cast_from(sc0);
    let dmn0 = dmin * f32::cast_from(mn0);
    let dsc1 = d * f32::cast_from(sc1);
    let dmn1 = dmin * f32::cast_from(mn1);
    let qw = raw[sb_u32 + 4usize + lane_32];

    let mut w_lo = Vector::<f32, Const<4>>::new(0.0f32);
    w_lo.insert(0usize, dsc0 * f32::cast_from(qw & 0x0Fu32) - dmn0);
    w_lo.insert(1usize, dsc0 * f32::cast_from((qw >> 8u32) & 0x0Fu32) - dmn0);
    w_lo.insert(
        2usize,
        dsc0 * f32::cast_from((qw >> 16u32) & 0x0Fu32) - dmn0,
    );
    w_lo.insert(
        3usize,
        dsc0 * f32::cast_from((qw >> 24u32) & 0x0Fu32) - dmn0,
    );

    let mut w_hi = Vector::<f32, Const<4>>::new(0.0f32);
    w_hi.insert(0usize, dsc1 * f32::cast_from((qw >> 4u32) & 0x0Fu32) - dmn1);
    w_hi.insert(
        1usize,
        dsc1 * f32::cast_from((qw >> 12u32) & 0x0Fu32) - dmn1,
    );
    w_hi.insert(
        2usize,
        dsc1 * f32::cast_from((qw >> 20u32) & 0x0Fu32) - dmn1,
    );
    w_hi.insert(3usize, dsc1 * f32::cast_from(qw >> 28u32) - dmn1);

    let k0 = b_idx * 256usize + chunk * 64usize + ic * 4usize;
    (w_lo, w_hi, k0)
}

#[cube]
pub(super) fn moe_octet_dot(
    x: &[f32],
    x_base: usize,
    k0: usize,
    w_lo: Vector<f32, Const<4>>,
    w_hi: Vector<f32, Const<4>>,
    acc: f32,
    #[comptime] fmt: u32,
) -> f32 {
    let p0 = x_base + k0;
    let mut a = fma(w_lo.extract(0usize), x[p0], acc);
    a = fma(w_lo.extract(1usize), x[p0 + 1usize], a);
    a = fma(w_lo.extract(2usize), x[p0 + 2usize], a);
    a = fma(w_lo.extract(3usize), x[p0 + 3usize], a);
    let p1 = p0
        + if fmt == GGML_FMT_Q4_K {
            32usize
        } else if fmt == GGML_FMT_Q5_1 || fmt == GGML_FMT_IQ4_NL || fmt == GGML_FMT_MXFP4 {
            16usize
        } else {
            4usize
        };
    a = fma(w_hi.extract(0usize), x[p1], a);
    a = fma(w_hi.extract(1usize), x[p1 + 1usize], a);
    a = fma(w_hi.extract(2usize), x[p1 + 2usize], a);
    fma(w_hi.extract(3usize), x[p1 + 3usize], a)
}

#[cube]
pub(super) fn moe_q4k_row_dot(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> f32 {
    let mut partial = 0.0f32;
    let blocks = cols_u / 256usize;
    let row_u32 = exp_row * blocks * 36usize;
    let lane_32 = lane % 32usize;
    let n_sub = if stride >= 64usize {
        stride / 32usize
    } else {
        1usize
    };
    let mut b_idx = lane / 32usize;
    while b_idx < blocks {
        let sb_u32 = row_u32 + b_idx * 36usize;
        let (w_lo, w_hi, k0) = moe_q4k_lane_weights(raw, sb_u32, b_idx, lane_32);
        partial = moe_octet_dot(x, x_base, k0, w_lo, w_hi, partial, GGML_FMT_Q4_K);
        b_idx += n_sub;
    }
    partial
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_octet_row_dot_tile8(
    tables: &Shared<[u32]>,
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
    #[comptime] fmt: u32,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let mut lo = Vector::<f32, Const<4>>::new(0.0f32);
    let mut hi = Vector::<f32, Const<4>>::new(0.0f32);
    // Decode once per lane and reuse the weights across up to eight tokens.
    let mut octet = lane;
    while octet < cols_u / 8usize {
        let (w_lo, w_hi, k0) = moe_octet_weights(tables, raw, exp_row, cols_u, octet, fmt);
        lo.insert(
            0usize,
            moe_octet_dot(x, xb0, k0, w_lo, w_hi, lo.extract(0usize), fmt),
        );
        if cnt > 1usize {
            lo.insert(
                1usize,
                moe_octet_dot(x, xb1, k0, w_lo, w_hi, lo.extract(1usize), fmt),
            );
        }
        if cnt > 2usize {
            lo.insert(
                2usize,
                moe_octet_dot(x, xb2, k0, w_lo, w_hi, lo.extract(2usize), fmt),
            );
        }
        if cnt > 3usize {
            lo.insert(
                3usize,
                moe_octet_dot(x, xb3, k0, w_lo, w_hi, lo.extract(3usize), fmt),
            );
        }
        if cnt > 4usize {
            hi.insert(
                0usize,
                moe_octet_dot(x, xb4, k0, w_lo, w_hi, hi.extract(0usize), fmt),
            );
        }
        if cnt > 5usize {
            hi.insert(
                1usize,
                moe_octet_dot(x, xb5, k0, w_lo, w_hi, hi.extract(1usize), fmt),
            );
        }
        if cnt > 6usize {
            hi.insert(
                2usize,
                moe_octet_dot(x, xb6, k0, w_lo, w_hi, hi.extract(2usize), fmt),
            );
        }
        if cnt > 7usize {
            hi.insert(
                3usize,
                moe_octet_dot(x, xb7, k0, w_lo, w_hi, hi.extract(3usize), fmt),
            );
        }
        octet += stride;
    }
    (lo, hi)
}

#[cube]
pub(super) fn moe_tile8_accum_pair(
    x: &[f32],
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    k0: usize,
    k1: usize,
    w0: f32,
    w1: f32,
    lo: Vector<f32, Const<4>>,
    hi: Vector<f32, Const<4>>,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let mut r_lo = lo;
    let mut r_hi = hi;
    r_lo.insert(
        0usize,
        fma(w0, x[xb0 + k0], fma(w1, x[xb0 + k1], r_lo.extract(0usize))),
    );
    if cnt > 1usize {
        r_lo.insert(
            1usize,
            fma(w0, x[xb1 + k0], fma(w1, x[xb1 + k1], r_lo.extract(1usize))),
        );
    }
    if cnt > 2usize {
        r_lo.insert(
            2usize,
            fma(w0, x[xb2 + k0], fma(w1, x[xb2 + k1], r_lo.extract(2usize))),
        );
    }
    if cnt > 3usize {
        r_lo.insert(
            3usize,
            fma(w0, x[xb3 + k0], fma(w1, x[xb3 + k1], r_lo.extract(3usize))),
        );
    }
    if cnt > 4usize {
        r_hi.insert(
            0usize,
            fma(w0, x[xb4 + k0], fma(w1, x[xb4 + k1], r_hi.extract(0usize))),
        );
    }
    if cnt > 5usize {
        r_hi.insert(
            1usize,
            fma(w0, x[xb5 + k0], fma(w1, x[xb5 + k1], r_hi.extract(1usize))),
        );
    }
    if cnt > 6usize {
        r_hi.insert(
            2usize,
            fma(w0, x[xb6 + k0], fma(w1, x[xb6 + k1], r_hi.extract(2usize))),
        );
    }
    if cnt > 7usize {
        r_hi.insert(
            3usize,
            fma(w0, x[xb7 + k0], fma(w1, x[xb7 + k1], r_hi.extract(3usize))),
        );
    }
    (r_lo, r_hi)
}

#[cube]
pub(super) fn moe_q5k_row_dot(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> f32 {
    let mut partial = 0.0f32;
    let blocks = cols_u / 256usize;
    let row_bytes = blocks * 176usize;
    let row_off = exp_row * row_bytes;
    let total_items = blocks * 128usize;
    let mut idx = lane;
    while idx < total_items {
        let b_idx = idx / 128usize;
        let lq = idx % 128usize;
        let sb_off = row_off + b_idx * 176usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let dmin = unpack_f16_lo(moe_read_u16(raw, sb_off + 2usize));
        let chunk = lq / 32usize;
        let l = lq % 32usize;
        let j0 = chunk * 2usize;
        let (sc0, mn0) = moe_read_k4_sc_min(raw, sb_off + 4usize, j0);
        let (sc1, mn1) = moe_read_k4_sc_min(raw, sb_off + 4usize, j0 + 1usize);
        let qhb = moe_read_u8(raw, sb_off + 16usize + l);
        let qbyte = moe_read_u8(raw, sb_off + 48usize + lq);
        let hi0 = select(((qhb >> (j0 as u32)) & 1u32) != 0u32, 16u32, 0u32);
        let hi1 = select(
            ((qhb >> ((j0 + 1usize) as u32)) & 1u32) != 0u32,
            16u32,
            0u32,
        );
        let w0 = d * f32::cast_from(sc0) * f32::cast_from((qbyte & 0x0Fu32) + hi0)
            - dmin * f32::cast_from(mn0);
        let w1 = d * f32::cast_from(sc1) * f32::cast_from((qbyte >> 4u32) + hi1)
            - dmin * f32::cast_from(mn1);
        let k0 = x_base + b_idx * 256usize + chunk * 64usize + l;
        partial = fma(w0, x[k0], fma(w1, x[k0 + 32usize], partial));
        idx += stride;
    }
    partial
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_q5k_row_dot_tile8(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let mut lo = Vector::<f32, Const<4>>::new(0.0f32);
    let mut hi = Vector::<f32, Const<4>>::new(0.0f32);
    let blocks = cols_u / 256usize;
    let row_bytes = blocks * 176usize;
    let row_off = exp_row * row_bytes;
    let total_items = blocks * 128usize;
    let mut idx = lane;
    while idx < total_items {
        let b_idx = idx / 128usize;
        let lq = idx % 128usize;
        let sb_off = row_off + b_idx * 176usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let dmin = unpack_f16_lo(moe_read_u16(raw, sb_off + 2usize));
        let chunk = lq / 32usize;
        let l = lq % 32usize;
        let j0 = chunk * 2usize;
        let (sc0, mn0) = moe_read_k4_sc_min(raw, sb_off + 4usize, j0);
        let (sc1, mn1) = moe_read_k4_sc_min(raw, sb_off + 4usize, j0 + 1usize);
        let qhb = moe_read_u8(raw, sb_off + 16usize + l);
        let qbyte = moe_read_u8(raw, sb_off + 48usize + lq);
        let hi0 = select(((qhb >> (j0 as u32)) & 1u32) != 0u32, 16u32, 0u32);
        let hi1 = select(
            ((qhb >> ((j0 + 1usize) as u32)) & 1u32) != 0u32,
            16u32,
            0u32,
        );
        let w0 = d * f32::cast_from(sc0) * f32::cast_from((qbyte & 0x0Fu32) + hi0)
            - dmin * f32::cast_from(mn0);
        let w1 = d * f32::cast_from(sc1) * f32::cast_from((qbyte >> 4u32) + hi1)
            - dmin * f32::cast_from(mn1);
        let k0 = b_idx * 256usize + chunk * 64usize + l;
        let (nl, nh) = moe_tile8_accum_pair(
            x,
            xb0,
            xb1,
            xb2,
            xb3,
            xb4,
            xb5,
            xb6,
            xb7,
            cnt,
            k0,
            k0 + 32usize,
            w0,
            w1,
            lo,
            hi,
        );
        lo = nl;
        hi = nh;
        idx += stride;
    }
    (lo, hi)
}

#[cube]
pub(super) fn moe_q6k_lane_weights(
    raw: &[u32],
    half_sb: usize,
    l: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, half_sb + 104usize));
    let shift_is = ((l / 16usize) * 8usize) as u32;
    let sc_w0 = moe_read_u32_u16aligned(raw, half_sb + 96usize) >> shift_is;
    let sc_w1 = moe_read_u32_u16aligned(raw, half_sb + 98usize) >> shift_is;
    let sc_w2 = moe_read_u32_u16aligned(raw, half_sb + 100usize) >> shift_is;
    let sc_w3 = moe_read_u32_u16aligned(raw, half_sb + 102usize) >> shift_is;

    let ql0 = moe_read_u8_u16aligned(raw, half_sb, l);
    let ql1 = moe_read_u8_u16aligned(raw, half_sb, 32usize + l);
    let ql2 = moe_read_u8_u16aligned(raw, half_sb, 64usize + l);
    let ql3 = moe_read_u8_u16aligned(raw, half_sb, 96usize + l);
    let qh0 = moe_read_u8_u16aligned(raw, half_sb, 128usize + l);
    let qh1 = moe_read_u8_u16aligned(raw, half_sb, 160usize + l);

    let mut w_n0 = Vector::<f32, Const<4>>::new(0.0f32);
    w_n0.insert(
        0usize,
        d * moe_unpack_i8_byte(sc_w0 & 0xFFu32)
            * (f32::cast_from((ql0 & 0x0Fu32) | ((qh0 & 3u32) << 4u32)) - 32.0f32),
    );
    w_n0.insert(
        1usize,
        d * moe_unpack_i8_byte((sc_w0 >> 16u32) & 0xFFu32)
            * (f32::cast_from((ql1 & 0x0Fu32) | (((qh0 >> 2u32) & 3u32) << 4u32)) - 32.0f32),
    );
    w_n0.insert(
        2usize,
        d * moe_unpack_i8_byte(sc_w1 & 0xFFu32)
            * (f32::cast_from((ql0 >> 4u32) | (((qh0 >> 4u32) & 3u32) << 4u32)) - 32.0f32),
    );
    w_n0.insert(
        3usize,
        d * moe_unpack_i8_byte((sc_w1 >> 16u32) & 0xFFu32)
            * (f32::cast_from((ql1 >> 4u32) | (((qh0 >> 6u32) & 3u32) << 4u32)) - 32.0f32),
    );

    let mut w_n1 = Vector::<f32, Const<4>>::new(0.0f32);
    w_n1.insert(
        0usize,
        d * moe_unpack_i8_byte(sc_w2 & 0xFFu32)
            * (f32::cast_from((ql2 & 0x0Fu32) | ((qh1 & 3u32) << 4u32)) - 32.0f32),
    );
    w_n1.insert(
        1usize,
        d * moe_unpack_i8_byte((sc_w2 >> 16u32) & 0xFFu32)
            * (f32::cast_from((ql3 & 0x0Fu32) | (((qh1 >> 2u32) & 3u32) << 4u32)) - 32.0f32),
    );
    w_n1.insert(
        2usize,
        d * moe_unpack_i8_byte(sc_w3 & 0xFFu32)
            * (f32::cast_from((ql2 >> 4u32) | (((qh1 >> 4u32) & 3u32) << 4u32)) - 32.0f32),
    );
    w_n1.insert(
        3usize,
        d * moe_unpack_i8_byte((sc_w3 >> 16u32) & 0xFFu32)
            * (f32::cast_from((ql3 >> 4u32) | (((qh1 >> 6u32) & 3u32) << 4u32)) - 32.0f32),
    );

    (w_n0, w_n1)
}

#[cube]
pub(super) fn moe_q6k_token_dot(
    x: &[f32],
    x_base: usize,
    b_l: usize,
    w_n0: Vector<f32, Const<4>>,
    w_n1: Vector<f32, Const<4>>,
    acc: f32,
) -> f32 {
    let p = x_base + b_l;
    let mut a = fma(w_n0.extract(0usize), x[p], acc);
    a = fma(w_n0.extract(1usize), x[p + 32usize], a);
    a = fma(w_n0.extract(2usize), x[p + 64usize], a);
    a = fma(w_n0.extract(3usize), x[p + 96usize], a);
    a = fma(w_n1.extract(0usize), x[p + 128usize], a);
    a = fma(w_n1.extract(1usize), x[p + 160usize], a);
    a = fma(w_n1.extract(2usize), x[p + 192usize], a);
    fma(w_n1.extract(3usize), x[p + 224usize], a)
}

#[cube]
pub(super) fn moe_q6k_row_dot(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> f32 {
    let mut partial = 0.0f32;
    let blocks = cols_u / 256usize;
    let row_halves = exp_row * blocks * 105usize;
    let l = lane % 32usize;
    let n_sub = if stride >= 64usize {
        stride / 32usize
    } else {
        1usize
    };
    let mut b_idx = lane / 32usize;
    while b_idx < blocks {
        let half_sb = row_halves + b_idx * 105usize;
        let (w_n0, w_n1) = moe_q6k_lane_weights(raw, half_sb, l);
        partial = moe_q6k_token_dot(x, x_base, b_idx * 256usize + l, w_n0, w_n1, partial);
        b_idx += n_sub;
    }
    partial
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_q6k_row_dot_tile8(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let mut lo = Vector::<f32, Const<4>>::new(0.0f32);
    let mut hi = Vector::<f32, Const<4>>::new(0.0f32);
    let blocks = cols_u / 256usize;
    let row_halves = exp_row * blocks * 105usize;
    let l = lane % 32usize;
    let n_sub = if stride >= 64usize {
        stride / 32usize
    } else {
        1usize
    };
    let mut b_idx = lane / 32usize;
    while b_idx < blocks {
        let half_sb = row_halves + b_idx * 105usize;
        let (w_n0, w_n1) = moe_q6k_lane_weights(raw, half_sb, l);
        let b_l = b_idx * 256usize + l;
        lo.insert(
            0usize,
            moe_q6k_token_dot(x, xb0, b_l, w_n0, w_n1, lo.extract(0usize)),
        );
        if cnt > 1usize {
            lo.insert(
                1usize,
                moe_q6k_token_dot(x, xb1, b_l, w_n0, w_n1, lo.extract(1usize)),
            );
        }
        if cnt > 2usize {
            lo.insert(
                2usize,
                moe_q6k_token_dot(x, xb2, b_l, w_n0, w_n1, lo.extract(2usize)),
            );
        }
        if cnt > 3usize {
            lo.insert(
                3usize,
                moe_q6k_token_dot(x, xb3, b_l, w_n0, w_n1, lo.extract(3usize)),
            );
        }
        if cnt > 4usize {
            hi.insert(
                0usize,
                moe_q6k_token_dot(x, xb4, b_l, w_n0, w_n1, hi.extract(0usize)),
            );
        }
        if cnt > 5usize {
            hi.insert(
                1usize,
                moe_q6k_token_dot(x, xb5, b_l, w_n0, w_n1, hi.extract(1usize)),
            );
        }
        if cnt > 6usize {
            hi.insert(
                2usize,
                moe_q6k_token_dot(x, xb6, b_l, w_n0, w_n1, hi.extract(2usize)),
            );
        }
        if cnt > 7usize {
            hi.insert(
                3usize,
                moe_q6k_token_dot(x, xb7, b_l, w_n0, w_n1, hi.extract(3usize)),
            );
        }
        b_idx += n_sub;
    }
    (lo, hi)
}

#[cube]
pub(super) fn moe_q5_0_row_dot(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> f32 {
    let mut partial = 0.0f32;
    let blocks = cols_u / 32usize;
    let row_bytes = blocks * 22usize;
    let row_off = exp_row * row_bytes;
    let total_items = blocks * 32usize;
    let mut idx = lane;
    while idx < total_items {
        let b_idx = idx / 32usize;
        let el = idx % 32usize;
        let j = el & 15usize;
        let sb_off = row_off + b_idx * 22usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let qh_byte = moe_read_u8(raw, sb_off + 2usize + (el / 8usize));
        let xh = ((qh_byte >> ((el & 7usize) as u32)) & 1u32) << 4u32;
        let qbyte = moe_read_u8(raw, sb_off + 6usize + j);
        let q_nib = select(el < 16usize, qbyte & 0x0Fu32, qbyte >> 4u32);
        let w = d * (f32::cast_from(q_nib | xh) - 16.0f32);
        partial = fma(w, x[x_base + b_idx * 32usize + el], partial);
        idx += stride;
    }
    partial
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_q5_0_row_dot_tile8(
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    let mut lo = Vector::<f32, Const<4>>::new(0.0f32);
    let mut hi = Vector::<f32, Const<4>>::new(0.0f32);
    let blocks = cols_u / 32usize;
    let row_bytes = blocks * 22usize;
    let row_off = exp_row * row_bytes;
    let total_items = blocks * 32usize;
    let mut idx = lane;
    while idx < total_items {
        let b_idx = idx / 32usize;
        let el = idx % 32usize;
        let j = el & 15usize;
        let sb_off = row_off + b_idx * 22usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let qh_byte = moe_read_u8(raw, sb_off + 2usize + (el / 8usize));
        let xh = ((qh_byte >> ((el & 7usize) as u32)) & 1u32) << 4u32;
        let qbyte = moe_read_u8(raw, sb_off + 6usize + j);
        let q_nib = select(el < 16usize, qbyte & 0x0Fu32, qbyte >> 4u32);
        let w = d * (f32::cast_from(q_nib | xh) - 16.0f32);
        let k0 = b_idx * 32usize + el;
        let (nl, nh) = moe_tile8_accum_pair(
            x, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, k0, k0, w, 0.0f32, lo, hi,
        );
        lo = nl;
        hi = nh;
        idx += stride;
    }
    (lo, hi)
}

#[cube]
pub(super) fn moe_load_iq_tables(tables: &[u32], sh_tables: &mut Shared<[u32]>) {
    let tid = UNIT_POS_X as usize;
    sh_tables[tid] = tables[tid];
    if tid < 16usize {
        sh_tables[256usize + tid] = tables[256usize + tid];
    }
    sync_cube();
}

// Four adjacent values in each vector. IQ3 and Q8 store the two halves
// contiguously. The nibble formats place their high half 16 columns later.
#[cube]
pub(super) fn moe_octet_weights(
    tables: &Shared<[u32]>,
    raw: &[u32],
    row: usize,
    cols: usize,
    octet: usize,
    #[comptime] fmt: u32,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>, usize) {
    let mut lo = Vector::<f32, Const<4>>::new(0.0f32);
    let mut hi = Vector::<f32, Const<4>>::new(0.0f32);
    if fmt == GGML_FMT_IQ3_XXS {
        let block = (row * (cols / 256usize) + octet / 32usize) * 49usize;
        let group = (octet % 32usize) / 4usize;
        let meta = moe_read_u32_u16aligned(raw, block + 33usize + 2usize * group);
        let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, block));
        let scale = d * (0.25f32 + 0.5f32 * f32::cast_from(meta >> 28u32));
        let code = (meta >> (((octet % 4usize) * 7usize) as u32)) & 127u32;
        let folded = code ^ (code >> 4u32);
        let pair = folded ^ (folded >> 2u32);
        let signs = code | (((pair ^ (pair >> 1u32)) & 1u32) << 7u32);
        let indices = moe_read_u16_u16aligned(raw, block + 1usize + octet % 32usize);
        let low = tables[(indices & 255u32) as usize];
        let high = tables[(indices >> 8u32) as usize];
        #[unroll]
        for j in 0usize..4usize {
            let shift = (8usize * j) as u32;
            let a = f32::cast_from((low >> shift) & 255u32);
            let b = f32::cast_from((high >> shift) & 255u32);
            let bits = signs >> (j as u32);
            lo.insert(j, select(bits & 1u32 != 0u32, -a, a) * scale);
            hi.insert(j, select(bits & 16u32 != 0u32, -b, b) * scale);
        }
        (lo, hi, octet * 8usize)
    } else if fmt == GGML_FMT_Q4_K {
        let block = row * (cols / 256usize) + octet / 32usize;
        moe_q4k_lane_weights(raw, block * 36usize, octet / 32usize, octet % 32usize)
    } else {
        let block = row * (cols / 32usize) + octet / 4usize;
        let word = octet % 4usize;
        if fmt == GGML_FMT_MXFP4 {
            let sb = block * 17usize;
            let d = mxfp4_e8m0_half(moe_read_u8(raw, sb));
            let packed = moe_read_u32_unaligned(raw, sb + 1usize + word * 4usize);
            #[unroll]
            for j in 0usize..4usize {
                let b = packed >> ((j * 8usize) as u32);
                lo.insert(j, d * mxfp4_val(b & 15u32));
                hi.insert(j, d * mxfp4_val((b >> 4u32) & 15u32));
            }
            (lo, hi, (octet / 4usize) * 32usize + word * 4usize)
        } else if fmt == GGML_FMT_Q8_0 {
            let start = block * 17usize;
            let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, start));
            let a = moe_read_u32_u16aligned(raw, start + 1usize + word * 4usize);
            let b = moe_read_u32_u16aligned(raw, start + 3usize + word * 4usize);
            #[unroll]
            for j in 0usize..4usize {
                let shift = (j * 8usize) as u32;
                lo.insert(j, d * moe_unpack_i8_byte(a >> shift));
                hi.insert(j, d * moe_unpack_i8_byte(b >> shift));
            }
            (lo, hi, octet * 8usize)
        } else {
            if fmt == GGML_FMT_Q5_1 {
                let start = block * 6usize;
                let d = unpack_f16_lo(raw[start]);
                let m = unpack_f16_hi(raw[start]);
                let high = raw[start + 1usize] >> ((word * 4usize) as u32);
                let packed = raw[start + 2usize + word];
                #[unroll]
                for j in 0usize..4usize {
                    let b = packed >> ((j * 8usize) as u32);
                    let bits = high >> (j as u32);
                    lo.insert(
                        j,
                        d * f32::cast_from((b & 15u32) | ((bits & 1u32) << 4u32)) + m,
                    );
                    hi.insert(
                        j,
                        d * f32::cast_from(((b >> 4u32) & 15u32) | ((bits >> 12u32) & 16u32)) + m,
                    );
                }
            } else {
                let start = block * 9usize;
                let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, start));
                let packed = moe_read_u32_u16aligned(raw, start + 1usize + word * 2usize);
                #[unroll]
                for j in 0usize..4usize {
                    let b = packed >> ((j * 8usize) as u32);
                    lo.insert(
                        j,
                        d * moe_unpack_i8_byte(tables[256usize + (b & 15u32) as usize]),
                    );
                    hi.insert(
                        j,
                        d * moe_unpack_i8_byte(tables[256usize + ((b >> 4u32) & 15u32) as usize]),
                    );
                }
            }
            (lo, hi, (octet / 4usize) * 32usize + word * 4usize)
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_ggml_row_dot(
    tables: &Shared<[u32]>,
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    x_base: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
    #[comptime] fmt: u32,
) -> f32 {
    if fmt >= GGML_FMT_IQ3_XXS {
        let mut sum = 0.0f32;
        let mut octet = lane;
        while octet < cols_u / 8usize {
            let (lo, hi, start) = moe_octet_weights(tables, raw, exp_row, cols_u, octet, fmt);
            sum = moe_octet_dot(x, x_base, start, lo, hi, sum, fmt);
            octet += stride;
        }
        sum
    } else if fmt == GGML_FMT_Q4_K {
        moe_q4k_row_dot(raw, x, exp_row, x_base, cols_u, lane, stride)
    } else if fmt == GGML_FMT_Q5_K {
        moe_q5k_row_dot(raw, x, exp_row, x_base, cols_u, lane, stride)
    } else if fmt == GGML_FMT_Q6_K {
        moe_q6k_row_dot(raw, x, exp_row, x_base, cols_u, lane, stride)
    } else {
        moe_q5_0_row_dot(raw, x, exp_row, x_base, cols_u, lane, stride)
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_ggml_row_dot_tile8(
    tables: &Shared<[u32]>,
    raw: &[u32],
    x: &[f32],
    exp_row: usize,
    xb0: usize,
    xb1: usize,
    xb2: usize,
    xb3: usize,
    xb4: usize,
    xb5: usize,
    xb6: usize,
    xb7: usize,
    cnt: usize,
    cols_u: usize,
    lane: usize,
    stride: usize,
    #[comptime] fmt: u32,
) -> (Vector<f32, Const<4>>, Vector<f32, Const<4>>) {
    if fmt == GGML_FMT_Q4_K || fmt >= GGML_FMT_IQ3_XXS {
        moe_octet_row_dot_tile8(
            tables, raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, cols_u, lane,
            stride, fmt,
        )
    } else if fmt == GGML_FMT_Q6_K {
        moe_q6k_row_dot_tile8(
            raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, cols_u, lane, stride,
        )
    } else if fmt == GGML_FMT_Q5_K {
        moe_q5k_row_dot_tile8(
            raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, cols_u, lane, stride,
        )
    } else {
        moe_q5_0_row_dot_tile8(
            raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, cnt, cols_u, lane, stride,
        )
    }
}

// The fused tensor stores all gate rows followed by all up rows for each expert.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn inkling_gate_up_kernel(
    weights: &[u32],
    input: &[f32],
    indices: &[u32],
    act: &mut [f32],
    h: u32,
    d_ff: u32,
    k: u32,
    beta: f32,
    linear_beta: f32,
) {
    let row = (CUBE_POS_X as usize) * ((CUBE_DIM_X / PLANE_DIM) as usize) + PLANE_POS as usize;
    let slot = CUBE_POS_Y as usize;
    let token = CUBE_POS_Z as usize;
    let width = d_ff as usize;
    if row < width {
        let pick = token * k as usize + slot;
        let gate_row = indices[pick] as usize * (2usize * width) + row;
        let base = token * h as usize;
        let lane = UNIT_POS_PLANE as usize;
        let stride = PLANE_DIM as usize;
        let gate = plane_sum(moe_q5k_row_dot(
            weights, input, gate_row, base, h as usize, lane, stride,
        ));
        let up = plane_sum(moe_q5k_row_dot(
            weights,
            input,
            gate_row + width,
            base,
            h as usize,
            lane,
            stride,
        ));
        if lane == 0usize {
            let sig = 1.0f32 / (1.0f32 + f32::exp(-gate));
            let linear = if linear_beta > 0.0f32 {
                linear_beta * tanh_safe(up / linear_beta)
            } else {
                up
            };
            act[pick * width + row] = beta * tanh_safe(gate / beta) * sig * linear;
        }
    }
}

/// Apply the packed Q5_K gate and up projections and SiTu for the selected experts.
#[allow(clippy::too_many_arguments)]
pub fn inkling_gate_up(
    dev: &UmaDevice,
    weights: &GpuBuffer,
    input: &GpuBuffer,
    indices: &GpuBuffer,
    act: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k: usize,
    beta: f32,
    linear_beta: f32,
) {
    assert!(h.is_multiple_of(256) && indices.len >= batch * k && act.len >= batch * k * d_ff);
    let planes = (256 / dev.profile.plane_dim.clamp(16, 64)) as usize;
    unsafe {
        inkling_gate_up_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(planes) as u32, k as u32, batch as u32),
            CubeDim::new_1d(256),
            weights.as_arg(),
            input.as_arg(),
            indices.as_arg(),
            act.as_arg(),
            h as u32,
            d_ff as u32,
            k as u32,
            beta,
            linear_beta,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage1_ggml_raw_kernel(
    tables: &[u32],
    gate_raw: &[u32],
    up_raw: &[u32],
    x: &[f32],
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
        let x_base = t * h_u;
        let mut g_raw = 0.0f32;
        if comptime!(act_mode == 0u32) {
            let g_p = moe_ggml_row_dot(
                &sh_tables, gate_raw, x, exp_row, x_base, h_u, lane, stride, gate_fmt,
            );
            g_raw = plane_sum(g_p);
        }
        let u_p = moe_ggml_row_dot(
            &sh_tables, up_raw, x, exp_row, x_base, h_u, lane, stride, up_fmt,
        );
        let u_raw = plane_sum(u_p);
        if lane == 0usize {
            if comptime!(act_mode == 1u32) {
                out_act[(t * ku + slot) * dff_u + row] =
                    crate::activation::relu_sqr_tanh_clamp_scalar(u_raw, clamp_limit);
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

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage2_ggml_raw_kernel(
    tables: &[u32],
    down_raw: &[u32],
    act_f32: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    #[comptime] down_fmt: u32,
) {
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let t = CUBE_POS_Y as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    if row < h_u {
        let mut acc = 0.0f32;
        for slot in 0..ku {
            let w_ex = top_w[t * ku + slot];
            if w_ex > 0.0f32 {
                let exp_id = top_idx[t * ku + slot] as usize;
                let exp_row = exp_id * h_u + row;
                let a_base = (t * ku + slot) * dff_u;
                let p = moe_ggml_row_dot(
                    &sh_tables, down_raw, act_f32, exp_row, a_base, dff_u, lane, stride, down_fmt,
                );
                acc = fma(w_ex, plane_sum(p), acc);
            }
        }
        if lane == 0usize {
            out[t * h_u + row] = acc;
        }
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage2_ggml_raw_split_kernel(
    tables: &[u32],
    down_raw: &[u32],
    act_f32: &[f32],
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
    let ku = k_used as usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    if row < h_u {
        let idx = t * ku + slot;
        let w_ex = top_w[idx];
        let mut p = 0.0f32;
        if w_ex > 0.0f32 {
            let exp_id = top_idx[idx] as usize;
            let exp_row = exp_id * h_u + row;
            let a_base = idx * dff_u;
            p = moe_ggml_row_dot(
                &sh_tables, down_raw, act_f32, exp_row, a_base, dff_u, lane, stride, down_fmt,
            );
        }
        let s = plane_sum(p);
        if lane == 0usize {
            slot_out[idx * h_u + row] = w_ex * s;
        }
    }
}

#[cube(launch_unchecked)]
pub(super) fn moe_reduce_slots_kernel(
    slot_out: &[f32],
    out: &mut [f32],
    batch: u32,
    h: u32,
    k_used: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    let h_u = h as usize;
    let total = (batch as usize) * h_u;
    if idx < total {
        let t = idx / h_u;
        let d = idx % h_u;
        let ku = k_used as usize;
        let mut acc = 0.0f32;
        for s in 0..ku {
            acc += slot_out[(t * ku + s) * h_u + d];
        }
        out[idx] = acc;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage1_ggml_raw_grouped_kernel(
    tables: &[u32],
    gate_raw: &[u32],
    up_raw: &[u32],
    x: &[f32],
    sorted_tok: &[u32],
    expert_offsets: &[u32],
    grouped_act: &mut [f32],
    d_ff: u32,
    h: u32,
    clamp_limit: f32,
    #[comptime] gate_fmt: u32,
    #[comptime] up_fmt: u32,
    #[comptime] act_mode: u32,
    #[comptime] pad_tile: bool,
) {
    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(
        gate_fmt == GGML_FMT_IQ3_XXS
            || gate_fmt == GGML_FMT_IQ4_NL
            || up_fmt == GGML_FMT_IQ3_XXS
            || up_fmt == GGML_FMT_IQ4_NL
    ) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let dff_u = d_ff as usize;
    if row >= dff_u {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let h_u = h as usize;
    let exp_row = ex * dff_u + row;

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 8usize { 8usize } else { rem };
        let mut width = cnt;
        if comptime!(pad_tile) {
            width = 8usize;
        }
        // Fill the tail with valid rows so both inner dot loops have a fixed trip count.
        // Only the first cnt results are stored.
        let xb0 = (sorted_tok[m_base] as usize) * h_u;
        let xb1 = if cnt > 1usize {
            (sorted_tok[m_base + 1usize] as usize) * h_u
        } else {
            0usize
        };
        let xb2 = if cnt > 2usize {
            (sorted_tok[m_base + 2usize] as usize) * h_u
        } else {
            0usize
        };
        let xb3 = if cnt > 3usize {
            (sorted_tok[m_base + 3usize] as usize) * h_u
        } else {
            0usize
        };
        let xb4 = if cnt > 4usize {
            (sorted_tok[m_base + 4usize] as usize) * h_u
        } else {
            0usize
        };
        let xb5 = if cnt > 5usize {
            (sorted_tok[m_base + 5usize] as usize) * h_u
        } else {
            0usize
        };
        let xb6 = if cnt > 6usize {
            (sorted_tok[m_base + 6usize] as usize) * h_u
        } else {
            0usize
        };
        let xb7 = if cnt > 7usize {
            (sorted_tok[m_base + 7usize] as usize) * h_u
        } else {
            0usize
        };

        let mut g0 = 0.0f32;
        let mut g1 = 0.0f32;
        let mut g2 = 0.0f32;
        let mut g3 = 0.0f32;
        let mut g4 = 0.0f32;
        let mut g5 = 0.0f32;
        let mut g6 = 0.0f32;
        let mut g7 = 0.0f32;
        if comptime!(act_mode == 0u32) {
            let (gp_lo, gp_hi) = moe_ggml_row_dot_tile8(
                &sh_tables, gate_raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, width,
                h_u, lane, stride, gate_fmt,
            );
            g0 = plane_sum(gp_lo.extract(0usize));
            g1 = plane_sum(gp_lo.extract(1usize));
            g2 = plane_sum(gp_lo.extract(2usize));
            g3 = plane_sum(gp_lo.extract(3usize));
            g4 = plane_sum(gp_hi.extract(0usize));
            g5 = plane_sum(gp_hi.extract(1usize));
            g6 = plane_sum(gp_hi.extract(2usize));
            g7 = plane_sum(gp_hi.extract(3usize));
        }
        let (up_lo, up_hi) = moe_ggml_row_dot_tile8(
            &sh_tables, up_raw, x, exp_row, xb0, xb1, xb2, xb3, xb4, xb5, xb6, xb7, width, h_u,
            lane, stride, up_fmt,
        );

        let u0 = plane_sum(up_lo.extract(0usize));
        let u1 = plane_sum(up_lo.extract(1usize));
        let u2 = plane_sum(up_lo.extract(2usize));
        let u3 = plane_sum(up_lo.extract(3usize));
        let u4 = plane_sum(up_hi.extract(0usize));
        let u5 = plane_sum(up_hi.extract(1usize));
        let u6 = plane_sum(up_hi.extract(2usize));
        let u7 = plane_sum(up_hi.extract(3usize));

        if lane == 0usize {
            for k in 0..cnt {
                let u_raw = select(
                    k < 4usize,
                    select(
                        k == 0usize,
                        u0,
                        select(k == 1usize, u1, select(k == 2usize, u2, u3)),
                    ),
                    select(
                        k == 4usize,
                        u4,
                        select(k == 5usize, u5, select(k == 6usize, u6, u7)),
                    ),
                );
                if comptime!(act_mode == 1u32) {
                    grouped_act[(m_base + k) * dff_u + row] =
                        crate::activation::relu_sqr_tanh_clamp_scalar(u_raw, clamp_limit);
                } else {
                    let g_raw = select(
                        k < 4usize,
                        select(
                            k == 0usize,
                            g0,
                            select(k == 1usize, g1, select(k == 2usize, g2, g3)),
                        ),
                        select(
                            k == 4usize,
                            g4,
                            select(k == 5usize, g5, select(k == 6usize, g6, g7)),
                        ),
                    );
                    let g_val = select(clamp_limit > 0.0f32, f32::min(g_raw, clamp_limit), g_raw);
                    let u_val = select(
                        clamp_limit > 0.0f32,
                        f32::clamp(u_raw, -clamp_limit, clamp_limit),
                        u_raw,
                    );
                    let silu = g_val / (1.0f32 + f32::exp(-g_val));
                    grouped_act[(m_base + k) * dff_u + row] = silu * u_val;
                }
            }
        }
        m_base += cnt;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_stage2_ggml_raw_grouped_kernel(
    tables: &[u32],
    down_raw: &[u32],
    grouped_act: &[f32],
    sorted_w: &[f32],
    expert_offsets: &[u32],
    grouped_out: &mut [f32],
    h: u32,
    d_ff: u32,
    #[comptime] down_fmt: u32,
    #[comptime] pad_tile: bool,
) {
    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }
    let ex = CUBE_POS_Y as usize;
    let start = expert_offsets[ex] as usize;
    let end = expert_offsets[ex + 1usize] as usize;
    if start >= end {
        terminate!();
    }
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    let row = (CUBE_POS_X as usize) * n_planes + (PLANE_POS as usize);
    let h_u = h as usize;
    if row >= h_u {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let dff_u = d_ff as usize;
    let exp_row = ex * h_u + row;

    let mut m_base = start;
    while m_base < end {
        let rem = end - m_base;
        let cnt = if rem >= 8usize { 8usize } else { rem };
        let mut width = cnt;
        if comptime!(pad_tile) {
            width = 8usize;
        }
        // Repeat a valid activation for unused lanes of the final tile.
        let mut last = 7usize;
        if comptime!(pad_tile) {
            last = cnt - 1usize;
        }
        let ab0 = m_base * dff_u;
        let ab1 = (m_base + usize::min(1usize, last)) * dff_u;
        let ab2 = (m_base + usize::min(2usize, last)) * dff_u;
        let ab3 = (m_base + usize::min(3usize, last)) * dff_u;
        let ab4 = (m_base + usize::min(4usize, last)) * dff_u;
        let ab5 = (m_base + usize::min(5usize, last)) * dff_u;
        let ab6 = (m_base + usize::min(6usize, last)) * dff_u;
        let ab7 = (m_base + usize::min(7usize, last)) * dff_u;

        let (p_lo, p_hi) = moe_ggml_row_dot_tile8(
            &sh_tables,
            down_raw,
            grouped_act,
            exp_row,
            ab0,
            ab1,
            ab2,
            ab3,
            ab4,
            ab5,
            ab6,
            ab7,
            width,
            dff_u,
            lane,
            stride,
            down_fmt,
        );

        let d0 = plane_sum(p_lo.extract(0usize));
        let d1 = plane_sum(p_lo.extract(1usize));
        let d2 = plane_sum(p_lo.extract(2usize));
        let d3 = plane_sum(p_lo.extract(3usize));
        let d4 = plane_sum(p_hi.extract(0usize));
        let d5 = plane_sum(p_hi.extract(1usize));
        let d6 = plane_sum(p_hi.extract(2usize));
        let d7 = plane_sum(p_hi.extract(3usize));

        if lane == 0usize {
            for k in 0..cnt {
                let d_val = select(
                    k < 4usize,
                    select(
                        k == 0usize,
                        d0,
                        select(k == 1usize, d1, select(k == 2usize, d2, d3)),
                    ),
                    select(
                        k == 4usize,
                        d4,
                        select(k == 5usize, d5, select(k == 6usize, d6, d7)),
                    ),
                );
                let sp = m_base + k;
                grouped_out[sp * h_u + row] = d_val * sorted_w[sp];
            }
        }
        m_base += cnt;
    }
}

/// Launch direct packed GGML MoE Stage 1 (`Gate + Up + SwiGLU -> f32 act`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_ggml_raw(
    dev: &UmaDevice,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage1_ggml_raw_clamped(
        dev, gate_raw, gate_dtype, up_raw, up_dtype, x, top_idx, act_out, batch, h, d_ff, k_used,
        0.0,
    );
}

/// Launch direct packed GGML MoE Stage 1 with optional SwiGLU clamping
/// (`clamp_limit > 0.0`: `gate = min(gate, limit)`, `up = clamp(up, -limit, limit)`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_ggml_raw_clamped(
    dev: &UmaDevice,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
) {
    assert!(
        h.is_multiple_of(gate_dtype.block_size()) && h.is_multiple_of(up_dtype.block_size()),
        "moe_stage1_ggml_raw requires h divisible by block_size (h={h}, gate={gate_dtype:?}, up={up_dtype:?})"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let gate_fmt = ggml_raw_fmt_code(gate_dtype);
    let up_fmt = ggml_raw_fmt_code(up_dtype);
    unsafe {
        moe_stage1_ggml_raw_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            gate_raw.as_arg(),
            up_raw.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            clamp_limit,
            gate_fmt,
            up_fmt,
            0u32,
        );
    }
    dev.record_launch();
}

/// Launch direct packed GGML MoE Stage 1 for un-gated `(max(0, limit * tanh(up / limit)))^2`
/// (NemoChonk / Mistral 5 Nano, including `DType::MXFP4` experts).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_ggml_raw_ungated_relu_sqr(
    dev: &UmaDevice,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
) {
    assert!(
        h.is_multiple_of(up_dtype.block_size()),
        "moe_stage1_ggml_raw_ungated_relu_sqr requires h divisible by block_size (h={h}, up={up_dtype:?})"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let up_fmt = ggml_raw_fmt_code(up_dtype);
    unsafe {
        moe_stage1_ggml_raw_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            up_raw.as_arg(),
            up_raw.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            clamp_limit,
            up_fmt,
            up_fmt,
            1u32,
        );
    }
    dev.record_launch();
}

/// Launch direct packed GGML MoE Stage 2 (`Down weighted -> out`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_ggml_raw(
    dev: &UmaDevice,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    act_f32: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_ggml_raw_with_scratch(
        dev, down_raw, down_dtype, act_f32, top_idx, top_w, out, None, batch, h, d_ff, k_used,
    );
}

/// Launch direct GGML Stage 2 using split-slot parallelism when `slot_scratch` is supplied.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_ggml_raw_with_scratch(
    dev: &UmaDevice,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    act_f32: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    out: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    assert!(
        d_ff.is_multiple_of(down_dtype.block_size()),
        "moe_stage2_ggml_raw requires d_ff divisible by block_size (d_ff={d_ff}, down={down_dtype:?})"
    );
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let down_fmt = ggml_raw_fmt_code(down_dtype);
    let needed_slot = batch * k_used * h;
    if let Some(ss) = slot_scratch
        && batch <= 4
        && k_used >= 8
        && ss.len >= needed_slot
    {
        unsafe {
            moe_stage2_ggml_raw_split_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(n_planes) as u32, k_used as u32, batch as u32),
                CubeDim::new_1d(cube_dim),
                dev.iq_tables().as_arg(),
                down_raw.as_arg(),
                act_f32.as_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                ss.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                down_fmt,
            );
            moe_reduce_slots_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static((batch * h).div_ceil(256) as u32, 1, 1),
                CubeDim::new_1d(256),
                ss.as_arg(),
                out.as_arg(),
                batch as u32,
                h as u32,
                k_used as u32,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    unsafe {
        moe_stage2_ggml_raw_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(n_planes) as u32, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            down_raw.as_arg(),
            act_f32.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            down_fmt,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub(super) fn moe_forward_ggml_raw_grouped_impl(
    dev: &UmaDevice,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_act: &GpuBuffer,
    grouped_out: &GpuBuffer,
    shared_out: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
    act_mode: u32,
) {
    assert!(
        n_experts <= MAX_EXPERTS_GPU && k_used <= MAX_TOPK_GPU && k_used <= n_experts,
        "moe_forward_ggml_raw_grouped: invalid config n_experts={n_experts}, k_used={k_used}"
    );
    assert!(
        h.is_multiple_of(gate_dtype.block_size())
            && h.is_multiple_of(up_dtype.block_size())
            && d_ff.is_multiple_of(down_dtype.block_size()),
        "moe_forward_ggml_raw_grouped: dimensions must align to GGML block sizes"
    );
    let total_slots = batch * k_used;
    // On HIP, fixed-width dots pay off for dense routing. Keep sparse batches
    // on the guarded path to avoid computing mostly unused tail positions.
    let pad_tile = dev.profile.backend_name == "rocm-hip"
        && dev.profile.plane_dim == 32
        && total_slots >= n_experts.saturating_mul(16);
    let pdim = dev.profile.plane_dim.clamp(16, 64);
    let cube_dim = 256u32;
    let n_planes = (cube_dim / pdim) as usize;
    let gate_fmt = ggml_raw_fmt_code(gate_dtype);
    let up_fmt = ggml_raw_fmt_code(up_dtype);
    let down_fmt = ggml_raw_fmt_code(down_dtype);
    let (sh_out_buf, sh_gate_buf, has_shared) = match shared_out {
        Some((s_out, s_gate)) => (s_out, s_gate, true),
        None => (grouped_out, grouped_out, false),
    };

    unsafe {
        moe_bucket_sort_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            top_w.as_arg(),
            expert_offsets.as_arg(),
            sorted_tok.as_arg(),
            sorted_w.as_arg(),
            slot_to_sorted.as_arg(),
            total_slots as u32,
            n_experts as u32,
            k_used as u32,
        );
        moe_stage1_ggml_raw_grouped_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(n_planes) as u32, n_experts as u32, 1),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            gate_raw.as_arg(),
            up_raw.as_arg(),
            x.as_arg(),
            sorted_tok.as_arg(),
            expert_offsets.as_arg(),
            grouped_act.as_arg(),
            d_ff as u32,
            h as u32,
            clamp_limit,
            gate_fmt,
            up_fmt,
            act_mode,
            pad_tile,
        );
        moe_stage2_ggml_raw_grouped_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(n_planes) as u32, n_experts as u32, 1),
            CubeDim::new_1d(cube_dim),
            dev.iq_tables().as_arg(),
            down_raw.as_arg(),
            grouped_act.as_arg(),
            sorted_w.as_arg(),
            expert_offsets.as_arg(),
            grouped_out.as_arg(),
            h as u32,
            d_ff as u32,
            down_fmt,
            pad_tile,
        );
        moe_scatter_reduce_shared_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static((batch * h).div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            grouped_out.as_arg(),
            slot_to_sorted.as_arg(),
            sh_out_buf.as_arg(),
            sh_gate_buf.as_arg(),
            out.as_arg(),
            batch as u32,
            h as u32,
            k_used as u32,
            has_shared,
        );
    }
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();
}

/// Bucket-sorted, 8-token register-tiled packed GGML MoE prefill forward.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_ggml_raw_grouped_clamped(
    dev: &UmaDevice,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_act: &GpuBuffer,
    grouped_out: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
) {
    moe_forward_ggml_raw_grouped_impl(
        dev,
        gate_raw,
        gate_dtype,
        up_raw,
        up_dtype,
        down_raw,
        down_dtype,
        x,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_act,
        grouped_out,
        None,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        clamp_limit,
        0,
    );
}

/// Bucket-sorted, 8-token register-tiled packed GGML MoE prefill forward for un-gated
/// `relu_sqr_tanh_clamp` (NemoChonk / Mistral 5 Nano, including `DType::MXFP4` experts).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_ggml_raw_ungated_relu_sqr_grouped(
    dev: &UmaDevice,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    expert_offsets: &GpuBuffer,
    sorted_tok: &GpuBuffer,
    sorted_w: &GpuBuffer,
    slot_to_sorted: &GpuBuffer,
    grouped_act: &GpuBuffer,
    grouped_out: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    clamp_limit: f32,
) {
    moe_forward_ggml_raw_grouped_impl(
        dev,
        up_raw,
        up_dtype,
        up_raw,
        up_dtype,
        down_raw,
        down_dtype,
        x,
        top_idx,
        top_w,
        expert_offsets,
        sorted_tok,
        sorted_w,
        slot_to_sorted,
        grouped_act,
        grouped_out,
        None,
        out,
        batch,
        n_experts,
        h,
        d_ff,
        k_used,
        clamp_limit,
        1,
    );
}

impl Default for MoESpecBudgetConfig {
    fn default() -> Self {
        Self {
            expert_budget: 4,
            renormalize_weights: true,
        }
    }
}
