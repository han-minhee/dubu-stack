use super::super::*;
use crate::core::DType;
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};

#[cube]
pub(crate) fn moe_read_u8(buf: &[u32], byte_off: usize) -> u32 {
    let bo = byte_off as u32;
    let word_idx = (bo >> 2u32) as usize;
    let shift = (bo & 3u32) * 8u32;
    (buf[word_idx] >> shift) & 0xFFu32
}
#[cube]
pub(crate) fn moe_read_u16(buf: &[u32], byte_off: usize) -> u32 {
    moe_read_u8(buf, byte_off) | (moe_read_u8(buf, byte_off + 1usize) << 8u32)
}
#[cube]
pub(crate) fn moe_read_k4_sc_min(buf: &[u32], sc_off: usize, j: usize) -> (u32, u32) {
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
pub(crate) fn ggml_raw_fmt_code(dt: DType) -> u32 {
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
pub(crate) fn moe_read_u32_unaligned(buf: &[u32], byte_off: usize) -> u32 {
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
pub(crate) fn mxfp4_e8m0_half(e: u32) -> f32 {
    if e == 0u32 {
        f32::reinterpret(0x0020_0000u32)
    } else {
        f32::reinterpret(e << 23u32) * 0.5f32
    }
}
#[cube]
pub(crate) fn mxfp4_val(nib: u32) -> f32 {
    let mag = nib & 7u32;
    let abs_v = select(
        mag < 5u32,
        f32::cast_from(mag),
        select(mag == 5u32, 6.0f32, select(mag == 6u32, 8.0f32, 12.0f32)),
    );
    select((nib & 8u32) != 0u32, -abs_v, abs_v)
}
#[cube]
pub(crate) fn moe_unpack_i8_byte(b: u32) -> f32 {
    let v = b & 0xFFu32;
    select(v >= 128u32, f32::cast_from(v) - 256.0f32, f32::cast_from(v))
}
#[cube]
pub(crate) fn moe_read_u16_u16aligned(buf: &[u32], half_off: usize) -> u32 {
    let w = buf[half_off >> 1usize];
    select((half_off & 1usize) != 0usize, w >> 16u32, w & 0xFFFFu32)
}
#[cube]
pub(crate) fn moe_read_u32_u16aligned(buf: &[u32], half_off: usize) -> u32 {
    let wi = half_off >> 1usize;
    let w0 = buf[wi];
    if (half_off & 1usize) != 0usize {
        (w0 >> 16u32) | (buf[wi + 1usize] << 16u32)
    } else {
        w0
    }
}
#[cube]
pub(crate) fn moe_read_u8_u16aligned(buf: &[u32], half_sb: usize, byte_in_blk: usize) -> u32 {
    let h_off = half_sb + (byte_in_blk >> 1usize);
    let u16v = moe_read_u16_u16aligned(buf, h_off);
    select(
        (byte_in_blk & 1usize) != 0usize,
        u16v >> 8u32,
        u16v & 0xFFu32,
    )
}
#[cube]
pub(crate) fn moe_k4_sc_min_chunk(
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
pub(crate) fn moe_q4k_lane_weights(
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
pub(crate) fn moe_octet_dot(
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
pub(crate) fn moe_q4k_row_dot(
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
pub(crate) fn moe_octet_row_dot_tile8(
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
pub(crate) fn moe_tile8_accum_pair(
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
pub(crate) fn moe_q5k_row_dot(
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
pub(crate) fn moe_q5k_row_dot_tile8(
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
pub(crate) fn moe_q6k_lane_weights(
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
pub(crate) fn moe_q6k_token_dot(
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
pub(crate) fn moe_q6k_row_dot(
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
pub(crate) fn moe_q6k_row_dot_tile8(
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
pub(crate) fn moe_q5_0_row_dot(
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
pub(crate) fn moe_q5_0_row_dot_tile8(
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
pub(crate) fn moe_load_iq_tables(tables: &[u32], sh_tables: &mut Shared<[u32]>) {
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
pub(crate) fn moe_octet_weights(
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
pub(crate) fn moe_ggml_row_dot(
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
pub(crate) fn moe_ggml_row_dot_tile8(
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
