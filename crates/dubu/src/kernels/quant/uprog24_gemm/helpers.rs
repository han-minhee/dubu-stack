use super::super::*;
use half::f16;

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_uprog24_half_magic(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    row_valid: bool,
    row_off: usize,
    rq: usize,
    sc_sh: u32,
    bpr: usize,
    blk_idx: usize,
    half: usize,
    w_sh_off: usize,
) {
    if row_valid {
        let s = unpack_ue5m3(scales[rq * bpr + blk_idx] >> sc_sh);
        let bias = -7.5f32 * s;
        let off = row_off + blk_idx * 2usize + half;
        let hi = plane_hi[off];
        let lo = plane_lo[off];
        #[unroll]
        for i in 0..16usize {
            let sh = (i * 2usize) as u32;
            let q = (((hi >> sh) & 3u32) << 2u32) | ((lo >> sh) & 3u32);
            sh_w[w_sh_off + i] = f16::cast_from(fma(f32::cast_from(q), s, bias));
        }
    } else {
        let z = f16::new(0.0);
        #[unroll]
        for i in 0..16usize {
            sh_w[w_sh_off + i] = z;
        }
    }
}
/// Shared-memory tiled `f32` **U_PROG24 (4.25 bpw)** GEMM (`BM=64` tokens x `BN=64` rows x `BK=32`).
#[cube]
pub(crate) fn pack_f32_v4(a: f32, b: f32, c: f32, d: f32) -> Vector<f32, Const<4>> {
    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(0usize, a);
    v.insert(1usize, b);
    v.insert(2usize, c);
    v.insert(3usize, d);
    v
}
#[cube]
pub(crate) fn u4_to_f32_unsigned_magic(q: u32) -> f32 {
    f32::reinterpret(0x4B00_0000u32 | (q & 0x0Fu32)) - 8388608.0f32
}
#[cube]
pub(crate) fn store_uprog_col4(
    out: &mut [f32],
    gb: usize,
    g_m0: usize,
    batch_u: usize,
    rows_u: usize,
    cv: Vector<f32, Const<4>>,
) {
    if gb < batch_u {
        let row_off = gb * rows_u + g_m0;
        #[unroll]
        for cr in 0..4usize {
            if g_m0 + cr < rows_u {
                out[row_off + cr] = cv.extract(cr);
            }
        }
    }
}

/// Vectorized (`f16x4` / 64-bit LDS store) `U_PROG24` half-block dequantizer:
/// identical math order to [`dequant_uprog24_half_magic`] but packs 16 weights
/// into 4 vector stores instead of 16 scalar stores.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dequant_uprog24_half_magic_v4(
    plane_hi: &[u32],
    plane_lo: &[u32],
    scales: &[u32],
    sh_w: &mut Shared<[f16]>,
    row_valid: bool,
    row_off: usize,
    rq: usize,
    sc_sh: u32,
    bpr: usize,
    blk_idx: usize,
    half: usize,
    w_off_v4: usize,
) {
    let sh_w_v4 = sh_w.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    if row_valid {
        let s = unpack_ue5m3(scales[rq * bpr + blk_idx] >> sc_sh);
        let bias = -7.5f32 * s;
        let off = row_off + blk_idx * 2usize + half;
        let hi = plane_hi[off];
        let lo = plane_lo[off];
        #[unroll]
        for q in 0..4usize {
            let mut v = Vector::<f16, Const<4>>::empty();
            #[unroll]
            for j in 0..4usize {
                let i = q * 4usize + j;
                let sh = (i * 2usize) as u32;
                let qv = (((hi >> sh) & 3u32) << 2u32) | ((lo >> sh) & 3u32);
                v.insert(j, f16::cast_from(fma(f32::cast_from(qv), s, bias)));
            }
            sh_w_v4[w_off_v4 + q] = v;
        }
    } else {
        let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
        #[unroll]
        for q in 0..4usize {
            sh_w_v4[w_off_v4 + q] = z;
        }
    }
}

/// Vectorized `f32x4 -> f16x4` LDS store (64-bit) used by the HC kernels.
#[cube]
pub(crate) fn store_f16_vec4(sh: &mut Shared<[f16]>, off_v4: usize, v: Vector<f32, Const<4>>) {
    let sh_v4 = sh.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    let mut out = Vector::<f16, Const<4>>::empty();
    #[unroll]
    for c in 0..4usize {
        out.insert(c, f16::cast_from(v.extract(c)));
    }
    sh_v4[off_v4] = out;
}

/// Vectorized zero `f16x4` LDS store (64-bit) used for batch-tail padding.
#[cube]
pub(crate) fn store_zero_f16_vec4(sh: &mut Shared<[f16]>, off_v4: usize) {
    let sh_v4 = sh.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
    let z = Vector::<f16, Const<4>>::new(f16::cast_from(0.0f32));
    sh_v4[off_v4] = z;
}
