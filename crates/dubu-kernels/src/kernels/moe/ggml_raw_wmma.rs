use super::ggml_raw::{
    ggml_raw_fmt_code, moe_k4_sc_min_chunk, moe_load_iq_tables, moe_read_k4_sc_min, moe_read_u8,
    moe_read_u8_u16aligned, moe_read_u16, moe_read_u16_u16aligned, moe_read_u32_u16aligned,
    moe_read_u32_unaligned, moe_unpack_i8_byte, mxfp4_e8m0_half, mxfp4_val,
};
use super::router::launch_moe_reduce_slots_with_shared;
use super::uprog24_wmma::{moe_build_tiles16_gpu, moe_wmma_min_batch};
use super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use dubu_core::core::DType;
use half::f16;

/// Cooperative decode of one 32-element sub-block (`sub32` in `0..cols/32`) of a packed GGML
/// MoE row directly into padded `Shared<[f16]>` (`sh_w[w_off..w_off+32]`).
///
/// Supports `Q4_K`, `Q5_K`, `Q6_K`, `Q5_0`, `Q5_1`, `Q8_0`, `MXFP4`, `IQ4_NL`, and `IQ3_XXS`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn dequant_ggml_row32_f16(
    tables: &Shared<[u32]>,
    raw: &[u32],
    sh_w: &mut Shared<[f16]>,
    row_valid: bool,
    exp_row: usize,
    cols_u: usize,
    sub32: usize,
    w_off: usize,
    #[comptime] fmt: u32,
) {
    if !row_valid {
        let z = f16::new(0.0);
        #[unroll]
        for i in 0..32usize {
            sh_w[w_off + i] = z;
        }
    } else if fmt == GGML_FMT_Q4_K {
        let blocks = cols_u / 256usize;
        let sb = sub32 / 8usize;
        let j = sub32 % 8usize;
        let chunk = j / 2usize;
        let is_hi = (j & 1usize) != 0usize;
        let sb_u32 = (exp_row * blocks + sb) * 36usize;
        let hdr = raw[sb_u32];
        let d = unpack_f16_lo(hdr);
        let dmin = unpack_f16_hi(hdr);
        let sw0 = raw[sb_u32 + 1usize];
        let sw1 = raw[sb_u32 + 2usize];
        let sw2 = raw[sb_u32 + 3usize];
        let (sc0, mn0, sc1, mn1) = moe_k4_sc_min_chunk(sw0, sw1, sw2, chunk);
        let sc = select(is_hi, sc1, sc0);
        let mn = select(is_hi, mn1, mn0);
        let dsc = d * f32::cast_from(sc);
        let dmn = dmin * f32::cast_from(mn);
        let q_base = sb_u32 + 4usize + chunk * 8usize;
        #[unroll]
        for wi in 0..8usize {
            let qw = raw[q_base + wi];
            let shifted = select(is_hi, qw >> 4u32, qw);
            sh_w[w_off + wi * 4usize] =
                f16::cast_from(dsc * f32::cast_from(shifted & 0x0Fu32) - dmn);
            sh_w[w_off + wi * 4usize + 1usize] =
                f16::cast_from(dsc * f32::cast_from((shifted >> 8u32) & 0x0Fu32) - dmn);
            sh_w[w_off + wi * 4usize + 2usize] =
                f16::cast_from(dsc * f32::cast_from((shifted >> 16u32) & 0x0Fu32) - dmn);
            sh_w[w_off + wi * 4usize + 3usize] =
                f16::cast_from(dsc * f32::cast_from((shifted >> 24u32) & 0x0Fu32) - dmn);
        }
    } else if fmt == GGML_FMT_MXFP4 {
        let blocks32 = cols_u / 32usize;
        let sb_off = (exp_row * blocks32 + sub32) * 17usize;
        let d = mxfp4_e8m0_half(moe_read_u8(raw, sb_off));
        #[unroll]
        for wi in 0..4usize {
            let packed = moe_read_u32_unaligned(raw, sb_off + 1usize + wi * 4usize);
            #[unroll]
            for bi in 0..4usize {
                let b = (packed >> ((bi * 8usize) as u32)) & 0xFFu32;
                let l = wi * 4usize + bi;
                sh_w[w_off + l] = f16::cast_from(d * mxfp4_val(b & 0x0Fu32));
                sh_w[w_off + 16usize + l] = f16::cast_from(d * mxfp4_val((b >> 4u32) & 0x0Fu32));
            }
        }
    } else if fmt == GGML_FMT_Q8_0 {
        let blocks32 = cols_u / 32usize;
        let start = (exp_row * blocks32 + sub32) * 17usize;
        let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, start));
        #[unroll]
        for wi in 0..8usize {
            let w = moe_read_u32_u16aligned(raw, start + 1usize + wi * 2usize);
            sh_w[w_off + wi * 4usize] = f16::cast_from(d * moe_unpack_i8_byte(w));
            sh_w[w_off + wi * 4usize + 1usize] = f16::cast_from(d * moe_unpack_i8_byte(w >> 8u32));
            sh_w[w_off + wi * 4usize + 2usize] = f16::cast_from(d * moe_unpack_i8_byte(w >> 16u32));
            sh_w[w_off + wi * 4usize + 3usize] = f16::cast_from(d * moe_unpack_i8_byte(w >> 24u32));
        }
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
        let dsc = d * f32::cast_from(sc);
        let dmn = dmin * f32::cast_from(mn);
        let j_sh = j as u32;
        #[unroll]
        for l in 0..32usize {
            let qhb = moe_read_u8(raw, sb_off + 16usize + l);
            let hi = select(((qhb >> j_sh) & 1u32) != 0u32, 16u32, 0u32);
            let qb = moe_read_u8(raw, sb_off + 48usize + chunk * 32usize + l);
            let nib = select(is_hi, qb >> 4u32, qb & 0x0Fu32);
            sh_w[w_off + l] = f16::cast_from(dsc * f32::cast_from(nib + hi) - dmn);
        }
    } else if fmt == GGML_FMT_Q6_K {
        let blocks = cols_u / 256usize;
        let sb = sub32 / 8usize;
        let j = sub32 % 8usize;
        let half128 = j / 4usize;
        let q_in = j % 4usize;
        let half_sb = (exp_row * blocks + sb) * 105usize;
        let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, half_sb + 104usize));
        let sc0 =
            d * moe_unpack_i8_byte(moe_read_u8_u16aligned(raw, half_sb, 192usize + j * 2usize));
        let sc1 = d * moe_unpack_i8_byte(moe_read_u8_u16aligned(
            raw,
            half_sb,
            192usize + j * 2usize + 1usize,
        ));
        let ql_base = half128 * 64usize + (q_in & 1usize) * 32usize;
        let qh_base = 128usize + half128 * 32usize;
        let qh_sh = (q_in * 2usize) as u32;
        let is_hi = q_in >= 2usize;
        #[unroll]
        for l in 0..32usize {
            let ql = moe_read_u8_u16aligned(raw, half_sb, ql_base + l);
            let qh = moe_read_u8_u16aligned(raw, half_sb, qh_base + l);
            let nib = select(is_hi, ql >> 4u32, ql & 0x0Fu32);
            let q = nib | (((qh >> qh_sh) & 3u32) << 4u32);
            let ds = select(l < 16usize, sc0, sc1);
            sh_w[w_off + l] = f16::cast_from(ds * (f32::cast_from(q) - 32.0f32));
        }
    } else if fmt == GGML_FMT_Q5_1 {
        let blocks32 = cols_u / 32usize;
        let start = (exp_row * blocks32 + sub32) * 6usize;
        let hdr = raw[start];
        let d = unpack_f16_lo(hdr);
        let m = unpack_f16_hi(hdr);
        let qh = raw[start + 1usize];
        #[unroll]
        for wi in 0..4usize {
            let packed = raw[start + 2usize + wi];
            #[unroll]
            for bi in 0..4usize {
                let l = wi * 4usize + bi;
                let qb = (packed >> ((bi * 8usize) as u32)) & 0xFFu32;
                let lo = (qb & 0x0Fu32) | (((qh >> (l as u32)) & 1u32) << 4u32);
                let hi = (qb >> 4u32) | (((qh >> ((l + 16usize) as u32)) & 1u32) << 4u32);
                sh_w[w_off + l] = f16::cast_from(d * f32::cast_from(lo) + m);
                sh_w[w_off + 16usize + l] = f16::cast_from(d * f32::cast_from(hi) + m);
            }
        }
    } else if fmt == GGML_FMT_Q5_0 {
        let blocks32 = cols_u / 32usize;
        let sb_off = (exp_row * blocks32 + sub32) * 22usize;
        let d = unpack_f16_lo(moe_read_u16(raw, sb_off));
        let qh = moe_read_u32_unaligned(raw, sb_off + 2usize);
        #[unroll]
        for l in 0..16usize {
            let qb = moe_read_u8(raw, sb_off + 6usize + l);
            let lo = (qb & 0x0Fu32) | (((qh >> (l as u32)) & 1u32) << 4u32);
            let hi = (qb >> 4u32) | (((qh >> ((l + 16usize) as u32)) & 1u32) << 4u32);
            sh_w[w_off + l] = f16::cast_from(d * (f32::cast_from(lo) - 16.0f32));
            sh_w[w_off + 16usize + l] = f16::cast_from(d * (f32::cast_from(hi) - 16.0f32));
        }
    } else if fmt == GGML_FMT_IQ4_NL {
        let blocks32 = cols_u / 32usize;
        let start = (exp_row * blocks32 + sub32) * 9usize;
        let d = unpack_f16_lo(moe_read_u16_u16aligned(raw, start));
        #[unroll]
        for wi in 0..4usize {
            let packed = moe_read_u32_u16aligned(raw, start + 1usize + wi * 2usize);
            #[unroll]
            for bi in 0..4usize {
                let b = (packed >> ((bi * 8usize) as u32)) & 0xFFu32;
                let l = wi * 4usize + bi;
                sh_w[w_off + l] = f16::cast_from(
                    d * moe_unpack_i8_byte(tables[256usize + (b & 0x0Fu32) as usize]),
                );
                sh_w[w_off + 16usize + l] = f16::cast_from(
                    d * moe_unpack_i8_byte(tables[256usize + ((b >> 4u32) & 0x0Fu32) as usize]),
                );
            }
        }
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
            #[unroll]
            for j in 0..4usize {
                let shift = (8usize * j) as u32;
                let a = f32::cast_from((low >> shift) & 255u32);
                let b = f32::cast_from((high >> shift) & 255u32);
                let bits = signs >> (j as u32);
                sh_w[w_off + oi * 8usize + j] =
                    f16::cast_from(select(bits & 1u32 != 0u32, -a, a) * scale);
                sh_w[w_off + oi * 8usize + 4usize + j] =
                    f16::cast_from(select(bits & 16u32 != 0u32, -b, b) * scale);
            }
        }
    }
}

/// 16-wave/CU (`29,312 B` LDS -> 2 WGs/CU on gfx1151) `M16 x N64 x K128` Split-K2 hardware FP16
/// WMMA Stage 1 (`Gate + Up + Act`) for packed `GgmlRaw` MoE tensors.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_stage1_ggml_raw_wmma_tile16_k128_w256_kernel(
    tables: &[u32],
    gate_raw: &[u32],
    up_raw: &[u32],
    x: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    act_out: &mut [f32],
    d_ff: u32,
    h: u32,
    k_used: u32,
    alpha: f32,
    limit: f32,
    #[comptime] gate_fmt: u32,
    #[comptime] up_fmt: u32,
    #[comptime] act_kind: u32,
    #[comptime] stride: usize,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let dff_u = d_ff as usize;
    let h_u = h as usize;
    let ku = k_used as usize;
    let bpr = h_u / 32usize;
    let vec4_k = h_u / 4usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(
        gate_fmt == GGML_FMT_IQ3_XXS
            || gate_fmt == GGML_FMT_IQ4_NL
            || up_fmt == GGML_FMT_IQ3_XXS
            || up_fmt == GGML_FMT_IQ4_NL
    ) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(16usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;

    let c_g = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let c_u = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let x_row0 = if tx_v0 {
        (tile_meta[tm + 2usize + xt_in * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let x_row1 = if tx_v1 {
        (tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize) * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * stride + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * stride + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < dff_u;
    let exp_row = exp_id * dff_u + g_row;
    let w_off = wr_in * stride + w_kh * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * stride;

    if !tx_v0 {
        let z = f16::new(0.0);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = blk_base * 8usize + xk_v;
        if tx_v0 {
            let xv = x[x_row0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = x[x_row1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let sub32 = blk_base + w_kh;
        if comptime!(act_kind != 4u32) {
            dequant_ggml_row32_f16(
                &sh_tables, gate_raw, &mut sh_w, row_valid, exp_row, h_u, sub32, w_off, gate_fmt,
            );
            sync_cube();
            #[unroll]
            for k_sub in 0..4usize {
                let k_off = k_base_sub + k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_x.slice(k_off, comptime!(16usize * stride)),
                    stride as u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_w.slice(w_n_base + k_off, comptime!(64usize * stride)),
                    stride as u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_g, &c_g);
            }
            sync_cube();
        }

        dequant_ggml_row32_f16(
            &sh_tables, up_raw, &mut sh_w, row_valid, exp_row, h_u, sub32, w_off, up_fmt,
        );
        sync_cube();
        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_x.slice(k_off, comptime!(16usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_u, &c_u);
        }
        sync_cube();

        blk_base += 4usize;
    }

    let p_lo = p * 256usize;
    let p_hi = (p + 4usize) * 256usize;
    let mut g0 = 0.0f32;
    let mut g1 = 0.0f32;
    let mut g2 = 0.0f32;
    let mut g3 = 0.0f32;
    let mut g4 = 0.0f32;
    let mut g5 = 0.0f32;
    let mut g6 = 0.0f32;
    let mut g7 = 0.0f32;
    if comptime!(act_kind != 4u32) {
        cmma::store(
            sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
            &c_g,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();
        if k_grp == 0usize {
            g0 = sh_out[p_lo + lane] + sh_out[p_hi + lane];
            g1 = sh_out[p_lo + lane + 32usize] + sh_out[p_hi + lane + 32usize];
            g2 = sh_out[p_lo + lane + 64usize] + sh_out[p_hi + lane + 64usize];
            g3 = sh_out[p_lo + lane + 96usize] + sh_out[p_hi + lane + 96usize];
            g4 = sh_out[p_lo + lane + 128usize] + sh_out[p_hi + lane + 128usize];
            g5 = sh_out[p_lo + lane + 160usize] + sh_out[p_hi + lane + 160usize];
            g6 = sh_out[p_lo + lane + 192usize] + sh_out[p_hi + lane + 192usize];
            g7 = sh_out[p_lo + lane + 224usize] + sh_out[p_hi + lane + 224usize];
        }
        sync_cube();
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_u,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if k_grp == 0usize {
        let out_row_base = r_base + wn * 16usize;
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let lm = idx / 16usize;
            let gr = out_row_base + (idx % 16usize);
            if lm < cnt && gr < dff_u {
                let g_val = if e == 0usize {
                    g0
                } else if e == 1usize {
                    g1
                } else if e == 2usize {
                    g2
                } else if e == 3usize {
                    g3
                } else if e == 4usize {
                    g4
                } else if e == 5usize {
                    g5
                } else if e == 6usize {
                    g6
                } else {
                    g7
                };
                let u_val = sh_out[p_lo + idx] + sh_out[p_hi + idx];
                let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                    + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                act_out[sl * dff_u + gr] = moe_act_val(g_val, u_val, alpha, limit, act_kind);
            }
        }
    }
}

/// 16-wave/CU (`29,312 B` LDS -> 2 WGs/CU on gfx1151) `M16 x N64 x K128` Split-K2 hardware FP16
/// WMMA Stage 2 (`Down`) for packed `GgmlRaw` MoE tensors.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
pub(super) fn moe_down_ggml_raw_wmma_tile16_k128_w256_kernel(
    tables: &[u32],
    down_raw: &[u32],
    act: &[Vector<f32, Const<4>>],
    tile_meta: &[u32],
    tile_count: &[u32],
    slot_out: &mut [f32],
    h: u32,
    d_ff: u32,
    k_used: u32,
    #[comptime] down_fmt: u32,
    #[comptime] stride: usize,
) {
    let tile = CUBE_POS_Y as usize;
    if tile >= (tile_count[0] as usize) {
        terminate!();
    }
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let k_grp = p / 4usize;
    let wn = p % 4usize;
    let r_base = (CUBE_POS_X as usize) * 64usize;

    let h_u = h as usize;
    let dff_u = d_ff as usize;
    let ku = k_used as usize;
    let bpr = dff_u / 32usize;
    let vec4_k = dff_u / 4usize;

    let mut sh_tables = Shared::<[u32]>::new_slice(272usize);
    if comptime!(down_fmt == GGML_FMT_IQ3_XXS || down_fmt == GGML_FMT_IQ4_NL) {
        moe_load_iq_tables(tables, &mut sh_tables);
    }

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(16usize * stride));
    let mut sh_w = Shared::<[f16]>::new_slice(comptime!(64usize * stride));
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 256usize);

    let tm = tile * 34usize;
    let exp_id = tile_meta[tm] as usize;
    let cnt = tile_meta[tm + 1usize] as usize;

    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::A,
            16usize,
            16usize,
            16usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<f16>::uninitialized(
            MatrixIdent::B,
            16usize,
            16usize,
            16usize,
            MatrixLayout::ColMajor,
        )
    };

    let xt_in = tid / 32usize;
    let xk_v = tid % 32usize;
    let tx_v0 = xt_in < cnt;
    let sl_0 = if tx_v0 {
        let tk = tile_meta[tm + 2usize + xt_in * 2usize] as usize;
        let sl = tile_meta[tm + 3usize + xt_in * 2usize] as usize;
        (tk * ku + sl) * vec4_k
    } else {
        0usize
    };
    let tx_v1 = (xt_in + 8usize) < cnt;
    let sl_1 = if tx_v1 {
        let tk = tile_meta[tm + 2usize + (xt_in + 8usize) * 2usize] as usize;
        let sl = tile_meta[tm + 3usize + (xt_in + 8usize) * 2usize] as usize;
        (tk * ku + sl) * vec4_k
    } else {
        0usize
    };
    let sh_x0 = xt_in * stride + xk_v * 4usize;
    let sh_x1 = (xt_in + 8usize) * stride + xk_v * 4usize;

    let wr_in = tid / 4usize;
    let w_kh = tid % 4usize;
    let g_row = r_base + wr_in;
    let row_valid = g_row < h_u;
    let exp_row = exp_id * h_u + g_row;
    let w_off = wr_in * stride + w_kh * 32usize;
    let k_base_sub = k_grp * 64usize;
    let w_n_base = (wn * 16usize) * stride;

    if !tx_v0 {
        let z = f16::new(0.0);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x0 + c] = z;
        }
    }
    if !tx_v1 {
        let z = f16::new(0.0);
        #[unroll]
        for c in 0..4usize {
            sh_x[sh_x1 + c] = z;
        }
    }

    let mut blk_base = 0usize;
    while blk_base < bpr {
        let x_v_base = blk_base * 8usize + xk_v;
        if tx_v0 {
            let xv = act[sl_0 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x0 + c] = f16::cast_from(xv.extract(c));
            }
        }
        if tx_v1 {
            let xv = act[sl_1 + x_v_base];
            #[unroll]
            for c in 0..4usize {
                sh_x[sh_x1 + c] = f16::cast_from(xv.extract(c));
            }
        }

        let sub32 = blk_base + w_kh;
        dequant_ggml_row32_f16(
            &sh_tables, down_raw, &mut sh_w, row_valid, exp_row, dff_u, sub32, w_off, down_fmt,
        );
        sync_cube();

        #[unroll]
        for k_sub in 0..4usize {
            let k_off = k_base_sub + k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_x.slice(k_off, comptime!(16usize * stride)),
                stride as u32,
            );
            cmma::load(
                &mut b_mat,
                sh_w.slice(w_n_base + k_off, comptime!(64usize * stride)),
                stride as u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        }
        sync_cube();

        blk_base += 4usize;
    }

    cmma::store(
        sh_out.slice_mut(p * 256usize, (p + 1usize) * 256usize),
        &c_mat,
        16u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    if k_grp == 0usize {
        let p_lo = p * 256usize;
        let p_hi = (p + 4usize) * 256usize;
        let out_row_base = r_base + wn * 16usize;
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let lm = idx / 16usize;
            let gr = out_row_base + (idx % 16usize);
            if lm < cnt && gr < h_u {
                let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
                    + (tile_meta[tm + 3usize + lm * 2usize] as usize);
                slot_out[sl * h_u + gr] = sh_out[p_lo + idx] + sh_out[p_hi + idx];
            }
        }
    }
}

/// Returns `true` when grouped tile-16 hardware FP16 WMMA MoE prefill can run for `GgmlRaw` tensors.
#[inline]
pub fn moe_ggml_raw_wmma_tile16_eligible(
    dev: &Device,
    batch: usize,
    h: usize,
    d_ff: usize,
    gate_dt: DType,
    up_dt: DType,
    down_dt: DType,
) -> bool {
    let forced = crate::kernels::tunables::ggml_raw_wmma_override();
    if forced == Some(false) {
        return false;
    }
    let min_b = if forced == Some(true) {
        2
    } else {
        moe_wmma_min_batch()
    };
    batch >= min_b
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.plane_size_min >= 32
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(128)
        && h.is_multiple_of(gate_dt.block_size())
        && h.is_multiple_of(up_dt.block_size())
        && d_ff.is_multiple_of(down_dt.block_size())
}

/// Run compacted tile-16 hardware FP16 WMMA grouped MoE forward (`Gate+Up+Act -> Down -> weighted sum`)
/// on packed `GgmlRaw` tensors. Returns `false` if unsupported on this device/shape.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_ggml_raw_grouped_wmma(
    dev: &Device,
    gate_raw: &GpuBuffer,
    gate_dtype: DType,
    up_raw: &GpuBuffer,
    up_dtype: DType,
    down_raw: &GpuBuffer,
    down_dtype: DType,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    n_experts: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) -> bool {
    if batch == 0 || k_used == 0 {
        return true;
    }
    if !moe_ggml_raw_wmma_tile16_eligible(dev, batch, h, d_ff, gate_dtype, up_dtype, down_dtype)
        || n_experts > MAX_EXPERTS_GPU
        || !x.len.is_multiple_of(4)
        || !act_scratch.len.is_multiple_of(4)
        || act_scratch.len < batch * k_used * d_ff
    {
        return false;
    }
    let gate_fmt = ggml_raw_fmt_code(gate_dtype);
    let up_fmt = ggml_raw_fmt_code(up_dtype);
    let down_fmt = ggml_raw_fmt_code(down_dtype);

    let n_slots = batch * k_used;
    let max_tiles = (n_slots / 16 + n_experts.max(1)).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc)
        }
    };
    moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);

    let needed_slots = n_slots * h;
    let owned_slot_out;
    let slot_out = match slot_scratch {
        Some(s) if s.len >= needed_slots => s,
        _ => {
            owned_slot_out = dev.empty_f32(needed_slots);
            &owned_slot_out
        }
    };

    unsafe {
        moe_stage1_ggml_raw_wmma_tile16_k128_w256_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            dev.iq_tables().as_arg(),
            gate_raw.as_arg(),
            up_raw.as_arg(),
            x.as_vec4_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            act_scratch.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            alpha,
            limit,
            gate_fmt,
            up_fmt,
            act_kind,
            dev.wmma_f16_stride(128),
        );
        moe_down_ggml_raw_wmma_tile16_k128_w256_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            dev.iq_tables().as_arg(),
            down_raw.as_arg(),
            act_scratch.as_vec4_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            slot_out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            down_fmt,
            dev.wmma_f16_stride(128),
        );
    }
    dev.record_launch();
    dev.record_launch();
    launch_moe_reduce_slots_with_shared(dev, slot_out, top_w, out, out, batch, h, k_used, false);
    true
}
