use super::step::*;

use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

use super::*;

/// Stage 1 of Chunked WY-Transform (`C = 32, d_k = 128`) Gated DeltaNet prefill:
/// computes per-chunk cumulative log-decay `g_cum`, solves `(I + A) W = beta * exp(g_cum) * K`
/// and `(I + A) U = beta * V`, and optionally precomputes causal `M_qk` via Wave32 `16x16x16` WMMA.
/// Grid: `(batch.div_ceil(32), n_v_heads, 1)`, `CubeDim: 128` (4 Wave32s).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn deltanet_wy_chunk_prep_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta_in: &[f32],
    g_or_dt: &[f32],
    ssm_a: &[f32],
    wy_w: &mut [f32],
    wy_u: &mut [f32],
    wy_gcum: &mut [f32],
    wy_m: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
    ba_off: u32,
    ba_str: u32,
    #[comptime] fused_gates: bool,
    #[comptime] write_m_wmma: bool,
) {
    let c = CUBE_POS_X as usize;
    let vh = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let kh = vh % nkh;
    let dv = d_v as usize;
    let t_base = c * 32usize;
    let batch_u = batch as usize;
    let len = (batch_u - t_base).min(32usize);

    let mut sh_a = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_beta = Shared::<[f32]>::new_slice(32usize);
    let mut sh_gcum = Shared::<[f32]>::new_slice(32usize);

    if tid < 32usize {
        if tid < len {
            let t = t_base + tid;
            if fused_gates {
                let row = t * (ba_str as usize) + (ba_off as usize);
                let b_raw = beta_in[row + vh];
                sh_beta[tid] = 1.0f32 / (1.0f32 + f32::exp(-b_raw));
                let a_in = beta_in[row + nvh + vh] + g_or_dt[vh];
                let sp = f32::max(a_in, 0.0f32) + f32::ln(1.0f32 + f32::exp(-f32::abs(a_in)));
                sh_gcum[tid] = sp * ssm_a[vh];
            } else {
                sh_beta[tid] = beta_in[t * nvh + vh];
                sh_gcum[tid] = g_or_dt[t * nvh + vh];
            }
        } else {
            sh_beta[tid] = 0.0f32;
            sh_gcum[tid] = 0.0f32;
        }
    }
    sync_cube();

    if tid == 0usize {
        let mut acc_g = 0.0f32;
        for r in 0..len {
            acc_g += sh_gcum[r];
            sh_gcum[r] = acc_g;
            wy_gcum[(t_base + r) * nvh + vh] = acc_g;
        }
    }
    sync_cube();

    if write_m_wmma {
        // Drop sh_k[4096] (16 KiB) in the WMMA path: total LDS drops 41.25 -> 25.25 KiB (2 WGs/CU).
        let mut sh_k_f16 = Shared::<[f16]>::new_slice(4352usize);
        let mut sh_q_f16 = Shared::<[f16]>::new_slice(4352usize);
        let mut sh_tmp = Shared::<[f32]>::new_slice(1024usize);
        for r in 0..len {
            sh_k_f16[r * 136usize + tid] =
                f16::cast_from(k[((t_base + r) * nkh + kh) * 128usize + tid]);
            sh_q_f16[r * 136usize + tid] =
                f16::cast_from(q[((t_base + r) * nkh + kh) * 128usize + tid]);
        }
        for r in len..32usize {
            sh_k_f16[r * 136usize + tid] = f16::new(0.0);
            sh_q_f16[r * 136usize + tid] = f16::new(0.0);
        }
        sync_cube();
        let qm = p / 2usize;
        let qn = p % 2usize;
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
        let c_kk = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let c_qk = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        #[unroll]
        for k_sub in 0..8usize {
            let k_off = k_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_k_f16.slice((qm * 16usize) * 136usize + k_off, 4352usize),
                136u32,
            );
            cmma::load(
                &mut b_mat,
                sh_k_f16.slice((qn * 16usize) * 136usize + k_off, 4352usize),
                136u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_kk, &c_kk);
            cmma::load(
                &mut a_mat,
                sh_q_f16.slice((qm * 16usize) * 136usize + k_off, 4352usize),
                136u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_qk, &c_qk);
        }

        let tmp_base = p * 256usize;
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_kk,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let r = qm * 16usize + (idx / 16usize);
            let j = qn * 16usize + (idx % 16usize);
            let dot = sh_tmp[tmp_base + idx];
            let a_val = if j < r && r < len {
                sh_beta[r] * f32::exp(sh_gcum[r] - sh_gcum[j]) * dot
            } else {
                select(r == j, 1.0f32, 0.0f32)
            };
            sh_a[r * 32usize + j] = a_val;
        }
        sync_plane();

        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_qk,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let m_base = (c * nvh + vh) * 1024usize;
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let r = qm * 16usize + (idx / 16usize);
            let j = qn * 16usize + (idx % 16usize);
            let qk = sh_tmp[tmp_base + idx];
            let m_val = if j <= r && r < len && j < len {
                qk * q_scale * f32::exp(sh_gcum[r] - sh_gcum[j])
            } else {
                0.0f32
            };
            wy_m[m_base + r * 32usize + j] = m_val;
        }
        sync_cube();

        // Recursive 2x2 block-triangular inversion of (I + A) in sh_a: 5 cube barriers vs 62.
        // Step 1: 4 independent 8x8 diagonal blocks (1 wave each, sync_plane only).
        let b0 = p * 8usize;
        for rr in 1..8usize {
            let r = b0 + rr;
            let mut sum = 0.0f32;
            if lane < rr {
                let cc = b0 + lane;
                sum = -sh_a[r * 32usize + cc];
                for m in (lane + 1usize)..rr {
                    sum -= sh_a[r * 32usize + b0 + m] * sh_a[(b0 + m) * 32usize + cc];
                }
            }
            sync_plane();
            if lane < rr {
                sh_a[r * 32usize + b0 + lane] = sum;
            }
            sync_plane();
        }
        sync_cube();

        // Step 2: 2 independent 16x16 subdiagonal 8x8 blocks: X_10 = -D_1 * (A_10 * D_0).
        // Each pair of waves handles one 16x16 block (Z in sh_tmp[0..128]).
        let blk16 = p / 2usize;
        let half8 = p % 2usize;
        let base16 = blk16 * 16usize;
        let row_sub = half8 * 4usize + (lane / 8usize);
        let col_sub = lane % 8usize;
        let mut z8 = 0.0f32;
        for m in col_sub..8usize {
            z8 += sh_a[(base16 + 8usize + row_sub) * 32usize + (base16 + m)]
                * sh_a[(base16 + m) * 32usize + (base16 + col_sub)];
        }
        sh_tmp[blk16 * 64usize + row_sub * 8usize + col_sub] = z8;
        sync_cube();

        let mut x8 = 0.0f32;
        for m in 0..(row_sub + 1usize) {
            x8 -= sh_a[(base16 + 8usize + row_sub) * 32usize + (base16 + 8usize + m)]
                * sh_tmp[blk16 * 64usize + m * 8usize + col_sub];
        }
        sh_a[(base16 + 8usize + row_sub) * 32usize + (base16 + col_sub)] = x8;
        sync_cube();

        // Step 3: 32x32 subdiagonal 16x16 block: Y_10 = -T_1 * (A_10 * T_0).
        // Z in sh_tmp[0..256]; 128 threads compute 2 elements each.
        let r16_a = p * 2usize + (lane / 16usize);
        let c16 = lane % 16usize;
        let r16_b = p * 2usize + 8usize + (lane / 16usize);
        let mut z16_a = 0.0f32;
        let mut z16_b = 0.0f32;
        for m in c16..16usize {
            let t0 = sh_a[m * 32usize + c16];
            z16_a += sh_a[(16usize + r16_a) * 32usize + m] * t0;
            z16_b += sh_a[(16usize + r16_b) * 32usize + m] * t0;
        }
        sh_tmp[r16_a * 16usize + c16] = z16_a;
        sh_tmp[r16_b * 16usize + c16] = z16_b;
        sync_cube();

        let mut y16_a = 0.0f32;
        for m in 0..(r16_a + 1usize) {
            y16_a -= sh_a[(16usize + r16_a) * 32usize + (16usize + m)] * sh_tmp[m * 16usize + c16];
        }
        let mut y16_b = 0.0f32;
        for m in 0..(r16_b + 1usize) {
            y16_b -= sh_a[(16usize + r16_b) * 32usize + (16usize + m)] * sh_tmp[m * 16usize + c16];
        }
        sh_a[(16usize + r16_a) * 32usize + c16] = y16_a;
        sh_a[(16usize + r16_b) * 32usize + c16] = y16_b;
        sync_cube();

        // Reuse sh_tmp[1024] as a [32, 32] f32 tile for W = T @ (beta*exp(g)*K) and U = T @ (beta*V).
        let t_col = tid % 32usize;
        let t_grp = tid / 32usize;
        for k_tile in 0..4usize {
            let kc = k_tile * 32usize + t_col;
            let mut r = t_grp;
            while r < len {
                sh_tmp[r * 32usize + t_col] = k[((t_base + r) * nkh + kh) * 128usize + kc]
                    * sh_beta[r]
                    * f32::exp(sh_gcum[r]);
                r += 4usize;
            }
            sync_cube();
            let mut rw = t_grp;
            while rw < len {
                let mut acc = sh_tmp[rw * 32usize + t_col];
                for m in 0..rw {
                    acc += sh_a[rw * 32usize + m] * sh_tmp[m * 32usize + t_col];
                }
                wy_w[((t_base + rw) * nvh + vh) * 128usize + kc] = acc;
                rw += 4usize;
            }
            sync_cube();
        }
        let mut v_base = 0usize;
        while v_base < dv {
            let vc = v_base + t_col;
            if vc < dv {
                let mut r = t_grp;
                while r < len {
                    sh_tmp[r * 32usize + t_col] =
                        sh_beta[r] * v[((t_base + r) * nvh + vh) * dv + vc];
                    r += 4usize;
                }
            }
            sync_cube();
            if vc < dv {
                let mut rw = t_grp;
                while rw < len {
                    let mut acc = sh_tmp[rw * 32usize + t_col];
                    for m in 0..rw {
                        acc += sh_a[rw * 32usize + m] * sh_tmp[m * 32usize + t_col];
                    }
                    wy_u[((t_base + rw) * nvh + vh) * dv + vc] = acc;
                    rw += 4usize;
                }
            }
            sync_cube();
            v_base += 32usize;
        }
    } else {
        let mut sh_k = Shared::<[f32]>::new_slice(4096usize);
        for r in 0..len {
            let kv = k[((t_base + r) * nkh + kh) * 128usize + tid];
            sh_k[r * 128usize + tid] = kv;
        }
        sync_cube();

        // Scalar f32 strictly lower-triangular A[r, j] = beta[r] * exp(g_cum[r] - g_cum[j]) * <k_r, k_j>
        let mut idx = tid;
        while idx < 1024usize {
            let r = idx / 32usize;
            let j = idx % 32usize;
            let mut val = select(r == j && r < len, 1.0f32, 0.0f32);
            if j < r && r < len {
                let mut dot = 0.0f32;
                for d in 0..128usize {
                    dot += sh_k[r * 128usize + d] * sh_k[j * 128usize + d];
                }
                val = sh_beta[r] * f32::exp(sh_gcum[r] - sh_gcum[j]) * dot;
            }
            sh_a[idx] = val;
            idx += 128usize;
        }
        sync_cube();

        // Invert (I + A) in-place in `sh_a` row-by-row using threads `0..32` with uniform cube barriers.
        for r in 1..len {
            let mut sum = 0.0f32;
            if tid < r {
                sum = -sh_a[r * 32usize + tid];
                for m in (tid + 1usize)..r {
                    sum -= sh_a[r * 32usize + m] * sh_a[m * 32usize + tid];
                }
            }
            sync_cube();
            if tid < r {
                sh_a[r * 32usize + tid] = sum;
            }
            sync_cube();
        }

        // Compute W = T @ (beta * exp(g_cum) * K), one thread per d_k column `tid in 0..128`.
        for r in 0..len {
            sh_k[r * 128usize + tid] = sh_k[r * 128usize + tid] * sh_beta[r] * f32::exp(sh_gcum[r]);
        }
        for r in 0..len {
            let mut acc = sh_k[r * 128usize + tid];
            for m in 0..r {
                acc += sh_a[r * 32usize + m] * sh_k[m * 128usize + tid];
            }
            wy_w[((t_base + r) * nvh + vh) * 128usize + tid] = acc;
        }

        // Compute U = T @ (beta * V), tiling d_v by 128 columns cleanly.
        let mut col_base = 0usize;
        while col_base < dv {
            let vc = col_base + tid;
            if vc < dv {
                for r in 0..len {
                    sh_k[r * 128usize + tid] = sh_beta[r] * v[((t_base + r) * nvh + vh) * dv + vc];
                }
                for r in 0..len {
                    let mut acc = sh_k[r * 128usize + tid];
                    for m in 0..r {
                        acc += sh_a[r * 32usize + m] * sh_k[m * 128usize + tid];
                    }
                    wy_u[((t_base + r) * nvh + vh) * dv + vc] = acc;
                }
            }
            col_base += 128usize;
        }
    }
}

/// Stage 2 WMMA (`16x16x16` `f16 -> f32`) of Chunked WY-Transform (`C = 32, d_k = 128, d_v % 32 == 0`).
/// Grid: `(n_v_heads, d_v / 32, 1)`, `CubeDim: 128` (4 Wave32s, `29.1 KiB` LDS -> 2 WGs/CU).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn deltanet_wy_chunk_recurrence_wmma_kernel(
    q: &[f32],
    k: &[f32],
    wy_w: &[f32],
    wy_u: &[f32],
    wy_gcum: &[f32],
    wy_m: &[f32],
    ssm_state: &mut [f32],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
) {
    let vh = CUBE_POS_X as usize;
    let tv = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let p = tid / 32usize;
    let lane = tid % 32usize;
    let qm = p / 2usize;
    let qn = p % 2usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let kh = vh % nkh;
    let dv = d_v as usize;
    let batch_u = batch as usize;
    let n_chunks = batch_u.div_ceil(32usize);
    let v_tile_base = tv * 32usize;

    let mut sh_s = Shared::<[f32]>::new_slice(4096usize);
    let mut sh_u = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_tmp = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_a = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_b = Shared::<[f16]>::new_slice(1280usize);
    let mut sh_gcum = Shared::<[f32]>::new_slice(32usize);

    // Load initial ssm_state [nvh, dv, 128] -> sh_s [128, 32] (transposed once on entry).
    let s_k = lane * 4usize;
    #[unroll]
    for lc_off in 0..8usize {
        let lc = p * 8usize + lc_off;
        let sb = (vh * dv + v_tile_base + lc) * 128usize + s_k;
        sh_s[s_k * 32usize + lc] = ssm_state[sb];
        sh_s[(s_k + 1usize) * 32usize + lc] = ssm_state[sb + 1usize];
        sh_s[(s_k + 2usize) * 32usize + lc] = ssm_state[sb + 2usize];
        sh_s[(s_k + 3usize) * 32usize + lc] = ssm_state[sb + 3usize];
    }
    sync_cube();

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
    let r4_row = tid / 32usize;
    let lk = lane;
    let lc = lane;

    for c in 0..n_chunks {
        let t_base = c * 32usize;
        let len = (batch_u - t_base).min(32usize);

        if tid < 32usize {
            sh_gcum[tid] = if tid < len {
                wy_gcum[(t_base + tid) * nvh + vh]
            } else {
                0.0f32
            };
        }
        #[unroll]
        for pass in 0..8usize {
            let r = pass * 4usize + r4_row;
            sh_u[r * 32usize + lc] = if r < len {
                wy_u[((t_base + r) * nvh + vh) * dv + v_tile_base + lc]
            } else {
                0.0f32
            };
        }
        sync_cube();

        // 1. U_new = U_c - W_c @ S (4 BK=32 K-slices)
        let c_ws = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        #[unroll]
        for ks in 0..4usize {
            let k0 = ks * 32usize;
            #[unroll]
            for pass in 0..8usize {
                let r = pass * 4usize + r4_row;
                sh_a[r * 40usize + lk] = if r < len {
                    f16::cast_from(wy_w[((t_base + r) * nvh + vh) * 128usize + k0 + lk])
                } else {
                    f16::new(0.0)
                };
                sh_b[lc * 40usize + r] = f16::cast_from(sh_s[(k0 + r) * 32usize + lc]);
            }
            sync_cube();
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_a.slice((qm * 16usize) * 40usize + k_off, 1280usize),
                    40u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_b.slice((qn * 16usize) * 40usize + k_off, 1280usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_ws, &c_ws);
            }
            sync_cube();
        }
        let tmp_base = p * 256usize;
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_ws,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let ur = qm * 16usize + (idx / 16usize);
            let uc = qn * 16usize + (idx % 16usize);
            sh_u[ur * 32usize + uc] -= sh_tmp[tmp_base + idx];
        }
        sync_cube();

        // 2. O_c = diag(exp(g_cum) * q_scale) * (Q_c @ S) + wy_m @ U_new.
        // Factor exp(g_cum) * q_scale AFTER the f16 WMMA matmul to avoid FP16 subnormal underflow.
        let c_qs = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        #[unroll]
        for ks in 0..4usize {
            let k0 = ks * 32usize;
            #[unroll]
            for pass in 0..8usize {
                let r = pass * 4usize + r4_row;
                sh_a[r * 40usize + lk] = if r < len {
                    f16::cast_from(q[((t_base + r) * nkh + kh) * 128usize + k0 + lk])
                } else {
                    f16::new(0.0)
                };
                sh_b[lc * 40usize + r] = f16::cast_from(sh_s[(k0 + r) * 32usize + lc]);
            }
            sync_cube();
            #[unroll]
            for k_sub in 0..2usize {
                let k_off = k_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_a.slice((qm * 16usize) * 40usize + k_off, 1280usize),
                    40u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_b.slice((qn * 16usize) * 40usize + k_off, 1280usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_qs, &c_qs);
            }
            sync_cube();
        }
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_qs,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        let mut qs_reg = Array::<f32>::new(8usize);
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let orow = qm * 16usize + (idx / 16usize);
            let scale_r = if orow < len {
                f32::exp(sh_gcum[orow]) * q_scale
            } else {
                0.0f32
            };
            qs_reg[e] = sh_tmp[tmp_base + idx] * scale_r;
        }
        sync_plane();

        // Intra-chunk M_qk @ U_new (leaves U_new^T in sh_b for step 3!)
        let c_o = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let m_base = (c * nvh + vh) * 1024usize;
        #[unroll]
        for pass in 0..8usize {
            let r = pass * 4usize + r4_row;
            sh_a[r * 40usize + lk] = f16::cast_from(wy_m[m_base + r * 32usize + lk]);
            sh_b[lc * 40usize + r] = if r < len {
                f16::cast_from(sh_u[r * 32usize + lc])
            } else {
                f16::new(0.0)
            };
        }
        sync_cube();
        #[unroll]
        for j_sub in 0..2usize {
            let j_off = j_sub * 16usize;
            cmma::load(
                &mut a_mat,
                sh_a.slice((qm * 16usize) * 40usize + j_off, 1280usize),
                40u32,
            );
            cmma::load(
                &mut b_mat,
                sh_b.slice((qn * 16usize) * 40usize + j_off, 1280usize),
                40u32,
            );
            cmma::execute(&a_mat, &b_mat, &c_o, &c_o);
        }
        cmma::store(
            sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
            &c_o,
            16u32,
            MatrixLayout::RowMajor,
        );
        sync_plane();
        #[unroll]
        for e in 0..8usize {
            let idx = lane + e * 32usize;
            let orow = qm * 16usize + (idx / 16usize);
            let ocol = qn * 16usize + (idx % 16usize);
            if orow < len {
                out[((t_base + orow) * nvh + vh) * dv + v_tile_base + ocol] =
                    qs_reg[e] + sh_tmp[tmp_base + idx];
            }
        }
        sync_cube();

        // 3. S = S * exp(g_end) + K_scaled^T @ U_new (sh_b still holds U_new^T!)
        let g_end = sh_gcum[len - 1usize];
        let ge = f32::exp(g_end);
        let mut idx_s = tid;
        while idx_s < 4096usize {
            sh_s[idx_s] *= ge;
            idx_s += 128usize;
        }
        sync_cube();

        #[unroll]
        for ks in 0..4usize {
            let k0 = ks * 32usize;
            #[unroll]
            for pass in 0..8usize {
                let j = pass * 4usize + r4_row;
                sh_a[lk * 40usize + j] = if j < len {
                    let decay = f32::exp(g_end - sh_gcum[j]);
                    f16::cast_from(k[((t_base + j) * nkh + kh) * 128usize + k0 + lk] * decay)
                } else {
                    f16::new(0.0)
                };
            }
            sync_cube();
            let c_upd = cmma::Matrix::<f32>::from_value(
                MatrixIdent::Accumulator,
                16usize,
                16usize,
                16usize,
                MatrixLayout::Undefined,
                0.0f32,
            );
            #[unroll]
            for j_sub in 0..2usize {
                let j_off = j_sub * 16usize;
                cmma::load(
                    &mut a_mat,
                    sh_a.slice((qm * 16usize) * 40usize + j_off, 1280usize),
                    40u32,
                );
                cmma::load(
                    &mut b_mat,
                    sh_b.slice((qn * 16usize) * 40usize + j_off, 1280usize),
                    40u32,
                );
                cmma::execute(&a_mat, &b_mat, &c_upd, &c_upd);
            }
            cmma::store(
                sh_tmp.slice_mut(tmp_base, tmp_base + 256usize),
                &c_upd,
                16u32,
                MatrixLayout::RowMajor,
            );
            sync_plane();
            #[unroll]
            for e in 0..8usize {
                let idx = lane + e * 32usize;
                let sk = k0 + qm * 16usize + (idx / 16usize);
                let sc = qn * 16usize + (idx % 16usize);
                sh_s[sk * 32usize + sc] += sh_tmp[tmp_base + idx];
            }
            sync_cube();
        }
    }

    // Write sh_s [128, 32] back to ssm_state [nvh, dv, 128].
    #[unroll]
    for lc_off in 0..8usize {
        let lc_w = p * 8usize + lc_off;
        let sb = (vh * dv + v_tile_base + lc_w) * 128usize + s_k;
        ssm_state[sb] = sh_s[s_k * 32usize + lc_w];
        ssm_state[sb + 1usize] = sh_s[(s_k + 1usize) * 32usize + lc_w];
        ssm_state[sb + 2usize] = sh_s[(s_k + 2usize) * 32usize + lc_w];
        ssm_state[sb + 3usize] = sh_s[(s_k + 3usize) * 32usize + lc_w];
    }
}

/// Stage 2 of Chunked WY-Transform (`C = 32, d_k = 128`) Gated DeltaNet prefill:
/// recurses chunk-by-chunk with register-resident `S`, computing `U_new = U_c - W_c @ S`,
/// inter+intra-chunk outputs `O_c`, and rank-32 state update `S = S * exp(g_end) + K_scaled^T @ U_new`.
/// Grid: `(n_v_heads, d_v / 8, 1)`, `CubeDim::new_2d(32, 4)` (4 Wave32s, 2 columns/wave).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn deltanet_wy_chunk_recurrence_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    wy_w: &[Vector<f32, Const<4>>],
    wy_u: &[f32],
    wy_gcum: &[f32],
    ssm_state: &mut [Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
) {
    let vh = CUBE_POS_X as usize;
    let tv = CUBE_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let wave = UNIT_POS_Y as usize;
    let tid = wave * 32usize + lane;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let kh = vh % nkh;
    let dv = d_v as usize;
    let batch_u = batch as usize;
    let n_chunks = batch_u.div_ceil(32usize);

    let v_tile_base = tv * 8usize;
    let j0 = v_tile_base + wave * 2usize;
    let j1 = j0 + 1usize;

    let p0 = (vh * dv + j0) * 32usize + lane;
    let p1 = (vh * dv + j1) * 32usize + lane;
    let mut s_a = ssm_state[p0];
    let mut s_b = ssm_state[p1];

    let mut sh_mat = Shared::<[Vector<f32, Const<4>>]>::new_slice(1024usize);
    let mut sh_m = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_u = Shared::<[f32]>::new_slice(256usize);
    let mut sh_o = Shared::<[f32]>::new_slice(256usize);
    let mut sh_gcum = Shared::<[f32]>::new_slice(32usize);

    for c in 0..n_chunks {
        let t_base = c * 32usize;
        let len = (batch_u - t_base).min(32usize);

        if tid < len {
            sh_gcum[tid] = wy_gcum[(t_base + tid) * nvh + vh];
        }
        let total_u = len * 8usize;
        let mut idx = tid;
        while idx < total_u {
            let r = idx / 8usize;
            let lc = idx % 8usize;
            sh_u[idx] = wy_u[((t_base + r) * nvh + vh) * dv + v_tile_base + lc];
            idx += 128usize;
        }
        let mut r_base = 0usize;
        while r_base < len {
            let r = r_base + wave;
            if r < len {
                sh_mat[r * 32usize + lane] = wy_w[((t_base + r) * nvh + vh) * 32usize + lane];
            }
            r_base += 4usize;
        }
        sync_cube();

        // U_new = U_c - W_c @ S
        for r in 0..len {
            let wv = sh_mat[r * 32usize + lane];
            let d_a = plane_sum(dn_vec4_dot(wv, s_a));
            let d_b = plane_sum(dn_vec4_dot(wv, s_b));
            if lane == 0usize {
                sh_u[r * 8usize + wave * 2usize] -= d_a;
                sh_u[r * 8usize + wave * 2usize + 1usize] -= d_b;
            }
        }
        sync_cube();

        // Load Q_c into sh_mat
        let mut rq_base = 0usize;
        while rq_base < len {
            let r = rq_base + wave;
            if r < len {
                sh_mat[r * 32usize + lane] = q[((t_base + r) * nkh + kh) * 32usize + lane];
            }
            rq_base += 4usize;
        }
        sync_cube();

        // State output: (q_r * exp(g_cum[r]) * q_scale) @ S
        for r in 0..len {
            let qv = sh_mat[r * 32usize + lane];
            let coeff = f32::exp(sh_gcum[r]) * q_scale;
            let y_a = plane_sum(dn_vec4_dot(qv, s_a)) * coeff;
            let y_b = plane_sum(dn_vec4_dot(qv, s_b)) * coeff;
            if lane == 0usize {
                sh_o[r * 8usize + wave * 2usize] = y_a;
                sh_o[r * 8usize + wave * 2usize + 1usize] = y_b;
            }
        }

        // Intra-chunk strictly/lower-triangular M[r, j] = exp(g_cum[r] - g_cum[j]) * q_scale * <q_r, k_j>
        let mut j = wave;
        while j < len {
            let kv = k[((t_base + j) * nkh + kh) * 32usize + lane];
            let g_j = sh_gcum[j];
            for r in j..len {
                let qv = sh_mat[r * 32usize + lane];
                let qk = plane_sum(dn_vec4_dot(qv, kv));
                if lane == 0usize {
                    sh_m[r * 32usize + j] = qk * q_scale * f32::exp(sh_gcum[r] - g_j);
                }
            }
            j += 4usize;
        }
        sync_cube();

        // Combine state + intra-chunk outputs into `out` and load K_scaled into `sh_mat`.
        let mut o_idx = tid;
        while o_idx < total_u {
            let r = o_idx / 8usize;
            let lc = o_idx % 8usize;
            let mut acc = sh_o[o_idx];
            for jj in 0..(r + 1usize) {
                acc += sh_m[r * 32usize + jj] * sh_u[jj * 8usize + lc];
            }
            out[((t_base + r) * nvh + vh) * dv + v_tile_base + lc] = acc;
            o_idx += 128usize;
        }

        let g_end = sh_gcum[len - 1usize];
        let mut rk_base = 0usize;
        while rk_base < len {
            let r = rk_base + wave;
            if r < len {
                let decay_v = Vector::<f32, Const<4>>::new(f32::exp(g_end - sh_gcum[r]));
                sh_mat[r * 32usize + lane] =
                    k[((t_base + r) * nkh + kh) * 32usize + lane] * decay_v;
            }
            rk_base += 4usize;
        }
        sync_cube();

        let ge_v = Vector::<f32, Const<4>>::new(f32::exp(g_end));
        s_a *= ge_v;
        s_b *= ge_v;
        for jj in 0..len {
            let kv = sh_mat[jj * 32usize + lane];
            let u_a = Vector::<f32, Const<4>>::new(sh_u[jj * 8usize + wave * 2usize]);
            let u_b = Vector::<f32, Const<4>>::new(sh_u[jj * 8usize + wave * 2usize + 1usize]);
            s_a = fma(kv, u_a, s_a);
            s_b = fma(kv, u_b, s_b);
        }
        sync_cube();
    }

    ssm_state[p0] = s_a;
    ssm_state[p1] = s_b;
}

/// Subgroup-invariant Wave16 Stage 2 of Chunked WY-Transform (`C = 32, d_k = 128`) Gated DeltaNet prefill.
/// Grid: `(n_v_heads, d_v / 8, 1)`, `CubeDim::new_1d(64)` (4 Wave16 waves, 2 columns/wave, 2 vec4/lane).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn deltanet_wy_chunk_recurrence_w16_kernel(
    q: &[Vector<f32, Const<4>>],
    k: &[Vector<f32, Const<4>>],
    wy_w: &[Vector<f32, Const<4>>],
    wy_u: &[f32],
    wy_gcum: &[f32],
    ssm_state: &mut [Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    n_k_heads: u32,
    n_v_heads: u32,
    d_v: u32,
    q_scale: f32,
) {
    let vh = CUBE_POS_X as usize;
    let tv = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let lane = tid % 16usize;
    let wave = tid / 16usize;
    let nkh = n_k_heads as usize;
    let nvh = n_v_heads as usize;
    let kh = vh % nkh;
    let dv = d_v as usize;
    let batch_u = batch as usize;
    let n_chunks = batch_u.div_ceil(32usize);

    let v_tile_base = tv * 8usize;
    let j0 = v_tile_base + wave * 2usize;
    let j1 = j0 + 1usize;

    let p0_lo = (vh * dv + j0) * 32usize + lane;
    let p0_hi = p0_lo + 16usize;
    let p1_lo = (vh * dv + j1) * 32usize + lane;
    let p1_hi = p1_lo + 16usize;
    let mut s_a0 = ssm_state[p0_lo];
    let mut s_a1 = ssm_state[p0_hi];
    let mut s_b0 = ssm_state[p1_lo];
    let mut s_b1 = ssm_state[p1_hi];

    let mut sh_mat = Shared::<[Vector<f32, Const<4>>]>::new_slice(1024usize);
    let mut sh_m = Shared::<[f32]>::new_slice(1024usize);
    let mut sh_u = Shared::<[f32]>::new_slice(256usize);
    let mut sh_o = Shared::<[f32]>::new_slice(256usize);
    let mut sh_gcum = Shared::<[f32]>::new_slice(32usize);

    for c in 0..n_chunks {
        let t_base = c * 32usize;
        let len = (batch_u - t_base).min(32usize);

        if tid < len {
            sh_gcum[tid] = wy_gcum[(t_base + tid) * nvh + vh];
        }
        let total_u = len * 8usize;
        let mut idx = tid;
        while idx < total_u {
            let r = idx / 8usize;
            let lc = idx % 8usize;
            sh_u[idx] = wy_u[((t_base + r) * nvh + vh) * dv + v_tile_base + lc];
            idx += 64usize;
        }
        let mut r_base = 0usize;
        while r_base < len {
            let r = r_base + wave;
            if r < len {
                let g_base = ((t_base + r) * nvh + vh) * 32usize + lane;
                sh_mat[r * 32usize + lane] = wy_w[g_base];
                sh_mat[r * 32usize + lane + 16usize] = wy_w[g_base + 16usize];
            }
            r_base += 4usize;
        }
        sync_cube();

        // U_new = U_c - W_c @ S
        for r in 0..len {
            let wv0 = sh_mat[r * 32usize + lane];
            let wv1 = sh_mat[r * 32usize + lane + 16usize];
            let d_a = shuffle_sum_16(dn_vec4_dot(wv0, s_a0) + dn_vec4_dot(wv1, s_a1));
            let d_b = shuffle_sum_16(dn_vec4_dot(wv0, s_b0) + dn_vec4_dot(wv1, s_b1));
            if lane == 0usize {
                sh_u[r * 8usize + wave * 2usize] -= d_a;
                sh_u[r * 8usize + wave * 2usize + 1usize] -= d_b;
            }
        }
        sync_cube();

        // Load Q_c into sh_mat
        let mut rq_base = 0usize;
        while rq_base < len {
            let r = rq_base + wave;
            if r < len {
                let q_base = ((t_base + r) * nkh + kh) * 32usize + lane;
                sh_mat[r * 32usize + lane] = q[q_base];
                sh_mat[r * 32usize + lane + 16usize] = q[q_base + 16usize];
            }
            rq_base += 4usize;
        }
        sync_cube();

        // State output: (q_r * exp(g_cum[r]) * q_scale) @ S
        for r in 0..len {
            let qv0 = sh_mat[r * 32usize + lane];
            let qv1 = sh_mat[r * 32usize + lane + 16usize];
            let coeff = f32::exp(sh_gcum[r]) * q_scale;
            let y_a = shuffle_sum_16(dn_vec4_dot(qv0, s_a0) + dn_vec4_dot(qv1, s_a1)) * coeff;
            let y_b = shuffle_sum_16(dn_vec4_dot(qv0, s_b0) + dn_vec4_dot(qv1, s_b1)) * coeff;
            if lane == 0usize {
                sh_o[r * 8usize + wave * 2usize] = y_a;
                sh_o[r * 8usize + wave * 2usize + 1usize] = y_b;
            }
        }

        // Intra-chunk strictly/lower-triangular M[r, j] = exp(g_cum[r] - g_cum[j]) * q_scale * <q_r, k_j>
        let mut j = wave;
        while j < len {
            let k_base = ((t_base + j) * nkh + kh) * 32usize + lane;
            let kv0 = k[k_base];
            let kv1 = k[k_base + 16usize];
            let g_j = sh_gcum[j];
            for r in j..len {
                let qv0 = sh_mat[r * 32usize + lane];
                let qv1 = sh_mat[r * 32usize + lane + 16usize];
                let qk = shuffle_sum_16(dn_vec4_dot(qv0, kv0) + dn_vec4_dot(qv1, kv1));
                if lane == 0usize {
                    sh_m[r * 32usize + j] = qk * q_scale * f32::exp(sh_gcum[r] - g_j);
                }
            }
            j += 4usize;
        }
        sync_cube();

        // Combine state + intra-chunk outputs into `out` and load K_scaled into `sh_mat`.
        let mut o_idx = tid;
        while o_idx < total_u {
            let r = o_idx / 8usize;
            let lc = o_idx % 8usize;
            let mut acc = sh_o[o_idx];
            for jj in 0..(r + 1usize) {
                acc += sh_m[r * 32usize + jj] * sh_u[jj * 8usize + lc];
            }
            out[((t_base + r) * nvh + vh) * dv + v_tile_base + lc] = acc;
            o_idx += 64usize;
        }

        let g_end = sh_gcum[len - 1usize];
        let mut rk_base = 0usize;
        while rk_base < len {
            let r = rk_base + wave;
            if r < len {
                let decay_v = Vector::<f32, Const<4>>::new(f32::exp(g_end - sh_gcum[r]));
                let k_base = ((t_base + r) * nkh + kh) * 32usize + lane;
                sh_mat[r * 32usize + lane] = k[k_base] * decay_v;
                sh_mat[r * 32usize + lane + 16usize] = k[k_base + 16usize] * decay_v;
            }
            rk_base += 4usize;
        }
        sync_cube();

        let ge_v = Vector::<f32, Const<4>>::new(f32::exp(g_end));
        s_a0 *= ge_v;
        s_a1 *= ge_v;
        s_b0 *= ge_v;
        s_b1 *= ge_v;
        for jj in 0..len {
            let kv0 = sh_mat[jj * 32usize + lane];
            let kv1 = sh_mat[jj * 32usize + lane + 16usize];
            let u_a = Vector::<f32, Const<4>>::new(sh_u[jj * 8usize + wave * 2usize]);
            let u_b = Vector::<f32, Const<4>>::new(sh_u[jj * 8usize + wave * 2usize + 1usize]);
            s_a0 = fma(kv0, u_a, s_a0);
            s_a1 = fma(kv1, u_a, s_a1);
            s_b0 = fma(kv0, u_b, s_b0);
            s_b1 = fma(kv1, u_b, s_b1);
        }
        sync_cube();
    }

    ssm_state[p0_lo] = s_a0;
    ssm_state[p0_hi] = s_a1;
    ssm_state[p1_lo] = s_b0;
    ssm_state[p1_hi] = s_b1;
}

/// Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill for `d_k == 128, d_v % 8 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy_with_m(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta: &GpuBuffer,
    g: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    wy_m: Option<&GpuBuffer>,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    assert!(
        d_k == 128
            && d_v.is_multiple_of(8)
            && dev.plane_size_min >= 16
            && q.len.is_multiple_of(4)
            && k.len.is_multiple_of(4)
            && wy_w.len.is_multiple_of(4)
            && ssm_state.len.is_multiple_of(4),
        "gated_delta_rule_prefill_chunked_wy requires dk=128, dv%8==0, plane_size_min>=16, vec4 alignment"
    );
    let _ = wy_m;
    let n_chunks = batch.div_ceil(32) as u32;
    let tiles_v = (d_v / 8) as u32;
    unsafe {
        deltanet_wy_chunk_prep_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_chunks, n_v_heads as u32, 1),
            CubeDim::new_1d(128),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta.as_arg(),
            g.as_arg(),
            g.as_arg(),
            wy_w.as_arg(),
            wy_u.as_arg(),
            wy_gcum.as_arg(),
            wy_u.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
            0u32,
            (2 * n_v_heads) as u32,
            false,
            false,
        );
        if dev.has_fixed_plane_dim(32) {
            deltanet_wy_chunk_recurrence_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_2d(32, 4),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        } else {
            deltanet_wy_chunk_recurrence_w16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
    }
    dev.record_launch();
    dev.record_launch();
}

/// Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill for `d_k == 128, d_v % 8 == 0`.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta: &GpuBuffer,
    g: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    gated_delta_rule_prefill_chunked_wy_with_m(
        dev, q, k, v, beta, g, wy_w, wy_u, wy_gcum, None, ssm_state, out, batch, n_k_heads,
        n_v_heads, d_k, d_v, q_scale,
    );
}

/// Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill directly from interleaved `beta_alpha`.
/// Uses hardware WMMA (`16x16x16` `f16 -> f32`) when `supports_cmma_f16_f32 && d_v % 32 == 0`,
/// else falls back to the register-vec4 recurrence kernel.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy_fused_gates(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    wy_m: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        wy_w,
        wy_u,
        wy_gcum,
        wy_m,
        ssm_state,
        out,
        batch,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        0,
        2 * n_v_heads,
    );
}

/// Strided Chunked WY-Transform (`C = 32`) parallel Gated DeltaNet prefill from interleaved `beta_alpha`.
/// Uses hardware WMMA (`16x16x16` `f16 -> f32`) when `supports_cmma_f16_f32 && d_v % 32 == 0`,
/// else falls back to the register-vec4 recurrence kernel.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    wy_m: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    assert!(
        d_k == 128
            && d_v.is_multiple_of(8)
            && dev.plane_size_min >= 16
            && q.len.is_multiple_of(4)
            && k.len.is_multiple_of(4)
            && wy_w.len.is_multiple_of(4)
            && ssm_state.len.is_multiple_of(4),
        "gated_delta_rule_prefill_chunked_wy_fused_gates requires dk=128, dv%8==0, plane_size_min>=16, vec4 alignment"
    );
    let _ = wy_m;
    let n_chunks = batch.div_ceil(32) as u32;
    if dev.has_fixed_plane_dim(32) && dev.supports_cmma_f16_f32 && d_v.is_multiple_of(32) {
        let tiles_v = (d_v / 32) as u32;
        unsafe {
            deltanet_wy_chunk_prep_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_chunks, n_v_heads as u32, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                k.as_arg(),
                v.as_arg(),
                beta_alpha.as_arg(),
                dt_bias.as_arg(),
                ssm_a.as_arg(),
                wy_w.as_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                wy_m.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
                ba_offset as u32,
                ba_stride as u32,
                true,
                true,
            );
            deltanet_wy_chunk_recurrence_wmma_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_1d(128),
                q.as_arg(),
                k.as_arg(),
                wy_w.as_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                wy_m.as_arg(),
                ssm_state.as_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    let tiles_v = (d_v / 8) as u32;
    unsafe {
        deltanet_wy_chunk_prep_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(n_chunks, n_v_heads as u32, 1),
            CubeDim::new_1d(128),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta_alpha.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            wy_w.as_arg(),
            wy_u.as_arg(),
            wy_gcum.as_arg(),
            wy_m.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
            ba_offset as u32,
            ba_stride as u32,
            true,
            false,
        );
        if dev.has_fixed_plane_dim(32) {
            deltanet_wy_chunk_recurrence_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_2d(32, 4),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        } else {
            deltanet_wy_chunk_recurrence_w16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(n_v_heads as u32, tiles_v, 1),
                CubeDim::new_1d(64),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                wy_w.as_vec4_arg(),
                wy_u.as_arg(),
                wy_gcum.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
    }
    dev.record_launch();
    dev.record_launch();
}

/// Fast 4-column Wave64 prefill DeltaNet recurrence from interleaved `beta_alpha` (`batch > 1`, `d_k == 128`, `d_v % 16 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_4col(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    beta_tmp: &GpuBuffer,
    g_exp_tmp: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
) {
    gated_delta_rule_prefill_4col_strided(
        dev,
        q,
        k,
        v,
        beta_alpha,
        dt_bias,
        ssm_a,
        beta_tmp,
        g_exp_tmp,
        ssm_state,
        out,
        batch,
        n_k_heads,
        n_v_heads,
        d_k,
        d_v,
        q_scale,
        0,
        2 * n_v_heads,
    );
}

/// Fast 4-column Wave64 prefill DeltaNet recurrence from a strided projection buffer.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_rule_prefill_4col_strided(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_alpha: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    beta_tmp: &GpuBuffer,
    g_exp_tmp: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) {
    let can_sub8 = d_v.is_multiple_of(32)
        && q.len.is_multiple_of(4)
        && k.len.is_multiple_of(4)
        && ssm_state.len.is_multiple_of(4)
        && dev.profile.plane_dim >= 8;
    assert!(
        d_k == 128 && (can_sub8 || (d_v.is_multiple_of(16) && dev.profile.plane_dim == 64)),
        "gated_delta_rule_prefill_4col requires dk=128 and sub8 or plane_dim=64"
    );
    let total_gates = batch * n_v_heads;
    let gate_cubes = (total_gates as u32).div_ceil(256);
    unsafe {
        deltanet_ba_exp_gates_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(gate_cubes, 1, 1),
            CubeDim::new_1d(256),
            beta_alpha.as_arg(),
            dt_bias.as_arg(),
            ssm_a.as_arg(),
            beta_tmp.as_arg(),
            g_exp_tmp.as_arg(),
            total_gates as u32,
            n_v_heads as u32,
            ba_offset as u32,
            ba_stride as u32,
        );
    }
    dev.record_launch();

    if can_sub8 {
        let tiles_v = d_v / 32;
        let total_wgs = (n_v_heads * tiles_v) as u32;
        unsafe {
            gated_delta_rule_step_128_sub8_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(total_wgs, 1, 1),
                CubeDim::new_1d(256),
                q.as_vec4_arg(),
                k.as_vec4_arg(),
                v.as_arg(),
                beta_tmp.as_arg(),
                g_exp_tmp.as_arg(),
                ssm_state.as_vec4_arg(),
                out.as_arg(),
                batch as u32,
                n_k_heads as u32,
                n_v_heads as u32,
                d_v as u32,
                q_scale,
            );
        }
        dev.record_launch();
        return;
    }

    let tiles_v = d_v / 16;
    let total_wgs = (n_v_heads * tiles_v) as u32;
    unsafe {
        gated_delta_rule_step_128_4col_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_wgs, 1, 1),
            CubeDim::new_2d(64, 4),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            beta_tmp.as_arg(),
            g_exp_tmp.as_arg(),
            ssm_state.as_arg(),
            out.as_arg(),
            batch as u32,
            n_k_heads as u32,
            n_v_heads as u32,
            d_v as u32,
            q_scale,
        );
    }
    dev.record_launch();
}
