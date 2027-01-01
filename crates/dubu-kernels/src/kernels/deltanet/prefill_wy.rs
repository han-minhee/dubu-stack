use super::step::*;

use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};
use half::f16;

use super::*;

mod dispatch;
/// Stage 1 of Chunked WY-Transform (`C = 32, d_k = 128`) Gated DeltaNet prefill:
/// computes per-chunk cumulative log-decay `g_cum`, solves `(I + A) W = beta * exp(g_cum) * K`
/// and `(I + A) U = beta * V`, and optionally precomputes causal `M_qk` via Wave32 `16x16x16` WMMA.
/// Grid: `(batch.div_ceil(32), n_v_heads, 1)`, `CubeDim: 128` (4 Wave32s).
mod recurrence;
pub use dispatch::gated_delta_rule_prefill_4col;
pub use dispatch::gated_delta_rule_prefill_4col_strided;
pub use dispatch::gated_delta_rule_prefill_chunked_wy;
pub use dispatch::gated_delta_rule_prefill_chunked_wy_fused_gates;
pub use dispatch::gated_delta_rule_prefill_chunked_wy_fused_gates_strided;
pub use dispatch::gated_delta_rule_prefill_chunked_wy_with_m;
pub(super) use recurrence::deltanet_wy_chunk_recurrence_kernel;
pub(super) use recurrence::deltanet_wy_chunk_recurrence_w16_kernel;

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
