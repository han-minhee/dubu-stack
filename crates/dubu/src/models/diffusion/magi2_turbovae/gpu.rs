use std::sync::Arc;

use anyhow::{Result, ensure};
use cubecl::prelude::*;
use serde::{Deserialize, Serialize};

use crate::core::f32_to_f16_bits;
use crate::kernels::{Device, GpuBuffer, gemm};
use crate::models::diffusion::gpu_ops::{grid_2d, norm_cube_dim};

use super::cpu::{concat_time, pad_last_latent_frame, slice_time};
#[cfg(all(feature = "hip", target_os = "linux"))]
use super::hip_wmma;
use super::{
    Conv2dWeights, Conv3dWeights, Magi2TurboVaed, Magi2TurboVaedConfig, ResNet3dWeights,
    decode_sliding_chunks,
};

const MAX_PLANES_PER_CUBE: usize = 256;
/// Max spatial-temporal tokens processed per GEMM tile to cap im2col scratch memory.
const MAX_IM2COL_TOKENS: usize = 4096;

/// Compute precision mode for [`GpuMagi2TurboVaed`] convolution GEMMs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuTurboVaedPrecision {
    /// Full FP32 weights and GEMMs (strict `< 1e-4` parity vs CPU reference).
    F32,
    /// Packed FP16 weights (`2×f16` per `u32`); uses direct implicit-GEMM WMMA
    /// on RDNA HIP (`F16` activations, `F32` accumulators/norms/bias/skip) and
    /// `gemm_f16_packed` elsewhere.
    F16Packed,
    /// Per-output-channel FP8 E4M3FN weights (`4×fp8` per `u32` + `w_scale`,
    /// ~50% smaller VRAM vs `F16Packed`, ~75% vs `F32`); uses bit-exact
    /// `2^-8 * FP16` decode (`sc * 256.0` epilogue) in direct implicit-GEMM WMMA
    /// on RDNA HIP.
    Fp8E4M3,
    /// Per-output-channel INT8 weights + dynamic per-tensor INT8 activations
    /// (`4×i8` per `u32` + `w_scale`, ~50% smaller VRAM vs `F16Packed`, ~75% vs `F32`);
    /// uses `WmmaI8Ops` (`i32` accumulate) direct implicit-GEMM on RDNA HIP.
    W8A8Int8,
}

/// Reorder Conv3d weights from `[out_c, in_c, kt, kh, kw]` to `[out_c, kt * kh * kw, in_c]`
/// so channel-last `im2col` copies contiguous `in_c`-wide token vectors.
pub(super) fn reorder_conv3d_to_okc(c: &Conv3dWeights) -> Vec<f32> {
    let k_pos = c.kt * c.kh * c.kw;
    let mut out = vec![0.0f32; c.out_c * k_pos * c.in_c];
    for o in 0..c.out_c {
        for dt in 0..c.kt {
            for dh in 0..c.kh {
                for dw in 0..c.kw {
                    let kp = (dt * c.kh + dh) * c.kw + dw;
                    for i in 0..c.in_c {
                        let s_idx = (((o * c.in_c + i) * c.kt + dt) * c.kh + dh) * c.kw + dw;
                        let d_idx = (o * k_pos + kp) * c.in_c + i;
                        out[d_idx] = c.weight[s_idx];
                    }
                }
            }
        }
    }
    out
}

/// Reorder Conv2d weights from `[out_c, in_c, kh, kw]` to `[out_c, kh * kw, in_c]`.
pub(super) fn reorder_conv2d_to_okc(c: &Conv2dWeights) -> Vec<f32> {
    let k_pos = c.kh * c.kw;
    let mut out = vec![0.0f32; c.out_c * k_pos * c.in_c];
    for o in 0..c.out_c {
        for dh in 0..c.kh {
            for dw in 0..c.kw {
                let kp = dh * c.kw + dw;
                for i in 0..c.in_c {
                    let s_idx = ((o * c.in_c + i) * c.kh + dh) * c.kw + dw;
                    let d_idx = (o * k_pos + kp) * c.in_c + i;
                    out[d_idx] = c.weight[s_idx];
                }
            }
        }
    }
    out
}

pub(super) fn pack_f16_u32(vals: &[f32]) -> Vec<u32> {
    let mut words = Vec::with_capacity(vals.len().div_ceil(2));
    let mut i = 0usize;
    while i < vals.len() {
        let lo = f32_to_f16_bits(vals[i]) as u32;
        let hi = if i + 1 < vals.len() {
            f32_to_f16_bits(vals[i + 1]) as u32
        } else {
            0
        };
        words.push(lo | (hi << 16));
        i += 2;
    }
    words
}

/// Transpose `[B, C, T, H, W]` -> channel-last `[B * T * H * W, C]`.
#[cube(launch_unchecked)]
fn turbovae_ncthw_to_cl_kernel(inp: &[f32], out: &mut [f32], total: u32, ch: u32, sp: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let c_u = ch as usize;
        let sp_u = sp as usize;
        let ci = idx % c_u;
        let n = idx / c_u;
        let bi = n / sp_u;
        let pos = n % sp_u;
        out[idx] = inp[(bi * c_u + ci) * sp_u + pos];
    }
}

/// Fused channel-last RMSNorm + optional activation (`0=none, 1=SiLU, 2=ReLU`).
#[cube(launch_unchecked)]
fn turbovae_rmsnorm_act_cl_kernel(
    x: &[f32],
    out: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] act_mode: u32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let row_off = row * cols_u;

    let mut local_sq = 0.0f32;
    let mut c = tid;
    while c < cols_u {
        let v = x[row_off + c];
        local_sq += v * v;
        c += cube_dim;
    }
    let plane_s = plane_sum(local_sq);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_s;
    }
    sync_cube();
    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_sq = 0.0f32;
    for p in 0..n_planes {
        total_sq += shared[p];
    }
    let inv_rms = 1.0f32 / f32::sqrt(total_sq / f32::cast_from(cols) + eps);
    let mut c2 = tid;
    while c2 < cols_u {
        let mut v = x[row_off + c2] * inv_rms;
        if act_mode == 1u32 {
            v = v / (1.0f32 + f32::exp(-v));
        } else if act_mode == 2u32 {
            v = f32::max(v, 0.0f32);
        }
        out[row_off + c2] = v;
        c2 += cube_dim;
    }
}

/// Channel-last 3D im2col with replicate temporal padding and zero spatial padding.
/// Writes `[n_count, kt * kh * kw * in_c]` for tokens `[n_start .. n_start + n_count)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_im2col_3d_cl_kernel(
    x: &[f32],
    col: &mut [f32],
    total: u32,
    n_start: u32,
    in_c: u32,
    t_sz: u32,
    h_sz: u32,
    w_sz: u32,
    kt: u32,
    kh: u32,
    kw: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let ic = in_c as usize;
        let kt_u = kt as usize;
        let kh_u = kh as usize;
        let kw_u = kw as usize;
        let k_pos = kt_u * kh_u * kw_u;
        let k_tot = k_pos * ic;
        let ww = w_sz as usize;
        let hh = h_sz as usize;
        let tt = t_sz as usize;
        let pt = (kt_u / 2usize) as i32;
        let ph = (kh_u / 2usize) as i32;
        let pw = (kw_u / 2usize) as i32;

        let local_n = idx / k_tot;
        let rem_k = idx % k_tot;
        let ci = rem_k % ic;
        let kp = rem_k / ic;
        let dw = kp % kw_u;
        let r_kp = kp / kw_u;
        let dh = r_kp % kh_u;
        let dt = r_kp / kh_u;

        let gn = (n_start as usize) + local_n;
        let ow = gn % ww;
        let r1 = gn / ww;
        let oh = r1 % hh;
        let r2 = r1 / hh;
        let ot = r2 % tt;
        let bi = r2 / tt;

        let ih = oh as i32 + dh as i32 - ph;
        let iw = ow as i32 + dw as i32 - pw;
        if ih >= 0 && ih < (hh as i32) && iw >= 0 && iw < (ww as i32) {
            let mut it = ot as i32 + dt as i32 - pt;
            let t_max = (tt - 1usize) as i32;
            if it < 0 {
                it = 0;
            }
            if it > t_max {
                it = t_max;
            }
            let src_n = (((bi * tt) + (it as usize)) * hh + (ih as usize)) * ww + (iw as usize);
            col[idx] = x[src_n * ic + ci];
        } else {
            col[idx] = 0.0f32;
        }
    }
}

/// Fused nearest-exact 2× spatial upsample + 3×3 channel-last im2col.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_upsample2x_im2col_cl_kernel(
    x: &[f32],
    col: &mut [f32],
    total: u32,
    n_start: u32,
    in_c: u32,
    t_sz: u32,
    in_h: u32,
    in_w: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let ic = in_c as usize;
        let k_tot = 9usize * ic;
        let ih_sz = in_h as usize;
        let iw_sz = in_w as usize;
        let nh = ih_sz * 2usize;
        let nw = iw_sz * 2usize;
        let tt = t_sz as usize;

        let local_n = idx / k_tot;
        let rem_k = idx % k_tot;
        let ci = rem_k % ic;
        let kp = rem_k / ic;
        let dw = kp % 3usize;
        let dh = kp / 3usize;

        let gn = (n_start as usize) + local_n;
        let ow = gn % nw;
        let r1 = gn / nw;
        let oh = r1 % nh;
        let r2 = r1 / nh;
        let ti = r2 % tt;
        let bi = r2 / tt;

        let ih = oh as i32 + dh as i32 - 1;
        let iw = ow as i32 + dw as i32 - 1;
        if ih >= 0 && ih < (nh as i32) && iw >= 0 && iw < (nw as i32) {
            let sh = (ih as usize) >> 1usize;
            let sw = (iw as usize) >> 1usize;
            let src_n = ((bi * tt + ti) * ih_sz + sh) * iw_sz + sw;
            col[idx] = x[src_n * ic + ci];
        } else {
            col[idx] = 0.0f32;
        }
    }
}

/// Add `[cols]` bias to every row of `[rows, cols]` and optionally fuse residual add `+= skip`.
#[cube(launch_unchecked)]
fn turbovae_bias_add_cl_kernel(
    out: &mut [f32],
    bias: &[f32],
    skip: &[f32],
    total: u32,
    cols: u32,
    #[comptime] add_skip: bool,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let c = idx % (cols as usize);
        let mut v = out[idx] + bias[c];
        if add_skip {
            v += skip[idx];
        }
        out[idx] = v;
    }
}

/// Channel-last temporal split upsample (`[B, T, H, W, 2*C]` -> `[B, 2*T - drop, H, W, C]`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_time_upsample_cl_kernel(
    x: &[f32],
    out: &mut [f32],
    total: u32,
    ch: u32,
    in_t: u32,
    out_t: u32,
    hw: u32,
    drop: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let c_u = ch as usize;
        let hw_u = hw as usize;
        let ot_u = out_t as usize;
        let it_u = in_t as usize;

        let ci = idx % c_u;
        let n = idx / c_u;
        let sp = n % hw_u;
        let r1 = n / hw_u;
        let ot = r1 % ot_u;
        let bi = r1 / ot_u;

        let src_t = ot + (drop as usize);
        let split = src_t & 1usize;
        let it = src_t >> 1usize;
        let src_n = (bi * it_u + it) * hw_u + sp;
        out[idx] = x[src_n * (2usize * c_u) + split * c_u + ci];
    }
}

/// Direct channel-last unpatchify `[B*T*H*W, C*p*p]` -> `[B, C, T, H*p, W*p]`.
/// Exact Wan2.2 order: `c_in = (ci * p + pw) * p + ph`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn turbovae_unpatchify_cl_to_ncthw_kernel(
    x: &[f32],
    out: &mut [f32],
    total: u32,
    out_c: u32,
    t_sz: u32,
    in_h: u32,
    in_w: u32,
    patch: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let p = patch as usize;
        let ih_sz = in_h as usize;
        let iw_sz = in_w as usize;
        let nh = ih_sz * p;
        let nw = iw_sz * p;
        let tt = t_sz as usize;
        let oc = out_c as usize;

        let ow = idx % nw;
        let r1 = idx / nw;
        let oh = r1 % nh;
        let r2 = r1 / nh;
        let ti = r2 % tt;
        let r3 = r2 / tt;
        let ci = r3 % oc;
        let bi = r3 / oc;

        let hi = oh / p;
        let ph = oh % p;
        let wi = ow / p;
        let pw = ow % p;
        let c_in = (ci * p + pw) * p + ph;
        let src_n = ((bi * tt + ti) * ih_sz + hi) * iw_sz + wi;
        out[idx] = x[src_n * (oc * p * p) + c_in];
    }
}

/// Barrier-free 1D GEMM (`out[m, n] = x[m, k] @ w[n, k]^T`) for the CubeCL CPU backend,
/// avoiding `gemm_f32_kernel`'s 256-thread `sync_cube()` spin-barrier oversubscription.
#[cube(launch_unchecked)]
fn turbovae_gemm_f32_simple_kernel(
    w: &[f32],
    x: &[f32],
    out: &mut [f32],
    m_sz: u32,
    n_sz: u32,
    k_sz: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let m = m_sz as usize;
    let n = n_sz as usize;
    let k = k_sz as usize;
    if idx < m * n {
        let row = idx / n;
        let col = idx % n;
        let x_off = row * k;
        let w_off = col * k;
        let mut acc = 0.0f32;
        for i in 0..k {
            acc += x[x_off + i] * w[w_off + i];
        }
        out[idx] = acc;
    }
}

enum GpuConvWeight {
    F32(GpuBuffer),
    F16Packed(GpuBuffer),
}

impl GpuConvWeight {
    fn upload(dev: &Device, data: &[f32], precision: GpuTurboVaedPrecision, k: usize) -> Self {
        match precision {
            GpuTurboVaedPrecision::F16Packed
            | GpuTurboVaedPrecision::Fp8E4M3
            | GpuTurboVaedPrecision::W8A8Int8
                if k.is_multiple_of(2) =>
            {
                Self::F16Packed(dev.create_u32(&pack_f16_u32(data)))
            }
            _ => Self::F32(dev.create_f32(data)),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::F32(w) | Self::F16Packed(w) => w.byte_len(),
        }
    }

    fn gemm(&self, dev: &Device, x: &GpuBuffer, out: &GpuBuffer, m: usize, n: usize, k: usize) {
        if dev.profile.backend_name == "cpu"
            && let Self::F32(w) = self
        {
            let total = m * n;
            let wg = dev.cube_dim_1d(256);
            let (cx, cy) = grid_2d(total, wg);
            unsafe {
                turbovae_gemm_f32_simple_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cx, cy, 1),
                    CubeDim::new_1d(wg),
                    w.as_arg(),
                    x.as_arg(),
                    out.as_arg(),
                    m as u32,
                    n as u32,
                    k as u32,
                );
            }
            dev.record_launch();
            return;
        }
        match self {
            Self::F32(w) => gemm::gemm_f32(dev, w, x, out, m, n, k),
            Self::F16Packed(w) => gemm::gemm_f16_packed(dev, w, x, out, m, n, k),
        }
    }
}

struct GpuConv3dCl {
    w: GpuConvWeight,
    b: GpuBuffer,
    out_c: usize,
    in_c: usize,
    kt: usize,
    kh: usize,
    kw: usize,
    k_total: usize,
}

impl GpuConv3dCl {
    fn from_host(dev: &Device, c: &Conv3dWeights, precision: GpuTurboVaedPrecision) -> Self {
        let reord = reorder_conv3d_to_okc(c);
        let k_total = c.kt * c.kh * c.kw * c.in_c;
        Self {
            w: GpuConvWeight::upload(dev, &reord, precision, k_total),
            b: dev.create_f32(&c.bias),
            out_c: c.out_c,
            in_c: c.in_c,
            kt: c.kt,
            kh: c.kh,
            kw: c.kw,
            k_total,
        }
    }

    fn forward_cl(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        skip: Option<&GpuBuffer>,
    ) -> GpuBuffer {
        let n_tot = b * t * h * w;
        let out = dev.empty_f32(n_tot * self.out_c);
        let wg = dev.cube_dim_1d(256);

        if self.kt == 1 && self.kh == 1 && self.kw == 1 {
            // Pointwise 1×1×1 shortcut: zero im2col copy.
            let mut off = 0usize;
            while off < n_tot {
                let cnt = (n_tot - off).min(MAX_IM2COL_TOKENS);
                let x_s = x.slice_elems(off * self.in_c, cnt * self.in_c);
                let o_s = out.slice_elems(off * self.out_c, cnt * self.out_c);
                self.w.gemm(dev, &x_s, &o_s, cnt, self.out_c, self.in_c);
                off += cnt;
            }
        } else {
            let max_cnt = n_tot.min(MAX_IM2COL_TOKENS);
            let col = dev.empty_f32(max_cnt * self.k_total);
            let mut off = 0usize;
            while off < n_tot {
                let cnt = (n_tot - off).min(max_cnt);
                let col_elems = cnt * self.k_total;
                let col_s = col.slice_elems(0, col_elems);
                let (cx, cy) = grid_2d(col_elems, wg);
                unsafe {
                    turbovae_im2col_3d_cl_kernel::launch_unchecked(
                        &dev.client,
                        CubeCount::Static(cx, cy, 1),
                        CubeDim::new_1d(wg),
                        x.as_arg(),
                        col_s.as_arg(),
                        col_elems as u32,
                        off as u32,
                        self.in_c as u32,
                        t as u32,
                        h as u32,
                        w as u32,
                        self.kt as u32,
                        self.kh as u32,
                        self.kw as u32,
                    );
                }
                dev.record_launch();
                let o_s = out.slice_elems(off * self.out_c, cnt * self.out_c);
                self.w
                    .gemm(dev, &col_s, &o_s, cnt, self.out_c, self.k_total);
                off += cnt;
            }
        }

        let total_o = n_tot * self.out_c;
        let (bx, by) = grid_2d(total_o, wg);
        let skip_buf = skip.unwrap_or(&out);
        let dummy_skip = if skip.is_some() { skip_buf } else { x };
        unsafe {
            turbovae_bias_add_cl_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(bx, by, 1),
                CubeDim::new_1d(wg),
                out.as_arg(),
                self.b.as_arg(),
                dummy_skip.as_arg(),
                total_o as u32,
                self.out_c as u32,
                skip.is_some(),
            );
        }
        dev.record_launch();
        out
    }
}

struct GpuConv2dCl {
    w: GpuConvWeight,
    b: GpuBuffer,
    out_c: usize,
    in_c: usize,
    k_total: usize,
}

impl GpuConv2dCl {
    fn from_host(dev: &Device, c: &Conv2dWeights, precision: GpuTurboVaedPrecision) -> Self {
        let reord = reorder_conv2d_to_okc(c);
        let k_total = c.kh * c.kw * c.in_c;
        Self {
            w: GpuConvWeight::upload(dev, &reord, precision, k_total),
            b: dev.create_f32(&c.bias),
            out_c: c.out_c,
            in_c: c.in_c,
            k_total,
        }
    }

    fn upsample2x_forward_cl(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        b: usize,
        t: usize,
        in_h: usize,
        in_w: usize,
    ) -> GpuBuffer {
        let nh = in_h * 2;
        let nw = in_w * 2;
        let n_tot = b * t * nh * nw;
        let out = dev.empty_f32(n_tot * self.out_c);
        let wg = dev.cube_dim_1d(256);
        let max_cnt = n_tot.min(MAX_IM2COL_TOKENS);
        let col = dev.empty_f32(max_cnt * self.k_total);
        let mut off = 0usize;
        while off < n_tot {
            let cnt = (n_tot - off).min(max_cnt);
            let col_elems = cnt * self.k_total;
            let col_s = col.slice_elems(0, col_elems);
            let (cx, cy) = grid_2d(col_elems, wg);
            unsafe {
                turbovae_upsample2x_im2col_cl_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(cx, cy, 1),
                    CubeDim::new_1d(wg),
                    x.as_arg(),
                    col_s.as_arg(),
                    col_elems as u32,
                    off as u32,
                    self.in_c as u32,
                    t as u32,
                    in_h as u32,
                    in_w as u32,
                );
            }
            dev.record_launch();
            let o_s = out.slice_elems(off * self.out_c, cnt * self.out_c);
            self.w
                .gemm(dev, &col_s, &o_s, cnt, self.out_c, self.k_total);
            off += cnt;
        }
        let total_o = n_tot * self.out_c;
        let (bx, by) = grid_2d(total_o, wg);
        unsafe {
            turbovae_bias_add_cl_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(bx, by, 1),
                CubeDim::new_1d(wg),
                out.as_arg(),
                self.b.as_arg(),
                x.as_arg(),
                total_o as u32,
                self.out_c as u32,
                false,
            );
        }
        dev.record_launch();
        out
    }
}

struct GpuResNet3d {
    conv1: GpuConv3dCl,
    conv2: GpuConv3dCl,
    conv_shortcut: Option<GpuConv3dCl>,
    use_relu: bool,
    norm3_eps: f32,
}

impl GpuResNet3d {
    fn from_host(dev: &Device, r: &ResNet3dWeights, precision: GpuTurboVaedPrecision) -> Self {
        Self {
            conv1: GpuConv3dCl::from_host(dev, &r.conv1, precision),
            conv2: GpuConv3dCl::from_host(dev, &r.conv2, precision),
            conv_shortcut: r
                .conv_shortcut
                .as_ref()
                .map(|c| GpuConv3dCl::from_host(dev, c, precision)),
            use_relu: r.use_relu_before_conv1,
            norm3_eps: r.norm3_eps,
        }
    }
}

struct GpuUpBlock3d {
    conv_in: Option<GpuResNet3d>,
    resample: Option<(GpuConv2dCl, Option<GpuConv3dCl>)>,
    resnets: Vec<GpuResNet3d>,
}

// ---------------------------------------------------------------------------

/// GPU-accelerated channel-last `sand-ai/MAGI-2-TurboVAED` decoder using direct
/// implicit-GEMM FP16 WMMA on RDNA HIP (zero `im2col`, FP16 activations, fused
/// bias/residual/upsample) and tiled `im2col + GEMM` elsewhere.
enum TurboVaedGpuBackend {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    HipWmma(Box<hip_wmma::HipTurboVaedWmma>),
    CubeCl {
        conv_in: GpuConv3dCl,
        mid_resnets: Vec<GpuResNet3d>,
        up_blocks: Vec<GpuUpBlock3d>,
        conv_out: GpuConv3dCl,
    },
}

pub struct GpuMagi2TurboVaed {
    pub dev: Arc<Device>,
    pub config: Magi2TurboVaedConfig,
    pub precision: GpuTurboVaedPrecision,
    backend: TurboVaedGpuBackend,
    mean: Vec<f32>,
    std: Vec<f32>,
}

impl GpuMagi2TurboVaed {
    pub fn from_host(dev: Arc<Device>, cpu: &Magi2TurboVaed) -> Self {
        Self::from_host_with_precision(dev, cpu, GpuTurboVaedPrecision::F32)
    }

    pub fn from_host_with_precision(
        dev: Arc<Device>,
        cpu: &Magi2TurboVaed,
        precision: GpuTurboVaedPrecision,
    ) -> Self {
        // Try direct implicit-GEMM HIP WMMA first so we never upload a duplicate CubeCL weight copy.
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if matches!(
            precision,
            GpuTurboVaedPrecision::F16Packed
                | GpuTurboVaedPrecision::Fp8E4M3
                | GpuTurboVaedPrecision::W8A8Int8
        ) && std::env::var_os("DUBU_MAGI2_NO_IMPLICIT_WMMA").is_none()
            && let Some(hw) = hip_wmma::HipTurboVaedWmma::try_new(dev.clone(), cpu, precision)
        {
            return Self {
                dev,
                config: cpu.config.clone(),
                precision,
                backend: TurboVaedGpuBackend::HipWmma(Box::new(hw)),
                mean: cpu.weights.mean.clone(),
                std: cpu.weights.std.clone(),
            };
        }
        let conv_in = GpuConv3dCl::from_host(&dev, &cpu.weights.conv_in, precision);
        let mid_resnets = cpu
            .weights
            .mid_resnets
            .iter()
            .map(|r| GpuResNet3d::from_host(&dev, r, precision))
            .collect();
        let up_blocks = cpu
            .weights
            .up_blocks
            .iter()
            .map(|u| GpuUpBlock3d {
                conv_in: u
                    .conv_in
                    .as_ref()
                    .map(|r| GpuResNet3d::from_host(&dev, r, precision)),
                resample: u.upsampler.as_ref().map(|us| {
                    let c2 = GpuConv2dCl::from_host(&dev, &us.resample_conv, precision);
                    let tc = us
                        .time_conv
                        .as_ref()
                        .map(|c| GpuConv3dCl::from_host(&dev, c, precision));
                    (c2, tc)
                }),
                resnets: u
                    .resnets
                    .iter()
                    .map(|r| GpuResNet3d::from_host(&dev, r, precision))
                    .collect(),
            })
            .collect();
        let conv_out = GpuConv3dCl::from_host(&dev, &cpu.weights.conv_out, precision);
        Self {
            dev,
            config: cpu.config.clone(),
            precision,
            backend: TurboVaedGpuBackend::CubeCl {
                conv_in,
                mid_resnets,
                up_blocks,
                conv_out,
            },
            mean: cpu.weights.mean.clone(),
            std: cpu.weights.std.clone(),
        }
    }

    /// Exact device-resident weight (+ scale + bias) byte count for the active backend.
    pub fn weight_bytes(&self) -> usize {
        match &self.backend {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            TurboVaedGpuBackend::HipWmma(hw) => hw.weight_bytes(),
            TurboVaedGpuBackend::CubeCl {
                conv_in,
                mid_resnets,
                up_blocks,
                conv_out,
            } => {
                let conv3 = |c: &GpuConv3dCl| c.w.bytes() + c.b.byte_len();
                let conv2 = |c: &GpuConv2dCl| c.w.bytes() + c.b.byte_len();
                let res = |r: &GpuResNet3d| {
                    conv3(&r.conv1) + conv3(&r.conv2) + r.conv_shortcut.as_ref().map_or(0, conv3)
                };
                conv3(conv_in)
                    + mid_resnets.iter().map(res).sum::<usize>()
                    + up_blocks
                        .iter()
                        .map(|u| {
                            u.conv_in.as_ref().map_or(0, res)
                                + u.resample
                                    .as_ref()
                                    .map_or(0, |(c2, tc)| conv2(c2) + tc.as_ref().map_or(0, conv3))
                                + u.resnets.iter().map(res).sum::<usize>()
                        })
                        .sum::<usize>()
                    + conv3(conv_out)
            }
        }
    }

    /// Returns true when the direct implicit-GEMM RDNA HIP WMMA backend is active.
    pub fn uses_implicit_wmma(&self) -> bool {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            matches!(&self.backend, TurboVaedGpuBackend::HipWmma(_))
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            false
        }
    }

    fn rmsnorm_act_cl(
        &self,
        x: &GpuBuffer,
        rows: usize,
        cols: usize,
        eps: f32,
        act_mode: u32,
    ) -> GpuBuffer {
        let out = self.dev.empty_f32(rows * cols);
        let dim = norm_cube_dim(&self.dev, cols);
        unsafe {
            turbovae_rmsnorm_act_cl_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(rows as u32, 1, 1),
                CubeDim::new_1d(dim),
                x.as_arg(),
                out.as_arg(),
                cols as u32,
                eps,
                act_mode,
            );
        }
        self.dev.record_launch();
        out
    }

    fn resnet3d_cl(
        &self,
        inputs: &GpuBuffer,
        b: usize,
        c: usize,
        t: usize,
        h: usize,
        w: usize,
        res: &GpuResNet3d,
    ) -> GpuBuffer {
        let rows = b * t * h * w;
        let act1 = if res.use_relu { 2u32 } else { 1u32 };
        let n1 = self.rmsnorm_act_cl(inputs, rows, c, 1e-8, act1);
        let h1 = res.conv1.forward_cl(&self.dev, &n1, b, t, h, w, None);
        let out_c = res.conv1.out_c;
        let n2 = self.rmsnorm_act_cl(&h1, rows, out_c, 1e-8, 1u32);
        let skip_buf = if let Some(sc) = &res.conv_shortcut {
            let ns = self.rmsnorm_act_cl(inputs, rows, c, res.norm3_eps, 0u32);
            sc.forward_cl(&self.dev, &ns, b, t, h, w, None)
        } else {
            inputs.clone()
        };
        res.conv2
            .forward_cl(&self.dev, &n2, b, t, h, w, Some(&skip_buf))
    }

    fn decode_chunk_gpu(
        &self,
        z: &[f32],
        b: usize,
        t: usize,
        h: usize,
        w: usize,
        is_first_chunk: bool,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
        let wg = self.dev.cube_dim_1d(256);
        let in_c = self.config.latent_channels;
        let z_ncthw = self.dev.create_f32(z);
        let total_in = b * in_c * t * h * w;
        let x_cl = self.dev.empty_f32(total_in);
        let (ix, iy) = grid_2d(total_in, wg);
        unsafe {
            turbovae_ncthw_to_cl_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(ix, iy, 1),
                CubeDim::new_1d(wg),
                z_ncthw.as_arg(),
                x_cl.as_arg(),
                total_in as u32,
                in_c as u32,
                (t * h * w) as u32,
            );
        }
        self.dev.record_launch();

        let (conv_in, mid_resnets, up_blocks, conv_out) = match &self.backend {
            TurboVaedGpuBackend::CubeCl {
                conv_in,
                mid_resnets,
                up_blocks,
                conv_out,
            } => (conv_in, mid_resnets, up_blocks, conv_out),
            #[cfg(all(feature = "hip", target_os = "linux"))]
            TurboVaedGpuBackend::HipWmma(_) => {
                unreachable!("decode_chunk_gpu called on HipWmma backend")
            }
        };
        let mut x = conv_in.forward_cl(&self.dev, &x_cl, b, t, h, w, None);
        let (mut cur_c, mut cur_t, mut cur_h, mut cur_w) = (conv_in.out_c, t, h, w);
        for res in mid_resnets {
            x = self.resnet3d_cl(&x, b, cur_c, cur_t, cur_h, cur_w, res);
        }
        for up in up_blocks {
            if let Some(res_in) = &up.conv_in {
                x = self.resnet3d_cl(&x, b, cur_c, cur_t, cur_h, cur_w, res_in);
                cur_c = res_in.conv2.out_c;
            }
            if let Some((c2, tc_opt)) = &up.resample {
                if let Some(tc) = tc_opt {
                    let y = tc.forward_cl(&self.dev, &x, b, cur_t, cur_h, cur_w, None);
                    let drop = usize::from(is_first_chunk);
                    let next_t = cur_t * 2 - drop;
                    let total_t = b * cur_c * next_t * cur_h * cur_w;
                    let zt = self.dev.empty_f32(total_t);
                    let (cx, cy) = grid_2d(total_t, wg);
                    unsafe {
                        turbovae_time_upsample_cl_kernel::launch_unchecked(
                            &self.dev.client,
                            CubeCount::Static(cx, cy, 1),
                            CubeDim::new_1d(wg),
                            y.as_arg(),
                            zt.as_arg(),
                            total_t as u32,
                            cur_c as u32,
                            cur_t as u32,
                            next_t as u32,
                            (cur_h * cur_w) as u32,
                            drop as u32,
                        );
                    }
                    self.dev.record_launch();
                    x = zt;
                    cur_t = next_t;
                }
                x = c2.upsample2x_forward_cl(&self.dev, &x, b, cur_t, cur_h, cur_w);
                cur_c = c2.out_c;
                cur_h *= 2;
                cur_w *= 2;
            }
            for res in &up.resnets {
                x = self.resnet3d_cl(&x, b, cur_c, cur_t, cur_h, cur_w, res);
            }
        }
        let rows = b * cur_t * cur_h * cur_w;
        x = self.rmsnorm_act_cl(&x, rows, cur_c, 1e-8, 1u32);
        x = conv_out.forward_cl(&self.dev, &x, b, cur_t, cur_h, cur_w, None);

        let p = self.config.patch_size;
        let out_c = conv_out.out_c / (p * p);
        let nh = cur_h * p;
        let nw = cur_w * p;
        let total_p = b * out_c * cur_t * nh * nw;
        let out = self.dev.empty_f32(total_p);
        let (cx, cy) = grid_2d(total_p, wg);
        unsafe {
            turbovae_unpatchify_cl_to_ncthw_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                x.as_arg(),
                out.as_arg(),
                total_p as u32,
                out_c as u32,
                cur_t as u32,
                cur_h as u32,
                cur_w as u32,
                p as u32,
            );
        }
        self.dev.record_launch();
        let host = self
            .dev
            .read_f32(&out)
            .map_err(|e| anyhow::anyhow!("read_f32 turbovae: {e}"))?;
        Ok((host, out_c, cur_t, nh, nw))
    }

    /// Decode `[B, C_latent, T, H, W]` latents on GPU with exact chunked sliding windows.
    pub fn decode_gpu(
        &self,
        latents: &[f32],
        b: usize,
        frames: usize,
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize, usize, usize, usize)> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if let TurboVaedGpuBackend::HipWmma(hw) = &self.backend {
            return hw.decode(latents, b, frames, h, w);
        }
        let c = self.config.latent_channels;
        ensure!(
            latents.len() == b * c * frames * h * w,
            "latent buffer len mismatch"
        );
        let mut z = vec![0.0f32; latents.len()];
        for bi in 0..b {
            for ci in 0..c {
                let m = self.mean[ci];
                let s = self.std[ci];
                let off = (bi * c + ci) * frames * h * w;
                for i in 0..(frames * h * w) {
                    z[off + i] = latents[off + i] * s + m;
                }
            }
        }
        let first = self.config.first_chunk_size;
        let step = self.config.step_size;
        let t_ratio = self.config.temporal_compression_ratio;
        let overlap_px = t_ratio;
        let pad_frames = if frames < first {
            first - frames
        } else if !(frames - first).is_multiple_of(step) {
            step - (frames - first) % step
        } else {
            0
        };
        let total_t = frames + pad_frames;
        let z_pad = pad_last_latent_frame(&z, b, c, frames, h, w, pad_frames);

        if total_t == first {
            let (mut out, oc, ot, oh, ow) =
                self.decode_chunk_gpu(&z_pad, b, total_t, h, w, true)?;
            if pad_frames > 0 {
                let keep_t = ot.saturating_sub(pad_frames * t_ratio);
                out = slice_time(&out, b, oc, ot, oh, ow, 0, keep_t);
                return Ok((out, oc, keep_t, oh, ow));
            }
            return Ok((out, oc, ot, oh, ow));
        }

        let mut chunks: Vec<(Vec<f32>, usize)> = Vec::new();
        let (c0, oc, t0, oh, ow) = {
            let sub = slice_time(&z_pad, b, c, total_t, h, w, 0, first + 1);
            self.decode_chunk_gpu(&sub, b, first + 1, h, w, true)?
        };
        let keep0 = t0 - overlap_px;
        chunks.push((slice_time(&c0, b, oc, t0, oh, ow, 0, keep0), keep0));

        let mut i = first;
        while i < total_t {
            let is_last = i + step == total_t;
            let left = i - 1;
            let right = if is_last { i + step } else { i + step + 1 };
            let sub_t = right - left;
            let sub = slice_time(&z_pad, b, c, total_t, h, w, left, right);
            let (ck, _, tk, _, _) = self.decode_chunk_gpu(&sub, b, sub_t, h, w, false)?;
            let end_t = if is_last { tk } else { tk - overlap_px };
            let keep = end_t - overlap_px;
            chunks.push((slice_time(&ck, b, oc, tk, oh, ow, overlap_px, end_t), keep));
            i += step;
        }

        let mut out_t: usize = chunks.iter().map(|(_, tk)| *tk).sum();
        let mut out = concat_time(&chunks, b, oc, oh, ow);
        if pad_frames > 0 {
            let trim = pad_frames * t_ratio;
            let keep_t = out_t.saturating_sub(trim);
            out = slice_time(&out, b, oc, out_t, oh, ow, 0, keep_t);
            out_t = keep_t;
        }
        Ok((out, oc, out_t, oh, ow))
    }

    /// Stream-decode `[B, C_latent, T, H, W]` latents on GPU, invoking `on_chunk` for each
    /// overlap- and pad-trimmed video chunk `(chunk_idx, pixels, out_c, chunk_t, out_h, out_w)`.
    pub fn decode_chunked_with_callback<F>(
        &self,
        latents: &[f32],
        b: usize,
        frames: usize,
        h: usize,
        w: usize,
        mut on_chunk: F,
    ) -> Result<(usize, usize, usize, usize)>
    where
        F: FnMut(usize, Vec<f32>, usize, usize, usize, usize) -> Result<()>,
    {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if let TurboVaedGpuBackend::HipWmma(hw) = &self.backend {
            return hw.decode_chunked_with_callback(latents, b, frames, h, w, on_chunk);
        }
        decode_sliding_chunks(
            &self.config,
            &self.mean,
            &self.std,
            latents,
            b,
            frames,
            h,
            w,
            |sub, b, sub_t, h, w, is_first| self.decode_chunk_gpu(sub, b, sub_t, h, w, is_first),
            &mut on_chunk,
        )
    }
}
