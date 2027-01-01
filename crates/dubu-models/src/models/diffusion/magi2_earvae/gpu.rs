use std::sync::Arc;

use anyhow::{Result, ensure};
use cubecl::prelude::*;

use crate::models::diffusion::gpu_ops::grid_2d;
use dubu_kernels::kernels::{Device, GpuBuffer};

use super::cpu::build_earvae_rope_tables;
use super::{Conv1dWeights, EAR_VAE_NORM_EPS, EarVaeConfig, EarVaeDecoder, SnakeBetaWeights};

#[cube(launch_unchecked)]
fn earvae_denorm_kernel(
    inp: &[f32],
    mean: &[f32],
    std: &[f32],
    out: &mut [f32],
    total: u32,
    dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let c = idx % (dim as usize);
        out[idx] = inp[idx] * std[c] + mean[c];
    }
}

#[cube(launch_unchecked)]
fn earvae_layernorm_kernel(
    x: &[f32],
    gamma: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    eps: f32,
) {
    let r = CUBE_POS_X as usize;
    if r < (rows as usize) && UNIT_POS_X == 0u32 {
        let c_u = cols as usize;
        let off = r * c_u;
        let mut sum = 0.0f32;
        for c in 0..c_u {
            sum += x[off + c];
        }
        let mean = sum / f32::cast_from(cols);
        let mut var = 0.0f32;
        for c in 0..c_u {
            let d = x[off + c] - mean;
            var += d * d;
        }
        let inv = 1.0f32 / f32::sqrt(var / f32::cast_from(cols) + eps);
        for c in 0..c_u {
            out[off + c] = (x[off + c] - mean) * inv * gamma[c];
        }
    }
}

#[cube(launch_unchecked)]
fn earvae_linear_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    rows: u32,
    out_dim: u32,
    in_dim: u32,
    #[comptime] use_bias: bool,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    let total = (rows as usize) * (out_dim as usize);
    if idx < total {
        let od = out_dim as usize;
        let id = in_dim as usize;
        let r = idx / od;
        let o = idx % od;
        let mut acc = 0.0f32;
        if use_bias {
            acc = bias[o];
        }
        for i in 0..id {
            acc += x[r * id + i] * w[o * id + i];
        }
        out[idx] = acc;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn earvae_rope_mha_kernel(
    qkv: &[f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    out: &mut [f32],
    batch: u32,
    seq_len: u32,
    num_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    scale: f32,
) {
    let bt = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let s = seq_len as usize;
    let nh = num_heads as usize;
    let hd = head_dim as usize;
    let rd = rot_dim as usize;
    let half = rd / 2usize;
    let dim = nh * hd;
    if bt < (batch as usize) * s && h < nh && UNIT_POS_X == 0u32 {
        let b = bt / s;
        let qi = bt % s;
        let q_base = (b * s + qi) * 3usize * dim + h * hd;

        // Compute rotated q into local buffer (head_dim <= 64)
        let mut q_rot = Array::<f32>::new(64usize);
        for d in 0..hd {
            q_rot[d] = qkv[q_base + d];
        }
        for j in 0..half {
            let x1 = q_rot[j];
            let x2 = q_rot[half + j];
            let c = cos_tab[qi * rd + j];
            let sn = sin_tab[qi * rd + j];
            q_rot[j] = x1 * c - x2 * sn;
            q_rot[half + j] = x2 * c + x1 * sn;
        }

        // Pass 1: max logit
        let mut m_max = f32::new(-1.0e30);
        for ki in 0..s {
            let k_base = (b * s + ki) * 3usize * dim + dim + h * hd;
            let mut dot = 0.0f32;
            for j in 0..half {
                let k1 = qkv[k_base + j];
                let k2 = qkv[k_base + half + j];
                let c = cos_tab[ki * rd + j];
                let sn = sin_tab[ki * rd + j];
                dot += q_rot[j] * (k1 * c - k2 * sn);
                dot += q_rot[half + j] * (k2 * c + k1 * sn);
            }
            for d in rd..hd {
                dot += q_rot[d] * qkv[k_base + d];
            }
            let sc = dot * scale;
            if ki == 0usize || sc > m_max {
                m_max = sc;
            }
        }
        // Pass 2: sum & output
        let mut sum_e = 0.0f32;
        let out_base = (b * s + qi) * dim + h * hd;
        for d in 0..hd {
            out[out_base + d] = 0.0f32;
        }
        for ki in 0..s {
            let k_base = (b * s + ki) * 3usize * dim + dim + h * hd;
            let v_base = (b * s + ki) * 3usize * dim + 2usize * dim + h * hd;
            let mut dot = 0.0f32;
            for j in 0..half {
                let k1 = qkv[k_base + j];
                let k2 = qkv[k_base + half + j];
                let c = cos_tab[ki * rd + j];
                let sn = sin_tab[ki * rd + j];
                dot += q_rot[j] * (k1 * c - k2 * sn);
                dot += q_rot[half + j] * (k2 * c + k1 * sn);
            }
            for d in rd..hd {
                dot += q_rot[d] * qkv[k_base + d];
            }
            let p = f32::exp(dot * scale - m_max);
            sum_e += p;
            for d in 0..hd {
                out[out_base + d] += p * qkv[v_base + d];
            }
        }
        let inv = 1.0f32 / f32::max(sum_e, 1.0e-30f32);
        for d in 0..hd {
            out[out_base + d] *= inv;
        }
    }
}

#[cube(launch_unchecked)]
fn earvae_glu_silu_kernel(proj: &[f32], out: &mut [f32], total: u32, inner: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let d = inner as usize;
        let r = idx / d;
        let j = idx % d;
        let xv = proj[r * 2usize * d + j];
        let gv = proj[r * 2usize * d + d + j];
        out[idx] = xv * (gv / (1.0f32 + f32::exp(-gv)));
    }
}

#[cube(launch_unchecked)]
fn earvae_add_kernel(dst: &mut [f32], src: &[f32], total: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        dst[idx] += src[idx];
    }
}

#[cube(launch_unchecked)]
fn earvae_transpose_btd_to_bdt_kernel(
    inp: &[f32],
    out: &mut [f32],
    total: u32,
    dim: u32,
    frames: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let f = frames as usize;
        let d = dim as usize;
        let t = idx % f;
        let r = idx / f;
        let c = r % d;
        let b = r / d;
        out[idx] = inp[(b * f + t) * d + c];
    }
}

#[cube(launch_unchecked)]
fn earvae_snake_beta_kernel(
    inp: &[f32],
    exp_alpha: &[f32],
    inv_exp_beta: &[f32],
    out: &mut [f32],
    total: u32,
    channels: u32,
    len: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let l = len as usize;
        let c = (idx / l) % (channels as usize);
        let x = inp[idx];
        let s = f32::sin(x * exp_alpha[c]);
        out[idx] = x + inv_exp_beta[c] * (s * s);
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn earvae_conv1d_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    total: u32,
    out_c: u32,
    in_c: u32,
    len: u32,
    out_len: u32,
    kernel: u32,
    dilation: u32,
    pad: u32,
    #[comptime] use_bias: bool,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let ol = out_len as usize;
        let l = len as usize;
        let oc = out_c as usize;
        let ic = in_c as usize;
        let k = kernel as usize;
        let dil = dilation as usize;
        let p = pad as i32;
        let ot = idx % ol;
        let r = idx / ol;
        let o = r % oc;
        let b = r / oc;

        let mut acc = 0.0f32;
        if use_bias {
            acc = bias[o];
        }
        for i in 0..ic {
            for dk in 0..k {
                let it = ot as i32 + (dk * dil) as i32 - p;
                if it >= 0 && it < (l as i32) {
                    acc += x[(b * ic + i) * l + (it as usize)] * w[(o * ic + i) * k + dk];
                }
            }
        }
        out[idx] = acc;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn earvae_conv_transpose1d_kernel(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    out: &mut [f32],
    total: u32,
    in_c: u32,
    out_c: u32,
    len: u32,
    out_len: u32,
    kernel: u32,
    stride: u32,
    pad: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let ol = out_len as usize;
        let l = len as usize;
        let oc = out_c as usize;
        let ic = in_c as usize;
        let k = kernel as usize;
        let st = stride as usize;
        let p = pad as usize;
        let ot = idx % ol;
        let r = idx / ol;
        let o = r % oc;
        let b = r / oc;

        let mut acc = bias[o];
        let ot_p = ot + p;
        for dk in 0..k {
            if ot_p >= dk {
                let num = ot_p - dk;
                if num.is_multiple_of(st) {
                    let it = num / st;
                    if it < l {
                        for i in 0..ic {
                            acc += x[(b * ic + i) * l + it] * w[(i * oc + o) * k + dk];
                        }
                    }
                }
            }
        }
        out[idx] = acc;
    }
}

struct GpuSnake {
    exp_alpha: GpuBuffer,
    inv_exp_beta: GpuBuffer,
}

struct GpuConv1d {
    w: GpuBuffer,
    b: Option<GpuBuffer>,
    out_c: usize,
    in_c: usize,
    kernel: usize,
    dilation: usize,
    pad: usize,
}

struct GpuConvT1d {
    w: GpuBuffer,
    b: GpuBuffer,
    in_c: usize,
    out_c: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
}

struct GpuResUnit {
    act: GpuSnake,
    conv1: GpuConv1d,
    conv2: GpuConv1d,
}

struct GpuDecBlock {
    act: GpuSnake,
    upsample: GpuConvT1d,
    res_units: Vec<GpuResUnit>,
}

struct GpuTrLayer {
    pre_norm_gamma: GpuBuffer,
    to_qkv: GpuBuffer,
    to_out: GpuBuffer,
    ff_norm_gamma: GpuBuffer,
    ff_proj_w: GpuBuffer,
    ff_proj_b: GpuBuffer,
    ff_proj_b_host: Vec<f32>,
    ff_out_w: GpuBuffer,
    ff_out_b: GpuBuffer,
    ff_out_b_host: Vec<f32>,
}

/// GPU-accelerated `earlab/EAR_VAE` 44.1 kHz stereo audio decoder.
pub struct GpuEarVaeDecoder {
    pub dev: Arc<Device>,
    pub config: EarVaeConfig,
    pub npu: Option<Arc<dubu_npu::npu::NpuSession>>,
    mean: GpuBuffer,
    std: GpuBuffer,
    tr_layers: Vec<GpuTrLayer>,
    conv_in: GpuConv1d,
    blocks: Vec<GpuDecBlock>,
    final_act: GpuSnake,
    conv_out: GpuConv1d,
}

impl GpuEarVaeDecoder {
    /// Attach an optional NPU session so transformer linear projections can run on the `Audio` lane.
    pub fn with_npu_session(mut self, npu: Option<Arc<dubu_npu::npu::NpuSession>>) -> Self {
        self.npu = npu;
        self
    }

    pub fn from_host(dev: Arc<Device>, cpu: &EarVaeDecoder) -> Self {
        let up_c1 = |c: &Conv1dWeights| GpuConv1d {
            w: dev.create_f32(&c.weight),
            b: c.bias.as_deref().map(|b| dev.create_f32(b)),
            out_c: c.out_c,
            in_c: c.in_c,
            kernel: c.kernel,
            dilation: c.dilation,
            pad: c.pad,
        };
        let up_sn = |s: &SnakeBetaWeights| {
            let exp_a: Vec<f32> = s.alpha.iter().map(|&a| a.exp()).collect();
            let inv_b: Vec<f32> = s.beta.iter().map(|&b| 1.0 / (b.exp() + 1.0e-9)).collect();
            GpuSnake {
                exp_alpha: dev.create_f32(&exp_a),
                inv_exp_beta: dev.create_f32(&inv_b),
            }
        };
        let tr_layers = cpu
            .weights
            .transformer_layers
            .iter()
            .map(|l| GpuTrLayer {
                pre_norm_gamma: dev.create_f32(&l.pre_norm_gamma),
                to_qkv: dev.create_f32(&l.to_qkv),
                to_out: dev.create_f32(&l.to_out),
                ff_norm_gamma: dev.create_f32(&l.ff_norm_gamma),
                ff_proj_w: dev.create_f32(&l.ff_proj_w),
                ff_proj_b: dev.create_f32(&l.ff_proj_b),
                ff_proj_b_host: l.ff_proj_b.clone(),
                ff_out_w: dev.create_f32(&l.ff_out_w),
                ff_out_b: dev.create_f32(&l.ff_out_b),
                ff_out_b_host: l.ff_out_b.clone(),
            })
            .collect();
        let blocks = cpu
            .weights
            .blocks
            .iter()
            .map(|b| GpuDecBlock {
                act: up_sn(&b.act),
                upsample: GpuConvT1d {
                    w: dev.create_f32(&b.upsample.weight),
                    b: dev.create_f32(&b.upsample.bias),
                    in_c: b.upsample.in_c,
                    out_c: b.upsample.out_c,
                    kernel: b.upsample.kernel,
                    stride: b.upsample.stride,
                    pad: b.upsample.pad,
                },
                res_units: b
                    .res_units
                    .iter()
                    .map(|ru| GpuResUnit {
                        act: up_sn(&ru.act),
                        conv1: up_c1(&ru.conv1),
                        conv2: up_c1(&ru.conv2),
                    })
                    .collect(),
            })
            .collect();
        Self {
            mean: dev.create_f32(&cpu.weights.mean),
            std: dev.create_f32(&cpu.weights.std),
            tr_layers,
            conv_in: up_c1(&cpu.weights.conv_in),
            blocks,
            final_act: up_sn(&cpu.weights.final_act),
            conv_out: up_c1(&cpu.weights.conv_out),
            dev,
            config: cpu.config.clone(),
            npu: None,
        }
    }

    fn snake(
        &self,
        inp: &GpuBuffer,
        act: &GpuSnake,
        batch: usize,
        c: usize,
        len: usize,
    ) -> GpuBuffer {
        let total = batch * c * len;
        let out = self.dev.empty_f32(total);
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        unsafe {
            earvae_snake_beta_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                inp.as_arg(),
                act.exp_alpha.as_arg(),
                act.inv_exp_beta.as_arg(),
                out.as_arg(),
                total as u32,
                c as u32,
                len as u32,
            );
        }
        self.dev.record_launch();
        out
    }

    fn conv1d(
        &self,
        inp: &GpuBuffer,
        c: &GpuConv1d,
        batch: usize,
        len: usize,
    ) -> (GpuBuffer, usize) {
        let out_len = len + 2 * c.pad - c.dilation * (c.kernel - 1);
        let total = batch * c.out_c * out_len;
        let out = self.dev.empty_f32(total);
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        let dummy = c.b.as_ref().unwrap_or(inp);
        unsafe {
            earvae_conv1d_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                inp.as_arg(),
                c.w.as_arg(),
                dummy.as_arg(),
                out.as_arg(),
                total as u32,
                c.out_c as u32,
                c.in_c as u32,
                len as u32,
                out_len as u32,
                c.kernel as u32,
                c.dilation as u32,
                c.pad as u32,
                c.b.is_some(),
            );
        }
        self.dev.record_launch();
        (out, out_len)
    }

    fn conv_t1d(
        &self,
        inp: &GpuBuffer,
        c: &GpuConvT1d,
        batch: usize,
        len: usize,
    ) -> (GpuBuffer, usize) {
        let out_len = ((len - 1) * c.stride + c.kernel) - 2 * c.pad;
        let total = batch * c.out_c * out_len;
        let out = self.dev.empty_f32(total);
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        unsafe {
            earvae_conv_transpose1d_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                inp.as_arg(),
                c.w.as_arg(),
                c.b.as_arg(),
                out.as_arg(),
                total as u32,
                c.in_c as u32,
                c.out_c as u32,
                len as u32,
                out_len as u32,
                c.kernel as u32,
                c.stride as u32,
                c.pad as u32,
            );
        }
        self.dev.record_launch();
        (out, out_len)
    }

    fn linear(
        &self,
        x: &GpuBuffer,
        w: &GpuBuffer,
        b: Option<&GpuBuffer>,
        b_host: Option<&[f32]>,
        rows: usize,
        od: usize,
        id: usize,
    ) -> GpuBuffer {
        if let Some(ref session) = self.npu
            && rows >= 16
            && session.supports_f16_gemm()
            && dubu_npu::npu::lane::can_dispatch_lane(
                session,
                dubu_npu::npu::lane::NpuLaneKind::Audio,
                dubu_core::core::DType::F16,
            )
            && let Ok(x_h) = self.dev.read_f32(x)
            && x_h.len() == rows * id
        {
            // Cache transposed [K, N] FP16 weight inside NpuSession instead of reading & transposing every call.
            let w_key = (w as *const GpuBuffer as usize as u64)
                ^ ((od as u64).rotate_left(17))
                ^ ((id as u64).rotate_left(37));
            let expected_bytes = (od as u64).saturating_mul(id as u64).saturating_mul(2);
            let w_kn_opt = session
                .get_or_pin_f16_object(dubu_core::objects::ObjectId(w_key), expected_bytes, || {
                    let w_h = self.dev.read_f32(w).map_err(|e| e.to_string())?;
                    if w_h.len() != od * id {
                        return Err("ear_vae weight length mismatch".into());
                    }
                    let mut w_kn = vec![0u16; id * od];
                    for r in 0..od {
                        for c in 0..id {
                            w_kn[c * od + r] = half::f16::from_f32(w_h[r * id + c]).to_bits();
                        }
                    }
                    Ok(w_kn)
                })
                .ok()
                .flatten();
            if let Some(w_kn) = w_kn_opt
                && let Some(mut y) = try_earvae_linear_npu(session, &x_h, &w_kn, rows, od, id)
            {
                if let Some(bias) = b_host
                    && bias.len() == od
                {
                    for row in y.chunks_exact_mut(od) {
                        for (dst, &bv) in row.iter_mut().zip(bias) {
                            *dst += bv;
                        }
                    }
                } else if let Some(bias_buf) = b
                    && let Ok(bias) = self.dev.read_f32(bias_buf)
                    && bias.len() == od
                {
                    for row in y.chunks_exact_mut(od) {
                        for (dst, &bv) in row.iter_mut().zip(&bias) {
                            *dst += bv;
                        }
                    }
                }
                return self.dev.create_f32(&y);
            }
        }
        let total = rows * od;
        let out = self.dev.empty_f32(total);
        let wg = self.dev.cube_dim_1d(256);
        let (cx, cy) = grid_2d(total, wg);
        let dummy = b.unwrap_or(x);
        unsafe {
            earvae_linear_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(cx, cy, 1),
                CubeDim::new_1d(wg),
                x.as_arg(),
                w.as_arg(),
                dummy.as_arg(),
                out.as_arg(),
                rows as u32,
                od as u32,
                id as u32,
                b.is_some(),
            );
        }
        self.dev.record_launch();
        out
    }

    /// Decode normalized audio latents `[B, A, latent_dim]` on GPU to `[B, io_channels, A * hop_size]`.
    pub fn decode_gpu(&self, latents: &[f32], batch: usize, frames: usize) -> Result<Vec<f32>> {
        let dim = self.config.latent_dim;
        ensure!(
            latents.len() == batch * frames * dim,
            "latents len mismatch"
        );
        let rows = batch * frames;
        let total_lat = rows * dim;
        let wg = self.dev.cube_dim_1d(256);
        let (lx, ly) = grid_2d(total_lat, wg);

        let inp = self.dev.create_f32(latents);
        let x = self.dev.empty_f32(total_lat);
        unsafe {
            earvae_denorm_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(lx, ly, 1),
                CubeDim::new_1d(wg),
                inp.as_arg(),
                self.mean.as_arg(),
                self.std.as_arg(),
                x.as_arg(),
                total_lat as u32,
                dim as u32,
            );
        }
        self.dev.record_launch();

        let hd = self.config.transformer_dim_heads;
        let nh = dim / hd;
        let rot_dim = self.config.rot_dim();
        let inner = dim * self.config.ff_mult;
        let (cos_h, sin_h) = build_earvae_rope_tables(frames, rot_dim);
        let cos_buf = self.dev.create_f32(&cos_h);
        let sin_buf = self.dev.create_f32(&sin_h);
        let scale = 1.0 / (hd as f32).sqrt();

        for layer in &self.tr_layers {
            let xn = self.dev.empty_f32(total_lat);
            unsafe {
                earvae_layernorm_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(rows as u32, 1, 1),
                    CubeDim::new_1d(1),
                    x.as_arg(),
                    layer.pre_norm_gamma.as_arg(),
                    xn.as_arg(),
                    rows as u32,
                    dim as u32,
                    EAR_VAE_NORM_EPS,
                );
            }
            self.dev.record_launch();
            let qkv = self.linear(&xn, &layer.to_qkv, None, None, rows, 3 * dim, dim);
            let attn = self.dev.empty_f32(total_lat);
            unsafe {
                earvae_rope_mha_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(rows as u32, nh as u32, 1),
                    CubeDim::new_1d(1),
                    qkv.as_arg(),
                    cos_buf.as_arg(),
                    sin_buf.as_arg(),
                    attn.as_arg(),
                    batch as u32,
                    frames as u32,
                    nh as u32,
                    hd as u32,
                    rot_dim as u32,
                    scale,
                );
            }
            self.dev.record_launch();
            let ao = self.linear(&attn, &layer.to_out, None, None, rows, dim, dim);
            unsafe {
                earvae_add_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(lx, ly, 1),
                    CubeDim::new_1d(wg),
                    x.as_arg(),
                    ao.as_arg(),
                    total_lat as u32,
                );
            }
            self.dev.record_launch();

            let xf = self.dev.empty_f32(total_lat);
            unsafe {
                earvae_layernorm_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(rows as u32, 1, 1),
                    CubeDim::new_1d(1),
                    x.as_arg(),
                    layer.ff_norm_gamma.as_arg(),
                    xf.as_arg(),
                    rows as u32,
                    dim as u32,
                    EAR_VAE_NORM_EPS,
                );
            }
            self.dev.record_launch();
            let proj = self.linear(
                &xf,
                &layer.ff_proj_w,
                Some(&layer.ff_proj_b),
                Some(&layer.ff_proj_b_host),
                rows,
                2 * inner,
                dim,
            );
            let glu = self.dev.empty_f32(rows * inner);
            let (gx, gy) = grid_2d(rows * inner, wg);
            unsafe {
                earvae_glu_silu_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(gx, gy, 1),
                    CubeDim::new_1d(wg),
                    proj.as_arg(),
                    glu.as_arg(),
                    (rows * inner) as u32,
                    inner as u32,
                );
            }
            self.dev.record_launch();
            let fo = self.linear(
                &glu,
                &layer.ff_out_w,
                Some(&layer.ff_out_b),
                Some(&layer.ff_out_b_host),
                rows,
                dim,
                inner,
            );
            unsafe {
                earvae_add_kernel::launch_unchecked(
                    &self.dev.client,
                    CubeCount::Static(lx, ly, 1),
                    CubeDim::new_1d(wg),
                    x.as_arg(),
                    fo.as_arg(),
                    total_lat as u32,
                );
            }
            self.dev.record_launch();
        }

        // Transpose `[B, A, dim]` -> `[B, dim, A]`
        let h0 = self.dev.empty_f32(total_lat);
        unsafe {
            earvae_transpose_btd_to_bdt_kernel::launch_unchecked(
                &self.dev.client,
                CubeCount::Static(lx, ly, 1),
                CubeDim::new_1d(wg),
                x.as_arg(),
                h0.as_arg(),
                total_lat as u32,
                dim as u32,
                frames as u32,
            );
        }
        self.dev.record_launch();

        let (mut h, mut cur_t) = self.conv1d(&h0, &self.conv_in, batch, frames);
        let mut cur_c = self.conv_in.out_c;
        for blk in &self.blocks {
            let sa = self.snake(&h, &blk.act, batch, cur_c, cur_t);
            let (up, next_t) = self.conv_t1d(&sa, &blk.upsample, batch, cur_t);
            h = up;
            cur_c = blk.upsample.out_c;
            cur_t = next_t;
            let total_h = batch * cur_c * cur_t;
            let (hx, hy) = grid_2d(total_h, wg);
            for ru in &blk.res_units {
                let r1 = self.snake(&h, &ru.act, batch, cur_c, cur_t);
                let (c1, _) = self.conv1d(&r1, &ru.conv1, batch, cur_t);
                let r2 = self.snake(&c1, &ru.act, batch, cur_c, cur_t);
                let (c2, _) = self.conv1d(&r2, &ru.conv2, batch, cur_t);
                unsafe {
                    earvae_add_kernel::launch_unchecked(
                        &self.dev.client,
                        CubeCount::Static(hx, hy, 1),
                        CubeDim::new_1d(wg),
                        h.as_arg(),
                        c2.as_arg(),
                        total_h as u32,
                    );
                }
                self.dev.record_launch();
            }
        }
        let fa = self.snake(&h, &self.final_act, batch, cur_c, cur_t);
        let (out, _) = self.conv1d(&fa, &self.conv_out, batch, cur_t);
        self.dev
            .read_f32(&out)
            .map_err(|e| anyhow::anyhow!("read_f32 ear_vae: {e}"))
    }
}

/// Optional NPU `Audio` co-processing lane helper for EAR_VAE linear projections.
/// Returns `None` when NPU is unavailable or throttled so callers fall back cleanly to GPU.
pub fn try_earvae_linear_npu(
    session: &dubu_npu::npu::NpuSession,
    x_f32: &[f32],
    w_kn_f16: &[u16],
    batch: usize,
    rows: usize,
    cols: usize,
) -> Option<Vec<f32>> {
    dubu_npu::npu::lane::try_gemm_on_lane(
        session,
        dubu_npu::npu::lane::NpuLaneKind::Audio,
        x_f32,
        w_kn_f16,
        batch,
        rows,
        cols,
    )
}
