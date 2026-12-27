use cubecl::prelude::*;

use crate::kernels::backend::{Device, GpuBuffer};

const MAX_PLANES_PER_CUBE: usize = 32;

/// Numerically overflow-safe `tanh(x)` for CubeCL/WGSL (`exp(-2*|x|)` stays in `(0, 1]`).
#[cube]
pub(crate) fn tanh_safe(x: f32) -> f32 {
    let ax = f32::abs(x);
    let e = f32::exp(-2.0f32 * ax);
    let mag = (1.0f32 - e) / (1.0f32 + e);
    select(x < 0.0f32, -mag, mag)
}

#[cube]
pub(crate) fn relu_sqr_tanh_clamp_scalar(x: f32, limit: f32) -> f32 {
    if x <= 0.0f32 {
        0.0f32
    } else {
        let c = if limit > 0.0f32 {
            limit * tanh_safe(x / limit)
        } else {
            x
        };
        c * c
    }
}

#[cube(launch_unchecked)]
fn relu_sqr_tanh_clamp_inplace_kernel(buf: &mut [f32], total: u32, limit: f32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        buf[idx] = relu_sqr_tanh_clamp_scalar(buf[idx], limit);
    }
}

#[cube]
pub(crate) fn gelu_tanh_scalar(g: f32) -> f32 {
    let k = 0.797_884_6_f32; // sqrt(2 / pi)
    let inner = k * (g + 0.044715f32 * g * g * g);
    0.5f32 * g * (1.0f32 + tanh_safe(inner))
}

/// Fused SwiGLU: `out[i] = (gate[i] / (1.0 + exp(-gate[i]))) * up[i]`.
#[cube(launch_unchecked)]
fn fused_swiglu_kernel(gate: &[f32], up: &[f32], out: &mut [f32], total: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let g = gate[idx];
        let silu = g / (1.0f32 + f32::exp(-g));
        out[idx] = silu * up[idx];
    }
}

/// Vectorized `vec4` Fused SwiGLU (`total % 4 == 0`).
#[cube(launch_unchecked)]
fn fused_swiglu_vec4_kernel(
    gate: &[Vector<f32, Const<4>>],
    up: &[Vector<f32, Const<4>>],
    out: &mut [Vector<f32, Const<4>>],
    n_vec4: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (n_vec4 as usize) {
        let g = gate[idx];
        let u = up[idx];
        let mut r = Vector::<f32, Const<4>>::empty();
        #[unroll]
        for j in 0..4usize {
            let gj = g.extract(j);
            r.insert(j, (gj / (1.0f32 + f32::exp(-gj))) * u.extract(j));
        }
        out[idx] = r;
    }
}

/// Fused GeGLU (Gemma 4 tanh-GELU): `out[i] = gelu_tanh(gate[i]) * up[i]`.
#[cube(launch_unchecked)]
fn fused_geglu_kernel(gate: &[f32], up: &[f32], out: &mut [f32], total: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        out[idx] = gelu_tanh_scalar(gate[idx]) * up[idx];
    }
}

/// Vectorized `vec4` Fused GeGLU (`total % 4 == 0`).
#[cube(launch_unchecked)]
fn fused_geglu_vec4_kernel(
    gate: &[Vector<f32, Const<4>>],
    up: &[Vector<f32, Const<4>>],
    out: &mut [Vector<f32, Const<4>>],
    n_vec4: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (n_vec4 as usize) {
        let g = gate[idx];
        let u = up[idx];
        let mut r = Vector::<f32, Const<4>>::empty();
        #[unroll]
        for j in 0..4usize {
            r.insert(j, gelu_tanh_scalar(g.extract(j)) * u.extract(j));
        }
        out[idx] = r;
    }
}

/// Fused SwiGLU-OAI (MiniMax M3.1): clamped gate/up with alpha sigmoid and +1 bias on up.
#[cube(launch_unchecked)]
fn fused_swiglu_oai_kernel(
    gate: &[f32],
    up: &[f32],
    out: &mut [f32],
    total: u32,
    alpha: f32,
    limit: f32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let g = f32::min(gate[idx], limit);
        let u = f32::min(f32::max(up[idx], -limit), limit);
        let sig = 1.0f32 / (1.0f32 + f32::exp(-alpha * g));
        out[idx] = g * sig * (u + 1.0f32);
    }
}

/// Fused SwiGLU clamped (DeepSeek V4.1): `silu(min(gate, limit)) * clamp(up, -limit, limit)`.
#[cube(launch_unchecked)]
fn fused_swiglu_clamped_kernel(gate: &[f32], up: &[f32], out: &mut [f32], total: u32, limit: f32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let g = f32::min(gate[idx], limit);
        let u = f32::min(f32::max(up[idx], -limit), limit);
        let sig = 1.0f32 / (1.0f32 + f32::exp(-g));
        out[idx] = g * sig * u;
    }
}

/// Fused SiTU (Inkling 2): `beta * tanh(gate / beta) * sigmoid(gate) * lb_up`.
#[cube(launch_unchecked)]
fn fused_situ_kernel(
    gate: &[f32],
    up: &[f32],
    out: &mut [f32],
    total: u32,
    beta: f32,
    linear_beta: f32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let g = gate[idx];
        let u_raw = up[idx];
        let sig = 1.0f32 / (1.0f32 + f32::exp(-g));
        let act = beta * tanh_safe(g / beta) * sig;
        let u = select(
            linear_beta > 0.0f32,
            linear_beta * tanh_safe(u_raw / linear_beta),
            u_raw,
        );
        out[idx] = act * u;
    }
}

/// Attention output gating (Qwen 4 QSA, Inkling 2): `out[i] = x[i] * sigmoid(gate[i])`.
#[cube(launch_unchecked)]
fn sigmoid_mul_kernel(x: &[f32], gate: &[f32], out: &mut [f32], total: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let sig = 1.0f32 / (1.0f32 + f32::exp(-gate[idx]));
        out[idx] = x[idx] * sig;
    }
}

/// Gemma 4 / Inkling 2 logit softcapping in-place: `buf[i] = cap * tanh(buf[i] / cap)`.
#[cube(launch_unchecked)]
fn softcap_tanh_kernel(buf: &mut [f32], total: u32, stride: u32, valid: u32, cap: f32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let col = idx % (stride as usize);
        if col >= (valid as usize) {
            buf[idx] = -1.0e30f32;
        } else if cap > 0.0f32 {
            buf[idx] = cap * tanh_safe(buf[idx] / cap);
        }
    }
}

#[cube(launch_unchecked)]
fn scale_inplace_kernel(buf: &mut [f32], total: u32, scale: f32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        buf[idx] = buf[idx] * scale;
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn logit_multimax_kernel(
    buf: &mut [f32],
    total: u32,
    stride: u32,
    valid: u32,
    r0: f32,
    r1: f32,
    r2: f32,
    r3: f32,
    t0: f32,
    t1: f32,
    t2: f32,
    t3: f32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let col = idx % (stride as usize);
        if col < (valid as usize) {
            let l = buf[idx];
            let b0 = f32::max(0.0f32, r0 - l);
            let a1 = f32::max(0.0f32, l - r1);
            let b2 = f32::max(0.0f32, r2 - l);
            let a3 = f32::max(0.0f32, l - r3);
            buf[idx] = l + t0 * b0 + t1 * a1 + t2 * b2 * b2 + t3 * a3 * a3;
        } else {
            buf[idx] = f32::new(-1.0e30);
        }
    }
}

#[cube(launch_unchecked)]
fn silu_inplace_kernel(buf: &mut [f32], total: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let v = buf[idx];
        buf[idx] = v / (1.0f32 + f32::exp(-v));
    }
}

#[cube(launch_unchecked)]
fn silu_inplace_vec4_kernel(buf: &mut [Vector<f32, Const<4>>], n_vec4: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (n_vec4 as usize) {
        let v = buf[idx];
        let mut r = Vector::<f32, Const<4>>::empty();
        #[unroll]
        for j in 0..4usize {
            let vj = v.extract(j);
            r.insert(j, vj / (1.0f32 + f32::exp(-vj)));
        }
        buf[idx] = r;
    }
}

/// Gemma 4 PLE multiply: `out[i] = gelu_tanh(gate[i]) * x[i]`.
#[cube(launch_unchecked)]
fn gelu_tanh_mul_kernel(x: &[f32], gate: &[f32], out: &mut [f32], total: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        out[idx] = gelu_tanh_scalar(gate[idx]) * x[idx];
    }
}

/// Fused Gemma-4 PLE slice + GeLU-tanh gate multiply:
/// `out[row, col] = gelu_tanh(gate[row, col]) * ple_all[(row_offset + row) * tot_p + layer_offset + col]`.
#[cube(launch_unchecked)]
fn ple_gate_mul_kernel(
    ple_all: &[f32],
    gate: &[f32],
    out: &mut [f32],
    tot_p: u32,
    row_offset: u32,
    layer_offset: u32,
    pdim: u32,
    total: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (total as usize) {
        let p_u = pdim as usize;
        let row = idx / p_u;
        let col = idx % p_u;
        let ple_idx =
            ((row_offset as usize) + row) * (tot_p as usize) + (layer_offset as usize) + col;
        out[idx] = gelu_tanh_scalar(gate[idx]) * ple_all[ple_idx];
    }
}

/// Numerically stable row-wise softmax (used for MoE routing and sampling).
#[cube(launch_unchecked)]
fn softmax_rows_kernel(logits: &[f32], out: &mut [f32], cols: u32) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let mut local_max = f32::new(-1.0e30);
    let mut c = tid;
    while c < cols_usize {
        local_max = f32::max(local_max, logits[row_off + c]);
        c += cube_dim;
    }
    let plane_m = plane_max(local_max);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_m;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut row_max = f32::new(-1.0e30);
    for p in 0..n_planes {
        row_max = f32::max(row_max, shared[p]);
    }

    let mut local_sum = 0.0f32;
    let mut c2 = tid;
    while c2 < cols_usize {
        let e = f32::exp(logits[row_off + c2] - row_max);
        out[row_off + c2] = e;
        local_sum += e;
        c2 += cube_dim;
    }
    let plane_s = plane_sum(local_sum);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_s;
    }
    sync_cube();

    let mut row_sum = 0.0f32;
    for p in 0..n_planes {
        row_sum += shared[p];
    }
    let inv_sum = 1.0f32 / row_sum;

    let mut c3 = tid;
    while c3 < cols_usize {
        out[row_off + c3] = out[row_off + c3] * inv_sum;
        c3 += cube_dim;
    }
}

pub fn fused_swiglu(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    if total_elems >= 32768
        && total_elems.is_multiple_of(4)
        && gate.len.is_multiple_of(4)
        && up.len.is_multiple_of(4)
        && out.len.is_multiple_of(4)
    {
        let n_vec4 = (total_elems / 4) as u32;
        let cube_dim = 256u32;
        let cubes = n_vec4.div_ceil(cube_dim).max(1);
        unsafe {
            fused_swiglu_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_1d(cube_dim),
                gate.as_vec4_arg(),
                up.as_vec4_arg(),
                out.as_vec4_arg(),
                n_vec4,
            );
        }
        dev.record_launch();
        return;
    }
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        fused_swiglu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            gate.as_arg(),
            up.as_arg(),
            out.as_arg(),
            total_elems as u32,
        );
    }
    dev.record_launch();
}

pub fn softmax_rows(dev: &Device, logits: &GpuBuffer, out: &GpuBuffer, rows: usize, cols: usize) {
    let cube_dim = dev.cube_dim_1d(256);
    unsafe {
        softmax_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(cube_dim),
            logits.as_arg(),
            out.as_arg(),
            cols as u32,
        );
    }
    dev.record_launch();
}

pub fn fused_geglu(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    if total_elems >= 32768
        && total_elems.is_multiple_of(4)
        && gate.len.is_multiple_of(4)
        && up.len.is_multiple_of(4)
        && out.len.is_multiple_of(4)
    {
        let n_vec4 = (total_elems / 4) as u32;
        let cube_dim = 256u32;
        let cubes = n_vec4.div_ceil(cube_dim).max(1);
        unsafe {
            fused_geglu_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_1d(cube_dim),
                gate.as_vec4_arg(),
                up.as_vec4_arg(),
                out.as_vec4_arg(),
                n_vec4,
            );
        }
        dev.record_launch();
        return;
    }
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        fused_geglu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            gate.as_arg(),
            up.as_arg(),
            out.as_arg(),
            total_elems as u32,
        );
    }
    dev.record_launch();
}

pub fn fused_swiglu_oai(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
    alpha: f32,
    limit: f32,
) {
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        fused_swiglu_oai_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            gate.as_arg(),
            up.as_arg(),
            out.as_arg(),
            total_elems as u32,
            alpha,
            limit,
        );
    }
    dev.record_launch();
}

pub fn fused_swiglu_clamped(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
    limit: f32,
) {
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        fused_swiglu_clamped_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            gate.as_arg(),
            up.as_arg(),
            out.as_arg(),
            total_elems as u32,
            limit,
        );
    }
    dev.record_launch();
}

pub fn fused_situ(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
    beta: f32,
    linear_beta: f32,
) {
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        fused_situ_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            gate.as_arg(),
            up.as_arg(),
            out.as_arg(),
            total_elems as u32,
            beta,
            linear_beta,
        );
    }
    dev.record_launch();
}

pub fn sigmoid_mul(
    dev: &Device,
    x: &GpuBuffer,
    gate: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        sigmoid_mul_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            gate.as_arg(),
            out.as_arg(),
            total_elems as u32,
        );
    }
    dev.record_launch();
}

/// Fused `out = x * sigmoid(gate)` + Q8_1 block quantization (`CubeDim::new_1d(256)`, `cols % 32 == 0`).
#[cube(launch_unchecked)]
fn sigmoid_mul_q8_1_kernel(
    x: &[f32],
    gate: &[f32],
    out: &mut [f32],
    x_q8_qs: &mut [u32],
    x_q8_scales: &mut [f32],
    cols: u32,
    #[comptime] write_f32: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let blocks_per_row = cols_usize / 32usize;
    let n_iters = blocks_per_row.div_ceil(8usize);
    let blk_group = tid / 32usize;
    let blk_lane = tid % 32usize;
    let mut sh_vals = Shared::<[f32]>::new_slice(256usize);
    let mut sh_max = Shared::<[f32]>::new_slice(64usize);

    for it in 0..n_iters {
        let b = it * 8usize + blk_group;
        let active = b < blocks_per_row;
        let c_off = b * 32usize + blk_lane;
        let val = if active {
            let g = gate[row_off + c_off];
            let s = 1.0f32 / (1.0f32 + f32::exp(-g));
            let v = x[row_off + c_off] * s;
            if write_f32 {
                out[row_off + c_off] = v;
            }
            v
        } else {
            0.0f32
        };
        sh_vals[tid] = val;
        sync_cube();

        if blk_lane < 8usize {
            let base = blk_group * 32usize + blk_lane * 4usize;
            let m0 = f32::abs(sh_vals[base]);
            let m1 = f32::abs(sh_vals[base + 1usize]);
            let m2 = f32::abs(sh_vals[base + 2usize]);
            let m3 = f32::abs(sh_vals[base + 3usize]);
            sh_max[blk_group * 8usize + blk_lane] = f32::max(f32::max(m0, m1), f32::max(m2, m3));
        }
        sync_cube();

        if active && blk_lane < 8usize {
            let mbase = blk_group * 8usize;
            let mut amax = sh_max[mbase];
            #[unroll]
            for j in 1usize..8usize {
                amax = f32::max(amax, sh_max[mbase + j]);
            }
            let d = amax / 127.0f32;
            let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
            if blk_lane == 0usize {
                x_q8_scales[row * blocks_per_row + b] = d;
            }
            let base = blk_group * 32usize + blk_lane * 4usize;
            let q0 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q1 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 1usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q2 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 2usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let q3 = i32::cast_from(f32::clamp(
                f32::round(sh_vals[base + 3usize] * inv_d),
                -127.0f32,
                127.0f32,
            ));
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            x_q8_qs[(row * blocks_per_row + b) * 8usize + blk_lane] = packed;
        }
        sync_cube();
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sigmoid_mul_q8_1(
    dev: &Device,
    x: &GpuBuffer,
    gate: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32),
        "sigmoid_mul_q8_1 requires cols % 32 == 0"
    );
    let write_f32 = out_opt.is_some();
    let out = out_opt.unwrap_or(x);
    unsafe {
        sigmoid_mul_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(256),
            x.as_arg(),
            gate.as_arg(),
            out.as_arg(),
            x_q8_qs.as_arg(),
            x_q8_scales.as_arg(),
            cols as u32,
            write_f32,
        );
    }
    dev.record_launch();
}

/// Fused `out = act(x, gate)` + Q8_1 block quantization with integer block sums (`i32` in `u32`).
/// Zero-barrier, zero-shared-memory multi-CTA warp-32 path for devices with `plane_size_min >= 32`.
/// `is_swiglu = false` computes `x * sigmoid(gate)`; `is_swiglu = true` computes `silu(x) * gate`.
#[cube(launch_unchecked)]
fn gated_mul_q8_1_sums_warp32_kernel(
    x: &[f32],
    gate: &[f32],
    x_q8_qs: &mut [u32],
    x_q8_scales: &mut [f32],
    x_q8_sums: &mut [u32],
    cols: u32,
    #[comptime] is_swiglu: bool,
) {
    let row = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let blk_group = tid / 32usize;
    let lane32 = (tid % 32usize) as u32;
    let cols_usize = cols as usize;
    let blocks_per_row = cols_usize / 32usize;
    let b = (CUBE_POS_X as usize) * 8usize + blk_group;
    let active = b < blocks_per_row;
    let c_off = b * 32usize + (lane32 as usize);
    let row_off = row * cols_usize;

    let val = if active {
        if is_swiglu {
            let g = x[row_off + c_off];
            let s = g / (1.0f32 + f32::exp(-g));
            s * gate[row_off + c_off]
        } else {
            let g = gate[row_off + c_off];
            let s = 1.0f32 / (1.0f32 + f32::exp(-g));
            x[row_off + c_off] * s
        }
    } else {
        0.0f32
    };

    // XOR offsets 1..16 never cross bit 5, so this is exact on both plane_dim == 32 and 64.
    let mut amax = f32::abs(val);
    amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
    amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));

    let d = amax / 127.0f32;
    let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
    let q = i32::cast_from(f32::clamp(f32::round(val * inv_d), -127.0f32, 127.0f32));

    let mut q_sum = q;
    q_sum += plane_shuffle_xor(q_sum, 1u32);
    q_sum += plane_shuffle_xor(q_sum, 2u32);
    q_sum += plane_shuffle_xor(q_sum, 4u32);
    q_sum += plane_shuffle_xor(q_sum, 8u32);
    q_sum += plane_shuffle_xor(q_sum, 16u32);

    let b0 = u32::reinterpret(q) & 0xFFu32;
    let b1 = plane_shuffle_xor(b0, 1u32);
    let pair = b0 | (b1 << 8u32);
    let pair_hi = plane_shuffle_xor(pair, 2u32);

    if active {
        if lane32 == 0u32 {
            x_q8_scales[row * blocks_per_row + b] = d;
            x_q8_sums[row * blocks_per_row + b] = u32::reinterpret(q_sum);
        }
        if (lane32 % 4u32) == 0u32 {
            x_q8_qs[(row * blocks_per_row + b) * 8usize + (lane32 as usize) / 4usize] =
                pair | (pair_hi << 16u32);
        }
    }
}

/// Fused `out = act(x, gate)` + Q8_1 block quantization with integer block sums (`i32` in `u32`).
/// Multi-CTA fallback for devices with `plane_dim < 32` (e.g., Intel Xe3 SIMD16 / CPU).
/// `is_swiglu = false` computes `x * sigmoid(gate)`; `is_swiglu = true` computes `silu(x) * gate`.
#[cube(launch_unchecked)]
fn gated_mul_q8_1_sums_kernel(
    x: &[f32],
    gate: &[f32],
    x_q8_qs: &mut [u32],
    x_q8_scales: &mut [f32],
    x_q8_sums: &mut [u32],
    cols: u32,
    #[comptime] is_swiglu: bool,
) {
    let row = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cols_usize = cols as usize;
    let row_off = row * cols_usize;

    let blocks_per_row = cols_usize / 32usize;
    let blk_group = tid / 32usize;
    let blk_lane = tid % 32usize;
    let mut sh_vals = Shared::<[f32]>::new_slice(256usize);
    let mut sh_max = Shared::<[f32]>::new_slice(64usize);
    let mut sh_sum = Shared::<[i32]>::new_slice(64usize);

    let b = (CUBE_POS_X as usize) * 8usize + blk_group;
    let active = b < blocks_per_row;
    let c_off = b * 32usize + blk_lane;
    let val = if active {
        if is_swiglu {
            let g = x[row_off + c_off];
            let s = g / (1.0f32 + f32::exp(-g));
            s * gate[row_off + c_off]
        } else {
            let g = gate[row_off + c_off];
            let s = 1.0f32 / (1.0f32 + f32::exp(-g));
            x[row_off + c_off] * s
        }
    } else {
        0.0f32
    };
    sh_vals[tid] = val;
    sync_cube();

    if blk_lane < 8usize {
        let base = blk_group * 32usize + blk_lane * 4usize;
        let m0 = f32::abs(sh_vals[base]);
        let m1 = f32::abs(sh_vals[base + 1usize]);
        let m2 = f32::abs(sh_vals[base + 2usize]);
        let m3 = f32::abs(sh_vals[base + 3usize]);
        sh_max[blk_group * 8usize + blk_lane] = f32::max(f32::max(m0, m1), f32::max(m2, m3));
    }
    sync_cube();

    if blk_lane < 8usize {
        let mbase = blk_group * 8usize;
        let mut amax = sh_max[mbase];
        #[unroll]
        for j in 1usize..8usize {
            amax = f32::max(amax, sh_max[mbase + j]);
        }
        let d = amax / 127.0f32;
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        let base = blk_group * 32usize + blk_lane * 4usize;
        let q0 = i32::cast_from(f32::clamp(
            f32::round(sh_vals[base] * inv_d),
            -127.0f32,
            127.0f32,
        ));
        let q1 = i32::cast_from(f32::clamp(
            f32::round(sh_vals[base + 1usize] * inv_d),
            -127.0f32,
            127.0f32,
        ));
        let q2 = i32::cast_from(f32::clamp(
            f32::round(sh_vals[base + 2usize] * inv_d),
            -127.0f32,
            127.0f32,
        ));
        let q3 = i32::cast_from(f32::clamp(
            f32::round(sh_vals[base + 3usize] * inv_d),
            -127.0f32,
            127.0f32,
        ));
        sh_sum[blk_group * 8usize + blk_lane] = q0 + q1 + q2 + q3;
        if active {
            if blk_lane == 0usize {
                x_q8_scales[row * blocks_per_row + b] = d;
            }
            let packed = (u32::reinterpret(q0) & 0xFFu32)
                | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
                | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
                | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
            x_q8_qs[(row * blocks_per_row + b) * 8usize + blk_lane] = packed;
        }
    }
    sync_cube();
    if active && blk_lane == 0usize {
        let sbase = blk_group * 8usize;
        let mut qsum = sh_sum[sbase];
        #[unroll]
        for j in 1usize..8usize {
            qsum += sh_sum[sbase + j];
        }
        x_q8_sums[row * blocks_per_row + b] = u32::reinterpret(qsum);
    }
}

/// Fused `x * sigmoid(gate)` -> Q8_1 `(qs, scales, sums)` (`cols % 32 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn sigmoid_mul_q8_1_sums(
    dev: &Device,
    x: &GpuBuffer,
    gate: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32),
        "sigmoid_mul_q8_1_sums requires cols % 32 == 0"
    );
    let blocks_per_row = cols / 32;
    let grid_x = blocks_per_row.div_ceil(8).max(1) as u32;
    if dev.plane_size_min >= 32 && dev.profile.plane_dim >= 32 {
        unsafe {
            gated_mul_q8_1_sums_warp32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, rows as u32, 1),
                CubeDim::new_1d(256),
                x.as_arg(),
                gate.as_arg(),
                x_q8_qs.as_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                cols as u32,
                false,
            );
        }
    } else {
        unsafe {
            gated_mul_q8_1_sums_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, rows as u32, 1),
                CubeDim::new_1d(256),
                x.as_arg(),
                gate.as_arg(),
                x_q8_qs.as_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                cols as u32,
                false,
            );
        }
    }
    dev.record_launch();
}

/// Fused `silu(gate) * up` -> Q8_1 `(qs, scales, sums)` (`cols % 32 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn fused_swiglu_q8_1_sums(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
) {
    assert!(
        cols.is_multiple_of(32),
        "fused_swiglu_q8_1_sums requires cols % 32 == 0"
    );
    let blocks_per_row = cols / 32;
    let grid_x = blocks_per_row.div_ceil(8).max(1) as u32;
    if dev.plane_size_min >= 32 && dev.profile.plane_dim >= 32 {
        unsafe {
            gated_mul_q8_1_sums_warp32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, rows as u32, 1),
                CubeDim::new_1d(256),
                gate.as_arg(),
                up.as_arg(),
                x_q8_qs.as_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                cols as u32,
                true,
            );
        }
    } else {
        unsafe {
            gated_mul_q8_1_sums_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(grid_x, rows as u32, 1),
                CubeDim::new_1d(256),
                gate.as_arg(),
                up.as_arg(),
                x_q8_qs.as_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                cols as u32,
                true,
            );
        }
    }
    dev.record_launch();
}

pub fn gelu_tanh_mul(
    dev: &Device,
    x: &GpuBuffer,
    gate: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        gelu_tanh_mul_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            gate.as_arg(),
            out.as_arg(),
            total_elems as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
pub fn ple_gate_mul(
    dev: &Device,
    ple_all: &GpuBuffer,
    gate: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    tot_p: usize,
    row_offset: usize,
    layer_offset: usize,
    pdim: usize,
) {
    let total_elems = batch * pdim;
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        ple_gate_mul_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            ple_all.as_arg(),
            gate.as_arg(),
            out.as_arg(),
            tot_p as u32,
            row_offset as u32,
            layer_offset as u32,
            pdim as u32,
            total_elems as u32,
        );
    }
    dev.record_launch();
}

pub fn softcap_tanh(dev: &Device, buf: &GpuBuffer, total_elems: usize, cap: f32) {
    softcap_masked(dev, buf, total_elems, total_elems, cap);
}

/// Softcap valid logits and exclude the padded tail from sampling in one launch.
pub fn softcap_masked(dev: &Device, buf: &GpuBuffer, total_elems: usize, valid: usize, cap: f32) {
    softcap_masked_batched(dev, buf, 1, total_elems, valid, cap);
}

/// Softcap valid logits and exclude the padded tail across `[batch, stride]` in one launch.
pub fn softcap_masked_batched(
    dev: &Device,
    buf: &GpuBuffer,
    batch: usize,
    stride: usize,
    valid: usize,
    cap: f32,
) {
    let total_elems = batch * stride;
    if total_elems == 0 {
        return;
    }
    assert!(valid <= stride && total_elems <= buf.len);
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        softcap_tanh_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            buf.as_arg(),
            total_elems as u32,
            stride as u32,
            valid as u32,
            cap,
        );
    }
    dev.record_launch();
}

pub fn scale_inplace(dev: &Device, buf: &GpuBuffer, total_elems: usize, scale: f32) {
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        scale_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            buf.as_arg(),
            total_elems as u32,
            scale,
        );
    }
    dev.record_launch();
}

pub fn silu_inplace(dev: &Device, buf: &GpuBuffer, total_elems: usize) {
    if total_elems >= 32768 && total_elems.is_multiple_of(4) && buf.len.is_multiple_of(4) {
        let n_vec4 = (total_elems / 4) as u32;
        let cube_dim = 256u32;
        let cubes = n_vec4.div_ceil(cube_dim).max(1);
        unsafe {
            silu_inplace_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_1d(cube_dim),
                buf.as_vec4_arg(),
                n_vec4,
            );
        }
        dev.record_launch();
        return;
    }
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        silu_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            buf.as_arg(),
            total_elems as u32,
        );
    }
    dev.record_launch();
}

/// Apply ERNIE 5.5 MultiMax logit transform in-place across `[batch, stride]`
/// and mask `col >= valid` padding entries to `-1e30`.
pub fn logit_multimax_inplace(
    dev: &Device,
    buf: &GpuBuffer,
    batch: usize,
    stride: usize,
    valid: usize,
    ranges: [f32; 4],
    ts: [f32; 4],
) {
    let total_elems = batch * stride;
    if total_elems == 0 {
        return;
    }
    assert!(valid <= stride && total_elems <= buf.len);
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        logit_multimax_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            buf.as_arg(),
            total_elems as u32,
            stride as u32,
            valid as u32,
            ranges[0],
            ranges[1],
            ranges[2],
            ranges[3],
            ts[0],
            ts[1],
            ts[2],
            ts[3],
        );
    }
    dev.record_launch();
}

/// Apply tanh-clamped squared ReLU in-place: `x <= 0 ? 0 : (limit * tanh(x / limit))^2`.
pub fn relu_sqr_tanh_clamp_inplace(dev: &Device, buf: &GpuBuffer, total_elems: usize, limit: f32) {
    if total_elems == 0 {
        return;
    }
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        relu_sqr_tanh_clamp_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            buf.as_arg(),
            total_elems as u32,
            limit,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn relu_sqr_tanh_clamp_fwht_q8_1_blocksum_kernel(
    buf: &[f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    q8_sums: &mut [u32],
    n_blocks: u32,
    limit: f32,
) {
    let blk = (CUBE_POS_X * 4u32 + PLANE_POS) as usize;
    if blk >= (n_blocks as usize) {
        terminate!();
    }
    let lane = UNIT_POS_PLANE as usize;
    let val = relu_sqr_tanh_clamp_scalar(buf[blk * 32usize + lane], limit);
    let rot = crate::kernels::norm::shuffle_fwht32_lane(val, lane as u32);
    crate::kernels::hyperconn::quantize_subblock32_q8_1_inner(
        rot, true, lane, blk, 0usize, 1usize, q8_qs, q8_scales, q8_sums, true,
    );
}

/// Fused tanh-clamped squared ReLU + block-32 FWHT + `Q8_1_BlockSum` quantization (`batch == 1` Wave32).
pub fn relu_sqr_tanh_clamp_fwht_q8_1_blocksum(
    dev: &Device,
    buf: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    total_elems: usize,
    limit: f32,
) {
    if total_elems == 0 {
        return;
    }
    assert!(
        total_elems.is_multiple_of(32) && dev.has_fixed_plane_dim(32),
        "relu_sqr_tanh_clamp_fwht_q8_1_blocksum requires total_elems%32==0 and Wave32"
    );
    let n_blocks = total_elems / 32;
    let cubes = (n_blocks as u32).div_ceil(4);
    unsafe {
        relu_sqr_tanh_clamp_fwht_q8_1_blocksum_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(128),
            buf.as_arg(),
            q8_qs.as_arg(),
            q8_scales.as_arg(),
            q8_sums.as_arg(),
            n_blocks as u32,
            limit,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn sigmoid_mul_fwht_kernel(x: &[f32], gate: &[f32], out: &mut [f32], n_blocks: u32) {
    let tid = UNIT_POS_X as usize;
    let blk_in_cube = tid / 32usize;
    let lane32 = (tid % 32usize) as u32;
    let blk = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize / 32usize) + blk_in_cube;
    if blk >= (n_blocks as usize) {
        terminate!();
    }
    let idx = blk * 32usize + (lane32 as usize);
    let val = x[idx] / (1.0f32 + f32::exp(-gate[idx]));
    out[idx] = crate::kernels::norm::shuffle_fwht32_lane(val, lane32);
}

/// Fused attention output gating + block-32 FWHT (`out = FWHT32(x * sigmoid(gate))`).
/// Safe in-place when `out` aliases `x`. Works on Wave32 and Wave64 (`plane_dim >= 32`);
/// falls back to separate `sigmoid_mul` + `fwht_rows_block32` on smaller planes or unaligned sizes.
pub fn sigmoid_mul_fwht(
    dev: &Device,
    x: &GpuBuffer,
    gate: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    if total_elems == 0 {
        return;
    }
    if dev.profile.plane_dim < 32 || !total_elems.is_multiple_of(32) {
        sigmoid_mul(dev, x, gate, out, total_elems);
        crate::kernels::quant::fwht_rows_block32(dev, out, out, total_elems);
        return;
    }
    let n_blocks = total_elems / 32;
    let cube_dim = dev.cube_dim_1d(128).max(32);
    let blocks_per_cube = (cube_dim / 32).max(1);
    let cubes = (n_blocks as u32).div_ceil(blocks_per_cube);
    unsafe {
        sigmoid_mul_fwht_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            gate.as_arg(),
            out.as_arg(),
            n_blocks as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn fused_swiglu_fwht_kernel(gate: &[f32], up: &[f32], out: &mut [f32], n_blocks: u32) {
    let tid = UNIT_POS_X as usize;
    let blk_in_cube = tid / 32usize;
    let lane32 = (tid % 32usize) as u32;
    let blk = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize / 32usize) + blk_in_cube;
    if blk >= (n_blocks as usize) {
        terminate!();
    }
    let idx = blk * 32usize + (lane32 as usize);
    let g = gate[idx];
    let val = (g / (1.0f32 + f32::exp(-g))) * up[idx];
    out[idx] = crate::kernels::norm::shuffle_fwht32_lane(val, lane32);
}

/// Fused SwiGLU + block-32 FWHT (`out = FWHT32(silu(gate) * up)`).
/// Safe in-place when `out` aliases `gate`. Works on Wave32 and Wave64 (`plane_dim >= 32`);
/// falls back to separate `fused_swiglu` + `fwht_rows_block32` on smaller planes or unaligned sizes.
pub fn fused_swiglu_fwht(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    if total_elems == 0 {
        return;
    }
    if dev.profile.plane_dim < 32 || !total_elems.is_multiple_of(32) {
        fused_swiglu(dev, gate, up, out, total_elems);
        crate::kernels::quant::fwht_rows_block32(dev, out, out, total_elems);
        return;
    }
    let n_blocks = total_elems / 32;
    let cube_dim = dev.cube_dim_1d(128).max(32);
    let blocks_per_cube = (cube_dim / 32).max(1);
    let cubes = (n_blocks as u32).div_ceil(blocks_per_cube);
    unsafe {
        fused_swiglu_fwht_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            gate.as_arg(),
            up.as_arg(),
            out.as_arg(),
            n_blocks as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn fused_swiglu_post_clamped_kernel(
    gate: &[f32],
    up: &[f32],
    out: &mut [f32],
    total_elems: u32,
    limit: f32,
) {
    let idx = ABSOLUTE_POS;
    if idx < (total_elems as usize) {
        let g = gate[idx];
        let sg = g / (1.0f32 + f32::exp(-g));
        let gc = f32::min(sg, limit);
        let uc = f32::max(f32::min(up[idx], limit), -limit);
        out[idx] = gc * uc;
    }
}

/// Fused post-SiLU clamped SwiGLU: `min(silu(gate), limit) * clamp(up, -limit, limit)`.
pub fn fused_swiglu_post_clamped(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
    limit: f32,
) {
    if total_elems == 0 {
        return;
    }
    if limit <= 0.0 {
        fused_swiglu(dev, gate, up, out, total_elems);
        return;
    }
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        fused_swiglu_post_clamped_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            gate.as_arg(),
            up.as_arg(),
            out.as_arg(),
            total_elems as u32,
            limit,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn mul_head_sigmoid_gate_kernel(
    x: &[f32],
    gate_logits: &[f32],
    out: &mut [f32],
    n_heads: u32,
    head_dim: u32,
    total_elems: u32,
) {
    let idx = ABSOLUTE_POS;
    if idx < (total_elems as usize) {
        let hd = head_dim as usize;
        let nh = n_heads as usize;
        let head_row = idx / hd;
        let t = head_row / nh;
        let h = head_row % nh;
        let g = 1.0f32 / (1.0f32 + f32::exp(-gate_logits[t * nh + h]));
        out[idx] = x[idx] * g;
    }
}

/// Head-wise sigmoid gating: `out[t, h, d] = x[t, h, d] * sigmoid(gate_logits[t, h])`.
pub fn mul_head_sigmoid_gate(
    dev: &Device,
    x: &GpuBuffer,
    gate_logits: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let total_elems = batch * n_heads * head_dim;
    if total_elems == 0 {
        return;
    }
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        mul_head_sigmoid_gate_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            gate_logits.as_arg(),
            out.as_arg(),
            n_heads as u32,
            head_dim as u32,
            total_elems as u32,
        );
    }
    dev.record_launch();
}
