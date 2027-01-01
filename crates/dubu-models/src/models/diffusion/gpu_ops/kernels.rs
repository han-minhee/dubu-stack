use cubecl::prelude::*;

use dubu_kernels::kernels::attention::bidirectional_flash_attention;
use dubu_kernels::kernels::{Device, GpuBuffer, activation};

use super::{MAX_PLANES_PER_CUBE, SAFE_ELEM_CHUNK};

pub fn grid_2d(total: usize, wg: u32) -> (u32, u32) {
    let wg_u64 = u64::from(wg.max(1));
    let cubes = (total as u64).div_ceil(wg_u64).max(1);
    let cx = cubes.min(65535);
    let cy = cubes.div_ceil(cx);
    assert!(
        cy <= 65535,
        "grid_2d overflow: total={total}, wg={wg} yields ({cx}, {cy}) > 65535x65535"
    );
    (cx as u32, cy as u32)
}

pub fn norm_cube_dim(dev: &Device, cols: usize) -> u32 {
    let p = dev.profile.plane_dim.max(1);
    let desired = (cols as u32).min(256).max(p);
    (desired.div_ceil(p) * p).min(dev.max_units_per_cube).max(p)
}

#[cube(launch_unchecked)]
fn add_bias_rows_kernel(buf: &mut [f32], bias: &[f32], total: u32, cols: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let c = idx % (cols as usize);
        buf[idx] += bias[c];
    }
}

/// Add a `[cols]` bias vector to every row of a `[rows, cols]` buffer in-place.
pub fn add_bias_rows(dev: &Device, buf: &GpuBuffer, bias: &GpuBuffer, rows: usize, cols: usize) {
    let total = rows * cols;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        add_bias_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            buf.as_arg(),
            bias.as_arg(),
            total as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn add_inplace_kernel(dst: &mut [f32], src: &[f32], total: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        dst[idx] += src[idx];
    }
}

/// In-place elementwise addition `dst[i] += src[i]`.
pub fn add_inplace_gpu(dev: &Device, dst: &GpuBuffer, src: &GpuBuffer, total: usize) {
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        add_inplace_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            dst.as_arg(),
            src.as_arg(),
            total as u32,
        );
    }
    dev.record_launch();
}

/// Fused weighted RMSNorm + optional adaLN modulation:
/// `out[r, c] = (x[r, c] * inv_rms * weight[c]) * (1.0 + scale[m_off + c]) + shift[m_off + c]`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn rms_norm_modulate_kernel(
    x: &[f32],
    weight: &[f32],
    scale: &[f32],
    shift: &[f32],
    out: &mut [f32],
    cols: u32,
    eps: f32,
    #[comptime] broadcast_mod: bool,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let row_off = row * cols_u;
    let mut mod_off = 0usize;
    if !broadcast_mod {
        mod_off = row_off;
    }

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
        let normed = x[row_off + c2] * inv_rms * weight[c2];
        out[row_off + c2] = normed * (1.0f32 + scale[mod_off + c2]) + shift[mod_off + c2];
        c2 += cube_dim;
    }
}

/// Launch fused weighted RMSNorm + adaLN modulation `(1 + scale) * rms_norm(x, w) + shift`.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_modulate_gpu(
    dev: &Device,
    x: &GpuBuffer,
    weight: &GpuBuffer,
    scale: &GpuBuffer,
    shift: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    eps: f32,
    broadcast_mod: bool,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let dim = norm_cube_dim(dev, cols);
    unsafe {
        rms_norm_modulate_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(dim),
            x.as_arg(),
            weight.as_arg(),
            scale.as_arg(),
            shift.as_arg(),
            out.as_arg(),
            cols as u32,
            eps,
            broadcast_mod,
        );
    }
    dev.record_launch();
}

/// Fused affine-less LayerNorm + two-stream (txt / img) broadcast modulation for single-stream
/// Flux-3 blocks where rows `< txt_len` use `(txt_scale, txt_shift)` and rows `>= txt_len` use
/// `(img_scale, img_shift)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn layer_norm_dual_stream_modulate_kernel(
    x: &[f32],
    txt_scale: &[f32],
    txt_shift: &[f32],
    img_scale: &[f32],
    img_shift: &[f32],
    out: &mut [f32],
    txt_len: u32,
    cols: u32,
    eps: f32,
) {
    let row = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let cols_u = cols as usize;
    let row_off = row * cols_u;
    let is_txt = row < (txt_len as usize);

    let mut local_sum = 0.0f32;
    let mut c = tid;
    while c < cols_u {
        local_sum += x[row_off + c];
        c += cube_dim;
    }
    let plane_s = plane_sum(local_sum);
    let mut shared = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared[PLANE_POS as usize] = plane_s;
    }
    sync_cube();

    let n_planes = cube_dim / (PLANE_DIM as usize);
    let mut total_sum = 0.0f32;
    for p in 0..n_planes {
        total_sum += shared[p];
    }
    let mean = total_sum / f32::cast_from(cols);

    let mut local_var = 0.0f32;
    let mut c2 = tid;
    while c2 < cols_u {
        let d = x[row_off + c2] - mean;
        local_var += d * d;
        c2 += cube_dim;
    }
    let plane_v = plane_sum(local_var);
    let mut shared_var = Shared::<[f32]>::new_slice(MAX_PLANES_PER_CUBE);
    if UNIT_POS_PLANE == 0u32 {
        shared_var[PLANE_POS as usize] = plane_v;
    }
    sync_cube();

    let mut total_var = 0.0f32;
    for p in 0..n_planes {
        total_var += shared_var[p];
    }
    let inv_std = 1.0f32 / f32::sqrt(total_var / f32::cast_from(cols) + eps);

    let mut c3 = tid;
    while c3 < cols_u {
        let norm = (x[row_off + c3] - mean) * inv_std;
        let sc = select(is_txt, txt_scale[c3], img_scale[c3]);
        let sh = select(is_txt, txt_shift[c3], img_shift[c3]);
        out[row_off + c3] = norm * (1.0f32 + sc) + sh;
        c3 += cube_dim;
    }
}

/// Launch two-stream affine-less LayerNorm + adaLN modulation for joint `[txt, img]` sequences.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_dual_stream_modulate_gpu(
    dev: &Device,
    x: &GpuBuffer,
    txt_scale: &GpuBuffer,
    txt_shift: &GpuBuffer,
    img_scale: &GpuBuffer,
    img_shift: &GpuBuffer,
    out: &GpuBuffer,
    total_rows: usize,
    txt_len: usize,
    cols: usize,
    eps: f32,
) {
    if total_rows == 0 || cols == 0 {
        return;
    }
    let dim = norm_cube_dim(dev, cols);
    unsafe {
        layer_norm_dual_stream_modulate_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_rows as u32, 1, 1),
            CubeDim::new_1d(dim),
            x.as_arg(),
            txt_scale.as_arg(),
            txt_shift.as_arg(),
            img_scale.as_arg(),
            img_shift.as_arg(),
            out.as_arg(),
            txt_len as u32,
            cols as u32,
            eps,
        );
    }
    dev.record_launch();
}

/// In-place two-stream gated residual add on `[txt, img]`:
/// rows `< txt_len` use `txt_gate`, rows `>= txt_len` use `img_gate`.
#[cube(launch_unchecked)]
fn residual_dual_stream_gated_add_kernel(
    x: &mut [f32],
    txt_gate: &[f32],
    img_gate: &[f32],
    y: &[f32],
    total: u32,
    txt_len: u32,
    cols: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let cols_u = cols as usize;
        let row = idx / cols_u;
        let col = idx % cols_u;
        let g = select(row < (txt_len as usize), txt_gate[col], img_gate[col]);
        x[idx] += g * y[idx];
    }
}

/// Launch in-place two-stream gated residual update on `[txt, img]`.
#[allow(clippy::too_many_arguments)]
pub fn residual_dual_stream_gated_add_gpu(
    dev: &Device,
    x: &GpuBuffer,
    txt_gate: &GpuBuffer,
    img_gate: &GpuBuffer,
    y: &GpuBuffer,
    total_rows: usize,
    txt_len: usize,
    cols: usize,
) {
    let total = total_rows * cols;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        residual_dual_stream_gated_add_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            x.as_arg(),
            txt_gate.as_arg(),
            img_gate.as_arg(),
            y.as_arg(),
            total as u32,
            txt_len as u32,
            cols as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn split_qkv_kernel(
    qkv: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    total: u32,
    attn_dim: u32,
) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let d = attn_dim as usize;
        let tok = idx / d;
        let col = idx % d;
        let base = tok * 3usize * d;
        q[idx] = qkv[base + col];
        k[idx] = qkv[base + d + col];
        v[idx] = qkv[base + 2usize * d + col];
    }
}

/// Split interleaved `[seq, 3 * attn_dim]` QKV projection into contiguous `q, k, v` `[seq, attn_dim]`.
pub fn split_qkv_gpu(
    dev: &Device,
    qkv: &GpuBuffer,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    seq_len: usize,
    attn_dim: usize,
) {
    let total = seq_len * attn_dim;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        split_qkv_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            qkv.as_arg(),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            total as u32,
            attn_dim as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn split_gate_up_swiglu_kernel(fc1: &[f32], out: &mut [f32], total: u32, inner: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        let d = inner as usize;
        let tok = idx / d;
        let col = idx % d;
        let row_base = tok * 2usize * d;
        let g = fc1[row_base + col];
        let u = fc1[row_base + d + col];
        let silu = g / (1.0f32 + f32::exp(-g));
        out[idx] = silu * u;
    }
}

/// Split `[seq, 2 * inner]` (`[gate | up]` per row) and compute `silu(gate) * up` into `[seq, inner]`.
pub fn split_gate_up_swiglu_gpu(
    dev: &Device,
    fc1_out: &GpuBuffer,
    out: &GpuBuffer,
    seq_len: usize,
    inner: usize,
) {
    let total = seq_len * inner;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        split_gate_up_swiglu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            fc1_out.as_arg(),
            out.as_arg(),
            total as u32,
            inner as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]

fn concat_rows_kernel(a: &[f32], b: &[f32], out: &mut [f32], elems_a: u32, total_elems: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_elems as usize) {
        let ea = elems_a as usize;
        if idx < ea {
            out[idx] = a[idx];
        } else {
            out[idx] = b[idx - ea];
        }
    }
}

/// Concatenate `[rows_a, cols]` and `[rows_b, cols]` into `[rows_a + rows_b, cols]` on GPU.
pub fn concat_rows_gpu(
    dev: &Device,
    a: &GpuBuffer,
    b: &GpuBuffer,
    out: &GpuBuffer,
    rows_a: usize,
    rows_b: usize,
    cols: usize,
) {
    let elems_a = rows_a * cols;
    let total = (rows_a + rows_b) * cols;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        concat_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            a.as_arg(),
            b.as_arg(),
            out.as_arg(),
            elems_a as u32,
            total as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn split_rows_kernel(joint: &[f32], a: &mut [f32], b: &mut [f32], elems_a: u32, total_elems: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total_elems as usize) {
        let ea = elems_a as usize;
        if idx < ea {
            a[idx] = joint[idx];
        } else {
            b[idx - ea] = joint[idx];
        }
    }
}

/// Split `[rows_a + rows_b, cols]` into `a: [rows_a, cols]` and `b: [rows_b, cols]` on GPU.
pub fn split_rows_gpu(
    dev: &Device,
    joint: &GpuBuffer,
    a: &GpuBuffer,
    b: &GpuBuffer,
    rows_a: usize,
    rows_b: usize,
    cols: usize,
) {
    let elems_a = rows_a * cols;
    let total = (rows_a + rows_b) * cols;
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        split_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            joint.as_arg(),
            a.as_arg(),
            b.as_arg(),
            elems_a as u32,
            total as u32,
        );
    }
    dev.record_launch();
}

/// Portable exact online-softmax bidirectional SDPA kernel supporting arbitrary `head_dim`
/// and GQA (`n_heads % n_kv_heads == 0`). Used as fallback for tiny test dimensions
/// (`head_dim != 64 && head_dim != 128`); real DiT / VAE dimensions (`head_dim in {64, 128}`)
/// dispatch directly to `kernels::attention::bidirectional_flash_attention` (WMMA / hiprtc).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn bidirectional_sdpa_general_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    m_q: u32,
    m_kv: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
) {
    let qi = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let d = UNIT_POS_X as usize;
    let hd = head_dim as usize;
    if qi < (m_q as usize) && h < (n_heads as usize) && d < hd {
        let nh = n_heads as usize;
        let nkv = n_kv_heads as usize;
        let group = nh / nkv;
        let kv_h = h / group;
        let q_base = (qi * nh + h) * hd;

        let mut m_run = f32::new(-1.0e30);
        let mut l_run = f32::new(0.0);
        let mut acc = f32::new(0.0);

        for ki in 0..(m_kv as usize) {
            let k_base = (ki * nkv + kv_h) * hd;
            let mut dot = f32::new(0.0);
            for c in 0..hd {
                dot += q[q_base + c] * k[k_base + c];
            }
            let s = dot * scale;
            let m_new = f32::max(m_run, s);
            let alpha = select(
                m_run > f32::new(-1.0e29),
                f32::exp(m_run - m_new),
                f32::new(0.0),
            );
            let p = f32::exp(s - m_new);
            acc = acc * alpha + p * v[k_base + d];
            l_run = l_run * alpha + p;
            m_run = m_new;
        }

        let inv_l = select(l_run > f32::new(0.0), f32::new(1.0) / l_run, f32::new(0.0));
        out[q_base + d] = acc * inv_l;
    }
}

/// GPU bidirectional attention supporting both MHA and GQA (`n_heads % n_kv_heads == 0`).
///
/// Dispatches `kernels::attention::bidirectional_flash_attention` (WMMA / hiprtc FlashAttention-2)
/// for all production `head_dim in {64, 128}` and falls back to `bidirectional_sdpa_general_kernel`
/// for small synthetic test head dimensions.
#[allow(clippy::too_many_arguments)]
pub fn bidirectional_attention_gpu(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &GpuBuffer,
    m_q: usize,
    m_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) {
    if m_q == 0 || m_kv == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    if head_dim == 64 || head_dim == 128 {
        bidirectional_flash_attention(
            dev, q, k, v, out, m_q, m_kv, n_heads, n_kv_heads, head_dim, scale,
        );
        return;
    }
    let dim = (head_dim as u32)
        .max(dev.profile.plane_dim.min(32))
        .min(dev.max_units_per_cube);
    unsafe {
        bidirectional_sdpa_general_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(m_q as u32, n_heads as u32, 1),
            CubeDim::new_1d(dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            out.as_arg(),
            m_q as u32,
            m_kv as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            scale,
        );
    }
    dev.record_launch();
}

/// Chunk-safe wrapper around `kernels::activation::fused_swiglu` for arbitrary DiT tensor sizes.
pub fn fused_swiglu_chunked(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    let mut off = 0usize;
    while off < total_elems {
        let n = (total_elems - off).min(SAFE_ELEM_CHUNK);
        activation::fused_swiglu(
            dev,
            &gate.slice_elems(off, n),
            &up.slice_elems(off, n),
            &out.slice_elems(off, n),
            n,
        );
        off += n;
    }
}

/// Chunk-safe wrapper around `kernels::activation::sigmoid_mul` for arbitrary DiT tensor sizes.
pub fn sigmoid_mul_chunked(
    dev: &Device,
    x: &GpuBuffer,
    gate: &GpuBuffer,
    out: &GpuBuffer,
    total_elems: usize,
) {
    let mut off = 0usize;
    while off < total_elems {
        let n = (total_elems - off).min(SAFE_ELEM_CHUNK);
        activation::sigmoid_mul(
            dev,
            &x.slice_elems(off, n),
            &gate.slice_elems(off, n),
            &out.slice_elems(off, n),
            n,
        );
        off += n;
    }
}

#[cube(launch_unchecked)]
fn sub_kernel(a: &[f32], b: &[f32], out: &mut [f32], total: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        out[idx] = a[idx] - b[idx];
    }
}

/// Elementwise subtraction `out[i] = a[i] - b[i]` on GPU (2D-grid-safe).
pub fn sub_gpu(dev: &Device, a: &GpuBuffer, b: &GpuBuffer, out: &GpuBuffer, total: usize) {
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        sub_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            a.as_arg(),
            b.as_arg(),
            out.as_arg(),
            total as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn copy_kernel(src: &[f32], dst: &mut [f32], total: u32) {
    let idx =
        (CUBE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X + CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X) as usize;
    if idx < (total as usize) {
        dst[idx] = src[idx];
    }
}

/// GPU buffer copy `dst[0..total] = src[0..total]` (2D-grid-safe).
pub fn copy_gpu(dev: &Device, src: &GpuBuffer, dst: &GpuBuffer, total: usize) {
    if total == 0 {
        return;
    }
    let wg = dev.cube_dim_1d(256);
    let (cx, cy) = grid_2d(total, wg);
    unsafe {
        copy_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            src.as_arg(),
            dst.as_arg(),
            total as u32,
        );
    }
    dev.record_launch();
}

/// Single radix-4 regular Hadamard butterfly stage in shared memory.
#[cube]
fn hadamard_radix4_stage(
    sh: &mut Shared<[f32]>,
    tid: usize,
    #[comptime] butterflies: usize,
    #[comptime] stride: usize,
) {
    if tid < butterflies {
        let grp = tid / stride;
        let rem = tid % stride;
        let i0 = grp * comptime!(stride * 4usize) + rem;
        let i1 = i0 + stride;
        let i2 = i1 + stride;
        let i3 = i2 + stride;
        let a = sh[i0];
        let b = sh[i1];
        let c = sh[i2];
        let d = sh[i3];
        let sum = a + b + c + d;
        sh[i0] = sum - 2.0f32 * d;
        sh[i1] = sum - 2.0f32 * c;
        sh[i2] = sum - 2.0f32 * b;
        sh[i3] = sum - 2.0f32 * a;
    }
    sync_cube();
}

/// GPU regular Hadamard `convrot` transform `out = x @ H_G` (`G in {16, 64, 256}`).
///
/// Exact Kronecker radix-4 butterfly matching `dubu_core::core::media_quant::apply_regular_hadamard_block_inplace`
/// and `comfy_kitchen.tensor.int8_utils._build_hadamard`:
/// `H4 = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]`.
#[cube(launch_unchecked)]
fn regular_hadamard_rows_kernel(
    x: &[f32],
    out: &mut [f32],
    total_blocks: u32,
    inv_sqrt_g: f32,
    #[comptime] group_size: usize,
) {
    let blk_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tid = UNIT_POS_X as usize;
    let butterflies = comptime!(group_size / 4usize);
    if blk_id < (total_blocks as usize) {
        let base = blk_id * group_size;
        let mut sh = Shared::<[f32]>::new_slice(group_size);
        if tid < butterflies {
            let off = tid * 4usize;
            sh[off] = x[base + off];
            sh[off + 1usize] = x[base + off + 1usize];
            sh[off + 2usize] = x[base + off + 2usize];
            sh[off + 3usize] = x[base + off + 3usize];
        }
        sync_cube();

        // Comptime-unrolled radix-4 butterfly stages: stride = 1, 4, (16), (64).
        hadamard_radix4_stage(&mut sh, tid, butterflies, 1usize);
        hadamard_radix4_stage(&mut sh, tid, butterflies, 4usize);
        if comptime!(group_size >= 64usize) {
            hadamard_radix4_stage(&mut sh, tid, butterflies, 16usize);
        }
        if comptime!(group_size >= 256usize) {
            hadamard_radix4_stage(&mut sh, tid, butterflies, 64usize);
        }

        if tid < butterflies {
            let off = tid * 4usize;
            out[base + off] = sh[off] * inv_sqrt_g;
            out[base + off + 1usize] = sh[off + 1usize] * inv_sqrt_g;
            out[base + off + 2usize] = sh[off + 2usize] * inv_sqrt_g;
            out[base + off + 3usize] = sh[off + 3usize] * inv_sqrt_g;
        }
    }
}

/// Apply normalized regular Hadamard `H_G` (`G in {16, 64, 256}`) along every row of
/// `x: [rows, cols]` on GPU into `out: [rows, cols]`.
pub fn regular_hadamard_rows_gpu(
    dev: &Device,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    group_size: usize,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let total_blocks = rows * (cols / group_size);
    if total_blocks == 0 {
        return;
    }
    let cx = (total_blocks as u32).min(65535);
    let cy = (total_blocks as u32).div_ceil(cx);
    let butterflies = (group_size / 4) as u32;
    let wg = butterflies
        .max(dev.profile.plane_dim.min(64))
        .min(dev.max_units_per_cube);
    let inv_sqrt_g = 1.0f32 / (group_size as f32).sqrt();
    unsafe {
        regular_hadamard_rows_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(wg),
            x.as_arg(),
            out.as_arg(),
            total_blocks as u32,
            inv_sqrt_g,
            group_size,
        );
    }
    dev.record_launch();
}

/// Fused GPU regular Hadamard `convrot` (`G in {64, 256}`) + block-32 `Q8_1` activation
/// quantization into `(q8_qs, q8_scales)` in a single pass with zero F32 intermediate VRAM traffic.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn regular_hadamard_quantize_q8_1_kernel(
    x: &[f32],
    q8_qs: &mut [u32],
    q8_scales: &mut [f32],
    total_blocks: u32,
    inv_sqrt_g: f32,
    #[comptime] group_size: usize,
) {
    let blk_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let tid = UNIT_POS_X as usize; // 0..group_size (64 or 256)
    let butterflies = comptime!(group_size / 4usize);
    if blk_id < (total_blocks as usize) {
        let base = blk_id * group_size;
        let mut sh = Shared::<[f32]>::new_slice(group_size);
        sh[tid] = x[base + tid];
        sync_cube();

        hadamard_radix4_stage(&mut sh, tid, butterflies, 1usize);
        hadamard_radix4_stage(&mut sh, tid, butterflies, 4usize);
        hadamard_radix4_stage(&mut sh, tid, butterflies, 16usize);
        if comptime!(group_size >= 256usize) {
            hadamard_radix4_stage(&mut sh, tid, butterflies, 64usize);
        }

        // Quantize each 32-element sub-block directly from shared memory using XOR-shuffle
        // reductions (works identically on both plane_dim == 32 and plane_dim == 64).
        let v = sh[tid] * inv_sqrt_g;
        let lane32 = (tid & 31usize) as u32;
        let sub_blk = tid >> 5usize;
        let q8_blk = blk_id * comptime!(group_size / 32usize) + sub_blk;

        let mut amax = f32::abs(v);
        amax = f32::max(amax, plane_shuffle_xor(amax, 1u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 2u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 4u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 8u32));
        amax = f32::max(amax, plane_shuffle_xor(amax, 16u32));

        let scale = amax * (1.0f32 / 127.0f32);
        let inv_d = select(amax > 0.0f32, 127.0f32 / amax, 0.0f32);
        let q = i32::cast_from(f32::clamp(f32::round(v * inv_d), -127.0f32, 127.0f32));
        let b0 = u32::reinterpret(q) & 0xFFu32;
        let b1 = plane_shuffle_xor(b0, 1u32);
        let pair = b0 | (b1 << 8u32);
        let pair_hi = plane_shuffle_xor(pair, 2u32);

        if (lane32 & 3u32) == 0u32 {
            q8_qs[q8_blk * 8usize + (lane32 as usize) / 4usize] = pair | (pair_hi << 16u32);
        }
        if lane32 == 0u32 {
            q8_scales[q8_blk] = scale;
        }
    }
}

/// Fused regular Hadamard `H_G` (`G in {64, 256}`) + block-32 `Q8_1` quantization on GPU.
pub fn regular_hadamard_quantize_q8_1_gpu(
    dev: &Device,
    x: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    rows: usize,
    cols: usize,
    group_size: usize,
) {
    if rows == 0 || cols == 0 || !(group_size == 64 || group_size == 256) {
        return;
    }
    let total_blocks = rows * (cols / group_size);
    if total_blocks == 0 {
        return;
    }
    let cx = (total_blocks as u32).min(65535);
    let cy = (total_blocks as u32).div_ceil(cx);
    let inv_sqrt_g = 1.0f32 / (group_size as f32).sqrt();
    unsafe {
        regular_hadamard_quantize_q8_1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(group_size as u32),
            x.as_arg(),
            q8_qs.as_arg(),
            q8_scales.as_arg(),
            total_blocks as u32,
            inv_sqrt_g,
            group_size,
        );
    }
    dev.record_launch();
}

#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
