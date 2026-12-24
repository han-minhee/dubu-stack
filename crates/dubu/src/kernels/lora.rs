use cubecl::prelude::*;

use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_bf16_hi, unpack_bf16_lo, unpack_f16_hi, unpack_f16_lo};

const MAX_LORA_FUSED_RANK: usize = 64;
const MAX_LORA_FUSED_BATCH: usize = 4;

/// GPU storage dtype for LoRA adapter matrices (`>= 16-bit` precision).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum LoraGpuDtype {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
}

impl LoraGpuDtype {
    pub const fn code(self) -> u32 {
        self as u32
    }
}

#[cube]
fn read_lora_elem(words: &[u32], elem_idx: usize, #[comptime] dtype: u32) -> f32 {
    if dtype == 0u32 {
        f32::reinterpret(words[elem_idx])
    } else if dtype == 1u32 {
        let w = words[elem_idx / 2usize];
        if (elem_idx & 1usize) == 0usize {
            unpack_f16_lo(w)
        } else {
            unpack_f16_hi(w)
        }
    } else {
        let w = words[elem_idx / 2usize];
        if (elem_idx & 1usize) == 0usize {
            unpack_bf16_lo(w)
        } else {
            unpack_bf16_hi(w)
        }
    }
}

#[cube]
fn compute_lora_shrink_into_lds(
    a_words: &[u32],
    a_elem_off: usize,
    x: &[f32],
    x_elem_off: usize,
    sh_h: &mut Shared<[f32]>,
    sh_h_off: usize,
    r_u: usize,
    in_dim_u: usize,
    #[comptime] a_dtype: u32,
) {
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let pdim = PLANE_DIM as usize;
    let n_planes = (CUBE_DIM_X as usize) / pdim;
    let even_cols = (in_dim_u & 1usize) == 0usize && (a_elem_off & 1usize) == 0usize;

    let mut rk = p;
    while rk < r_u {
        let row_elem = a_elem_off + rk * in_dim_u;
        let mut acc = 0.0f32;
        if a_dtype != 0u32 && even_cols {
            let word_base = row_elem / 2usize;
            let n_pairs = in_dim_u / 2usize;
            let mut pr = lane;
            while pr < n_pairs {
                let w = a_words[word_base + pr];
                let (w0, w1) = if a_dtype == 1u32 {
                    (unpack_f16_lo(w), unpack_f16_hi(w))
                } else {
                    (unpack_bf16_lo(w), unpack_bf16_hi(w))
                };
                let c = pr * 2usize;
                acc = fma(w0, x[x_elem_off + c], acc);
                acc = fma(w1, x[x_elem_off + c + 1usize], acc);
                pr += pdim;
            }
        } else {
            let mut c = lane;
            while c < in_dim_u {
                let w = read_lora_elem(a_words, row_elem + c, a_dtype);
                acc = fma(w, x[x_elem_off + c], acc);
                c += pdim;
            }
        }
        let s = plane_sum(acc);
        if lane == 0usize {
            sh_h[sh_h_off + rk] = s;
        }
        rk += n_planes;
    }
}

/// LoRA Step 1 (`Naive` / `ScaleFolded` / `PackedMultiTarget` shrink):
/// Computes `h[batch, r] = x[batch, in_dim] @ A[r, in_dim]^T`.
/// Grid: `(r, batch, 1)`, `CubeDim::new_1d(256)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lora_shrink_kernel(
    a_words: &[u32],
    x: &[f32],
    h_out: &mut [f32],
    r: u32,
    in_dim: u32,
    #[comptime] a_dtype: u32,
) {
    let rk = CUBE_POS_X as usize;
    let t = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let lane = UNIT_POS_PLANE as usize;
    let p = PLANE_POS as usize;
    let cdim = CUBE_DIM_X as usize;
    let r_u = r as usize;
    let in_u = in_dim as usize;
    let x_base = t * in_u;
    let a_base = rk * in_u;

    let mut sh_red = Shared::<[f32]>::new_slice(32usize);
    let mut acc = 0.0f32;
    if a_dtype != 0u32 && (in_u & 1usize) == 0usize {
        let word_base = a_base / 2usize;
        let n_pairs = in_u / 2usize;
        let mut pr = tid;
        while pr < n_pairs {
            let w = a_words[word_base + pr];
            let (w0, w1) = if a_dtype == 1u32 {
                (unpack_f16_lo(w), unpack_f16_hi(w))
            } else {
                (unpack_bf16_lo(w), unpack_bf16_hi(w))
            };
            let c = pr * 2usize;
            acc = fma(w0, x[x_base + c], acc);
            acc = fma(w1, x[x_base + c + 1usize], acc);
            pr += cdim;
        }
    } else {
        let mut c = tid;
        while c < in_u {
            acc = fma(
                read_lora_elem(a_words, a_base + c, a_dtype),
                x[x_base + c],
                acc,
            );
            c += cdim;
        }
    }

    let psum = plane_sum(acc);
    if lane == 0usize {
        sh_red[p] = psum;
    }
    sync_cube();

    if tid == 0usize {
        let n_planes = cdim / (PLANE_DIM as usize);
        let mut sum = 0.0f32;
        for wi in 0..n_planes {
            sum += sh_red[wi];
        }
        h_out[t * r_u + rk] = sum;
    }
}

/// LoRA Step 2 (`Naive` / `ScaleFolded` / strided `Packed` expand):
/// Accumulates `y[t * out_dim + row] += scale * dot(B[row, 0..r], h[t * h_stride + h_offset ..])`.
/// Grid: `(out_dim.div_ceil(256), batch, 1)`, `CubeDim::new_1d(256)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lora_expand_add_strided_kernel(
    b_words: &[u32],
    h: &[f32],
    y: &mut [f32],
    out_dim: u32,
    y_stride: u32,
    r: u32,
    h_offset: u32,
    h_stride: u32,
    scale: f32,
    #[comptime] b_dtype: u32,
    #[comptime] scale_is_one: bool,
) {
    let row = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    let t = CUBE_POS_Y as usize;
    let out_u = out_dim as usize;
    if row >= out_u {
        terminate!();
    }
    let r_u = r as usize;
    let h_base = t * (h_stride as usize) + (h_offset as usize);
    let b_base = row * r_u;
    let mut acc = 0.0f32;
    if b_dtype != 0u32 && (r_u & 1usize) == 0usize {
        let wb = b_base / 2usize;
        let np = r_u / 2usize;
        for pr in 0..np {
            let w = b_words[wb + pr];
            let (w0, w1) = if b_dtype == 1u32 {
                (unpack_f16_lo(w), unpack_f16_hi(w))
            } else {
                (unpack_bf16_lo(w), unpack_bf16_hi(w))
            };
            let rk = pr * 2usize;
            acc = fma(w0, h[h_base + rk], acc);
            acc = fma(w1, h[h_base + rk + 1usize], acc);
        }
    } else {
        for rk in 0..r_u {
            acc = fma(
                read_lora_elem(b_words, b_base + rk, b_dtype),
                h[h_base + rk],
                acc,
            );
        }
    }
    let delta = if scale_is_one { acc } else { acc * scale };
    y[t * (y_stride as usize) + row] += delta;
}

/// Fused single-launch LoRA for `batch <= 4`, `r <= 64` (4 rows/thread, `1024` rows/cube):
/// Cooperatively computes `h[batch, r]` in LDS across planes, then expands `y += scale * B * h`.
/// Grid: `(out_dim.div_ceil(1024), 1, 1)`, `CubeDim::new_1d(256)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lora_fused_shrink_expand_w32_kernel(
    a_words: &[u32],
    b_words: &[u32],
    x: &[f32],
    y: &mut [f32],
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    y_stride: u32,
    r: u32,
    scale: f32,
    #[comptime] a_dtype: u32,
    #[comptime] b_dtype: u32,
    #[comptime] scale_is_one: bool,
) {
    let tid = UNIT_POS_X as usize;
    let tile_base = (CUBE_POS_X as usize) * 1024usize;
    let batch_u = batch as usize;
    let in_u = in_dim as usize;
    let out_u = out_dim as usize;
    let y_str = y_stride as usize;
    let r_u = r as usize;

    let mut sh_h = Shared::<[f32]>::new_slice(MAX_LORA_FUSED_BATCH * MAX_LORA_FUSED_RANK);
    for t in 0..batch_u {
        compute_lora_shrink_into_lds(
            a_words,
            0usize,
            x,
            t * in_u,
            &mut sh_h,
            t * MAX_LORA_FUSED_RANK,
            r_u,
            in_u,
            a_dtype,
        );
    }
    sync_cube();

    let even_r = b_dtype != 0u32 && (r_u & 1usize) == 0usize;
    let np = r_u / 2usize;
    for step in 0..4usize {
        let row = tile_base + step * 256usize + tid;
        if row < out_u {
            let b_base = row * r_u;
            for t in 0..batch_u {
                let h_off = t * MAX_LORA_FUSED_RANK;
                let mut acc = 0.0f32;
                if even_r {
                    let wb = b_base / 2usize;
                    for pr in 0..np {
                        let w = b_words[wb + pr];
                        let (w0, w1) = if b_dtype == 1u32 {
                            (unpack_f16_lo(w), unpack_f16_hi(w))
                        } else {
                            (unpack_bf16_lo(w), unpack_bf16_hi(w))
                        };
                        let rk = pr * 2usize;
                        acc = fma(w0, sh_h[h_off + rk], acc);
                        acc = fma(w1, sh_h[h_off + rk + 1usize], acc);
                    }
                } else {
                    for rk in 0..r_u {
                        acc = fma(
                            read_lora_elem(b_words, b_base + rk, b_dtype),
                            sh_h[h_off + rk],
                            acc,
                        );
                    }
                }
                let delta = if scale_is_one { acc } else { acc * scale };
                y[t * y_str + row] += delta;
            }
        }
    }
}

/// Fused 2-target expand reading a packed `h[batch, r0 + r1]` buffer in one kernel launch.
/// Grid: `(max(out0, out1).div_ceil(256), batch, 1)`, `CubeDim::new_1d(256)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lora_packed_expand_2_kernel(
    b0_words: &[u32],
    b1_words: &[u32],
    h_packed: &[f32],
    y0: &mut [f32],
    y1: &mut [f32],
    out0: u32,
    out1: u32,
    r0: u32,
    r1: u32,
    scale0: f32,
    scale1: f32,
    #[comptime] b_dtype: u32,
) {
    let row = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    let t = CUBE_POS_Y as usize;
    let out0_u = out0 as usize;
    let out1_u = out1 as usize;
    let r0_u = r0 as usize;
    let r1_u = r1 as usize;
    let h_base = t * (r0_u + r1_u);

    if row < out0_u {
        let b_base = row * r0_u;
        let mut acc = 0.0f32;
        for rk in 0..r0_u {
            acc = fma(
                read_lora_elem(b0_words, b_base + rk, b_dtype),
                h_packed[h_base + rk],
                acc,
            );
        }
        y0[t * out0_u + row] += acc * scale0;
    }
    if row < out1_u {
        let b_base = row * r1_u;
        let mut acc = 0.0f32;
        for rk in 0..r1_u {
            acc = fma(
                read_lora_elem(b1_words, b_base + rk, b_dtype),
                h_packed[h_base + r0_u + rk],
                acc,
            );
        }
        y1[t * out1_u + row] += acc * scale1;
    }
}

/// Fused 3-target expand reading a packed `h[batch, r0 + r1 + r2]` buffer in one kernel launch.
/// Grid: `(max(out0, out1, out2).div_ceil(256), batch, 1)`, `CubeDim::new_1d(256)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lora_packed_expand_3_kernel(
    b0_words: &[u32],
    b1_words: &[u32],
    b2_words: &[u32],
    h_packed: &[f32],
    y0: &mut [f32],
    y1: &mut [f32],
    y2: &mut [f32],
    out0: u32,
    out1: u32,
    out2: u32,
    r0: u32,
    r1: u32,
    r2: u32,
    scale0: f32,
    scale1: f32,
    scale2: f32,
    #[comptime] b_dtype: u32,
) {
    let row = (CUBE_POS_X as usize) * 256usize + (UNIT_POS_X as usize);
    let t = CUBE_POS_Y as usize;
    let out0_u = out0 as usize;
    let out1_u = out1 as usize;
    let out2_u = out2 as usize;
    let r0_u = r0 as usize;
    let r1_u = r1 as usize;
    let r2_u = r2 as usize;
    let h_base = t * (r0_u + r1_u + r2_u);

    if row < out0_u {
        let b_base = row * r0_u;
        let mut acc = 0.0f32;
        for rk in 0..r0_u {
            acc = fma(
                read_lora_elem(b0_words, b_base + rk, b_dtype),
                h_packed[h_base + rk],
                acc,
            );
        }
        y0[t * out0_u + row] += acc * scale0;
    }
    if row < out1_u {
        let b_base = row * r1_u;
        let mut acc = 0.0f32;
        for rk in 0..r1_u {
            acc = fma(
                read_lora_elem(b1_words, b_base + rk, b_dtype),
                h_packed[h_base + r0_u + rk],
                acc,
            );
        }
        y1[t * out1_u + row] += acc * scale1;
    }
    if row < out2_u {
        let b_base = row * r2_u;
        let mut acc = 0.0f32;
        for rk in 0..r2_u {
            acc = fma(
                read_lora_elem(b2_words, b_base + rk, b_dtype),
                h_packed[h_base + r0_u + r1_u + rk],
                acc,
            );
        }
        y2[t * out2_u + row] += acc * scale2;
    }
}

/// Punica-style heterogeneous Multi-LoRA BGMV (`batch` slots, per-slot adapter offsets in packed pools).
/// `slot_r[t] == 0` skips that slot cleanly with zero base-model interference.
/// Grid: `(out_dim.div_ceil(1024), batch, 1)`, `CubeDim::new_1d(256)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lora_bgmv_batch_kernel(
    pool_a_words: &[u32],
    pool_b_words: &[u32],
    x: &[f32],
    y: &mut [f32],
    slot_a_elem_off: &[u32],
    slot_b_elem_off: &[u32],
    slot_r: &[u32],
    slot_scale: &[f32],
    in_dim: u32,
    out_dim: u32,
    y_stride: u32,
    #[comptime] a_dtype: u32,
    #[comptime] b_dtype: u32,
) {
    let tid = UNIT_POS_X as usize;
    let tile_base = (CUBE_POS_X as usize) * 1024usize;
    let t = CUBE_POS_Y as usize;
    let r_u = slot_r[t] as usize;
    if r_u == 0usize {
        terminate!();
    }

    let in_u = in_dim as usize;
    let out_u = out_dim as usize;
    let y_str = y_stride as usize;
    let a_off = slot_a_elem_off[t] as usize;
    let b_off = slot_b_elem_off[t] as usize;
    let scale = slot_scale[t];

    let mut sh_h = Shared::<[f32]>::new_slice(MAX_LORA_FUSED_RANK);
    compute_lora_shrink_into_lds(
        pool_a_words,
        a_off,
        x,
        t * in_u,
        &mut sh_h,
        0usize,
        r_u,
        in_u,
        a_dtype,
    );
    sync_cube();

    let even_b = b_dtype != 0u32 && (r_u & 1usize) == 0usize && (b_off & 1usize) == 0usize;
    let np = r_u / 2usize;
    for step in 0..4usize {
        let row = tile_base + step * 256usize + tid;
        if row < out_u {
            let b_base = b_off + row * r_u;
            let mut acc = 0.0f32;
            if even_b {
                let wb = b_base / 2usize;
                for pr in 0..np {
                    let w = pool_b_words[wb + pr];
                    let (w0, w1) = if b_dtype == 1u32 {
                        (unpack_f16_lo(w), unpack_f16_hi(w))
                    } else {
                        (unpack_bf16_lo(w), unpack_bf16_hi(w))
                    };
                    let rk = pr * 2usize;
                    acc = fma(w0, sh_h[rk], acc);
                    acc = fma(w1, sh_h[rk + 1usize], acc);
                }
            } else {
                for rk in 0..r_u {
                    acc = fma(
                        read_lora_elem(pool_b_words, b_base + rk, b_dtype),
                        sh_h[rk],
                        acc,
                    );
                }
            }
            y[t * y_str + row] += acc * scale;
        }
    }
}

/// Fused routed top-k MoE LoRA for 3D `[n_experts, r, in_dim]` / `[n_experts, out_dim, r]`.
/// When `sum_weighted_out` is `true`, reduces `sum_s top_w[t, s] * scale * (B_ex @ A_ex @ x)` directly into `y[t, out_dim]`.
/// When `sum_weighted_out` is `false`, writes slot outputs into `y[(t * k_used + slot) * out_dim + row]`.
/// Grid: `(out_dim.div_ceil(256), batch, 1)`, `CubeDim::new_1d(256)`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn lora_moe_topk_fused_kernel(
    a3d_words: &[u32],
    b3d_words: &[u32],
    x: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    y: &mut [f32],
    in_dim: u32,
    out_dim: u32,
    r: u32,
    k_used: u32,
    scale: f32,
    #[comptime] a_dtype: u32,
    #[comptime] b_dtype: u32,
    #[comptime] x_per_slot: bool,
    #[comptime] sum_weighted_out: bool,
) {
    let tid = UNIT_POS_X as usize;
    let row = (CUBE_POS_X as usize) * 256usize + tid;
    let t = CUBE_POS_Y as usize;
    let in_u = in_dim as usize;
    let out_u = out_dim as usize;
    let r_u = r as usize;
    let k_u = k_used as usize;
    let a_exp_elems = r_u * in_u;
    let b_exp_elems = out_u * r_u;

    let mut sh_h = Shared::<[f32]>::new_slice(MAX_LORA_FUSED_RANK);
    let mut sum_acc = 0.0f32;

    for slot in 0..k_u {
        let w = top_w[t * k_u + slot];
        if w > 0.0f32 {
            let ex = top_idx[t * k_u + slot] as usize;
            let x_off = if x_per_slot {
                (t * k_u + slot) * in_u
            } else {
                t * in_u
            };
            compute_lora_shrink_into_lds(
                a3d_words,
                ex * a_exp_elems,
                x,
                x_off,
                &mut sh_h,
                0usize,
                r_u,
                in_u,
                a_dtype,
            );
            sync_cube();

            if row < out_u {
                let b_base = ex * b_exp_elems + row * r_u;
                let mut acc = 0.0f32;
                for rk in 0..r_u {
                    acc = fma(
                        read_lora_elem(b3d_words, b_base + rk, b_dtype),
                        sh_h[rk],
                        acc,
                    );
                }
                if sum_weighted_out {
                    sum_acc = fma(acc * scale, w, sum_acc);
                } else {
                    y[(t * k_u + slot) * out_u + row] += acc * scale;
                }
            }
            sync_cube();
        }
    }

    if sum_weighted_out && row < out_u {
        y[t * out_u + row] += sum_acc;
    }
}

/// Dispatch LoRA `A` shrink step (`h = x @ A^T`).
#[allow(clippy::too_many_arguments)]
pub fn lora_shrink(
    dev: &Device,
    a_words: &GpuBuffer,
    a_dtype: LoraGpuDtype,
    x: &GpuBuffer,
    h_out: &GpuBuffer,
    batch: usize,
    r: usize,
    in_dim: usize,
) {
    unsafe {
        lora_shrink_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(r as u32, batch as u32, 1),
            CubeDim::new_1d(256),
            a_words.as_arg(),
            x.as_arg(),
            h_out.as_arg(),
            r as u32,
            in_dim as u32,
            a_dtype.code(),
        );
    }
    dev.record_launch();
}

/// Dispatch LoRA `B` expand-and-add (`y += scale * B @ h`).
#[allow(clippy::too_many_arguments)]
pub fn lora_expand_add(
    dev: &Device,
    b_words: &GpuBuffer,
    b_dtype: LoraGpuDtype,
    h: &GpuBuffer,
    y: &GpuBuffer,
    batch: usize,
    out_dim: usize,
    r: usize,
    scale: f32,
) {
    lora_expand_add_strided(
        dev, b_words, b_dtype, h, y, batch, out_dim, out_dim, r, 0, r, scale,
    );
}

/// Dispatch strided LoRA `B` expand-and-add for packed shared-input shrink outputs and strided outputs.
#[allow(clippy::too_many_arguments)]
pub fn lora_expand_add_strided(
    dev: &Device,
    b_words: &GpuBuffer,
    b_dtype: LoraGpuDtype,
    h: &GpuBuffer,
    y: &GpuBuffer,
    batch: usize,
    out_dim: usize,
    y_stride: usize,
    r: usize,
    h_offset: usize,
    h_stride: usize,
    scale: f32,
) {
    let tiles = out_dim.div_ceil(256) as u32;
    let scale_is_one = (scale - 1.0f32).abs() < 1e-7;
    unsafe {
        lora_expand_add_strided_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(tiles, batch as u32, 1),
            CubeDim::new_1d(256),
            b_words.as_arg(),
            h.as_arg(),
            y.as_arg(),
            out_dim as u32,
            y_stride as u32,
            r as u32,
            h_offset as u32,
            h_stride as u32,
            scale,
            b_dtype.code(),
            scale_is_one,
        );
    }
    dev.record_launch();
}

/// Dispatch single-launch fused shrink+expand (`batch <= 4`, `r <= 64`).
/// Falls back to two-step `lora_shrink` + `lora_expand_add_strided` for larger `batch` or `r`.
#[allow(clippy::too_many_arguments)]
pub fn lora_fused_apply(
    dev: &Device,
    a_words: &GpuBuffer,
    a_dtype: LoraGpuDtype,
    b_words: &GpuBuffer,
    b_dtype: LoraGpuDtype,
    x: &GpuBuffer,
    h_scratch: &GpuBuffer,
    y: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    r: usize,
    scale: f32,
) {
    lora_fused_apply_y_strided(
        dev, a_words, a_dtype, b_words, b_dtype, x, h_scratch, y, batch, in_dim, out_dim, out_dim,
        r, scale,
    );
}

/// Dispatch single-launch fused shrink+expand writing into an output buffer with row stride `y_stride`.
#[allow(clippy::too_many_arguments)]
pub fn lora_fused_apply_y_strided(
    dev: &Device,
    a_words: &GpuBuffer,
    a_dtype: LoraGpuDtype,
    b_words: &GpuBuffer,
    b_dtype: LoraGpuDtype,
    x: &GpuBuffer,
    h_scratch: &GpuBuffer,
    y: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    y_stride: usize,
    r: usize,
    scale: f32,
) {
    if batch <= MAX_LORA_FUSED_BATCH && r <= MAX_LORA_FUSED_RANK && r > 0 && out_dim <= 2048 {
        let tiles = out_dim.div_ceil(1024) as u32;
        let scale_is_one = (scale - 1.0f32).abs() < 1e-7;
        unsafe {
            lora_fused_shrink_expand_w32_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(tiles, 1, 1),
                CubeDim::new_1d(256),
                a_words.as_arg(),
                b_words.as_arg(),
                x.as_arg(),
                y.as_arg(),
                batch as u32,
                in_dim as u32,
                out_dim as u32,
                y_stride as u32,
                r as u32,
                scale,
                a_dtype.code(),
                b_dtype.code(),
                scale_is_one,
            );
        }
        dev.record_launch();
        return;
    }
    lora_shrink(dev, a_words, a_dtype, x, h_scratch, batch, r, in_dim);
    lora_expand_add_strided(
        dev, b_words, b_dtype, h_scratch, y, batch, out_dim, y_stride, r, 0, r, scale,
    );
}

/// Dispatch fused 2-target expand from packed `h[batch, r0 + r1]`.
#[allow(clippy::too_many_arguments)]
pub fn lora_packed_expand_2(
    dev: &Device,
    b0_words: &GpuBuffer,
    b1_words: &GpuBuffer,
    b_dtype: LoraGpuDtype,
    h_packed: &GpuBuffer,
    y0: &GpuBuffer,
    y1: &GpuBuffer,
    batch: usize,
    out0: usize,
    out1: usize,
    r0: usize,
    r1: usize,
    scale0: f32,
    scale1: f32,
) {
    let tiles = out0.max(out1).div_ceil(256) as u32;
    unsafe {
        lora_packed_expand_2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(tiles, batch as u32, 1),
            CubeDim::new_1d(256),
            b0_words.as_arg(),
            b1_words.as_arg(),
            h_packed.as_arg(),
            y0.as_arg(),
            y1.as_arg(),
            out0 as u32,
            out1 as u32,
            r0 as u32,
            r1 as u32,
            scale0,
            scale1,
            b_dtype.code(),
        );
    }
    dev.record_launch();
}

/// Dispatch fused 3-target expand from packed `h[batch, r0 + r1 + r2]`.
#[allow(clippy::too_many_arguments)]
pub fn lora_packed_expand_3(
    dev: &Device,
    b0_words: &GpuBuffer,
    b1_words: &GpuBuffer,
    b2_words: &GpuBuffer,
    b_dtype: LoraGpuDtype,
    h_packed: &GpuBuffer,
    y0: &GpuBuffer,
    y1: &GpuBuffer,
    y2: &GpuBuffer,
    batch: usize,
    out0: usize,
    out1: usize,
    out2: usize,
    r0: usize,
    r1: usize,
    r2: usize,
    scale0: f32,
    scale1: f32,
    scale2: f32,
) {
    let tiles = out0.max(out1).max(out2).div_ceil(256) as u32;
    unsafe {
        lora_packed_expand_3_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(tiles, batch as u32, 1),
            CubeDim::new_1d(256),
            b0_words.as_arg(),
            b1_words.as_arg(),
            b2_words.as_arg(),
            h_packed.as_arg(),
            y0.as_arg(),
            y1.as_arg(),
            y2.as_arg(),
            out0 as u32,
            out1 as u32,
            out2 as u32,
            r0 as u32,
            r1 as u32,
            r2 as u32,
            scale0,
            scale1,
            scale2,
            b_dtype.code(),
        );
    }
    dev.record_launch();
}

/// Dispatch heterogeneous Punica-style BGMV batch LoRA (`r <= 64` per slot).
#[allow(clippy::too_many_arguments)]
pub fn lora_bgmv_batch(
    dev: &Device,
    pool_a_words: &GpuBuffer,
    a_dtype: LoraGpuDtype,
    pool_b_words: &GpuBuffer,
    b_dtype: LoraGpuDtype,
    x: &GpuBuffer,
    y: &GpuBuffer,
    slot_a_elem_off: &GpuBuffer,
    slot_b_elem_off: &GpuBuffer,
    slot_r: &GpuBuffer,
    slot_scale: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    out_dim: usize,
) {
    lora_bgmv_batch_y_strided(
        dev,
        pool_a_words,
        a_dtype,
        pool_b_words,
        b_dtype,
        x,
        y,
        slot_a_elem_off,
        slot_b_elem_off,
        slot_r,
        slot_scale,
        batch,
        in_dim,
        out_dim,
        out_dim,
    );
}

/// Dispatch heterogeneous Punica-style BGMV batch LoRA into a `y_stride`-strided buffer.
#[allow(clippy::too_many_arguments)]
pub fn lora_bgmv_batch_y_strided(
    dev: &Device,
    pool_a_words: &GpuBuffer,
    a_dtype: LoraGpuDtype,
    pool_b_words: &GpuBuffer,
    b_dtype: LoraGpuDtype,
    x: &GpuBuffer,
    y: &GpuBuffer,
    slot_a_elem_off: &GpuBuffer,
    slot_b_elem_off: &GpuBuffer,
    slot_r: &GpuBuffer,
    slot_scale: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    y_stride: usize,
) {
    let tiles = out_dim.div_ceil(1024) as u32;
    unsafe {
        lora_bgmv_batch_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(tiles, batch as u32, 1),
            CubeDim::new_1d(256),
            pool_a_words.as_arg(),
            pool_b_words.as_arg(),
            x.as_arg(),
            y.as_arg(),
            slot_a_elem_off.as_arg(),
            slot_b_elem_off.as_arg(),
            slot_r.as_arg(),
            slot_scale.as_arg(),
            in_dim as u32,
            out_dim as u32,
            y_stride as u32,
            a_dtype.code(),
            b_dtype.code(),
        );
    }
    dev.record_launch();
}

/// Dispatch routed top-k MoE LoRA (`r <= 64`) over 3D `[n_experts, ...]` adapters.
#[allow(clippy::too_many_arguments)]
pub fn lora_moe_topk_fused(
    dev: &Device,
    a3d_words: &GpuBuffer,
    a_dtype: LoraGpuDtype,
    b3d_words: &GpuBuffer,
    b_dtype: LoraGpuDtype,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    y: &GpuBuffer,
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    r: usize,
    k_used: usize,
    scale: f32,
    x_per_slot: bool,
    sum_weighted_out: bool,
) {
    assert!(
        r <= MAX_LORA_FUSED_RANK,
        "lora_moe_topk_fused supports r <= {MAX_LORA_FUSED_RANK}, got {r}"
    );
    let tiles = out_dim.div_ceil(256) as u32;
    unsafe {
        lora_moe_topk_fused_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(tiles, batch as u32, 1),
            CubeDim::new_1d(256),
            a3d_words.as_arg(),
            b3d_words.as_arg(),
            x.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            y.as_arg(),
            in_dim as u32,
            out_dim as u32,
            r as u32,
            k_used as u32,
            scale,
            a_dtype.code(),
            b_dtype.code(),
            x_per_slot,
            sum_weighted_out,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn dequantize_q8_1_slots_to_f32_kernel(
    qs: &[u32],
    scales: &[f32],
    slot_to_sorted: &[u32],
    out_f32: &mut [f32],
    total_slots: u32,
    d_ff: u32,
    #[comptime] use_slot_map: bool,
) {
    let idx_w = ABSOLUTE_POS as usize;
    let d_ff_u = d_ff as usize;
    let words_per_slot = d_ff_u / 4usize;
    let total_words = (total_slots as usize) * words_per_slot;
    if idx_w >= total_words {
        terminate!();
    }
    let slot = idx_w / words_per_slot;
    let w_in_slot = idx_w % words_per_slot;
    let blk = w_in_slot / 8usize;
    let blocks_per_slot = d_ff_u / 32usize;
    let src_slot = if use_slot_map {
        slot_to_sorted[slot] as usize
    } else {
        slot
    };
    let d = scales[src_slot * blocks_per_slot + blk];
    let qword = qs[src_slot * words_per_slot + w_in_slot];
    let out_base = slot * d_ff_u + w_in_slot * 4usize;
    #[unroll]
    for b in 0..4usize {
        let q_f =
            crate::kernels::fp16_util::sign_extend_i8((qword >> ((b as u32) * 8u32)) & 0xFFu32);
        out_f32[out_base + b] = q_f * d;
    }
}

/// Dequantize `[total_slots, d_ff]` Q8_1 intermediate MoE activations to F32 for unmerged down LoRA.
pub fn dequantize_q8_1_slots_to_f32(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    out_f32: &GpuBuffer,
    slot_to_sorted: Option<&GpuBuffer>,
    total_slots: usize,
    d_ff: usize,
) {
    let total_words = total_slots * (d_ff / 4);
    if total_words == 0 {
        return;
    }
    let (use_map, map_buf) = match slot_to_sorted {
        Some(m) => (true, m),
        None => (false, out_f32),
    };
    unsafe {
        dequantize_q8_1_slots_to_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(total_words.div_ceil(256) as u32, 1, 1),
            CubeDim::new_1d(256),
            qs.as_arg(),
            scales.as_arg(),
            map_buf.as_arg(),
            out_f32.as_arg(),
            total_slots as u32,
            d_ff as u32,
            use_map,
        );
    }
    dev.record_launch();
}
