use std::sync::atomic::{AtomicBool, Ordering};

use crate::models::scratch::WeightMatrix;
use dubu_kernels::kernels::{Device, GpuBuffer, gemm};

use super::super::fp8_w8a8::{gemm_fp8_e4m3_gpu, gemm_w8a8_per_row_f32_gpu};
#[cfg(all(feature = "hip", target_os = "linux"))]
use super::super::hiprtc as hiprtc_diffusion;
use super::super::kernels::{
    add_bias_rows, add_inplace_gpu, fused_swiglu_chunked, regular_hadamard_rows_gpu,
};
use super::{GpuGemmScratch, GpuLinear, GpuLinearBacking};

static WARNED_UNDERSIZED_ROT_X: AtomicBool = AtomicBool::new(false);

impl GpuLinear {
    /// Execute `out = x * W^T + bias` on GPU (`x: [batch, in_dim]`, `out: [batch, out_dim]`).
    ///
    /// Automatically dispatches pure-`i32` `128×128×64` INT8 WMMA (`118 TOPS` on `gfx1151`)
    /// with single-pass fused regular Hadamard `convrot` + per-row INT8 quantization and fused
    /// bias epilogue for `W8A8Int8ConvRot` / `W8A8Int8`, native HIPRTC `128×128×64` FP8->FP16
    /// WMMA for `Fp8E4M3Scaled`, and portable CubeCL kernels everywhere else.
    pub fn forward(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        batch: usize,
    ) {
        if batch == 0 {
            return;
        }
        if self.try_forward_quant_fast(dev, x, out, scratch, batch) {
            return;
        }
        if let Some(g) = self.convrot_group_size {
            let need = batch * self.in_dim;
            if scratch.rot_x.len >= need {
                regular_hadamard_rows_gpu(dev, x, &scratch.rot_x, batch, self.in_dim, g);
                self.forward_pre_rotated(dev, &scratch.rot_x, out, scratch, batch);
            } else {
                if !WARNED_UNDERSIZED_ROT_X.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        need,
                        capacity = scratch.rot_x.len,
                        batch,
                        in_dim = self.in_dim,
                        "GpuGemmScratch::rot_x is undersized; allocating temporary buffer per call. \
                         Size GpuGemmScratch::new with max_batch * max_cols >= need to avoid allocation thrashing."
                    );
                }
                let tmp = dev.empty_f32(need);
                regular_hadamard_rows_gpu(dev, x, &tmp, batch, self.in_dim, g);
                self.forward_pre_rotated(dev, &tmp, out, scratch, batch);
            }
            return;
        }
        self.forward_pre_rotated(dev, x, out, scratch, batch);
    }

    /// Dispatch backend-specific quantized fast paths (including fused bias epilogue) for
    /// unrotated activations. Returns `true` when the projection (and any bias add) is complete.
    ///
    /// Note: `dubu_kernels::kernels::gemm::{try_gemm_w8a8_per_row_xmx_or_tiled,
    /// try_gemm_fp8_e4m3_xmx_or_tiled}` have matching parameter signatures, but their shared
    /// `select_dit_quant_dispatch` promotes any device with `max_shared_mem_bytes >= 16 KiB`
    /// into `TiledF32` (not only Intel XMX). Calling them ahead of `fp8_w8a8.rs` would shadow
    /// CUDA `cp.async` WMMA, RDNA3 HIP `128×128` WMMA, and Wave32 `64×128` CMMA, and alter
    /// non-HIP fallback behavior. XMX/tiled dispatch therefore stays in `dubu-kernels` /
    /// `fp8_w8a8.rs` after backend-specific WMMA/CMMA checks.
    #[cfg_attr(
        not(all(feature = "hip", target_os = "linux")),
        allow(unused_variables)
    )]
    fn try_forward_quant_fast(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        batch: usize,
    ) -> bool {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if batch < 16 || self.out_dim < 16 || !self.in_dim.is_multiple_of(64) {
                return false;
            }
            return match &self.backing {
                GpuLinearBacking::W8A8PerRowPacked {
                    packed_u32,
                    scales,
                    rows,
                    cols,
                } => {
                    if scratch.x_q8_qs.len < batch * (*cols / 4) || scratch.x_q8_scales.len < batch
                    {
                        return false;
                    }
                    let q_ok = match self.convrot_group_size {
                        Some(g) => hiprtc_diffusion::try_hadamard_quant_per_row_i8(
                            dev,
                            x,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            batch,
                            *cols,
                            g,
                        ),
                        None => hiprtc_diffusion::try_quant_per_row_i8(
                            dev,
                            x,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            batch,
                            *cols,
                        ),
                    };
                    if !q_ok {
                        return false;
                    }
                    hiprtc_diffusion::try_gemm_w8a8_per_row_i8(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        packed_u32,
                        scales,
                        self.bias.as_ref(),
                        out,
                        batch,
                        *rows,
                        *cols,
                    )
                }
                GpuLinearBacking::Fp8E4M3Packed {
                    packed_u32,
                    scales,
                    per_row_scale,
                    rows,
                    cols,
                } => {
                    if scratch.rot_x.len * 2 < batch * (*cols) {
                        return false;
                    }
                    if !hiprtc_diffusion::try_cvt_f32_to_f16(
                        dev,
                        x,
                        &scratch.rot_x,
                        batch * (*cols),
                    ) {
                        return false;
                    }
                    hiprtc_diffusion::try_gemm_fp8_e4m3_f16(
                        dev,
                        &scratch.rot_x,
                        packed_u32,
                        scales,
                        self.bias.as_ref(),
                        out,
                        batch,
                        *rows,
                        *cols,
                        *per_row_scale,
                    )
                }
                GpuLinearBacking::Matrix(_) | GpuLinearBacking::SvdQuantW4A4 { .. } => false,
            };
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            false
        }
    }

    /// Dispatch backend-specific quantized fast paths (including fused bias epilogue) for
    /// pre-rotated activations. Returns `true` when the projection (and any bias add) is complete.
    #[cfg_attr(
        not(all(feature = "hip", target_os = "linux")),
        allow(unused_variables)
    )]
    fn try_forward_pre_rotated_quant_fast(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        batch: usize,
    ) -> bool {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            if let GpuLinearBacking::W8A8PerRowPacked {
                packed_u32,
                scales,
                rows,
                cols,
            } = &self.backing
            {
                return batch >= 16
                    && *rows >= 16
                    && cols.is_multiple_of(64)
                    && scratch.x_q8_qs.len >= batch * (*cols / 4)
                    && scratch.x_q8_scales.len >= batch
                    && hiprtc_diffusion::try_quant_per_row_i8(
                        dev,
                        x,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        *cols,
                    )
                    && hiprtc_diffusion::try_gemm_w8a8_per_row_i8(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        packed_u32,
                        scales,
                        self.bias.as_ref(),
                        out,
                        batch,
                        *rows,
                        *cols,
                    );
            }
        }
        false
    }

    /// Execute `out = x_in * W^T + bias` assuming `x_in` has already been Hadamard-rotated
    /// (when `convrot_group_size.is_some()`). Allows sibling projections (`q/k/v/gate` or
    /// `mlp_gate/mlp_up`) to share one GPU Hadamard rotation per block.
    pub fn forward_pre_rotated(
        &self,
        dev: &Device,
        x: &GpuBuffer,
        out: &GpuBuffer,
        scratch: &GpuGemmScratch,
        batch: usize,
    ) {
        if batch == 0 {
            return;
        }
        match &self.backing {
            GpuLinearBacking::W8A8PerRowPacked {
                packed_u32,
                scales,
                rows,
                cols,
            } => {
                if self.try_forward_pre_rotated_quant_fast(dev, x, out, scratch, batch) {
                    return;
                }
                gemm_w8a8_per_row_f32_gpu(dev, packed_u32, scales, x, out, batch, *rows, *cols);
            }
            GpuLinearBacking::Fp8E4M3Packed {
                packed_u32,
                scales,
                per_row_scale,
                rows,
                cols,
            } => {
                gemm_fp8_e4m3_gpu(
                    dev,
                    packed_u32,
                    scales,
                    x,
                    out,
                    batch,
                    *rows,
                    *cols,
                    *per_row_scale,
                );
            }
            GpuLinearBacking::Matrix(weight) => {
                let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
                if batch > gemv_max
                    && let WeightMatrix::Q8_0SoA {
                        qs,
                        scales,
                        rows,
                        cols,
                        qs_row_stride_u32,
                        scales_per_row_u32,
                    } = weight
                {
                    let need_qs = batch * (*cols / 4);
                    let need_sc = batch * (*cols / 32);
                    let x_qs = if scratch.x_q8_qs.len >= need_qs {
                        Some(&scratch.x_q8_qs)
                    } else {
                        None
                    };
                    let x_sc = if scratch.x_q8_scales.len >= need_sc {
                        Some(&scratch.x_q8_scales)
                    } else {
                        None
                    };
                    #[cfg(all(feature = "hip", target_os = "linux"))]
                    if let (Some(xq), Some(xs)) = (x_qs, x_sc)
                        && dubu_kernels::kernels::hiprtc::try_gemm_q8_0_soa_i8_quantizing_into(
                            dev,
                            qs,
                            scales,
                            x,
                            xq,
                            xs,
                            out,
                            batch,
                            *rows,
                            *cols,
                            *qs_row_stride_u32,
                            *scales_per_row_u32,
                        )
                    {
                        if let Some(b) = &self.bias {
                            add_bias_rows(dev, out, b, batch, self.out_dim);
                        }
                        return;
                    }
                    gemm::gemm_q8_0_soa_with_scratch(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        Some(&scratch.partial),
                        x_qs,
                        x_sc,
                        batch,
                        *rows,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    );
                } else {
                    weight.linear(dev, x, out, &scratch.partial, batch);
                }
            }
            GpuLinearBacking::SvdQuantW4A4 {
                residual,
                low_rank_r,
                low_rank_l,
                rank,
            } => {
                residual.linear(dev, x, out, &scratch.partial, batch);
                let rank_elems = batch * (*rank);
                let mut hidden_slot = scratch
                    .svd_hidden
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if hidden_slot.as_ref().is_none_or(|buf| buf.len < rank_elems) {
                    *hidden_slot = Some(dev.empty_f32(rank_elems.max(1)));
                }
                let hidden = hidden_slot
                    .as_ref()
                    .expect("SVDQuant hidden scratch allocated");
                low_rank_r.linear(dev, x, hidden, &scratch.partial, batch);
                let low_elems = batch * self.out_dim;
                let mut low_slot = scratch
                    .svd_low_out
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if low_slot.as_ref().is_none_or(|buf| buf.len < low_elems) {
                    *low_slot = Some(dev.empty_f32(low_elems.max(1)));
                }
                let low_out = low_slot
                    .as_ref()
                    .expect("SVDQuant low-rank scratch allocated");
                low_rank_l.linear(dev, hidden, low_out, &scratch.partial, batch);
                add_inplace_gpu(dev, out, low_out, low_elems);
            }
        }

        if let Some(b) = &self.bias {
            add_bias_rows(dev, out, b, batch, self.out_dim);
        }
    }
}

/// Execute multiple sibling [`GpuLinear`] projections sharing the exact same input activation `x`.
///
/// On RDNA 3/3.5/4 HIP:
/// - When all targets are `W8A8PerRowPacked` with identical `convrot_group_size`, performs
///   single-pass fused Hadamard + per-row INT8 quantization **once** into
///   `(scratch.x_q8_qs, scratch.x_q8_scales)` and dispatches every target directly through
///   pure-`i32` `128×128×64` INT8 WMMA with fused bias epilogue.
/// - When all targets are `Fp8E4M3Packed`, converts `x -> f16` **once** into `scratch.rot_x`
///   and dispatches every target directly through native `128×128×64` FP8->FP16 WMMA.
pub fn forward_shared_input(
    dev: &Device,
    x: &GpuBuffer,
    targets: &[(&GpuLinear, &GpuBuffer)],
    scratch: &GpuGemmScratch,
    batch: usize,
) {
    if batch == 0 || targets.is_empty() {
        return;
    }
    let first = targets[0].0;
    let in_dim = first.in_dim;
    let shared_rot = first.convrot_group_size;
    let all_same_rot = targets
        .iter()
        .all(|(lin, _)| lin.in_dim == in_dim && lin.convrot_group_size == shared_rot);

    #[cfg(all(feature = "hip", target_os = "linux"))]
    if batch >= 16 && in_dim.is_multiple_of(64) {
        let all_w8a8 = all_same_rot
            && scratch.x_q8_qs.len >= batch * (in_dim / 4)
            && scratch.x_q8_scales.len >= batch
            && targets.iter().all(|(lin, _)| {
                lin.out_dim >= 16
                    && matches!(lin.backing, GpuLinearBacking::W8A8PerRowPacked { .. })
            });
        if all_w8a8 {
            let q_ok = match shared_rot {
                Some(g) => hiprtc_diffusion::try_hadamard_quant_per_row_i8(
                    dev,
                    x,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch,
                    in_dim,
                    g,
                ),
                None => hiprtc_diffusion::try_quant_per_row_i8(
                    dev,
                    x,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch,
                    in_dim,
                ),
            };
            if q_ok {
                let mut all_ok = true;
                for (idx, (lin, out)) in targets.iter().enumerate() {
                    let dispatched = if let GpuLinearBacking::W8A8PerRowPacked {
                        packed_u32,
                        scales,
                        rows,
                        cols,
                    } = &lin.backing
                    {
                        hiprtc_diffusion::try_gemm_w8a8_per_row_i8(
                            dev,
                            &scratch.x_q8_qs,
                            &scratch.x_q8_scales,
                            packed_u32,
                            scales,
                            lin.bias.as_ref(),
                            out,
                            batch,
                            *rows,
                            *cols,
                        )
                    } else {
                        false
                    };
                    if !dispatched {
                        for (rem_lin, rem_out) in &targets[idx..] {
                            rem_lin.forward(dev, x, rem_out, scratch, batch);
                        }
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    return;
                }
            }
        }

        let all_fp8 = scratch.rot_x.len * 2 >= batch * in_dim
            && targets.iter().all(|(lin, _)| {
                lin.in_dim == in_dim
                    && lin.out_dim >= 16
                    && lin.convrot_group_size.is_none()
                    && matches!(lin.backing, GpuLinearBacking::Fp8E4M3Packed { .. })
            });
        if all_fp8 && hiprtc_diffusion::try_cvt_f32_to_f16(dev, x, &scratch.rot_x, batch * in_dim) {
            let mut all_ok = true;
            for (idx, (lin, out)) in targets.iter().enumerate() {
                let dispatched = if let GpuLinearBacking::Fp8E4M3Packed {
                    packed_u32,
                    scales,
                    per_row_scale,
                    rows,
                    cols,
                } = &lin.backing
                {
                    hiprtc_diffusion::try_gemm_fp8_e4m3_f16(
                        dev,
                        &scratch.rot_x,
                        packed_u32,
                        scales,
                        lin.bias.as_ref(),
                        out,
                        batch,
                        *rows,
                        *cols,
                        *per_row_scale,
                    )
                } else {
                    false
                };
                if !dispatched {
                    for (rem_lin, rem_out) in &targets[idx..] {
                        rem_lin.forward(dev, x, rem_out, scratch, batch);
                    }
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return;
            }
        }

        let all_q8_soa = all_same_rot
            && shared_rot.is_none()
            && batch >= 32
            && scratch.x_q8_qs.len >= batch * (in_dim / 4)
            && scratch.x_q8_scales.len >= batch * (in_dim / 32)
            && targets.iter().all(|(lin, _)| {
                lin.out_dim >= 16
                    && matches!(
                        lin.backing,
                        GpuLinearBacking::Matrix(WeightMatrix::Q8_0SoA { .. })
                    )
            });
        if all_q8_soa
            && dubu_kernels::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                dev,
                x,
                &scratch.x_q8_qs,
                &scratch.x_q8_scales,
                batch * (in_dim / 32),
            )
        {
            let mut all_ok = true;
            for (idx, (lin, out)) in targets.iter().enumerate() {
                let dispatched = if let GpuLinearBacking::Matrix(WeightMatrix::Q8_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                }) = &lin.backing
                {
                    if dubu_kernels::kernels::hiprtc::try_gemm_q8_0_soa_preq_i8(
                        dev,
                        qs,
                        scales,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        out,
                        batch,
                        *rows,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    ) {
                        if let Some(b) = &lin.bias {
                            add_bias_rows(dev, out, b, batch, lin.out_dim);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !dispatched {
                    for (rem_lin, rem_out) in &targets[idx..] {
                        rem_lin.forward(dev, x, rem_out, scratch, batch);
                    }
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return;
            }
        }
    }

    if all_same_rot
        && let Some(g) = shared_rot
        && scratch.rot_x.len >= batch * in_dim
    {
        regular_hadamard_rows_gpu(dev, x, &scratch.rot_x, batch, in_dim, g);
        for (lin, out) in targets {
            lin.forward_pre_rotated(dev, &scratch.rot_x, out, scratch, batch);
        }
        return;
    }

    for (lin, out) in targets {
        lin.forward(dev, x, out, scratch, batch);
    }
}

/// Execute `act_out = silu(gate(x)) * up(x)` using fused `128×64×64` pure-`i32` INT8 WMMA
/// (`W8A8PerRowPacked`) or fused `128×64×64` FP8->FP16 WMMA (`Fp8E4M3Packed`) on RDNA 3/3.5/4
/// HIP, eliminating intermediate `gate_buf`/`up_buf` VRAM writes and reads.
#[allow(clippy::too_many_arguments)]
pub fn forward_swiglu_pair(
    dev: &Device,
    x: &GpuBuffer,
    gate: &GpuLinear,
    up: &GpuLinear,
    gate_buf: &GpuBuffer,
    up_buf: &GpuBuffer,
    act_out: &GpuBuffer,
    scratch: &GpuGemmScratch,
    batch: usize,
) {
    if batch == 0 {
        return;
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if gate.in_dim == up.in_dim
        && gate.out_dim == up.out_dim
        && gate.convrot_group_size == up.convrot_group_size
        && batch >= 16
        && gate.out_dim >= 32
        && gate.in_dim.is_multiple_of(64)
    {
        match (&gate.backing, &up.backing) {
            (
                GpuLinearBacking::W8A8PerRowPacked {
                    packed_u32: g_w,
                    scales: g_sc,
                    rows,
                    cols,
                },
                GpuLinearBacking::W8A8PerRowPacked {
                    packed_u32: u_w,
                    scales: u_sc,
                    ..
                },
            ) if scratch.x_q8_qs.len >= batch * (*cols / 4) && scratch.x_q8_scales.len >= batch => {
                let q_ok = match gate.convrot_group_size {
                    Some(g) => hiprtc_diffusion::try_hadamard_quant_per_row_i8(
                        dev,
                        x,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        *cols,
                        g,
                    ),
                    None => hiprtc_diffusion::try_quant_per_row_i8(
                        dev,
                        x,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        batch,
                        *cols,
                    ),
                };
                if q_ok
                    && hiprtc_diffusion::try_gemm_w8a8_per_row_gate_up_swiglu_i8(
                        dev,
                        &scratch.x_q8_qs,
                        &scratch.x_q8_scales,
                        g_w,
                        g_sc,
                        gate.bias.as_ref(),
                        u_w,
                        u_sc,
                        up.bias.as_ref(),
                        act_out,
                        batch,
                        *rows,
                        *cols,
                    )
                {
                    return;
                }
            }
            (
                GpuLinearBacking::Fp8E4M3Packed {
                    packed_u32: g_w,
                    scales: g_sc,
                    per_row_scale: g_pr,
                    rows,
                    cols,
                },
                GpuLinearBacking::Fp8E4M3Packed {
                    packed_u32: u_w,
                    scales: u_sc,
                    per_row_scale: u_pr,
                    ..
                },
            ) if g_pr == u_pr
                && gate.convrot_group_size.is_none()
                && scratch.rot_x.len * 2 >= batch * (*cols) =>
            {
                if hiprtc_diffusion::try_cvt_f32_to_f16(dev, x, &scratch.rot_x, batch * (*cols))
                    && hiprtc_diffusion::try_gemm_fp8_e4m3_gate_up_swiglu_f16(
                        dev,
                        &scratch.rot_x,
                        g_w,
                        g_sc,
                        gate.bias.as_ref(),
                        u_w,
                        u_sc,
                        up.bias.as_ref(),
                        act_out,
                        batch,
                        *rows,
                        *cols,
                        *g_pr,
                    )
                {
                    return;
                }
            }
            (
                GpuLinearBacking::Matrix(WeightMatrix::Q8_0SoA {
                    qs: g_qs,
                    scales: g_scales,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                }),
                GpuLinearBacking::Matrix(WeightMatrix::Q8_0SoA {
                    qs: u_qs,
                    scales: u_scales,
                    qs_row_stride_u32: u_stride,
                    scales_per_row_u32: u_sc_stride,
                    ..
                }),
            ) if gate.bias.is_none()
                && up.bias.is_none()
                && gate.convrot_group_size.is_none()
                && batch >= 32
                && qs_row_stride_u32 == u_stride
                && scales_per_row_u32 == u_sc_stride
                && scratch.x_q8_qs.len >= batch * (*cols / 4)
                && scratch.x_q8_scales.len >= batch * (*cols / 32) =>
            {
                if dubu_kernels::kernels::hiprtc::try_quantize_f32_to_q8_1_w32(
                    dev,
                    x,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    batch * (*cols / 32),
                ) && dubu_kernels::kernels::hiprtc::try_gemm_q8_0_soa_gate_up_act_preq_i8(
                    dev,
                    g_qs,
                    g_scales,
                    u_qs,
                    u_scales,
                    &scratch.x_q8_qs,
                    &scratch.x_q8_scales,
                    act_out,
                    batch,
                    *rows,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                    0,
                ) {
                    return;
                }
            }
            _ => {}
        }
    }

    forward_shared_input(dev, x, &[(gate, gate_buf), (up, up_buf)], scratch, batch);
    fused_swiglu_chunked(dev, gate_buf, up_buf, act_out, batch * gate.out_dim);
}
