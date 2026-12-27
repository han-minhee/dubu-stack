use super::super::*;

/// Opt-in consumption of prequantized Q8_1 activations in the T1 kernel
/// (`DUBU_DEV_Q8_GEMM_T1_XQ8=1`, requires T1); default OFF because dequantized
/// f16(q*d) is not bit-identical to the f32-X -> f16 baseline.
#[inline]
fn hiprtc_q8_gemm_t1_xq8_enabled() -> bool {
    crate::kernels::env::env_bool("DUBU_DEV_Q8_GEMM_T1_XQ8", false)
}

/// T1 block raster override: `DUBU_DEV_Q8_GEMM_T1_RASTER=moe|row|row_innermost`
/// selects the row-innermost MoE raster; default is dense GroupSize=8.
#[inline]
fn hiprtc_q8_gemm_t1_raster_moe() -> bool {
    matches!(
        std::env::var("DUBU_DEV_Q8_GEMM_T1_RASTER")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("moe") | Some("row") | Some("row_innermost")
    )
}

/// Env gate for the T1 loop-diet kernel variants (`DUBU_DEV_Q8_T1_DIET=1`,
/// default OFF: unset/`0` keeps the baseline `gemm_q8_0_t1_128x128_bk64*`).
#[inline]
fn hiprtc_q8_gemm_t1_diet_enabled() -> bool {
    crate::kernels::env::env_bool("DUBU_DEV_Q8_T1_DIET", false)
}

/// Env gate for the Variant C fused gate/up + GLU prefill GEMM
/// (`DUBU_DEV_Q8_T1_GATE_UP=1`, default OFF).
#[inline]
fn hiprtc_q8_gemm_t1_gate_up_enabled() -> bool {
    crate::kernels::env::env_bool("DUBU_DEV_Q8_T1_GATE_UP", false)
}

/// Wave32 WMMA T1 prefill GEMM (`128x128x64`, 256 threads, 36,864 B single-buffer LDS).
/// Consumes Q8_0 SoA weights and either f32 `X` (bit-identical rounding order to the
/// CubeCL f16 WMMA loader) or, when `DUBU_DEV_Q8_GEMM_T1_XQ8=1` and prequantized
/// `x_q8_qs/x_q8_scales` are supplied, the Q8_1 activation blocks directly.
///
/// Dispatch is gated by `t1_layout::q8_gemm_t1_dispatch` (default-on for the
/// Q8_0SoA with_scratch path when `k_split == 1` and `batch >= 64`) and
/// `t1_layout::q8_gemm_t1_split_dispatch` (baseline split-K shapes when every
/// K range boundary is a multiple of `T1_BK = 64` and the split grid meets the
/// occupancy floor); opt-in for the generic strided path via
/// `DUBU_DEV_Q8_GEMM_T1=1`, and disabled everywhere with `DUBU_DEV_Q8_GEMM_T1=0`.
///
/// When `k_split > 1`, the partial T1 kernel writes `k_split` partial outputs
/// into `partial_scratch` at `split_id * batch * rows` and then the baseline
/// `reduce_gemm_ksplit` kernel sums them in split order (bit-exact vs the
/// baseline split-K path).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_t1(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    path: crate::kernels::t1_layout::Q8GemmT1Path,
    k_split: u32,
    k_unit: usize,
) -> bool {
    let mode = crate::kernels::t1_layout::q8_gemm_t1_mode();
    let (num_m, num_n) = crate::kernels::t1_layout::t1_tile_grid(batch, rows);
    let t1_tiles = num_m.saturating_mul(num_n);
    let split_plan = if k_split > 1 {
        if !crate::kernels::t1_layout::q8_gemm_t1_split_dispatch(
            mode, path, k_split, batch, t1_tiles,
        ) {
            return false;
        }
        let Some(plan) = crate::kernels::t1_layout::q8_gemm_t1_split_plan(k_split, cols, k_unit)
        else {
            return false;
        };
        let Some(ps) = partial_scratch else {
            return false;
        };
        if ps.len < batch.saturating_mul(rows).saturating_mul(k_split as usize) {
            return false;
        }
        Some((plan, ps))
    } else {
        if !crate::kernels::t1_layout::q8_gemm_t1_dispatch(mode, path, k_split, batch) {
            return false;
        }
        None
    };
    if !hiprtc_gemm_enabled()
        || !can_use_hiprtc(dev)
        || batch < 32
        || rows < 32
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(total_elems) = batch.checked_mul(cols) else {
        return false;
    };
    // 32-bit element offsets inside the device loop: require batch*cols and the weight
    // row offsets to stay below i32::MAX.
    if total_elems > (i32::MAX as usize) / 2
        || rows
            .checked_mul(qs_row_stride_u32.max(scales_per_row_u32 * 2))
            .is_none_or(|n| n > i32::MAX as usize)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 {
        return false;
    }
    let Ok(grid_x) = u32::try_from(t1_tiles) else {
        return false;
    };
    let grid = (grid_x, 1, 1);
    let (x_scale, inv_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let xq8_ok = split_plan.is_none()
        && hiprtc_q8_gemm_t1_xq8_enabled()
        && total_elems <= (i32::MAX as usize) / 2
        && rt.has_fn("gemm_q8_0_t1_128x128_bk64_xq8")
        && x_q8_qs.is_some_and(|b| b.len >= (total_elems / 4).next_multiple_of(4))
        && x_q8_scales.is_some_and(|b| b.len >= total_elems / 32);
    if xq8_ok {
        let (Some(xq), Some(xsc)) = (x_q8_qs, x_q8_scales) else {
            return false;
        };
        let inputs = [
            xq.handle.clone(),
            xsc.handle.clone(),
            qs.handle.clone(),
            scales.handle.clone(),
        ];
        let outputs = [out.handle.clone()];
        let ok = unsafe {
            enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
                let mut p_xq = ins[0];
                let mut p_xsc = ins[1];
                let mut p_qs = ins[2];
                let mut p_sc = ins[3];
                let mut p_y = outs[0];
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                // Q8_1 activations are dequantized without an extra x_scale factor.
                let mut p_inv = 1.0f32;
                let mut params: [*mut c_void; 11] = [
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xsc as *mut HipDevicePtr).cast(),
                    (&mut p_qs as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                    (&mut p_inv as *mut f32).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_t1_128x128_bk64_xq8",
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_t1_128x128_bk64_xq8 failed"))
            })
        };
        if ok {
            dev.record_launch();
        }
        return ok;
    }
    if let Some((plan, ps)) = split_plan {
        if !rt.has_fn("gemm_q8_0_t1_128x128_bk64_split") {
            return false;
        }
        let ks = plan.k_split;
        let k_step = plan.k_step;
        let split_grid = (grid_x, 1, ks);
        let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
        let outputs = [ps.handle.clone()];
        let ok = unsafe {
            enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
                let mut p_x = ins[0];
                let mut p_qs = ins[1];
                let mut p_sc = ins[2];
                let mut p_y = outs[0];
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut p_xscale = x_scale;
                let mut p_inv = inv_scale;
                let mut p_step = k_step as c_int;
                let mut params: [*mut c_void; 12] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_qs as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                    (&mut p_xscale as *mut f32).cast(),
                    (&mut p_inv as *mut f32).cast(),
                    (&mut p_step as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_t1_128x128_bk64_split",
                    split_grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_t1_128x128_bk64_split failed"))
            })
        };
        if ok {
            dev.record_launch();
            // Same reduce kernel as the baseline split-K path, so accumulation order
            // (and therefore the f32 bits) matches.
            crate::kernels::gemm::reduce_gemm_ksplit(dev, ps, out, batch, rows, ks);
        }
        return ok;
    }
    let raster_moe = hiprtc_q8_gemm_t1_raster_moe();
    let kname: &'static str = if hiprtc_q8_gemm_t1_diet_enabled() && !raster_moe {
        let diet = crate::kernels::t1_diet::t1_diet_variant_name(cols);
        if !rt.has_fn(diet) {
            return false;
        }
        diet
    } else if raster_moe {
        "gemm_q8_0_t1_128x128_bk64_moe"
    } else {
        "gemm_q8_0_t1_128x128_bk64"
    };
    if !rt.has_fn(kname) {
        return false;
    }
    let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_qs = ins[1];
            let mut p_sc = ins[2];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut p_qst = qs_row_stride_u32 as c_int;
            let mut p_spr = (scales_per_row_u32 * 2) as c_int;
            let mut p_xscale = x_scale;
            let mut p_inv = inv_scale;
            let mut params: [*mut c_void; 11] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
                (&mut p_xscale as *mut f32).cast(),
                (&mut p_inv as *mut f32).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_t1_128x128_bk64 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

struct Q8T1GateUpCPlan {
    rt: &'static HiprtcRuntime,
    qs_row_stride_u32: usize,
    scales_per_row_f16: usize,
    grid: (u32, u32, u32),
    x_scale: f32,
    inv_scale: f32,
}

/// Shared guard + launch shape for the Variant C fused gate/up kernels.
#[allow(clippy::too_many_arguments)]
fn q8_t1_gate_up_c_plan(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    gate_rows: usize,
    gate_cols: usize,
    gate_qs_row_stride_u32: usize,
    gate_scales_per_row_u32: usize,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    up_rows: usize,
    up_cols: usize,
    up_qs_row_stride_u32: usize,
    up_scales_per_row_u32: usize,
    x: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
) -> Option<Q8T1GateUpCPlan> {
    if !hiprtc_q8_gemm_t1_gate_up_enabled()
        || !hiprtc_q8_gemm_t1_diet_enabled()
        || !hiprtc_gemm_enabled()
        || !can_use_hiprtc(dev)
        || !crate::kernels::gemm::q8_gemm_f16_wmma_mode()
        || hiprtc_q8_gemm_t1_xq8_enabled()
    {
        return None;
    }
    let rows_equal = gate_rows == up_rows && gate_rows > 0;
    let cols_equal = gate_cols == up_cols;
    let strides_equal = gate_qs_row_stride_u32 == up_qs_row_stride_u32
        && gate_scales_per_row_u32 == up_scales_per_row_u32;
    if !rows_equal || !cols_equal || !strides_equal {
        return None;
    }
    if !crate::kernels::t1_diet::gate_up_weight_layout_fits(
        gate_rows,
        gate_qs_row_stride_u32,
        gate_scales_per_row_u32,
        gate_qs.len,
        gate_scales.len,
    ) || !crate::kernels::t1_diet::gate_up_weight_layout_fits(
        up_rows,
        up_qs_row_stride_u32,
        up_scales_per_row_u32,
        up_qs.len,
        up_scales.len,
    ) {
        return None;
    }
    let baseline_ksplit = crate::kernels::gemm::q8_soa_baseline_ksplit(
        dev,
        Some(partial_scratch),
        batch,
        gate_rows,
        gate_cols,
    );
    let t1_enabled = crate::kernels::t1_layout::q8_gemm_t1_dispatch(
        crate::kernels::t1_layout::q8_gemm_t1_mode(),
        crate::kernels::t1_layout::Q8GemmT1Path::WithScratch,
        baseline_ksplit,
        batch,
    );
    let rt = runtime_strict()?;
    if !crate::kernels::t1_diet::q8_t1_gate_up_c_dispatch(
        rt.is_gfx11,
        batch,
        gate_rows,
        gate_cols,
        baseline_ksplit,
        rows_equal,
        strides_equal,
        gate_qs_row_stride_u32,
        gate_scales_per_row_u32,
        x.len,
        !hiprtc_q8_gemm_t1_xq8_enabled(),
        crate::kernels::gemm::q8_gemm_f16_wmma_mode(),
        t1_enabled,
    ) {
        return None;
    }
    let (num_m, num_n) = crate::kernels::t1_diet::vc_tile_grid(batch, gate_rows);
    let grid_x = u32::try_from(num_m.checked_mul(num_n)?).ok()?;
    if grid_x == 0 {
        return None;
    }
    let (x_scale, inv_scale) = crate::kernels::t1_diet::t1_scales_for_cols(gate_cols);
    let scales_per_row_f16 = gate_scales_per_row_u32.checked_mul(2)?;
    Some(Q8T1GateUpCPlan {
        rt,
        qs_row_stride_u32: gate_qs_row_stride_u32,
        scales_per_row_f16,
        grid: (grid_x, 1, 1),
        x_scale,
        inv_scale,
    })
}

/// Env-gated Variant C fused gate/up + GLU prefill GEMM (`DUBU_DEV_Q8_T1_GATE_UP=1`,
/// default OFF). Consumes the two existing `Q8_0SoA` weight buffers directly
/// (virtual row interleave, no repack) and f32 `X`, writing the activated f32
/// result `[batch, features]` from the strict-IEEE HIPRTC module (`-O3`, no
/// `-ffast-math`) so `expf`/division match CubeCL's `fused_geglu`/`fused_swiglu`.
/// Returns `false` on any guard failure so callers fall back to the exact
/// separate gate/up GEMMs + activation path.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_t1_gate_up_c(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    gate_rows: usize,
    gate_cols: usize,
    gate_qs_row_stride_u32: usize,
    gate_scales_per_row_u32: usize,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    up_rows: usize,
    up_cols: usize,
    up_qs_row_stride_u32: usize,
    up_scales_per_row_u32: usize,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
    act: crate::kernels::t1_gate_up::GateUpAct,
) -> bool {
    let Some(plan) = q8_t1_gate_up_c_plan(
        dev,
        gate_qs,
        gate_scales,
        gate_rows,
        gate_cols,
        gate_qs_row_stride_u32,
        gate_scales_per_row_u32,
        up_qs,
        up_scales,
        up_rows,
        up_cols,
        up_qs_row_stride_u32,
        up_scales_per_row_u32,
        x,
        partial_scratch,
        batch,
    ) else {
        return false;
    };
    let Some(out_elems) = batch.checked_mul(gate_rows) else {
        return false;
    };
    if out.len < out_elems {
        return false;
    }
    let kname = crate::kernels::t1_diet::gate_up_c_kernel_name(
        matches!(act, crate::kernels::t1_gate_up::GateUpAct::SwiGlu),
        gate_cols,
    );
    if !plan.rt.has_fn(kname) {
        return false;
    }
    let inputs = [
        x.handle.clone(),
        gate_qs.handle.clone(),
        gate_scales.handle.clone(),
        up_qs.handle.clone(),
        up_scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let rt = plan.rt;
    let grid = plan.grid;
    let qst = plan.qs_row_stride_u32 as c_int;
    let spr = plan.scales_per_row_f16 as c_int;
    let x_scale = plan.x_scale;
    let inv_scale = plan.inv_scale;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_gqs = ins[1];
            let mut p_gsc = ins[2];
            let mut p_uqs = ins[3];
            let mut p_usc = ins[4];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = gate_rows as c_int;
            let mut p_k = gate_cols as c_int;
            let mut p_qst = qst;
            let mut p_spr = spr;
            let mut p_xscale = x_scale;
            let mut p_inv = inv_scale;
            let mut params: [*mut c_void; 13] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_gqs as *mut HipDevicePtr).cast(),
                (&mut p_gsc as *mut HipDevicePtr).cast(),
                (&mut p_uqs as *mut HipDevicePtr).cast(),
                (&mut p_usc as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
                (&mut p_xscale as *mut f32).cast(),
                (&mut p_inv as *mut f32).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (512, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_t1_gate_up_c failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Pre-activation debug epilogue launch for the microbench parity gate: writes
/// the raw gate and up accumulators to separate `[batch, features]` buffers so
/// fused C can be compared bit-exactly against separate T1 gate/up GEMMs.
/// Never called from production model dispatch.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_t1_gate_up_c_preact(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    gate_rows: usize,
    gate_cols: usize,
    gate_qs_row_stride_u32: usize,
    gate_scales_per_row_u32: usize,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    up_rows: usize,
    up_cols: usize,
    up_qs_row_stride_u32: usize,
    up_scales_per_row_u32: usize,
    x: &GpuBuffer,
    gate_out: &GpuBuffer,
    up_out: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
) -> bool {
    let Some(plan) = q8_t1_gate_up_c_plan(
        dev,
        gate_qs,
        gate_scales,
        gate_rows,
        gate_cols,
        gate_qs_row_stride_u32,
        gate_scales_per_row_u32,
        up_qs,
        up_scales,
        up_rows,
        up_cols,
        up_qs_row_stride_u32,
        up_scales_per_row_u32,
        x,
        partial_scratch,
        batch,
    ) else {
        return false;
    };
    let Some(out_elems) = batch.checked_mul(gate_rows) else {
        return false;
    };
    if gate_out.len < out_elems || up_out.len < out_elems {
        return false;
    }
    let kname = crate::kernels::t1_diet::gate_up_c_preact_kernel_name(gate_cols);
    if !plan.rt.has_fn(kname) {
        return false;
    }
    let inputs = [
        x.handle.clone(),
        gate_qs.handle.clone(),
        gate_scales.handle.clone(),
        up_qs.handle.clone(),
        up_scales.handle.clone(),
    ];
    let outputs = [gate_out.handle.clone(), up_out.handle.clone()];
    let rt = plan.rt;
    let grid = plan.grid;
    let qst = plan.qs_row_stride_u32 as c_int;
    let spr = plan.scales_per_row_f16 as c_int;
    let x_scale = plan.x_scale;
    let inv_scale = plan.inv_scale;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_gqs = ins[1];
            let mut p_gsc = ins[2];
            let mut p_uqs = ins[3];
            let mut p_usc = ins[4];
            let mut p_yg = outs[0];
            let mut p_yu = outs[1];
            let mut p_m = batch as c_int;
            let mut p_n = gate_rows as c_int;
            let mut p_k = gate_cols as c_int;
            let mut p_qst = qst;
            let mut p_spr = spr;
            let mut p_xscale = x_scale;
            let mut p_inv = inv_scale;
            let mut params: [*mut c_void; 14] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_gqs as *mut HipDevicePtr).cast(),
                (&mut p_gsc as *mut HipDevicePtr).cast(),
                (&mut p_uqs as *mut HipDevicePtr).cast(),
                (&mut p_usc as *mut HipDevicePtr).cast(),
                (&mut p_yg as *mut HipDevicePtr).cast(),
                (&mut p_yu as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
                (&mut p_xscale as *mut f32).cast(),
                (&mut p_inv as *mut f32).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (512, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_t1_gate_up_c_preact failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}
