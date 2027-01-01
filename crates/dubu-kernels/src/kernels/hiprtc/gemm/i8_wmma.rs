use super::super::*;

#[inline]
fn i8_q8_wmma_enabled() -> bool {
    hiprtc_gemm_enabled() && std::env::var_os("DUBU_HIPRTC_NO_I8_WMMA").is_none()
}

thread_local! {
    static FORCE_FP16_RQ_WMMA: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub struct Fp16RqWmmaGuard(bool);

impl Drop for Fp16RqWmmaGuard {
    fn drop(&mut self) {
        FORCE_FP16_RQ_WMMA.with(|f| f.set(self.0));
    }
}

/// Temporarily route `UProg24`/Row-Quad GEMMs to FP16 WMMA on the current thread.
pub fn enter_fp16_rq_wmma() -> Fp16RqWmmaGuard {
    let prev = FORCE_FP16_RQ_WMMA.with(|f| f.replace(true));
    Fp16RqWmmaGuard(prev)
}

#[inline]
fn i8_rq_wmma_enabled() -> bool {
    hiprtc_gemm_enabled()
        && std::env::var_os("DUBU_DEV_NO_I8_RQ_WMMA").is_none()
        && !FORCE_FP16_RQ_WMMA.with(std::cell::Cell::get)
}

#[inline]
fn pick_preq_q8_tile(batch: usize, rows: usize) -> (&'static str, u32) {
    let force_128 = std::env::var_os("DUBU_DEV_Q8_GEMM_128").is_some();
    let force_64 = std::env::var_os("DUBU_DEV_Q8_GEMM_64").is_some();
    let use_128 = if force_64 {
        false
    } else if force_128 {
        true
    } else {
        batch >= 192 && rows >= 128 && (batch.div_ceil(128) * rows.div_ceil(128)) >= 24
    };
    if use_128 {
        (
            "gemm_q8_0_soa_preq_128x128_bk64_i8",
            grid_128x128(batch, rows),
        )
    } else {
        (
            "gemm_q8_0_soa_preq_64x128_bk64_i8",
            grid_64x128(batch, rows),
        )
    }
}

#[inline]
pub(in crate::kernels::hiprtc) fn q8_1_scratch_layout(
    batch: usize,
    cols: usize,
) -> Option<(usize, usize, usize)> {
    let total_blocks = batch.checked_mul(cols / 32)?;
    let qs_bytes = total_blocks.checked_mul(32)?;
    let sc_bytes = total_blocks.checked_mul(4)?;
    let total_bytes = qs_bytes.checked_add(sc_bytes)?;
    Some((total_blocks, qs_bytes, total_bytes))
}

/// Pre-quantized double-buffered XOR-swizzled `Q8_0 SoA` INT8 WMMA (`118 TOPS` on `gfx1151`).
/// Consumes `Q8_1` activations (`x_q8_qs: [M, K/4] u32`, `x_q8_scales: [M, K/32] f32`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa_preq_i8(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_q8_wmma_enabled()
        || !dev.recipe_q8_0_i8_wmma()
        || batch < 32
        || rows < 16
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || x_q8_qs.len < batch * (cols / 4)
        || x_q8_scales.len < batch * (cols / 32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (kname, grid_x) = pick_preq_q8_tile(batch, rows);
    if !rt.has_wmma_i8() || !rt.has_fn(kname) {
        return false;
    }
    let inputs = [
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        qs.handle.clone(),
        scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_xq = ins[0];
            let mut p_xs = ins[1];
            let mut p_wq = ins[2];
            let mut p_ws = ins[3];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut p_qst = qs_row_stride_u32 as c_int;
            let mut p_spr = (scales_per_row_u32 * 2) as c_int;
            let mut params: [*mut c_void; 10] = [
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_wq as *mut HipDevicePtr).cast(),
                (&mut p_ws as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, (grid_x, 1, 1), (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_preq_i8 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Quantize `f32` `x` once into scratch `Q8_1` and run double-buffered XOR-swizzled `Q8_0 SoA` INT8 WMMA.
#[allow(clippy::too_many_arguments)]
/// Quantize `f32` `x` into caller-supplied `(x_q8_qs, x_q8_scales)` and run the
/// pre-quantized `Q8_0 SoA` INT8 WMMA kernel, so subsequent reused projections
/// (`x_already_quantized = true`, e.g. `v_proj` reusing `k_proj`) read valid `Q8_1`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa_i8_quantizing_into(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_q8_wmma_enabled()
        || !dev.recipe_q8_0_i8_wmma()
        || batch < 32
        || rows < 16
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
        || x_q8_qs.len < batch * (cols / 4)
        || x_q8_scales.len < batch * (cols / 32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (kname, grid_x) = pick_preq_q8_tile(batch, rows);
    if !rt.has_wmma_i8() || !rt.has_fn(kname) {
        return false;
    }
    let Some(total_blocks) = batch.checked_mul(cols / 32) else {
        return false;
    };
    let q_inputs = [x.handle.clone()];
    let q_outputs = [x_q8_qs.handle.clone(), x_q8_scales.handle.clone()];
    let q_ok = unsafe {
        enqueue_noscratch(
            dev,
            &q_inputs,
            &q_outputs,
            false,
            move |stream, ins, outs| {
                let mut p_x = ins[0];
                let mut p_xq = outs[0];
                let mut p_xs = outs[1];
                let mut p_nb = total_blocks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((total_blocks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc quantize_f32_to_q8_1_w32 failed"))
            },
        )
    };
    if !q_ok {
        return false;
    }
    dev.record_launch();
    let inputs = [
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        qs.handle.clone(),
        scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let g_ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_xq = ins[0];
            let mut p_xs = ins[1];
            let mut p_wq = ins[2];
            let mut p_ws = ins[3];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut p_qst = qs_row_stride_u32 as c_int;
            let mut p_spr = (scales_per_row_u32 * 2) as c_int;
            let mut params: [*mut c_void; 10] = [
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_wq as *mut HipDevicePtr).cast(),
                (&mut p_ws as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, (grid_x, 1, 1), (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_i8_quantizing_into failed"))
        })
    };
    if g_ok {
        dev.record_launch();
    }
    g_ok
}

pub fn try_gemm_q8_0_soa_i8_from_f32(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    let is_rdna = can_use_hiprtc(dev);
    let is_cdna = !is_rdna && can_use_cdna_mfma(dev);
    if (!is_rdna && !is_cdna)
        || !i8_q8_wmma_enabled()
        || !dev.recipe_q8_0_i8_wmma()
        || batch < 32
        || rows < 16
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (qname, kname, grid_x) = if is_cdna {
        if !rt.has_mfma()
            || !rt.has_fn("quantize_f32_to_q8_1_w64")
            || !rt.has_fn("gemm_q8_0_soa_cdna_mfma_64x64_bk64_i8")
        {
            return false;
        }
        (
            "quantize_f32_to_q8_1_w64",
            "gemm_q8_0_soa_cdna_mfma_64x64_bk64_i8",
            grid_64x64(batch, rows),
        )
    } else {
        let (kname, grid_x) = pick_preq_q8_tile(batch, rows);
        if !rt.has_wmma_i8() || !rt.has_fn(kname) {
            return false;
        }
        ("quantize_f32_to_q8_1_w32", kname, grid_x)
    };
    let Some((total_blocks, qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, cols) else {
        return false;
    };
    let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, wq_ptr, ws_ptr], y_ptr, scratch| {
                let mut p_x = x_ptr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(qs_bytes).cast::<c_void>();
                let mut p_nb = total_blocks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    qname,
                    ((total_blocks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc quantize_f32_to_q8_1 failed"))?;
                let mut p_wq = wq_ptr;
                let mut p_ws = ws_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_wq as *mut HipDevicePtr).cast(),
                    (&mut p_ws as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, kname, (grid_x, 1, 1), (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_i8_from_f32 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Pre-quantized double-buffered XOR-swizzled `Q8_0 SoA` fused `gate+up+act` `128x64x64` INT8 WMMA.
/// Quantizes `f32` `x` once into internal scratch `Q8_1` (`act_type`: `0` = SwiGLU, `1` = GeGLU).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa_gate_up_act_i8_from_f32(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    act_type: i32,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_q8_wmma_enabled()
        || !dev.recipe_q8_0_i8_wmma()
        || batch < 32
        || rows < 32
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma_i8() || !rt.has_fn("gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8") {
        return false;
    }
    let Some((total_blocks, qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, cols) else {
        return false;
    };
    let inputs = [
        x.handle.clone(),
        g_qs.handle.clone(),
        g_scales.handle.clone(),
        u_qs.handle.clone(),
        u_scales.handle.clone(),
    ];
    let grid = (grid_128x64(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, gq_ptr, gs_ptr, uq_ptr, us_ptr], y_ptr, scratch| {
                let mut p_x = x_ptr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(qs_bytes).cast::<c_void>();
                let mut p_nb = total_blocks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((total_blocks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc quantize_f32_to_q8_1_w32 failed"))?;
                let mut p_gq = gq_ptr;
                let mut p_gs = gs_ptr;
                let mut p_uq = uq_ptr;
                let mut p_us = us_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut p_act = act_type as c_int;
                let mut params: [*mut c_void; 13] = [
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_gq as *mut HipDevicePtr).cast(),
                    (&mut p_gs as *mut HipDevicePtr).cast(),
                    (&mut p_uq as *mut HipDevicePtr).cast(),
                    (&mut p_us as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                    (&mut p_act as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8",
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_gate_up_act_i8_from_f32 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Pre-quantized double-buffered XOR-swizzled `Q8_0 SoA` fused `gate+up+act` `128x64x64` INT8 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa_gate_up_act_preq_i8(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    act_type: i32,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_q8_wmma_enabled()
        || !dev.recipe_q8_0_i8_wmma()
        || batch < 32
        || rows < 32
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || x_q8_qs.len < batch * (cols / 4)
        || x_q8_scales.len < batch * (cols / 32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma_i8() || !rt.has_fn("gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8") {
        return false;
    }
    let inputs = [
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        g_qs.handle.clone(),
        g_scales.handle.clone(),
        u_qs.handle.clone(),
        u_scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_128x64(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_xq = ins[0];
            let mut p_xs = ins[1];
            let mut p_gq = ins[2];
            let mut p_gs = ins[3];
            let mut p_uq = ins[4];
            let mut p_us = ins[5];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut p_qst = qs_row_stride_u32 as c_int;
            let mut p_spr = (scales_per_row_u32 * 2) as c_int;
            let mut p_act = act_type as c_int;
            let mut params: [*mut c_void; 13] = [
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_gq as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_uq as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
                (&mut p_act as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_gate_up_act_preq_i8 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

#[inline]
fn pick_preq_rq_tile(batch: usize, rows: usize) -> (bool, u32) {
    let force_128 = std::env::var_os("DUBU_DEV_RQ_GEMM_128").is_some();
    let force_64 = std::env::var_os("DUBU_DEV_RQ_GEMM_64").is_some();
    let use_128 = if force_64 {
        false
    } else if force_128 {
        true
    } else {
        batch >= 192 && rows >= 128 && (batch.div_ceil(128) * rows.div_ceil(128)) >= 24
    };
    if use_128 {
        (true, grid_128x128(batch, rows))
    } else {
        (false, grid_64x128(batch, rows))
    }
}

/// Pre-quantized W4A8 double-buffered XOR-swizzled `UProg24` INT8 WMMA consuming caller-provided
/// `Q8_1` activations (`x_q8_qs: [M, K/4] u32`, `x_q8_scales: [M, K/32] f32`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_uprog24_preq_i8(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_rq_wmma_enabled()
        || dev.recipe_rq_wmma_policy() == dubu_core::core::RqWmmaPolicy::Fp16Only
        || batch < 16
        || rows < 32
        || !cols.is_multiple_of(64)
        || x_q8_qs.len < batch * (cols / 4)
        || x_q8_scales.len < batch * (cols / 32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (use_128, grid_x) = pick_preq_rq_tile(batch, rows);
    let kname = if use_128 {
        "gemm_uprog24_preq_128x128_bk64_i8"
    } else {
        "gemm_uprog24_preq_64x128_bk64_i8"
    };
    if !rt.has_wmma_i8() || !rt.has_fn(kname) {
        return false;
    }
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_x, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_hi = ins[0];
            let mut p_lo = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut params: [*mut c_void; 9] = [
                (&mut p_hi as *mut HipDevicePtr).cast(),
                (&mut p_lo as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_uprog24_preq_i8 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// W4A8 double-buffered XOR-swizzled `UProg24` INT8 WMMA (`128x128` at large M, `64x128` otherwise).
/// Returns `false` when disabled (`DUBU_DEV_NO_I8_RQ_WMMA=1`) so callers use CubeCL `128x128_k32`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_uprog24_i8_from_f32(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_rq_wmma_enabled()
        || dev.recipe_rq_wmma_policy() == dubu_core::core::RqWmmaPolicy::Fp16Only
        || batch < 16
        || rows < 32
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (use_128, grid_x) = pick_preq_rq_tile(batch, rows);
    let kname = if use_128 {
        "gemm_uprog24_preq_128x128_bk64_i8"
    } else {
        "gemm_uprog24_preq_64x128_bk64_i8"
    };
    if !rt.has_wmma_i8() || !rt.has_fn(kname) {
        return false;
    }
    let Some((total_blocks, qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, cols) else {
        return false;
    };
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_rot.handle.clone(),
    ];
    let grid = (grid_x, 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [hi_ptr, lo_ptr, sc_ptr, x_ptr], y_ptr, scratch| {
                let mut p_x = x_ptr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(qs_bytes).cast::<c_void>();
                let mut p_nb = total_blocks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((total_blocks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc quantize_f32_to_q8_1_w32 failed"))?;
                let mut p_hi = hi_ptr;
                let mut p_lo = lo_ptr;
                let mut p_sc = sc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 9] = [
                    (&mut p_hi as *mut HipDevicePtr).cast(),
                    (&mut p_lo as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_uprog24_preq_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Pre-quantized W{2,3,5,6,8}A8 double-buffered XOR-swizzled Row-Quad INT8 WMMA (`fmt_id != 2`)
/// consuming caller-provided `Q8_1` activations (`x_q8_qs`, `x_q8_scales`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_rq_preq_i8(
    dev: &Device,
    plane_a: &GpuBuffer,
    plane_b: &GpuBuffer,
    scales_a: &GpuBuffer,
    scales_b: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) -> bool {
    let rq_policy = dev.recipe_rq_wmma_policy();
    let allow_dq56_128 = rq_policy == dubu_core::core::RqWmmaPolicy::Int8All;
    if !can_use_hiprtc(dev)
        || !i8_rq_wmma_enabled()
        || rq_policy == dubu_core::core::RqWmmaPolicy::Fp16Only
        || batch < 16
        || rows < 32
        || !cols.is_multiple_of(64)
        || !plane_a.len.is_multiple_of(4)
        || !plane_b.len.is_multiple_of(4)
        || x_q8_qs.len < batch * (cols / 4)
        || x_q8_scales.len < batch * (cols / 32)
        || ((fmt_id == 0 || fmt_id == 6) && batch < 96)
        || (fmt_id == 4
            && batch >= 192
            && !allow_dq56_128
            && std::env::var_os("DUBU_DEV_I8_DQ56_128").is_none())
        || (fmt_id == 3 && batch >= 192 && std::env::var_os("DUBU_DEV_NO_I8_DQ5_128").is_some())
    {
        return false;
    }
    let (use_128, grid_x) = pick_preq_rq_tile(batch, rows);
    let kname = match (use_128, fmt_id) {
        (true, 0) => "gemm_rq_fmt0_preq_128x128_bk64_i8",
        (true, 1) => "gemm_rq_fmt1_preq_128x128_bk64_i8",
        (true, 3) => "gemm_rq_fmt3_preq_128x128_bk64_i8",
        (true, 4) => "gemm_rq_fmt4_preq_128x128_bk64_i8",
        (true, 5) => "gemm_rq_fmt5_preq_128x128_bk64_i8",
        (true, 6) => "gemm_rq_fmt6_preq_128x128_bk64_i8",
        (false, 0) => "gemm_rq_fmt0_preq_64x128_bk64_i8",
        (false, 1) => "gemm_rq_fmt1_preq_64x128_bk64_i8",
        (false, 3) => "gemm_rq_fmt3_preq_64x128_bk64_i8",
        (false, 4) => "gemm_rq_fmt4_preq_64x128_bk64_i8",
        (false, 5) => "gemm_rq_fmt5_preq_64x128_bk64_i8",
        (false, 6) => "gemm_rq_fmt6_preq_64x128_bk64_i8",
        _ => return false,
    };
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma_i8() || !rt.has_fn(kname) {
        return false;
    }
    let inputs = [
        plane_a.handle.clone(),
        plane_b.handle.clone(),
        scales_a.handle.clone(),
        scales_b.handle.clone(),
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_x, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_pa = ins[0];
            let mut p_pb = ins[1];
            let mut p_sa = ins[2];
            let mut p_sb = ins[3];
            let mut p_xq = ins[4];
            let mut p_xs = ins[5];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut params: [*mut c_void; 10] = [
                (&mut p_pa as *mut HipDevicePtr).cast(),
                (&mut p_pb as *mut HipDevicePtr).cast(),
                (&mut p_sa as *mut HipDevicePtr).cast(),
                (&mut p_sb as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_rq_preq_i8 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Exact W{2,3,5,6,8}A8 double-buffered XOR-swizzled Row-Quad INT8 WMMA (`fmt_id != 2`).
/// Uses `128x128` at large M and `64x128` otherwise; skips `DQ2` at `batch < 96`.
/// Returns `false` when disabled (`DUBU_DEV_NO_I8_RQ_WMMA=1`) so callers use CubeCL `128x128_k32`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_rq_i8_from_f32(
    dev: &Device,
    plane_a: &GpuBuffer,
    plane_b: &GpuBuffer,
    scales_a: &GpuBuffer,
    scales_b: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) -> bool {
    let rq_policy = dev.recipe_rq_wmma_policy();
    let allow_dq56_128 = rq_policy == dubu_core::core::RqWmmaPolicy::Int8All;
    if !can_use_hiprtc(dev)
        || !i8_rq_wmma_enabled()
        || rq_policy == dubu_core::core::RqWmmaPolicy::Fp16Only
        || batch < 16
        || rows < 32
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || !plane_a.len.is_multiple_of(4)
        || !plane_b.len.is_multiple_of(4)
        || ((fmt_id == 0 || fmt_id == 6) && batch < 96)
        || (fmt_id == 4
            && batch >= 192
            && !allow_dq56_128
            && std::env::var_os("DUBU_DEV_I8_DQ56_128").is_none())
        || (fmt_id == 3 && batch >= 192 && std::env::var_os("DUBU_DEV_NO_I8_DQ5_128").is_some())
    {
        return false;
    }
    let (use_128, grid_x) = pick_preq_rq_tile(batch, rows);
    let kname = match (use_128, fmt_id) {
        (true, 0) => "gemm_rq_fmt0_preq_128x128_bk64_i8",
        (true, 1) => "gemm_rq_fmt1_preq_128x128_bk64_i8",
        (true, 3) => "gemm_rq_fmt3_preq_128x128_bk64_i8",
        (true, 4) => "gemm_rq_fmt4_preq_128x128_bk64_i8",
        (true, 5) => "gemm_rq_fmt5_preq_128x128_bk64_i8",
        (true, 6) => "gemm_rq_fmt6_preq_128x128_bk64_i8",
        (false, 0) => "gemm_rq_fmt0_preq_64x128_bk64_i8",
        (false, 1) => "gemm_rq_fmt1_preq_64x128_bk64_i8",
        (false, 3) => "gemm_rq_fmt3_preq_64x128_bk64_i8",
        (false, 4) => "gemm_rq_fmt4_preq_64x128_bk64_i8",
        (false, 5) => "gemm_rq_fmt5_preq_64x128_bk64_i8",
        (false, 6) => "gemm_rq_fmt6_preq_64x128_bk64_i8",
        _ => return false,
    };
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma_i8() || !rt.has_fn(kname) {
        return false;
    }
    let Some((total_blocks, qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, cols) else {
        return false;
    };
    let inputs = [
        plane_a.handle.clone(),
        plane_b.handle.clone(),
        scales_a.handle.clone(),
        scales_b.handle.clone(),
        x_rot.handle.clone(),
    ];
    let grid = (grid_x, 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [pa_ptr, pb_ptr, sa_ptr, sb_ptr, x_ptr], y_ptr, scratch| {
                let mut p_x = x_ptr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(qs_bytes).cast::<c_void>();
                let mut p_nb = total_blocks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((total_blocks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc quantize_f32_to_q8_1_w32 failed"))?;
                let mut p_pa = pa_ptr;
                let mut p_pb = pb_ptr;
                let mut p_sa = sa_ptr;
                let mut p_sb = sb_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_pa as *mut HipDevicePtr).cast(),
                    (&mut p_pb as *mut HipDevicePtr).cast(),
                    (&mut p_sa as *mut HipDevicePtr).cast(),
                    (&mut p_sb as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_rq_preq_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}
