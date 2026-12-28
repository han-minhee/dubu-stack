use super::super::*;

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa(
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
    if !can_use_hiprtc(dev) {
        return try_gemm_q8_0_soa_i8_from_f32(
            dev,
            qs,
            scales,
            x,
            out,
            batch,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        );
    }
    if batch < 32 || rows < 32 || !cols.is_multiple_of(64) || !qs_row_stride_u32.is_multiple_of(4) {
        return false;
    }
    if try_gemm_q8_0_t1(
        dev,
        qs,
        scales,
        x,
        out,
        None,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        crate::kernels::t1_layout::Q8GemmT1Path::Strided,
        1,
        32,
    ) {
        return true;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let use_i8_wmma = hiprtc_gemm_enabled()
        && rt.has_wmma_i8()
        && rt.has_fn("gemm_q8_0_soa_64x128_bk64_i8")
        && std::env::var_os("DUBU_HIPRTC_NO_I8_WMMA").is_none()
        && x.len.is_multiple_of(4);
    if use_i8_wmma {
        let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
        let outputs = [out.handle.clone()];
        let grid = (grid_64x128(batch, rows), 1, 1);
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
                let mut params: [*mut c_void; 9] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_qs as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_soa_64x128_bk64_i8",
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_64x128_bk64_i8 failed"))
            })
        };
        if ok {
            dev.record_launch();
            return true;
        }
    }
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, qs_ptr, sc_ptr], y_ptr, scratch| {
                let x_f16 = convert_x(
                    rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    scratch,
                    elements,
                    x_scale,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_qs = qs_ptr;
                let mut p_sc = sc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut p_inv = inv_x_scale;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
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
                let use_64x128 =
                    hiprtc_gemm_enabled() && std::env::var_os("DUBU_DEV_Q8_GEMM_128").is_none();
                let (kname, grid_x) = if use_64x128 {
                    ("gemm_q8_0_soa_64x128_bk64", grid_64x128(batch, rows))
                } else {
                    ("gemm_q8_0_soa_128x128_bk64", grid_128x128(batch, rows))
                };
                rt.launch_on_stream(stream, kname, (grid_x, 1, 1), (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

pub fn try_gemm_q4k_direct(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let inputs = [x.handle.clone(), raw_u32.handle.clone()];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, w_ptr], y_ptr, scratch| {
                let x_f16 = convert_x(
                    rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    scratch,
                    elements,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_w = w_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 6] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_w as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q4k_direct_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q4k_direct_128x128_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q4k_direct_gate_up_swiglu(
    dev: &Device,
    g_raw: &GpuBuffer,
    u_raw: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let inputs = [x.handle.clone(), g_raw.handle.clone(), u_raw.handle.clone()];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, g_ptr, u_ptr], y_ptr, scratch| {
                let x_f16 = convert_x(
                    rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    scratch,
                    elements,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_g = g_ptr;
                let mut p_u = u_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 7] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_g as *mut HipDevicePtr).cast(),
                    (&mut p_u as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q4k_direct_gate_up_swiglu_128x64_bk64",
                    (grid_128x64(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| {
                    hiprtc_err("hiprtc gemm_q4k_direct_gate_up_swiglu_128x64_bk64 failed")
                })
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q6k_soa(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let inputs = [
        x.handle.clone(),
        ql.handle.clone(),
        qh.handle.clone(),
        scales.handle.clone(),
    ];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, ql_ptr, qh_ptr, sc_ptr], y_ptr, scratch| {
                let x_f16 = convert_x(
                    rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    scratch,
                    elements,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_ql = ql_ptr;
                let mut p_qh = qh_ptr;
                let mut p_sc = sc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 8] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_ql as *mut HipDevicePtr).cast(),
                    (&mut p_qh as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q6k_soa_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q6k_soa_128x128_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q6k_soa_gate_up_swiglu(
    dev: &Device,
    g_ql: &GpuBuffer,
    g_qh: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_ql: &GpuBuffer,
    u_qh: &GpuBuffer,
    u_sc: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let inputs = [
        x.handle.clone(),
        g_ql.handle.clone(),
        g_qh.handle.clone(),
        g_sc.handle.clone(),
        u_ql.handle.clone(),
        u_qh.handle.clone(),
        u_sc.handle.clone(),
    ];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream,
                  [x_ptr, gql_ptr, gqh_ptr, gsc_ptr, uql_ptr, uqh_ptr, usc_ptr],
                  y_ptr,
                  scratch| {
                let x_f16 = convert_x(
                    rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    scratch,
                    elements,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_gql = gql_ptr;
                let mut p_gqh = gqh_ptr;
                let mut p_gsc = gsc_ptr;
                let mut p_uql = uql_ptr;
                let mut p_uqh = uqh_ptr;
                let mut p_usc = usc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 11] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_gql as *mut HipDevicePtr).cast(),
                    (&mut p_gqh as *mut HipDevicePtr).cast(),
                    (&mut p_gsc as *mut HipDevicePtr).cast(),
                    (&mut p_uql as *mut HipDevicePtr).cast(),
                    (&mut p_uqh as *mut HipDevicePtr).cast(),
                    (&mut p_usc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q6k_soa_gate_up_swiglu_128x64_bk64",
                    (grid_128x64(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q6k_soa_gate_up_swiglu_128x64_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 fused `Q8_0 SoA` `gate + up + act` (`0=SwiGLU`, `1=GeGLU`) `64x64x64` WMMA GEMM.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa_gate_up_act(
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
        || !hiprtc_gemm_enabled()
        || batch < 32
        || rows < 32
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let inputs = [
        x.handle.clone(),
        g_qs.handle.clone(),
        g_scales.handle.clone(),
        u_qs.handle.clone(),
        u_scales.handle.clone(),
    ];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, gq_ptr, gs_ptr, uq_ptr, us_ptr], y_ptr, scratch| {
                let x_f16 = convert_x(
                    rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    scratch,
                    elements,
                    x_scale,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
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
                let mut p_inv = inv_x_scale;
                let mut p_act = act_type as c_int;
                let mut params: [*mut c_void; 13] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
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
                    (&mut p_inv as *mut f32).cast(),
                    (&mut p_act as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_soa_gate_up_act_64x64_bk64",
                    (grid_64x64(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_gate_up_act_64x64_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 `UProg24` `64x128x64` WMMA GEMM (direct `float4` `x_rot`, zero conversion launch).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_uprog24_64x128(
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
        || !hiprtc_gemm_enabled()
        || batch < 16
        || rows < 32
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_rot.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_64x128(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_hi = ins[0];
            let mut p_lo = ins[1];
            let mut p_sc = ins[2];
            let mut p_x = ins[3];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut params: [*mut c_void; 8] = [
                (&mut p_hi as *mut HipDevicePtr).cast(),
                (&mut p_lo as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemm_uprog24_64x128_bk64",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("hiprtc gemm_uprog24_64x128_bk64 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 Row-Quad `64x128x64` WMMA GEMM for `fmt_id in 0..=6` (direct `float4` `x_rot`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_rq_64x128(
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
    const NAMES: [&str; 7] = [
        "gemm_rq_fmt0_64x128_bk64",
        "gemm_rq_fmt1_64x128_bk64",
        "gemm_rq_fmt2_64x128_bk64",
        "gemm_rq_fmt3_64x128_bk64",
        "gemm_rq_fmt4_64x128_bk64",
        "gemm_rq_fmt5_64x128_bk64",
        "gemm_rq_fmt6_64x128_bk64",
    ];
    let Some(&kname) = NAMES.get(fmt_id as usize) else {
        return false;
    };
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch < 16
        || rows < 32
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || !plane_a.len.is_multiple_of(4)
        || !plane_b.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let inputs = [
        plane_a.handle.clone(),
        plane_b.handle.clone(),
        scales_a.handle.clone(),
        scales_b.handle.clone(),
        x_rot.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_64x128(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_pa = ins[0];
            let mut p_pb = ins[1];
            let mut p_sa = ins[2];
            let mut p_sb = ins[3];
            let mut p_x = ins[4];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut params: [*mut c_void; 9] = [
                (&mut p_pa as *mut HipDevicePtr).cast(),
                (&mut p_pb as *mut HipDevicePtr).cast(),
                (&mut p_sa as *mut HipDevicePtr).cast(),
                (&mut p_sb as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_rq_64x128_bk64 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}
