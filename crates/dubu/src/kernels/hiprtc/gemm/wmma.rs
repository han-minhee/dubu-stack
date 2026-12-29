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

/// Pure FP16 WMMA fused `UProg24` `gate + up + SwiGLU` (+ optional FWHT-32) `64x64x64` GEMM.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_uprog24_gate_up_swiglu_64x64(
    dev: &Device,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fuse_fwht: bool,
) -> bool {
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch < 16
        || rows < 32
        || !rows.is_multiple_of(64)
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() || !rt.has_fn("gemm_uprog24_gate_up_swiglu_64x64_bk64") {
        return false;
    }
    let inputs = [
        g_hi.handle.clone(),
        g_lo.handle.clone(),
        g_sc.handle.clone(),
        u_hi.handle.clone(),
        u_lo.handle.clone(),
        u_sc.handle.clone(),
        x_rot.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_64x64(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_gh = ins[0];
            let mut p_gl = ins[1];
            let mut p_gs = ins[2];
            let mut p_uh = ins[3];
            let mut p_ul = ins[4];
            let mut p_us = ins[5];
            let mut p_x = ins[6];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut p_fw = fuse_fwht as c_int;
            let mut params: [*mut c_void; 12] = [
                (&mut p_gh as *mut HipDevicePtr).cast(),
                (&mut p_gl as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_uh as *mut HipDevicePtr).cast(),
                (&mut p_ul as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_fw as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemm_uprog24_gate_up_swiglu_64x64_bk64",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("hiprtc gemm_uprog24_gate_up_swiglu_64x64_bk64 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Pure FP16 WMMA fused Row-Quad (`fmt_id in {3=DQ5, 4=DQ6}`) `gate + up + SwiGLU` (+ optional FWHT-32).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_rq_gate_up_swiglu_64x64(
    dev: &Device,
    g_pa: &GpuBuffer,
    g_pb: &GpuBuffer,
    g_sa: &GpuBuffer,
    g_sb: &GpuBuffer,
    u_pa: &GpuBuffer,
    u_pb: &GpuBuffer,
    u_sa: &GpuBuffer,
    u_sb: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
    fuse_fwht: bool,
) -> bool {
    let kname = match fmt_id {
        3 => "gemm_rq_fmt3_gate_up_swiglu_64x64_bk64",
        4 => "gemm_rq_fmt4_gate_up_swiglu_64x64_bk64",
        _ => return false,
    };
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch < 16
        || rows < 32
        || !rows.is_multiple_of(64)
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || !g_pa.len.is_multiple_of(4)
        || !g_pb.len.is_multiple_of(4)
        || !u_pa.len.is_multiple_of(4)
        || !u_pb.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() || !rt.has_fn(kname) {
        return false;
    }
    let inputs = [
        g_pa.handle.clone(),
        g_pb.handle.clone(),
        g_sa.handle.clone(),
        g_sb.handle.clone(),
        u_pa.handle.clone(),
        u_pb.handle.clone(),
        u_sa.handle.clone(),
        u_sb.handle.clone(),
        x_rot.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_64x64(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_gpa = ins[0];
            let mut p_gpb = ins[1];
            let mut p_gsa = ins[2];
            let mut p_gsb = ins[3];
            let mut p_upa = ins[4];
            let mut p_upb = ins[5];
            let mut p_usa = ins[6];
            let mut p_usb = ins[7];
            let mut p_x = ins[8];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut p_fw = fuse_fwht as c_int;
            let mut params: [*mut c_void; 14] = [
                (&mut p_gpa as *mut HipDevicePtr).cast(),
                (&mut p_gpb as *mut HipDevicePtr).cast(),
                (&mut p_gsa as *mut HipDevicePtr).cast(),
                (&mut p_gsb as *mut HipDevicePtr).cast(),
                (&mut p_upa as *mut HipDevicePtr).cast(),
                (&mut p_upb as *mut HipDevicePtr).cast(),
                (&mut p_usa as *mut HipDevicePtr).cast(),
                (&mut p_usb as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_fw as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_rq_gate_up_swiglu_64x64_bk64 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// High-intensity pure FP16 WMMA `UProg24` `128x128x64` GEMM (pre-converts `X_rot` to FP16).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_uprog24_128x128(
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
        || batch < 64
        || rows < 64
        || !rows.is_multiple_of(4)
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() || !rt.has_fn("gemm_uprog24_128x128_bk64") {
        return false;
    }
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_rot.handle.clone(),
    ];
    let grid = (grid_128x128(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [ph, pl, sc, x_ptr], y_ptr, scratch| {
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
                let mut p_hi = ph;
                let mut p_lo = pl;
                let mut p_sc = sc;
                let mut p_x = x_f16;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_ldx = cols as c_int;
                let mut params: [*mut c_void; 9] = [
                    (&mut p_hi as *mut HipDevicePtr).cast(),
                    (&mut p_lo as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_ldx as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_uprog24_128x128_bk64",
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_uprog24_128x128_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// High-intensity pure FP16 WMMA Row-Quad (`fmt_id in {1=DQ3/DQ3X, 3=DQ5, 4=DQ6, 5=U8H}`) `128x128x64` GEMM.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_rq_128x128(
    dev: &Device,
    pa: &GpuBuffer,
    pb: &GpuBuffer,
    scales_a: &GpuBuffer,
    scales_b: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) -> bool {
    let kname = match fmt_id {
        1 => "gemm_rq_fmt1_128x128_bk64",
        3 => "gemm_rq_fmt3_128x128_bk64",
        4 => "gemm_rq_fmt4_128x128_bk64",
        5 => "gemm_rq_fmt5_128x128_bk64",
        _ => return false,
    };
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch < 64
        || rows < 64
        || !rows.is_multiple_of(4)
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || !pa.len.is_multiple_of(4)
        || !pb.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let Some(func) = resolve_rq_128x128_fn(rt, fmt_id, kname) else {
        return false;
    };
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let inputs = [
        pa.handle.clone(),
        pb.handle.clone(),
        scales_a.handle.clone(),
        scales_b.handle.clone(),
        x_rot.handle.clone(),
    ];
    let grid = (grid_128x128(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [p_pa_i, p_pb_i, p_sa_i, p_sb_i, x_ptr], y_ptr, scratch| {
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
                let mut p_pa = p_pa_i;
                let mut p_pb = p_pb_i;
                let mut p_sa = p_sa_i;
                let mut p_sb = p_sb_i;
                let mut p_x = x_f16;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_ldx = cols as c_int;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_pa as *mut HipDevicePtr).cast(),
                    (&mut p_pb as *mut HipDevicePtr).cast(),
                    (&mut p_sa as *mut HipDevicePtr).cast(),
                    (&mut p_sb as *mut HipDevicePtr).cast(),
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_ldx as *mut c_int).cast(),
                ];
                launch_cached_fn(rt, func, kname, stream, grid, (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_rq_128x128_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[derive(Clone, Copy)]
struct CachedHipFn(HipFunction);

// SAFETY: `HipFunction` handles are resolved once from the process-lifetime `HiprtcRuntime`
// singleton module (`'static`) and are immutable function descriptors safe to share across threads.
unsafe impl Send for CachedHipFn {}
unsafe impl Sync for CachedHipFn {}

fn resolve_module_fn(
    rt: &'static HiprtcRuntime,
    slot: &'static OnceLock<Option<CachedHipFn>>,
    name: &'static str,
) -> Option<CachedHipFn> {
    if let Some(&f) = rt.funcs.get(name) {
        return Some(CachedHipFn(f));
    }
    *slot.get_or_init(|| {
        let cname = CString::new(name).ok()?;
        let mut f: HipFunction = std::ptr::null_mut();
        let rc = unsafe { (rt.api.hip_module_get_function)(&mut f, rt._module, cname.as_ptr()) };
        if rc == HIP_SUCCESS && !f.is_null() {
            Some(CachedHipFn(f))
        } else {
            None
        }
    })
}

fn resolve_rq_128x128_fn(
    rt: &'static HiprtcRuntime,
    fmt_id: u32,
    name: &'static str,
) -> Option<CachedHipFn> {
    static FMT1_FN: OnceLock<Option<CachedHipFn>> = OnceLock::new();
    static FMT5_FN: OnceLock<Option<CachedHipFn>> = OnceLock::new();
    match fmt_id {
        1 => resolve_module_fn(rt, &FMT1_FN, name),
        5 => resolve_module_fn(rt, &FMT5_FN, name),
        _ => rt.funcs.get(name).copied().map(CachedHipFn),
    }
}

unsafe fn launch_cached_fn(
    rt: &'static HiprtcRuntime,
    func: CachedHipFn,
    name: &'static str,
    stream: HipStream,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    params: &mut [*mut c_void],
) -> Result<(), ()> {
    let rc = unsafe {
        (rt.api.hip_module_launch_kernel)(
            func.0,
            grid.0 as c_uint,
            grid.1 as c_uint,
            grid.2 as c_uint,
            block.0 as c_uint,
            block.1 as c_uint,
            block.2 as c_uint,
            0,
            stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if rc != HIP_SUCCESS {
        tracing::warn!("hipModuleLaunchKernel({name}) failed ({rc})");
        return Err(());
    }
    Ok(())
}

/// Padded FP16 row stride in elements for pre-packed `X_f16`: adds `+64` halves (`+128 B`)
/// when `cols` is a multiple of `2048` (e.g. `8192`, `16384`) to break L1D set-0 conflicts.
#[inline]
pub(crate) fn fp16_packed_row_stride(cols: usize) -> usize {
    if cols.is_multiple_of(2048) {
        cols + 64
    } else {
        cols
    }
}

/// Fused Wave32 Block-32 FWHT + `f32 -> f16` pack into a caller-supplied packed-f16 buffer
/// (`dst_f16` holds `batch * (fp16_packed_row_stride(cols) / 2)` 32-bit words).
/// When `dst_rot` is `Some`, also writes rotated `f32` activations into `dst_rot`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fwht32_f32_to_f16(
    dev: &Device,
    src: &GpuBuffer,
    dst_f16: &GpuBuffer,
    dst_rot: Option<&GpuBuffer>,
    batch: usize,
    cols: usize,
) -> bool {
    static FWHT_F16_FN: OnceLock<Option<CachedHipFn>> = OnceLock::new();
    let write_rot = dst_rot.is_some();
    let ldx = fp16_packed_row_stride(cols);
    let total_blocks = batch * (cols / 32);
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch == 0
        || cols == 0
        || !cols.is_multiple_of(32)
        || src.len < batch * cols
        || dst_f16.len < batch * (ldx / 2)
        || dst_rot.is_some_and(|r| r.len < batch * cols)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let Some(func) = resolve_module_fn(rt, &FWHT_F16_FN, "fwht32_f32_to_f16_w32") else {
        return false;
    };
    let grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let bpr = (cols / 32) as c_int;
    let ldx_u32 = (ldx / 2) as c_int;
    let wr = write_rot as c_int;
    let ok = if let Some(rot_buf) = dst_rot {
        let inputs = [src.handle.clone()];
        let outputs = [dst_f16.handle.clone(), rot_buf.handle.clone()];
        unsafe {
            enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
                let mut p_src = ins[0];
                let mut p_f16 = outs[0];
                let mut p_rot = outs[1];
                let mut p_nb = total_blocks as c_int;
                let mut p_bpr = bpr;
                let mut p_ldx = ldx_u32;
                let mut p_wr = wr;
                let mut params: [*mut c_void; 7] = [
                    (&mut p_src as *mut HipDevicePtr).cast(),
                    (&mut p_f16 as *mut HipDevicePtr).cast(),
                    (&mut p_rot as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                    (&mut p_bpr as *mut c_int).cast(),
                    (&mut p_ldx as *mut c_int).cast(),
                    (&mut p_wr as *mut c_int).cast(),
                ];
                launch_cached_fn(
                    rt,
                    func,
                    "fwht32_f32_to_f16_w32",
                    stream,
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc fwht32_f32_to_f16_w32 failed"))
            })
        }
    } else {
        let inputs = [src.handle.clone()];
        let outputs = [dst_f16.handle.clone()];
        unsafe {
            enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
                let mut p_src = ins[0];
                let mut p_f16 = outs[0];
                let mut p_rot = outs[0];
                let mut p_nb = total_blocks as c_int;
                let mut p_bpr = bpr;
                let mut p_ldx = ldx_u32;
                let mut p_wr = wr;
                let mut params: [*mut c_void; 7] = [
                    (&mut p_src as *mut HipDevicePtr).cast(),
                    (&mut p_f16 as *mut HipDevicePtr).cast(),
                    (&mut p_rot as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                    (&mut p_bpr as *mut c_int).cast(),
                    (&mut p_ldx as *mut c_int).cast(),
                    (&mut p_wr as *mut c_int).cast(),
                ];
                launch_cached_fn(
                    rt,
                    func,
                    "fwht32_f32_to_f16_w32",
                    stream,
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc fwht32_f32_to_f16_w32 failed"))
            })
        }
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused Wave32 `GeGLU + Block-32 FWHT + f32 -> f16` pack.
/// When `write_rot` is `true`, also writes rotated `f32` activations back into `gate` in-place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_geglu_fwht32_f32_to_f16(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    dst_f16: &GpuBuffer,
    batch: usize,
    cols: usize,
    write_rot: bool,
) -> bool {
    static GEGLU_F16_FN: OnceLock<Option<CachedHipFn>> = OnceLock::new();
    let ldx = fp16_packed_row_stride(cols);
    let total_blocks = batch * (cols / 32);
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch == 0
        || cols == 0
        || !cols.is_multiple_of(32)
        || gate.len < batch * cols
        || up.len < batch * cols
        || dst_f16.len < batch * (ldx / 2)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let Some(func) = resolve_module_fn(rt, &GEGLU_F16_FN, "geglu_fwht32_f32_to_f16_w32") else {
        return false;
    };
    let inputs = [up.handle.clone()];
    let outputs = [gate.handle.clone(), dst_f16.handle.clone()];
    let grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let bpr = (cols / 32) as c_int;
    let ldx_u32 = (ldx / 2) as c_int;
    let wr = write_rot as c_int;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_gate = outs[0];
            let mut p_up = ins[0];
            let mut p_f16 = outs[1];
            let mut p_nb = total_blocks as c_int;
            let mut p_bpr = bpr;
            let mut p_ldx = ldx_u32;
            let mut p_wr = wr;
            let mut params: [*mut c_void; 7] = [
                (&mut p_gate as *mut HipDevicePtr).cast(),
                (&mut p_up as *mut HipDevicePtr).cast(),
                (&mut p_f16 as *mut HipDevicePtr).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bpr as *mut c_int).cast(),
                (&mut p_ldx as *mut c_int).cast(),
                (&mut p_wr as *mut c_int).cast(),
            ];
            launch_cached_fn(
                rt,
                func,
                "geglu_fwht32_f32_to_f16_w32",
                stream,
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("hiprtc geglu_fwht32_f32_to_f16_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Pure FP16 WMMA `UProg24` `128x128x64` GEMM consuming pre-packed `X_f16` (zero conversion launch).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemm_uprog24_128x128_f16(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_f16: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let ldx = fp16_packed_row_stride(cols);
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch < 64
        || rows < 64
        || !rows.is_multiple_of(4)
        || !cols.is_multiple_of(64)
        || x_f16.len < batch * (ldx / 2)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() || !rt.has_fn("gemm_uprog24_128x128_bk64") {
        return false;
    }
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_f16.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_128x128(batch, rows), 1, 1);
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
            let mut p_ldx = ldx as c_int;
            let mut params: [*mut c_void; 9] = [
                (&mut p_hi as *mut HipDevicePtr).cast(),
                (&mut p_lo as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_ldx as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemm_uprog24_128x128_bk64",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("hiprtc gemm_uprog24_128x128_bk64 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Pure FP16 WMMA Row-Quad (`fmt_id in {1=DQ3/DQ3X, 3=DQ5, 4=DQ6, 5=U8H}`) `128x128x64` GEMM
/// consuming pre-packed `X_f16` (zero conversion launch, zero scratch allocation).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemm_rq_128x128_f16(
    dev: &Device,
    pa: &GpuBuffer,
    pb: &GpuBuffer,
    scales_a: &GpuBuffer,
    scales_b: &GpuBuffer,
    x_f16: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) -> bool {
    let kname = match fmt_id {
        1 => "gemm_rq_fmt1_128x128_bk64",
        3 => "gemm_rq_fmt3_128x128_bk64",
        4 => "gemm_rq_fmt4_128x128_bk64",
        5 => "gemm_rq_fmt5_128x128_bk64",
        _ => return false,
    };
    let ldx = fp16_packed_row_stride(cols);
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch < 64
        || rows < 64
        || !rows.is_multiple_of(4)
        || !cols.is_multiple_of(64)
        || x_f16.len < batch * (ldx / 2)
        || !pa.len.is_multiple_of(4)
        || !pb.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let Some(func) = resolve_rq_128x128_fn(rt, fmt_id, kname) else {
        return false;
    };
    let inputs = [
        pa.handle.clone(),
        pb.handle.clone(),
        scales_a.handle.clone(),
        scales_b.handle.clone(),
        x_f16.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_128x128(batch, rows), 1, 1);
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
            let mut p_ldx = ldx as c_int;
            let mut params: [*mut c_void; 10] = [
                (&mut p_pa as *mut HipDevicePtr).cast(),
                (&mut p_pb as *mut HipDevicePtr).cast(),
                (&mut p_sa as *mut HipDevicePtr).cast(),
                (&mut p_sb as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_ldx as *mut c_int).cast(),
            ];
            launch_cached_fn(rt, func, kname, stream, grid, (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_rq_128x128_bk64 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Pure FP16 WMMA `USpq3Ldlq` (`DQ3X`) `128x128x64` GEMM followed on the same HIP stream by
/// high-occupancy `uspq3_outlier_add_f16_w32` (3 WGs/CU, 2x smaller L1D footprint vs f32,
/// zero `x_rot` f32 write, single CubeCL submission).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemm_rq_fmt1_ol_128x128_f16(
    dev: &Device,
    pa: &GpuBuffer,
    pb: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_f16: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    static OL_F16_FN: OnceLock<Option<CachedHipFn>> = OnceLock::new();
    let ldx = fp16_packed_row_stride(cols);
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch < 64
        || rows < 64
        || !rows.is_multiple_of(4)
        || !cols.is_multiple_of(64)
        || x_f16.len < batch * (ldx / 2)
        || outliers.len < rows * 16
        || !pa.len.is_multiple_of(4)
        || !pb.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }
    let Some(gemm_fn) = resolve_rq_128x128_fn(rt, 1, "gemm_rq_fmt1_128x128_bk64") else {
        return false;
    };
    let Some(ol_fn) = resolve_module_fn(rt, &OL_F16_FN, "uspq3_outlier_add_f16_w32") else {
        return false;
    };
    let inputs = [
        pa.handle.clone(),
        pb.handle.clone(),
        scales.handle.clone(),
        outliers.handle.clone(),
        x_f16.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let gemm_grid = (grid_128x128(batch, rows), 1, 1);
    let ol_grid = (rows.div_ceil(256) as u32, batch.div_ceil(32) as u32, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_pa = ins[0];
            let mut p_pb = ins[1];
            let mut p_sa = ins[2];
            let mut p_sb = ins[2];
            let mut p_x = ins[4];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut p_ldx = ldx as c_int;
            let mut g_params: [*mut c_void; 10] = [
                (&mut p_pa as *mut HipDevicePtr).cast(),
                (&mut p_pb as *mut HipDevicePtr).cast(),
                (&mut p_sa as *mut HipDevicePtr).cast(),
                (&mut p_sb as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_ldx as *mut c_int).cast(),
            ];
            launch_cached_fn(
                rt,
                gemm_fn,
                "gemm_rq_fmt1_128x128_bk64",
                stream,
                gemm_grid,
                (256, 1, 1),
                &mut g_params,
            )
            .map_err(|()| hiprtc_err("hiprtc gemm_rq_fmt1_128x128_bk64 failed"))?;

            let mut p_ol = ins[3];
            let mut p_x2 = ins[4];
            let mut p_y2 = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut p_ldx2 = ldx as c_int;
            let mut p_b = batch as c_int;
            let mut ol_params: [*mut c_void; 7] = [
                (&mut p_ol as *mut HipDevicePtr).cast(),
                (&mut p_x2 as *mut HipDevicePtr).cast(),
                (&mut p_y2 as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
                (&mut p_ldx2 as *mut c_int).cast(),
                (&mut p_b as *mut c_int).cast(),
            ];
            launch_cached_fn(
                rt,
                ol_fn,
                "uspq3_outlier_add_f16_w32",
                stream,
                ol_grid,
                (256, 1, 1),
                &mut ol_params,
            )
            .map_err(|()| hiprtc_err("hiprtc uspq3_outlier_add_f16_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}
