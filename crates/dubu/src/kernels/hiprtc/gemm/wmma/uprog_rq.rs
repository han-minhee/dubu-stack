use super::*;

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
