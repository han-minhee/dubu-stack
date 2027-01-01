use super::*;

/// HIPRTC Wave32 dense `B=1` Row-Quad single-pass combined-`sudot4` GEMV for `UProg24`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_sdot4(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    x_blk_offset: usize,
    y_offset: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !plane_hi.len.is_multiple_of(2)
        || !plane_lo.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let bpr = cols >> 5;
    let use_mw = rows <= 512
        && bpr >= 64
        && (bpr & 1) == 0
        && x_blk_offset == 0
        && y_offset == 0
        && plane_hi.len.is_multiple_of(4)
        && plane_lo.len.is_multiple_of(4)
        && scales.len.is_multiple_of(2)
        && x_scales.len.is_multiple_of(2)
        && x_sums.len.is_multiple_of(2);
    static MW_U24_FN: OnceLock<Option<usize>> = OnceLock::new();
    let mw_func = if use_mw {
        resolve_lazy_fn(rt, &MW_U24_FN, "gemv_uprog24_mw_sdot4_w32").map(|f| f as usize)
    } else {
        None
    };
    let mw_block = if bpr <= 128 {
        (64u32, 1u32, 1u32)
    } else {
        (128u32, 1u32, 1u32)
    };
    let grid = if mw_func.is_some() {
        (rows.div_ceil(2) as u32, 1, 1)
    } else {
        let row_pairs = rows.div_ceil(2);
        (row_pairs.div_ceil(4) as u32, 1, 1)
    };
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_hi = ins[0];
            let mut p_lo = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_xsum = ins[5];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            if let Some(faddr) = mw_func {
                let mut params: [*mut c_void; 9] = [
                    (&mut p_hi as *mut HipDevicePtr).cast(),
                    (&mut p_lo as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_r as *mut c_int).cast(),
                    (&mut p_c as *mut c_int).cast(),
                ];
                launch_resolved_on_stream(
                    rt,
                    faddr as HipFunction,
                    "gemv_uprog24_mw_sdot4_w32",
                    stream,
                    grid,
                    mw_block,
                    &mut params,
                )
                .map_err(|()| hiprtc_err("gemv_uprog24_mw_sdot4_w32 failed"))
            } else {
                let mut p_xb = x_blk_offset as c_int;
                let mut p_yo = y_offset as c_int;
                let mut params: [*mut c_void; 11] = [
                    (&mut p_hi as *mut HipDevicePtr).cast(),
                    (&mut p_lo as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_r as *mut c_int).cast(),
                    (&mut p_c as *mut c_int).cast(),
                    (&mut p_xb as *mut c_int).cast(),
                    (&mut p_yo as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemv_uprog24_sdot4_w32",
                    grid,
                    (128, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("gemv_uprog24_sdot4_w32 failed"))
            }
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 dense `B=1` Row-Pair single-pass combined-`sudot4` GEMV for `UProg46`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog46_sdot4(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_bits: u8,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !plane_b4.len.is_multiple_of(2)
        || !plane_b2.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_b4.handle.clone(),
        plane_b2.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let pb = (prefix_bits as c_int).clamp(4, 6);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b4 = ins[0];
            let mut p_b2 = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_xsum = ins[5];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut p_pb = pb;
            let mut params: [*mut c_void; 10] = [
                (&mut p_b4 as *mut HipDevicePtr).cast(),
                (&mut p_b2 as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
                (&mut p_pb as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_uprog46_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uprog46_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 dense `B=1` Row-Pair single-pass combined-`sudot4` GEMV for `UProg45`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog45_sdot4(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_4bit: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !plane_b4.len.is_multiple_of(2)
        || !plane_b1.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_b4.handle.clone(),
        plane_b1.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let bpr = cols >> 5;
    let use_mw = rows <= 512 && bpr >= 64;
    static MW_FN: OnceLock<Option<usize>> = OnceLock::new();
    let mw_func = if use_mw {
        resolve_lazy_fn(rt, &MW_FN, "gemv_uprog45_mw_sdot4_w32").map(|f| f as usize)
    } else {
        None
    };
    let grid = if mw_func.is_some() {
        (rows.div_ceil(4) as u32, 1, 1)
    } else if bpr <= 16 {
        (rows.div_ceil(4).div_ceil(4) as u32, 1, 1)
    } else {
        (rows.div_ceil(2).div_ceil(4) as u32, 1, 1)
    };
    let mw_block = if bpr <= 64 {
        (128u32, 1u32, 1u32)
    } else {
        (256u32, 1u32, 1u32)
    };
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b4 = ins[0];
            let mut p_b1 = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_xsum = ins[5];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut p_p4 = prefix_4bit as c_int;
            let mut params: [*mut c_void; 10] = [
                (&mut p_b4 as *mut HipDevicePtr).cast(),
                (&mut p_b1 as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
                (&mut p_p4 as *mut c_int).cast(),
            ];
            if let Some(faddr) = mw_func {
                launch_resolved_on_stream(
                    rt,
                    faddr as HipFunction,
                    "gemv_uprog45_mw_sdot4_w32",
                    stream,
                    grid,
                    mw_block,
                    &mut params,
                )
                .map_err(|()| hiprtc_err("gemv_uprog45_mw_sdot4_w32 failed"))
            } else {
                rt.launch_on_stream(
                    stream,
                    "gemv_uprog45_sdot4_w32",
                    grid,
                    (128, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("gemv_uprog45_sdot4_w32 failed"))
            }
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 dense `B=1` Row-Pair single-pass `sudot4` GEMV for `U8_H`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_u8_h_sdot4(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !qs.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        qs.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_qs = ins[0];
            let mut p_sc = ins[1];
            let mut p_xq = ins[2];
            let mut p_xs = ins[3];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 7] = [
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_u8_h_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_u8_h_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}
