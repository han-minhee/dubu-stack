use super::*;

/// HIPRTC Wave32 dense `B=1` Row-Quad `sudot4` GEMV for `U3Sliced`/`U2I8`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_u3_u2_sdot4(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    has_b1: bool,
    group64: bool,
    prefix_2bit: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !plane_b2.len.is_multiple_of(4)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_b2.handle.clone(),
        plane_b1.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_quads = rows.div_ceil(4);
    let use_mw = rows <= 64 && (cols >> 5) >= 64;
    let (kname, grid, block) = if use_mw {
        ("gemv_u3_u2_sdot4_mw_w32", (rows as u32, 1, 1), (256, 1, 1))
    } else {
        (
            "gemv_u3_u2_sdot4_w32",
            (row_quads.div_ceil(4) as u32, 1, 1),
            (128, 1, 1),
        )
    };
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b2 = ins[0];
            let mut p_b1 = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_xsum = ins[5];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut p_hb1 = has_b1 as c_int;
            let mut p_g64 = group64 as c_int;
            let mut p_p2 = prefix_2bit as c_int;
            let mut params: [*mut c_void; 12] = [
                (&mut p_b2 as *mut HipDevicePtr).cast(),
                (&mut p_b1 as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
                (&mut p_hb1 as *mut c_int).cast(),
                (&mut p_g64 as *mut c_int).cast(),
                (&mut p_p2 as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, block, &mut params)
                .map_err(|()| hiprtc_err("gemv_u3_u2_sdot4 launch failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 dense `B=1` Row-Pair fused `DQ3X` (`U_SPQ3_LDLQ`) `sudot4` + outlier rescue GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uspq3_sdot4(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    outliers: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !plane_b2.len.is_multiple_of(2)
        || !plane_b1.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
        || outliers.len < rows * 16
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_b2.handle.clone(),
        plane_b1.handle.clone(),
        scales.handle.clone(),
        outliers.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b2 = ins[0];
            let mut p_b1 = ins[1];
            let mut p_sc = ins[2];
            let mut p_ol = ins[3];
            let mut p_xq = ins[4];
            let mut p_xs = ins[5];
            let mut p_xsum = ins[6];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 10] = [
                (&mut p_b2 as *mut HipDevicePtr).cast(),
                (&mut p_b1 as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_ol as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_uspq3_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uspq3_sdot4_w32 launch failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Coalesced thread-per-row HIPRTC `DQ3X` (`U_SPQ3_LDLQ`) rotated BF16 outlier rescue adder (`batch >= 2`).
#[allow(clippy::too_many_arguments)]
pub fn try_uspq3_outlier_add_f32(
    dev: &Device,
    outliers: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 2 || rows == 0 || cols == 0 || outliers.len < rows * 16 {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [outliers.handle.clone(), x_rot.handle.clone()];
    let outputs = [out.handle.clone()];
    let grid = (rows.div_ceil(256) as u32, batch.div_ceil(32) as u32, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_ol = ins[0];
            let mut p_xr = ins[1];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut p_b = batch as c_int;
            let mut params: [*mut c_void; 6] = [
                (&mut p_ol as *mut HipDevicePtr).cast(),
                (&mut p_xr as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
                (&mut p_b as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "uspq3_outlier_add_f32_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("uspq3_outlier_add_f32_w32 launch failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused `B=1` Row-Pair HIPRTC `UProg24` (`DQ4`) `gate + up + GeGLU` `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_gate_up_geglu_sdot4(
    dev: &Device,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !g_hi.len.is_multiple_of(2)
        || !g_lo.len.is_multiple_of(2)
        || !u_hi.len.is_multiple_of(2)
        || !u_lo.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        g_hi.handle.clone(),
        g_lo.handle.clone(),
        g_sc.handle.clone(),
        u_hi.handle.clone(),
        u_lo.handle.clone(),
        u_sc.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_ghi = ins[0];
            let mut p_glo = ins[1];
            let mut p_gsc = ins[2];
            let mut p_uhi = ins[3];
            let mut p_ulo = ins[4];
            let mut p_usc = ins[5];
            let mut p_xq = ins[6];
            let mut p_xs = ins[7];
            let mut p_xsum = ins[8];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 12] = [
                (&mut p_ghi as *mut HipDevicePtr).cast(),
                (&mut p_glo as *mut HipDevicePtr).cast(),
                (&mut p_gsc as *mut HipDevicePtr).cast(),
                (&mut p_uhi as *mut HipDevicePtr).cast(),
                (&mut p_ulo as *mut HipDevicePtr).cast(),
                (&mut p_usc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_uprog24_gate_up_geglu_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uprog24_gate_up_geglu_sdot4_w32 launch failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused `B=1` Two-Pass Row-Pair `uint2` HIPRTC `DQ3X` (`U_SPQ3_LDLQ`) `gate + up + GeGLU` `sudot4` + outlier rescue GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uspq3_gate_up_geglu_sdot4(
    dev: &Device,
    g_b2: &GpuBuffer,
    g_b1: &GpuBuffer,
    g_sc: &GpuBuffer,
    g_outliers: &GpuBuffer,
    u_b2: &GpuBuffer,
    u_b1: &GpuBuffer,
    u_sc: &GpuBuffer,
    u_outliers: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !g_b2.len.is_multiple_of(2)
        || !g_b1.len.is_multiple_of(2)
        || !u_b2.len.is_multiple_of(2)
        || !u_b1.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
        || g_outliers.len < rows * 16
        || u_outliers.len < rows * 16
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        g_b2.handle.clone(),
        g_b1.handle.clone(),
        g_sc.handle.clone(),
        g_outliers.handle.clone(),
        u_b2.handle.clone(),
        u_b1.handle.clone(),
        u_sc.handle.clone(),
        u_outliers.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_gb2 = ins[0];
            let mut p_gb1 = ins[1];
            let mut p_gsc = ins[2];
            let mut p_gol = ins[3];
            let mut p_ub2 = ins[4];
            let mut p_ub1 = ins[5];
            let mut p_usc = ins[6];
            let mut p_uol = ins[7];
            let mut p_xq = ins[8];
            let mut p_xs = ins[9];
            let mut p_xsum = ins[10];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 14] = [
                (&mut p_gb2 as *mut HipDevicePtr).cast(),
                (&mut p_gb1 as *mut HipDevicePtr).cast(),
                (&mut p_gsc as *mut HipDevicePtr).cast(),
                (&mut p_gol as *mut HipDevicePtr).cast(),
                (&mut p_ub2 as *mut HipDevicePtr).cast(),
                (&mut p_ub1 as *mut HipDevicePtr).cast(),
                (&mut p_usc as *mut HipDevicePtr).cast(),
                (&mut p_uol as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_uspq3_gate_up_geglu_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uspq3_gate_up_geglu_sdot4_w32 launch failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused Wave32 `GeGLU + Block-32 FWHT + Q8_1` quantize.
/// When `write_rot` is true, writes the rotated `f32` back into `gate` in-place (per-wave lockstep).
#[allow(clippy::too_many_arguments)]
pub fn try_geglu_fwht32_q8_1(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    total_blocks: usize,
    write_rot: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || total_blocks == 0
        || gate.len < total_blocks * 32
        || up.len < total_blocks * 32
        || q8_qs.len < total_blocks * 8
        || q8_scales.len < total_blocks
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [up.handle.clone()];
    let outputs = [
        gate.handle.clone(),
        q8_qs.handle.clone(),
        q8_scales.handle.clone(),
    ];
    let grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let wr = write_rot as c_int;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_gate = outs[0];
            let mut p_up = ins[0];
            let mut p_qs = outs[1];
            let mut p_sc = outs[2];
            let mut p_nb = total_blocks as c_int;
            let mut p_wr = wr;
            let mut params: [*mut c_void; 6] = [
                (&mut p_gate as *mut HipDevicePtr).cast(),
                (&mut p_up as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_wr as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "geglu_fwht32_q8_1_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("geglu_fwht32_q8_1_w32 launch failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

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

/// HIPRTC Wave32 dense `B=1` Row-Pair raw GGML `Q4_K x Q8_1` (pre-summed) `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_direct_q8_1_sums_sdot4(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !raw_u32.len.is_multiple_of(4)
        || !x_qs.len.is_multiple_of(4)
        || x_sums.len < cols / 32
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        raw_u32.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_raw = ins[0];
            let mut p_xq = ins[1];
            let mut p_xs = ins[2];
            let mut p_xsum = ins[3];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 7] = [
                (&mut p_raw as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_q4k_direct_q8_1_sums_b1_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_q4k_direct_q8_1_sums_b1_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 fused `B=1` raw GGML `Q4_K x Q8_1` (pre-summed) Gate + Up + SwiGLU `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_direct_q8_1_gate_up_swiglu_sums_sdot4(
    dev: &Device,
    g_raw_u32: &GpuBuffer,
    u_raw_u32: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !g_raw_u32.len.is_multiple_of(4)
        || !u_raw_u32.len.is_multiple_of(4)
        || !x_qs.len.is_multiple_of(4)
        || x_sums.len < cols / 32
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        g_raw_u32.handle.clone(),
        u_raw_u32.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_g = ins[0];
            let mut p_u = ins[1];
            let mut p_xq = ins[2];
            let mut p_xs = ins[3];
            let mut p_xsum = ins[4];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 8] = [
                (&mut p_g as *mut HipDevicePtr).cast(),
                (&mut p_u as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_q4k_direct_q8_1_gate_up_swiglu_sums_b1_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| {
                hiprtc_err("gemv_q4k_direct_q8_1_gate_up_swiglu_sums_b1_sdot4_w32 failed")
            })
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 fused `B=1` raw GGML `Q4_K x Q8_1` (pre-summed) Gate + Up + GeGLU `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_direct_q8_1_gate_up_geglu_sums_sdot4(
    dev: &Device,
    g_raw_u32: &GpuBuffer,
    u_raw_u32: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !g_raw_u32.len.is_multiple_of(4)
        || !u_raw_u32.len.is_multiple_of(4)
        || !x_qs.len.is_multiple_of(4)
        || x_sums.len < cols / 32
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        g_raw_u32.handle.clone(),
        u_raw_u32.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_g = ins[0];
            let mut p_u = ins[1];
            let mut p_xq = ins[2];
            let mut p_xs = ins[3];
            let mut p_xsum = ins[4];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 8] = [
                (&mut p_g as *mut HipDevicePtr).cast(),
                (&mut p_u as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_q4k_direct_q8_1_gate_up_geglu_sums_b1_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_q4k_direct_q8_1_gate_up_geglu_sums_b1_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 fused `B=1` 3-way Q+K+V raw GGML `Q4_K x Q8_1` (pre-summed) `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_direct_q8_1_qkv_sums_sdot4(
    dev: &Device,
    q_raw_u32: &GpuBuffer,
    k_raw_u32: &GpuBuffer,
    v_raw_u32: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    q_rows: usize,
    k_rows: usize,
    v_rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || q_rows == 0
        || k_rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !q_raw_u32.len.is_multiple_of(4)
        || !k_raw_u32.len.is_multiple_of(4)
        || (v_rows > 0 && !v_raw_u32.len.is_multiple_of(4))
        || !x_qs.len.is_multiple_of(4)
        || x_sums.len < cols / 32
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        q_raw_u32.handle.clone(),
        k_raw_u32.handle.clone(),
        v_raw_u32.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [
        q_out.handle.clone(),
        k_out.handle.clone(),
        v_out.handle.clone(),
    ];
    let total_pairs = q_rows.div_ceil(2) + k_rows.div_ceil(2) + v_rows.div_ceil(2);
    let grid = (total_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_q = ins[0];
            let mut p_k = ins[1];
            let mut p_v = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_xsum = ins[5];
            let mut p_qo = outs[0];
            let mut p_ko = outs[1];
            let mut p_vo = outs[2];
            let mut p_qr = q_rows as c_int;
            let mut p_kr = k_rows as c_int;
            let mut p_vr = v_rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 13] = [
                (&mut p_q as *mut HipDevicePtr).cast(),
                (&mut p_k as *mut HipDevicePtr).cast(),
                (&mut p_v as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_qo as *mut HipDevicePtr).cast(),
                (&mut p_ko as *mut HipDevicePtr).cast(),
                (&mut p_vo as *mut HipDevicePtr).cast(),
                (&mut p_qr as *mut c_int).cast(),
                (&mut p_kr as *mut c_int).cast(),
                (&mut p_vr as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_q4k_direct_q8_1_qkv_sums_b1_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_q4k_direct_q8_1_qkv_sums_b1_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 dense `B=1` Row-Pair UMA-SoA `Q6_K x Q8_1` `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q6k_soa_q8_1_sdot4(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !ql.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        ql.handle.clone(),
        qh.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_ql = ins[0];
            let mut p_qh = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 8] = [
                (&mut p_ql as *mut HipDevicePtr).cast(),
                (&mut p_qh as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_q6k_soa_q8_1_b1_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_q6k_soa_q8_1_b1_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 `F32 -> Q8_1` (with block i32 sums) quantizer (1 wave per 32 elements, 8 blocks/WG).
/// Graph-capture safe; replaces the 1-WG serial CubeCL loop on Strix Halo / RDNA.
pub fn try_quantize_f32_to_q8_1_sums_w32(
    dev: &Device,
    x: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    total_blocks: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || total_blocks == 0
        || x.len < total_blocks * 32
        || x_qs.len < total_blocks * 8
        || x_scales.len < total_blocks
        || x_sums.len < total_blocks
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [x.handle.clone()];
    let outputs = [
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_xq = outs[0];
            let mut p_xs = outs[1];
            let mut p_xsum = outs[2];
            let mut p_nb = total_blocks as c_int;
            let mut params: [*mut c_void; 5] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_nb as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "quantize_f32_to_q8_1_sums_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("quantize_f32_to_q8_1_sums_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 dense `B=1` Row-Quad UMA-SoA `Q8_0 x Q8_1` `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q8_0_q8_1_sdot4(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows < 64
        || cols <= 512
        || !cols.is_multiple_of(32)
        || !qs.len.is_multiple_of(4)
        || !qs_row_stride_u32.is_multiple_of(4)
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
    let row_quads = rows.div_ceil(4);
    let grid = (row_quads.div_ceil(4) as u32, 1, 1);
    let qs_vec4_stride = qs_row_stride_u32 / 4;
    let spr_f16 = scales_per_row_u32 * 2;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_qs = ins[0];
            let mut p_sc = ins[1];
            let mut p_xq = ins[2];
            let mut p_xs = ins[3];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut p_vs = qs_vec4_stride as c_int;
            let mut p_ss = spr_f16 as c_int;
            let mut params: [*mut c_void; 9] = [
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
                (&mut p_vs as *mut c_int).cast(),
                (&mut p_ss as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_q8_0_q8_1_b1_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_q8_0_q8_1_b1_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 batched (`B=2..=8`) raw GGML `Q4_K x f32` (pre-quantized `Q8_1`+sums) `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_direct_f32_batch_sdot4(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !(2..=8).contains(&batch)
        || rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !raw_u32.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let total_blocks = batch * (cols / 32);
    let qs_bytes = (total_blocks * 32).next_multiple_of(16);
    let sc_bytes = (total_blocks * 4).next_multiple_of(16);
    let sum_bytes = (total_blocks * 4).next_multiple_of(16);
    let scratch_bytes = qs_bytes + sc_bytes + sum_bytes;
    let inputs = [raw_u32.handle.clone(), x.handle.clone()];
    let q_grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let g_grid = (rows.div_ceil(2).div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [raw_ptr, x_ptr], out_ptr, scratch| {
                let mut p_xq = scratch;
                let mut p_xs = scratch.add(qs_bytes);
                let mut p_xsum = scratch.add(qs_bytes + sc_bytes);
                let mut p_x = x_ptr;
                let mut p_tb = total_blocks as c_int;
                let mut qparams: [*mut c_void; 5] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_tb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_sums_w32",
                    q_grid,
                    (256, 1, 1),
                    &mut qparams,
                )
                .map_err(|()| hiprtc_err("quantize_f32_to_q8_1_sums_w32 failed"))?;

                let mut p_raw = raw_ptr;
                let mut p_out = out_ptr;
                let mut p_r = rows as c_int;
                let mut p_c = cols as c_int;
                let mut p_b = batch as c_int;
                let mut params: [*mut c_void; 8] = [
                    (&mut p_raw as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_r as *mut c_int).cast(),
                    (&mut p_c as *mut c_int).cast(),
                    (&mut p_b as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemv_q4k_direct_q8_1_batch_sdot4_w32",
                    g_grid,
                    (128, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("gemv_q4k_direct_q8_1_batch_sdot4_w32 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 batched (`B=2..=8`) `UProg24 x f32_rot` (pre-quantized `Q8_1`+sums) `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_f32_batch_sdot4(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !(2..=8).contains(&batch)
        || rows == 0
        || cols < 32
        || !cols.is_multiple_of(32)
        || !plane_hi.len.is_multiple_of(2)
        || !plane_lo.len.is_multiple_of(2)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let total_blocks = batch * (cols / 32);
    let qs_bytes = (total_blocks * 32).next_multiple_of(16);
    let sc_bytes = (total_blocks * 4).next_multiple_of(16);
    let sum_bytes = (total_blocks * 4).next_multiple_of(16);
    let scratch_bytes = qs_bytes + sc_bytes + sum_bytes;
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_rot.handle.clone(),
    ];
    let q_grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let g_grid = (rows.div_ceil(2).div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [hi_ptr, lo_ptr, sc_ptr, x_ptr], out_ptr, scratch| {
                let mut p_xq = scratch;
                let mut p_xs = scratch.add(qs_bytes);
                let mut p_xsum = scratch.add(qs_bytes + sc_bytes);
                let mut p_x = x_ptr;
                let mut p_tb = total_blocks as c_int;
                let mut qparams: [*mut c_void; 5] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_tb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_sums_w32",
                    q_grid,
                    (256, 1, 1),
                    &mut qparams,
                )
                .map_err(|()| hiprtc_err("quantize_f32_to_q8_1_sums_w32 failed"))?;

                let mut p_hi = hi_ptr;
                let mut p_lo = lo_ptr;
                let mut p_sc = sc_ptr;
                let mut p_out = out_ptr;
                let mut p_r = rows as c_int;
                let mut p_c = cols as c_int;
                let mut p_b = batch as c_int;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_hi as *mut HipDevicePtr).cast(),
                    (&mut p_lo as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_r as *mut c_int).cast(),
                    (&mut p_c as *mut c_int).cast(),
                    (&mut p_b as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemv_uprog24_q8_1_batch_sdot4_w32",
                    g_grid,
                    (128, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("gemv_uprog24_q8_1_batch_sdot4_w32 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 batched (`B=2..=8`) `UProg45`/`UProg46`/`U8H` (`fmt_id in 3|4|5`) x pre-quantized `Q8_1`+sums `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_rq_f32_batch_sdot4(
    dev: &Device,
    plane_a: &GpuBuffer,
    plane_b: &GpuBuffer,
    scales_a: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) -> bool {
    let kname = match fmt_id {
        3 => "gemv_rq_fmt3_q8_1_batch_sdot4_w32",
        4 => "gemv_rq_fmt4_q8_1_batch_sdot4_w32",
        5 => "gemv_rq_fmt5_q8_1_batch_sdot4_w32",
        _ => return false,
    };
    if !can_use_hiprtc(dev)
        || !(2..=8).contains(&batch)
        || rows == 0
        || cols < 32
        || !cols.is_multiple_of(32)
        || !plane_a.len.is_multiple_of(4)
        || !plane_b.len.is_multiple_of(4)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let total_blocks = batch * (cols / 32);
    let qs_bytes = (total_blocks * 32).next_multiple_of(16);
    let sc_bytes = (total_blocks * 4).next_multiple_of(16);
    let sum_bytes = (total_blocks * 4).next_multiple_of(16);
    let scratch_bytes = qs_bytes + sc_bytes + sum_bytes;
    let inputs = [
        plane_a.handle.clone(),
        plane_b.handle.clone(),
        scales_a.handle.clone(),
        x_rot.handle.clone(),
    ];
    let q_grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let g_grid = (rows.div_ceil(2).div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [pa_ptr, pb_ptr, sc_ptr, x_ptr], out_ptr, scratch| {
                let mut p_xq = scratch;
                let mut p_xs = scratch.add(qs_bytes);
                let mut p_xsum = scratch.add(qs_bytes + sc_bytes);
                let mut p_x = x_ptr;
                let mut p_tb = total_blocks as c_int;
                let mut qparams: [*mut c_void; 5] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_tb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_sums_w32",
                    q_grid,
                    (256, 1, 1),
                    &mut qparams,
                )
                .map_err(|()| hiprtc_err("quantize_f32_to_q8_1_sums_w32 failed"))?;

                let mut p_pa = pa_ptr;
                let mut p_pb = pb_ptr;
                let mut p_sc = sc_ptr;
                let mut p_out = out_ptr;
                let mut p_r = rows as c_int;
                let mut p_c = cols as c_int;
                let mut p_b = batch as c_int;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_pa as *mut HipDevicePtr).cast(),
                    (&mut p_pb as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_r as *mut c_int).cast(),
                    (&mut p_c as *mut c_int).cast(),
                    (&mut p_b as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, kname, g_grid, (128, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("gemv_rq_q8_1_batch_sdot4_w32 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Graph-safe Wave32 fused `sigmoid(gate) * x -> block-32 FWHT -> Q8_1 (qs, scales, sums)`.
#[allow(clippy::too_many_arguments)]
pub fn try_sigmoid_mul_fwht32_q8_1_blocksum(
    dev: &Device,
    x: &GpuBuffer,
    gate: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    n_elems: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || n_elems == 0
        || !n_elems.is_multiple_of(32)
        || x.len < n_elems
        || gate.len < n_elems
    {
        return false;
    }
    let total_blocks = n_elems / 32;
    if q8_qs.len < total_blocks * 8 || q8_scales.len < total_blocks || q8_sums.len < total_blocks {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("sigmoid_mul_fwht32_q8_1_blocksum_w32") {
        return false;
    }
    let inputs = [x.handle.clone(), gate.handle.clone()];
    let outputs = [
        q8_qs.handle.clone(),
        q8_scales.handle.clone(),
        q8_sums.handle.clone(),
    ];
    let grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_g = ins[1];
            let mut p_qs = outs[0];
            let mut p_sc = outs[1];
            let mut p_sm = outs[2];
            let mut p_tb = total_blocks as c_int;
            let mut params: [*mut c_void; 6] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_g as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tb as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "sigmoid_mul_fwht32_q8_1_blocksum_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("sigmoid_mul_fwht32_q8_1_blocksum_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Graph-safe Wave32 fused `silu(gate) * up -> block-32 FWHT -> Q8_1 (qs, scales, sums)`.
#[allow(clippy::too_many_arguments)]
pub fn try_swiglu_fwht32_q8_1_blocksum(
    dev: &Device,
    gate: &GpuBuffer,
    up: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    n_elems: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || n_elems == 0
        || !n_elems.is_multiple_of(32)
        || gate.len < n_elems
        || up.len < n_elems
    {
        return false;
    }
    let total_blocks = n_elems / 32;
    if q8_qs.len < total_blocks * 8 || q8_scales.len < total_blocks || q8_sums.len < total_blocks {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("swiglu_fwht32_q8_1_blocksum_w32") {
        return false;
    }
    let inputs = [gate.handle.clone(), up.handle.clone()];
    let outputs = [
        q8_qs.handle.clone(),
        q8_scales.handle.clone(),
        q8_sums.handle.clone(),
    ];
    let grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_g = ins[0];
            let mut p_u = ins[1];
            let mut p_qs = outs[0];
            let mut p_sc = outs[1];
            let mut p_sm = outs[2];
            let mut p_tb = total_blocks as c_int;
            let mut params: [*mut c_void; 6] = [
                (&mut p_g as *mut HipDevicePtr).cast(),
                (&mut p_u as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tb as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "swiglu_fwht32_q8_1_blocksum_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("swiglu_fwht32_q8_1_blocksum_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
fn try_gemv_uma_gate_up_swiglu_sdot4(
    dev: &Device,
    kname: &'static str,
    g_a: &GpuBuffer,
    g_b: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_a: &GpuBuffer,
    u_b: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || cols == 0
        || !cols.is_multiple_of(32)
        || !g_a.len.is_multiple_of(2)
        || !g_b.len.is_multiple_of(2)
        || !u_a.len.is_multiple_of(2)
        || !u_b.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn(kname) {
        return false;
    }
    let inputs = [
        g_a.handle.clone(),
        g_b.handle.clone(),
        g_sc.handle.clone(),
        u_a.handle.clone(),
        u_b.handle.clone(),
        u_sc.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (rows.div_ceil(2).div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_ga = ins[0];
            let mut p_gb = ins[1];
            let mut p_gs = ins[2];
            let mut p_ua = ins[3];
            let mut p_ub = ins[4];
            let mut p_us = ins[5];
            let mut p_xq = ins[6];
            let mut p_xs = ins[7];
            let mut p_xm = ins[8];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 12] = [
                (&mut p_ga as *mut HipDevicePtr).cast(),
                (&mut p_gb as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_ua as *mut HipDevicePtr).cast(),
                (&mut p_ub as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xm as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (128, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("gemv_uma_gate_up_swiglu_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_gate_up_swiglu_sdot4(
    dev: &Device,
    g_hi: &GpuBuffer,
    g_lo: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_hi: &GpuBuffer,
    u_lo: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    try_gemv_uma_gate_up_swiglu_sdot4(
        dev,
        "gemv_uprog24_gate_up_swiglu_sdot4_w32",
        g_hi,
        g_lo,
        g_sc,
        u_hi,
        u_lo,
        u_sc,
        x_qs,
        x_scales,
        x_sums,
        out,
        rows,
        cols,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog45_gate_up_swiglu_sdot4(
    dev: &Device,
    g_b4: &GpuBuffer,
    g_b1: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_b4: &GpuBuffer,
    u_b1: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if rows <= 512
        && (cols >> 5) >= 64
        && can_use_hiprtc_in_graph(dev)
        && rows > 0
        && cols.is_multiple_of(32)
        && g_b4.len.is_multiple_of(2)
        && g_b1.len.is_multiple_of(2)
        && u_b4.len.is_multiple_of(2)
        && u_b1.len.is_multiple_of(2)
        && x_qs.len.is_multiple_of(4)
        && let Some(rt) = runtime()
    {
        static MW_FN: OnceLock<Option<usize>> = OnceLock::new();
        if let Some(func) = resolve_lazy_fn(rt, &MW_FN, "gemv_uprog45_gate_up_swiglu_mw_sdot4_w32")
        {
            let func_addr = func as usize;
            let inputs = [
                g_b4.handle.clone(),
                g_b1.handle.clone(),
                g_sc.handle.clone(),
                u_b4.handle.clone(),
                u_b1.handle.clone(),
                u_sc.handle.clone(),
                x_qs.handle.clone(),
                x_scales.handle.clone(),
                x_sums.handle.clone(),
            ];
            let outputs = [out.handle.clone()];
            let grid = (rows.div_ceil(4) as u32, 1, 1);
            let mw_block = if (cols >> 5) <= 64 {
                (128u32, 1u32, 1u32)
            } else {
                (256u32, 1u32, 1u32)
            };
            let ok = unsafe {
                enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
                    let mut p_ga = ins[0];
                    let mut p_gb = ins[1];
                    let mut p_gs = ins[2];
                    let mut p_ua = ins[3];
                    let mut p_ub = ins[4];
                    let mut p_us = ins[5];
                    let mut p_xq = ins[6];
                    let mut p_xs = ins[7];
                    let mut p_xm = ins[8];
                    let mut p_out = outs[0];
                    let mut p_r = rows as c_int;
                    let mut p_c = cols as c_int;
                    let mut params: [*mut c_void; 12] = [
                        (&mut p_ga as *mut HipDevicePtr).cast(),
                        (&mut p_gb as *mut HipDevicePtr).cast(),
                        (&mut p_gs as *mut HipDevicePtr).cast(),
                        (&mut p_ua as *mut HipDevicePtr).cast(),
                        (&mut p_ub as *mut HipDevicePtr).cast(),
                        (&mut p_us as *mut HipDevicePtr).cast(),
                        (&mut p_xq as *mut HipDevicePtr).cast(),
                        (&mut p_xs as *mut HipDevicePtr).cast(),
                        (&mut p_xm as *mut HipDevicePtr).cast(),
                        (&mut p_out as *mut HipDevicePtr).cast(),
                        (&mut p_r as *mut c_int).cast(),
                        (&mut p_c as *mut c_int).cast(),
                    ];
                    launch_resolved_on_stream(
                        rt,
                        func_addr as HipFunction,
                        "gemv_uprog45_gate_up_swiglu_mw_sdot4_w32",
                        stream,
                        grid,
                        mw_block,
                        &mut params,
                    )
                    .map_err(|()| hiprtc_err("gemv_uprog45_gate_up_swiglu_mw_sdot4_w32 failed"))
                })
            };
            if ok {
                dev.record_launch();
                return true;
            }
        }
    }
    try_gemv_uma_gate_up_swiglu_sdot4(
        dev,
        "gemv_uprog45_gate_up_swiglu_sdot4_w32",
        g_b4,
        g_b1,
        g_sc,
        u_b4,
        u_b1,
        u_sc,
        x_qs,
        x_scales,
        x_sums,
        out,
        rows,
        cols,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog46_gate_up_swiglu_sdot4(
    dev: &Device,
    g_b4: &GpuBuffer,
    g_b2: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_b4: &GpuBuffer,
    u_b2: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    try_gemv_uma_gate_up_swiglu_sdot4(
        dev,
        "gemv_uprog46_gate_up_swiglu_sdot4_w32",
        g_b4,
        g_b2,
        g_sc,
        u_b4,
        u_b2,
        u_sc,
        x_qs,
        x_scales,
        x_sums,
        out,
        rows,
        cols,
    )
}

/// HIPRTC FP16-WMMA Chunked WY Gated DeltaNet prefill (`C=32`, `dk == 128`, `dv % 32 == 0`).
#[allow(clippy::too_many_arguments)]
pub fn try_deltanet_wy_prefill_c32_w32(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    ba: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    wy_m: &GpuBuffer,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || batch < 32
        || d_k != 128
        || d_v == 0
        || !d_v.is_multiple_of(32)
        || n_k_heads == 0
        || n_v_heads == 0
        || !q.len.is_multiple_of(4)
        || !k.len.is_multiple_of(4)
        || !ssm_state.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma()
        || !rt.has_fn("deltanet_wy_prep_c32_w32")
        || !rt.has_fn("deltanet_wy_recur_c32_w32")
    {
        return false;
    }
    let n_chunks = batch.div_ceil(32) as u32;
    let inputs = [
        q.handle.clone(),
        k.handle.clone(),
        v.handle.clone(),
        ba.handle.clone(),
        dt_bias.handle.clone(),
        ssm_a.handle.clone(),
    ];
    let outputs = [
        wy_w.handle.clone(),
        wy_u.handle.clone(),
        wy_gcum.handle.clone(),
        wy_m.handle.clone(),
        ssm_state.handle.clone(),
        out.handle.clone(),
    ];
    let grid_prep = (n_chunks, n_v_heads as u32, 1);
    let grid_recur = (n_v_heads as u32, (d_v / 32) as u32, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_q = ins[0];
            let mut p_k = ins[1];
            let mut p_v = ins[2];
            let mut p_ba = ins[3];
            let mut p_dt = ins[4];
            let mut p_sa = ins[5];
            let mut p_w = outs[0];
            let mut p_u = outs[1];
            let mut p_g = outs[2];
            let mut p_m = outs[3];
            let mut p_st = outs[4];
            let mut p_out = outs[5];
            let mut p_b = batch as c_int;
            let mut p_nkh = n_k_heads as c_int;
            let mut p_nvh = n_v_heads as c_int;
            let mut p_dv = d_v as c_int;
            let mut p_qs = q_scale;
            let mut p_bo = ba_offset as c_int;
            let mut p_bs = ba_stride as c_int;
            let mut params1: [*mut c_void; 17] = [
                (&mut p_q as *mut HipDevicePtr).cast(),
                (&mut p_k as *mut HipDevicePtr).cast(),
                (&mut p_v as *mut HipDevicePtr).cast(),
                (&mut p_ba as *mut HipDevicePtr).cast(),
                (&mut p_dt as *mut HipDevicePtr).cast(),
                (&mut p_sa as *mut HipDevicePtr).cast(),
                (&mut p_w as *mut HipDevicePtr).cast(),
                (&mut p_u as *mut HipDevicePtr).cast(),
                (&mut p_g as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut HipDevicePtr).cast(),
                (&mut p_b as *mut c_int).cast(),
                (&mut p_nkh as *mut c_int).cast(),
                (&mut p_nvh as *mut c_int).cast(),
                (&mut p_dv as *mut c_int).cast(),
                (&mut p_qs as *mut f32).cast(),
                (&mut p_bo as *mut c_int).cast(),
                (&mut p_bs as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "deltanet_wy_prep_c32_w32",
                grid_prep,
                (128, 1, 1),
                &mut params1,
            )
            .map_err(|()| hiprtc_err("deltanet_wy_prep_c32_w32 failed"))?;

            let mut params2: [*mut c_void; 13] = [
                (&mut p_q as *mut HipDevicePtr).cast(),
                (&mut p_k as *mut HipDevicePtr).cast(),
                (&mut p_w as *mut HipDevicePtr).cast(),
                (&mut p_u as *mut HipDevicePtr).cast(),
                (&mut p_g as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut HipDevicePtr).cast(),
                (&mut p_st as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_b as *mut c_int).cast(),
                (&mut p_nkh as *mut c_int).cast(),
                (&mut p_nvh as *mut c_int).cast(),
                (&mut p_dv as *mut c_int).cast(),
                (&mut p_qs as *mut f32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "deltanet_wy_recur_c32_w32",
                grid_recur,
                (128, 1, 1),
                &mut params2,
            )
            .map_err(|()| hiprtc_err("deltanet_wy_recur_c32_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Graph-safe Wave32 single-pass combined-`sudot4` Qwen4 HC up-collapse B=1 kernel.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_hc_up_collapse_b1_w32(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    xn: &GpuBuffer,
    out_opt: Option<&GpuBuffer>,
    q8_1_out: Option<(&GpuBuffer, &GpuBuffer)>,
    fwht_q8_out: Option<(&GpuBuffer, &GpuBuffer, Option<&GpuBuffer>)>,
    hc: usize,
    h: usize,
    hc_lr: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || hc == 0
        || h == 0
        || hc_lr == 0
        || !h.is_multiple_of(32)
        || !hc_lr.is_multiple_of(32)
        || !plane_hi.len.is_multiple_of(2)
        || !plane_lo.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("gemv_uprog24_hc_up_collapse_b1_w32") {
        return false;
    }
    let write_f32 = out_opt.is_some();
    let write_q8_1 = q8_1_out.is_some();
    let write_fwht_q8 = fwht_q8_out.is_some();
    let write_fwht_sums = fwht_q8_out.is_some_and(|(_, _, s)| s.is_some());
    if !(write_f32 || write_q8_1 || write_fwht_q8) {
        return false;
    }
    let flags = (write_f32 as c_int)
        | ((write_q8_1 as c_int) << 1)
        | ((write_fwht_q8 as c_int) << 2)
        | ((write_fwht_sums as c_int) << 3);
    let f32_buf = out_opt.unwrap_or(xn);
    let (q8_qs, q8_sc) = q8_1_out.unwrap_or((xn, xn));
    let (f_qs, f_sc, f_sm) = fwht_q8_out.unwrap_or((xn, xn, None));
    let f_sm_buf = f_sm.unwrap_or(xn);
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
        xn.handle.clone(),
    ];
    let outputs = [
        f32_buf.handle.clone(),
        q8_qs.handle.clone(),
        q8_sc.handle.clone(),
        f_qs.handle.clone(),
        f_sc.handle.clone(),
        f_sm_buf.handle.clone(),
    ];
    let grid = ((h / 32) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_hi = ins[0];
            let mut p_lo = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_xm = ins[5];
            let mut p_xn = ins[6];
            let mut p_of = outs[0];
            let mut p_oq = outs[1];
            let mut p_os = outs[2];
            let mut p_fq = outs[3];
            let mut p_fs = outs[4];
            let mut p_fm = outs[5];
            let mut p_hc = hc as c_int;
            let mut p_h = h as c_int;
            let mut p_lr = hc_lr as c_int;
            let mut p_fl = flags;
            let mut params: [*mut c_void; 17] = [
                (&mut p_hi as *mut HipDevicePtr).cast(),
                (&mut p_lo as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xm as *mut HipDevicePtr).cast(),
                (&mut p_xn as *mut HipDevicePtr).cast(),
                (&mut p_of as *mut HipDevicePtr).cast(),
                (&mut p_oq as *mut HipDevicePtr).cast(),
                (&mut p_os as *mut HipDevicePtr).cast(),
                (&mut p_fq as *mut HipDevicePtr).cast(),
                (&mut p_fs as *mut HipDevicePtr).cast(),
                (&mut p_fm as *mut HipDevicePtr).cast(),
                (&mut p_hc as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_lr as *mut c_int).cast(),
                (&mut p_fl as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_uprog24_hc_up_collapse_b1_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uprog24_hc_up_collapse_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

fn resolve_lazy_fn(
    rt: &'static HiprtcRuntime,
    slot: &'static OnceLock<Option<usize>>,
    name: &'static str,
) -> Option<HipFunction> {
    let addr = (*slot.get_or_init(|| {
        let cname = CString::new(name).ok()?;
        let mut f: HipFunction = std::ptr::null_mut();
        let rc = unsafe { (rt.api.hip_module_get_function)(&mut f, rt._module, cname.as_ptr()) };
        if rc == HIP_SUCCESS && !f.is_null() {
            Some(f as usize)
        } else {
            None
        }
    }))?;
    Some(addr as HipFunction)
}

unsafe fn launch_resolved_on_stream(
    rt: &'static HiprtcRuntime,
    func: HipFunction,
    name: &'static str,
    stream: HipStream,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    params: &mut [*mut c_void],
) -> Result<(), ()> {
    let rc = unsafe {
        (rt.api.hip_module_launch_kernel)(
            func,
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

/// Graph-safe device-position QSA indexer key store + boundary mean-pool/RMSNorm/RoPE (B=1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_qsa_indexer_k_store_and_pool_b1_w32(
    dev: &Device,
    idx_k: &GpuBuffer,
    norm_w: Option<&GpuBuffer>,
    pos_buf: &GpuBuffer,
    ik_raw: &GpuBuffer,
    ik_pool: &GpuBuffer,
    idx_dim: usize,
    ratio: usize,
    rot_dim: usize,
    theta: f32,
    eps: f32,
    neox: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || idx_dim == 0
        || idx_dim > 256
        || ratio == 0
        || rot_dim > idx_dim
        || idx_k.len < idx_dim
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    static FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(func) = resolve_lazy_fn(rt, &FN, "qsa_indexer_k_store_and_pool_b1_w32") else {
        return false;
    };
    let func_addr = func as usize;
    let flags = (norm_w.is_some() as c_int) | ((neox as c_int) << 1);
    let norm_buf = norm_w.unwrap_or(idx_k);
    let inputs = [
        idx_k.handle.clone(),
        norm_buf.handle.clone(),
        pos_buf.handle.clone(),
    ];
    let outputs = [ik_raw.handle.clone(), ik_pool.handle.clone()];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_ik = ins[0];
            let mut p_nw = ins[1];
            let mut p_pos = ins[2];
            let mut p_raw = outs[0];
            let mut p_pool = outs[1];
            let mut p_dim = idx_dim as c_int;
            let mut p_ratio = ratio as c_int;
            let mut p_rot = rot_dim as c_int;
            let mut p_theta = theta;
            let mut p_eps = eps;
            let mut p_fl = flags;
            let mut params: [*mut c_void; 11] = [
                (&mut p_ik as *mut HipDevicePtr).cast(),
                (&mut p_nw as *mut HipDevicePtr).cast(),
                (&mut p_pos as *mut HipDevicePtr).cast(),
                (&mut p_raw as *mut HipDevicePtr).cast(),
                (&mut p_pool as *mut HipDevicePtr).cast(),
                (&mut p_dim as *mut c_int).cast(),
                (&mut p_ratio as *mut c_int).cast(),
                (&mut p_rot as *mut c_int).cast(),
                (&mut p_theta as *mut f32).cast(),
                (&mut p_eps as *mut f32).cast(),
                (&mut p_fl as *mut c_int).cast(),
            ];
            launch_resolved_on_stream(
                rt,
                func_addr as HipFunction,
                "qsa_indexer_k_store_and_pool_b1_w32",
                stream,
                (1, 1, 1),
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("qsa_indexer_k_store_and_pool_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Graph-safe device-`seq_lens` GQA-grouped Split-KV Q8/F16 Paged FlashAttention Stage-1 (B=1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_qsa_flash_attn_q8_splitk_gpu_pos_b1_w32(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    seq_lens: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    split_out: &GpuBuffer,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    n_splits: usize,
    kv_q8: bool,
    scale: f32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || !(head_dim == 128 || head_dim == 256)
        || n_heads == 0
        || n_kv_heads == 0
        || !n_heads.is_multiple_of(n_kv_heads)
        || n_splits == 0
        || block_size == 0
        || q.len < n_heads * head_dim
        || !q.len.is_multiple_of(4)
        || split_out.len < n_heads * n_splits * (head_dim + 2)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    static FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(func) = resolve_lazy_fn(rt, &FN, "qsa_flash_attn_q8_splitk_gpu_pos_b1_w32") else {
        return false;
    };
    let func_addr = func as usize;
    let gqa_group = n_heads / n_kv_heads;
    let gqa_per_wg = gqa_group.clamp(1, 8);
    let gqa_tiles = gqa_group.div_ceil(gqa_per_wg);
    let grid = ((n_kv_heads * gqa_tiles) as u32, n_splits as u32, 1);
    let block = ((gqa_per_wg * 32) as u32, 1, 1);
    let inputs = [
        q.handle.clone(),
        block_table.handle.clone(),
        seq_lens.handle.clone(),
        k_cache.handle.clone(),
        v_cache.handle.clone(),
    ];
    let outputs = [split_out.handle.clone()];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_q = ins[0];
            let mut p_bt = ins[1];
            let mut p_sl = ins[2];
            let mut p_kc = ins[3];
            let mut p_vc = ins[4];
            let mut p_so = outs[0];
            let mut p_nh = n_heads as c_int;
            let mut p_nkv = n_kv_heads as c_int;
            let mut p_hd = head_dim as c_int;
            let mut p_bs = block_size as c_int;
            let mut p_rs = row_stride_u32 as c_int;
            let mut p_ns = n_splits as c_int;
            let mut p_gpw = gqa_per_wg as c_int;
            let mut p_q8 = kv_q8 as c_int;
            let mut p_sc = scale;
            let mut params: [*mut c_void; 15] = [
                (&mut p_q as *mut HipDevicePtr).cast(),
                (&mut p_bt as *mut HipDevicePtr).cast(),
                (&mut p_sl as *mut HipDevicePtr).cast(),
                (&mut p_kc as *mut HipDevicePtr).cast(),
                (&mut p_vc as *mut HipDevicePtr).cast(),
                (&mut p_so as *mut HipDevicePtr).cast(),
                (&mut p_nh as *mut c_int).cast(),
                (&mut p_nkv as *mut c_int).cast(),
                (&mut p_hd as *mut c_int).cast(),
                (&mut p_bs as *mut c_int).cast(),
                (&mut p_rs as *mut c_int).cast(),
                (&mut p_ns as *mut c_int).cast(),
                (&mut p_gpw as *mut c_int).cast(),
                (&mut p_q8 as *mut c_int).cast(),
                (&mut p_sc as *mut f32).cast(),
            ];
            launch_resolved_on_stream(
                rt,
                func_addr as HipFunction,
                "qsa_flash_attn_q8_splitk_gpu_pos_b1_w32",
                stream,
                grid,
                block,
                &mut params,
            )
            .map_err(|()| hiprtc_err("qsa_flash_attn_q8_splitk_gpu_pos_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused Stage-2 Split-KV Reduce + `sigmoid(q_gate)` + optional FWHT-32 + `Q8_1_BlockSum` (B=1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32(
    dev: &Device,
    split_out: &GpuBuffer,
    q_gate: &GpuBuffer,
    out_f32: Option<&GpuBuffer>,
    out_q8: Option<(&GpuBuffer, &GpuBuffer, Option<&GpuBuffer>)>,
    n_heads: usize,
    head_dim: usize,
    n_splits: usize,
    apply_fwht: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || n_heads == 0
        || head_dim == 0
        || !head_dim.is_multiple_of(32)
        || n_splits == 0
        || (out_f32.is_none() && out_q8.is_none())
        || split_out.len < n_heads * n_splits * (head_dim + 2)
        || q_gate.len < n_heads * head_dim
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    static FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(func) = resolve_lazy_fn(
        rt,
        &FN,
        "qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32",
    ) else {
        return false;
    };
    let func_addr = func as usize;
    let write_f32 = out_f32.is_some();
    let write_q8 = out_q8.is_some();
    let write_sums = out_q8.is_some_and(|(_, _, s)| s.is_some());
    let flags = (apply_fwht as c_int)
        | ((write_q8 as c_int) << 1)
        | ((write_sums as c_int) << 2)
        | ((write_f32 as c_int) << 3);
    let fallback_out = out_f32
        .or_else(|| out_q8.map(|(q, _, _)| q))
        .unwrap_or(q_gate);
    let f32_buf = out_f32.unwrap_or(fallback_out);
    let (qs_buf, sc_buf, sm_opt) = out_q8.unwrap_or((fallback_out, fallback_out, None));
    let sm_buf = sm_opt.unwrap_or(fallback_out);
    let inputs = [split_out.handle.clone(), q_gate.handle.clone()];
    let outputs = [
        f32_buf.handle.clone(),
        qs_buf.handle.clone(),
        sc_buf.handle.clone(),
        sm_buf.handle.clone(),
    ];
    let grid = ((n_heads * (head_dim / 32)) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_so = ins[0];
            let mut p_qg = ins[1];
            let mut p_of = outs[0];
            let mut p_oq = outs[1];
            let mut p_os = outs[2];
            let mut p_om = outs[3];
            let mut p_hd = head_dim as c_int;
            let mut p_ns = n_splits as c_int;
            let mut p_fl = flags;
            let mut params: [*mut c_void; 9] = [
                (&mut p_so as *mut HipDevicePtr).cast(),
                (&mut p_qg as *mut HipDevicePtr).cast(),
                (&mut p_of as *mut HipDevicePtr).cast(),
                (&mut p_oq as *mut HipDevicePtr).cast(),
                (&mut p_os as *mut HipDevicePtr).cast(),
                (&mut p_om as *mut HipDevicePtr).cast(),
                (&mut p_hd as *mut c_int).cast(),
                (&mut p_ns as *mut c_int).cast(),
                (&mut p_fl as *mut c_int).cast(),
            ];
            launch_resolved_on_stream(
                rt,
                func_addr as HipFunction,
                "qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32",
                stream,
                grid,
                (32, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Multi-wave-per-row HIPRTC Wave32 `F32` `B=1` GEMV (+ optional 1-row shared gate) for small-row routers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemv_f32_mw_b1_w32(
    dev: &Device,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    extra: Option<(&GpuBuffer, &GpuBuffer)>,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || cols == 0
        || !cols.is_multiple_of(16)
        || w.len < rows * cols
        || x.len < cols
        || out.len < rows
    {
        return false;
    }
    if let Some((ew, eo)) = extra
        && (ew.len < cols || eo.len < 1)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    static FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(func) = resolve_lazy_fn(rt, &FN, "gemv_f32_mw_b1_w32") else {
        return false;
    };
    let func_addr = func as usize;
    let has_extra = extra.is_some();
    let ew_buf = extra.map_or(w, |(ew, _)| ew);
    let eo_buf = extra.map_or(out, |(_, eo)| eo);
    let inputs = [w.handle.clone(), x.handle.clone(), ew_buf.handle.clone()];
    let outputs = [out.handle.clone(), eo_buf.handle.clone()];
    let grid = ((rows + usize::from(has_extra)) as u32, 1, 1);
    let cols4 = (cols / 4) as c_int;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_w = ins[0];
            let mut p_x = ins[1];
            let mut p_o = outs[0];
            let mut p_ew = ins[2];
            let mut p_eo = outs[1];
            let mut p_r = rows as c_int;
            let mut p_c4 = cols4;
            let mut p_he = has_extra as c_int;
            let mut params: [*mut c_void; 8] = [
                (&mut p_w as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_o as *mut HipDevicePtr).cast(),
                (&mut p_ew as *mut HipDevicePtr).cast(),
                (&mut p_eo as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c4 as *mut c_int).cast(),
                (&mut p_he as *mut c_int).cast(),
            ];
            launch_resolved_on_stream(
                rt,
                func_addr as HipFunction,
                "gemv_f32_mw_b1_w32",
                stream,
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_f32_mw_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Native HIPRTC Wave32 Block-32 FWHT + `Q8_1_BlockSum` quantize (graph-capture safe).
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_fwht32_q8_1_blocksum_w32(
    dev: &Device,
    x: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    n_elems: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || n_elems == 0
        || !n_elems.is_multiple_of(32)
        || x.len < n_elems
        || q8_qs.len < (n_elems / 4)
        || q8_scales.len < (n_elems / 32)
        || q8_sums.len < (n_elems / 32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    static FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(func) = resolve_lazy_fn(rt, &FN, "fwht32_q8_1_blocksum_w32") else {
        return false;
    };
    let func_addr = func as usize;
    let total_blocks = n_elems / 32;
    let inputs = [x.handle.clone()];
    let outputs = [
        q8_qs.handle.clone(),
        q8_scales.handle.clone(),
        q8_sums.handle.clone(),
    ];
    let grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_qs = outs[0];
            let mut p_sc = outs[1];
            let mut p_sm = outs[2];
            let mut p_nb = total_blocks as c_int;
            let mut params: [*mut c_void; 5] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_nb as *mut c_int).cast(),
            ];
            launch_resolved_on_stream(
                rt,
                func_addr as HipFunction,
                "fwht32_q8_1_blocksum_w32",
                stream,
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("fwht32_q8_1_blocksum_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Single-launch HIPRTC device position + `seq_len` updater (`pos_buf[0] = pos; seq_lens[0] = pos + 1`).
pub(crate) fn try_qsa_set_pos_b1_w32(
    dev: &Device,
    pos_buf: &GpuBuffer,
    seq_lens_buf: &GpuBuffer,
    pos: u32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev) || pos_buf.len < 1 || seq_lens_buf.len < 1 {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    static FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(func) = resolve_lazy_fn(rt, &FN, "qsa_set_pos_b1_w32") else {
        return false;
    };
    let func_addr = func as usize;
    let outputs = [pos_buf.handle.clone(), seq_lens_buf.handle.clone()];
    let ok = unsafe {
        enqueue_noscratch(dev, &[], &outputs, true, move |stream, _ins, outs| {
            let mut p_pos = outs[0];
            let mut p_sl = outs[1];
            let mut p_val = pos;
            let mut params: [*mut c_void; 3] = [
                (&mut p_pos as *mut HipDevicePtr).cast(),
                (&mut p_sl as *mut HipDevicePtr).cast(),
                (&mut p_val as *mut u32).cast(),
            ];
            launch_resolved_on_stream(
                rt,
                func_addr as HipFunction,
                "qsa_set_pos_b1_w32",
                stream,
                (1, 1, 1),
                (32, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("qsa_set_pos_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::backend::BackendPreference;
    use crate::kernels::{activation, attention, hyperconn, indexer, quant, rope, sampling};

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn dequant_q8_1(qs: &[u32], scales: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(scales.len() * 32);
        for (b, &d) in scales.iter().enumerate() {
            for w in 0..8 {
                let word = qs[b * 8 + w];
                for k in 0..4 {
                    let q = ((word >> (k * 8)) & 0xFF) as i8;
                    out.push((q as f32) * d);
                }
            }
        }
        out
    }

    fn ue5m3_f32(byte: u32) -> f32 {
        let b = byte & 0xFF;
        if b == 0 {
            0.0
        } else {
            f32::from_bits((((b >> 3) + 110) << 23) | ((b & 7) << 20))
        }
    }

    fn uprog24_q8_matvec_ref(
        wp: &crate::core::RepackedUProg24,
        x_qs: &[u32],
        x_scales: &[f32],
        rows: usize,
        cols: usize,
    ) -> Vec<f32> {
        let bpr = cols / 32;
        let x_dq = dequant_q8_1(x_qs, x_scales);
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let rq = r / 4;
            let ri = r % 4;
            let mut acc = 0.0f64;
            for b in 0..bpr {
                let sp = wp.scales[rq * bpr + b];
                let ws = ue5m3_f32(sp >> (ri * 8)) as f64;
                let hi0 = wp.plane_hi[(r * bpr + b) * 2];
                let hi1 = wp.plane_hi[(r * bpr + b) * 2 + 1];
                let lo0 = wp.plane_lo[(r * bpr + b) * 2];
                let lo1 = wp.plane_lo[(r * bpr + b) * 2 + 1];
                for k in 0..32 {
                    let (hw, lw, sh) = if k < 16 {
                        (hi0, lo0, k * 2)
                    } else {
                        (hi1, lo1, (k - 16) * 2)
                    };
                    let q = ((((hw >> sh) & 3) << 2) | ((lw >> sh) & 3)) as f64 - 7.5;
                    acc += (ws * q) * (x_dq[b * 32 + k] as f64);
                }
            }
            out[r] = acc as f32;
        }
        out
    }

    #[test]
    fn hiprtc_i2_uprog24_and_qsa_gpu_pos_match_reference() {
        let dev = match Device::init(BackendPreference::Hip) {
            Ok(d) => d,
            Err(e) => {
                if std::env::var_os("DUBU_REQUIRE_GPU_TESTS").is_some() {
                    panic!("HIP device required: {e}");
                }
                return;
            }
        };
        if !can_use_hiprtc(&dev) {
            if std::env::var_os("DUBU_REQUIRE_GPU_TESTS").is_some() {
                panic!("HIPRTC runtime unavailable on HIP device");
            }
            return;
        }

        // 1. gemv_uprog24_sdot4_w32 Row-Quad (including non-multiple-of-4 tail) vs CubeCL
        let (rows, cols) = (67usize, 256usize);
        let w_f32 = det_vec(rows * cols, 0x1101, 0.4);
        let x_f32 = det_vec(cols, 0x1102, 0.8);
        let wp = crate::core::quantize_uprog24(&w_f32, rows, cols).unwrap();
        let (whi, wlo, wsc) = (
            dev.create_u32(&wp.plane_hi),
            dev.create_u32(&wp.plane_lo),
            dev.create_u32(&wp.scales),
        );
        let x_g = dev.create_f32(&x_f32);
        let blks = cols / 32;
        let (xqs, xsc, xsm) = (
            dev.empty_u32(blks * 8),
            dev.empty_f32(blks),
            dev.empty_u32(blks),
        );
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &x_g, &xqs, &xsc, &xsm, cols);
        let out_hip = dev.empty_f32(rows);
        assert!(try_gemv_uprog24_sdot4(
            &dev, &whi, &wlo, &wsc, &xqs, &xsc, &xsm, &out_hip, rows, cols, 0, 0,
        ));
        let xqs_h = dev.read_u32(&xqs).unwrap();
        let xsc_h = dev.read_f32(&xsc).unwrap();
        let out_ref_h = uprog24_q8_matvec_ref(&wp, &xqs_h, &xsc_h, rows, cols);
        let md = out_ref_h
            .iter()
            .zip(dev.read_f32(&out_hip).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(md < 1e-4, "gemv_uprog24_sdot4_w32 Row-Quad diff {md}");

        // 2. gemv_uprog24_hc_up_collapse_b1_w32 (128 threads, 4 lanes/row) vs 2-step ref
        let (hc, h, hc_lr) = (4usize, 256usize, 256usize);
        let up_w = det_vec(hc * h * hc_lr, 0x1201, 0.35);
        let up_p = crate::core::quantize_uprog24(&up_w, hc * h, hc_lr).unwrap();
        let (uhi, ulo, usc) = (
            dev.create_u32(&up_p.plane_hi),
            dev.create_u32(&up_p.plane_lo),
            dev.create_u32(&up_p.scales),
        );
        let lo_f32 = det_vec(hc_lr, 0x1202, 0.7);
        let lo_g = dev.create_f32(&lo_f32);
        let lr_blks = hc_lr / 32;
        let (lqs, lsc, lsm) = (
            dev.empty_u32(lr_blks * 8),
            dev.empty_f32(lr_blks),
            dev.empty_u32(lr_blks),
        );
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &lo_g, &lqs, &lsc, &lsm, hc_lr);
        let xn_g = dev.create_f32(&det_vec(hc * h, 0x1203, 0.6));
        let gate_ref = dev.empty_f32(hc * h);
        assert!(try_gemv_uprog24_sdot4(
            &dev,
            &uhi,
            &ulo,
            &usc,
            &lqs,
            &lsc,
            &lsm,
            &gate_ref,
            hc * h,
            hc_lr,
            0,
            0,
        ));
        let (cur_ref, cur_hip) = (dev.empty_f32(h), dev.empty_f32(h));
        hyperconn::qwen4_hc_collapse_gated_q8_1(
            &dev,
            &xn_g,
            &gate_ref,
            Some(&cur_ref),
            None,
            None,
            1,
            hc,
            h,
            true,
        );
        let h_blks = h / 32;
        let (fqs_h, fsc_h, fsm_h) = (
            dev.empty_u32(h_blks * 8),
            dev.empty_f32(h_blks),
            dev.empty_u32(h_blks),
        );
        assert!(try_gemv_uprog24_hc_up_collapse_b1_w32(
            &dev,
            &uhi,
            &ulo,
            &usc,
            &lqs,
            &lsc,
            &lsm,
            &xn_g,
            Some(&cur_hip),
            None,
            Some((&fqs_h, &fsc_h, Some(&fsm_h))),
            hc,
            h,
            hc_lr,
        ));
        let hc_md = dev
            .read_f32(&cur_ref)
            .unwrap()
            .iter()
            .zip(dev.read_f32(&cur_hip).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(hc_md < 1e-4, "gemv_uprog24_hc_up_collapse diff {hc_md}");

        // 3. moe_stage1_uprog24_sdot4_w32 + moe_stage2_uprog24_sdot4_w32 (4-expert/wave) vs per-expert gemv ref
        let (m_h, m_dff, n_exp, k_used) = (256usize, 512usize, 6usize, 4usize);
        let mut g_hi_all = Vec::new();
        let mut g_lo_all = Vec::new();
        let mut g_sc_all = Vec::new();
        let mut u_hi_all = Vec::new();
        let mut u_lo_all = Vec::new();
        let mut u_sc_all = Vec::new();
        let mut d_hi_all = Vec::new();
        let mut d_lo_all = Vec::new();
        let mut d_sc_all = Vec::new();
        let mut g_exps = Vec::new();
        let mut u_exps = Vec::new();
        let mut d_exps = Vec::new();
        for e in 0..n_exp {
            let gp = crate::core::quantize_uprog24(
                &det_vec(m_dff * m_h, 0x2000 + e as u64 * 3, 0.3),
                m_dff,
                m_h,
            )
            .unwrap();
            let up = crate::core::quantize_uprog24(
                &det_vec(m_dff * m_h, 0x2001 + e as u64 * 3, 0.3),
                m_dff,
                m_h,
            )
            .unwrap();
            let dp = crate::core::quantize_uprog24(
                &det_vec(m_h * m_dff, 0x2002 + e as u64 * 3, 0.3),
                m_h,
                m_dff,
            )
            .unwrap();
            g_hi_all.extend_from_slice(&gp.plane_hi);
            g_lo_all.extend_from_slice(&gp.plane_lo);
            g_sc_all.extend_from_slice(&gp.scales);
            u_hi_all.extend_from_slice(&up.plane_hi);
            u_lo_all.extend_from_slice(&up.plane_lo);
            u_sc_all.extend_from_slice(&up.scales);
            d_hi_all.extend_from_slice(&dp.plane_hi);
            d_lo_all.extend_from_slice(&dp.plane_lo);
            d_sc_all.extend_from_slice(&dp.scales);
            g_exps.push(gp);
            u_exps.push(up);
            d_exps.push(dp);
        }
        let gu_bp_v2_stride = (m_dff * (m_h / 32)) as usize;
        let gu_sc_stride = ((m_dff / 4) * (m_h / 32)) as usize;
        let dn_bp_v2_stride = (m_h * (m_dff / 32)) as usize;
        let dn_sc_stride = ((m_h / 4) * (m_dff / 32)) as usize;

        let (gh_g, gl_g, gs_g) = (
            dev.create_u32(&g_hi_all),
            dev.create_u32(&g_lo_all),
            dev.create_u32(&g_sc_all),
        );
        let (uh_g, ul_g, us_g) = (
            dev.create_u32(&u_hi_all),
            dev.create_u32(&u_lo_all),
            dev.create_u32(&u_sc_all),
        );
        let (dh_g, dl_g, ds_g) = (
            dev.create_u32(&d_hi_all),
            dev.create_u32(&d_lo_all),
            dev.create_u32(&d_sc_all),
        );
        let top_idx_h = [4u32, 1, 5, 2];
        let top_w_h = [0.4f32, 0.25, 0.2, 0.15];
        let top_idx_g = dev.create_u32(&top_idx_h);
        let top_w_g = dev.create_f32(&top_w_h);
        let sh_out_h = det_vec(m_h, 0x2100, 0.5);
        let sh_gate_h = [0.35f32];
        let sh_out_g = dev.create_f32(&sh_out_h);
        let sh_gate_g = dev.create_f32(&sh_gate_h);
        let act_blks = k_used * (m_dff / 32);
        let (aqs, asc, asm) = (
            dev.empty_u32(act_blks * 8),
            dev.empty_f32(act_blks),
            dev.empty_u32(act_blks),
        );
        let moe_out_hip = dev.empty_f32(m_h);
        assert!(crate::kernels::hiprtc::try_moe_stage1_uprog24_sdot4(
            &dev,
            &gh_g,
            &gl_g,
            &gs_g,
            &uh_g,
            &ul_g,
            &us_g,
            &xqs,
            &xsc,
            &xsm,
            &top_idx_g,
            &aqs,
            &asc,
            &asm,
            1,
            m_h,
            m_dff,
            k_used,
            gu_bp_v2_stride,
            gu_sc_stride,
            0.0,
            0.0,
            0,
        ));
        assert!(crate::kernels::hiprtc::try_moe_stage2_uprog24_sdot4(
            &dev,
            &dh_g,
            &dl_g,
            &ds_g,
            &aqs,
            &asc,
            &asm,
            &top_idx_g,
            &top_w_g,
            &sh_out_g,
            &sh_gate_g,
            &moe_out_hip,
            1,
            m_h,
            m_dff,
            k_used,
            dn_bp_v2_stride,
            dn_sc_stride,
            true,
            true,
        ));
        let sg = 1.0f32 / (1.0 + (-sh_gate_h[0]).exp());
        let mut moe_ref: Vec<f32> = sh_out_h.iter().map(|&v| v * sg).collect();
        for slot in 0..k_used {
            let e = top_idx_h[slot] as usize;
            let gv = uprog24_q8_matvec_ref(&g_exps[e], &xqs_h, &xsc_h, m_dff, m_h);
            let uv = uprog24_q8_matvec_ref(&u_exps[e], &xqs_h, &xsc_h, m_dff, m_h);
            let swiglu: Vec<f32> = gv
                .iter()
                .zip(&uv)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let sw_g = dev.create_f32(&swiglu);
            let db = m_dff / 32;
            let (eqs, esc, esm) = (dev.empty_u32(db * 8), dev.empty_f32(db), dev.empty_u32(db));
            quant::fwht_rows_block32_q8_1_blocksum(&dev, &sw_g, &eqs, &esc, &esm, m_dff);
            let eqs_h = dev.read_u32(&eqs).unwrap();
            let esc_h = dev.read_f32(&esc).unwrap();
            let e_out = uprog24_q8_matvec_ref(&d_exps[e], &eqs_h, &esc_h, m_h, m_dff);
            for (dst, v) in moe_ref.iter_mut().zip(e_out) {
                *dst += top_w_h[slot] * v;
            }
        }
        let moe_md = moe_ref
            .iter()
            .zip(dev.read_f32(&moe_out_hip).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(moe_md < 2e-3, "moe_stage1+stage2 uprog24 diff {moe_md}");

        // 4. qsa_indexer_k_store_and_pool_b1_w32 vs CubeCL qsa_pool_norm_rope_keys
        let (idx_dim, ratio, rot_dim) = (128usize, 32usize, 128usize);
        let theta = 10000.0f32;
        let eps = 1e-6f32;
        let all_k = det_vec(ratio * idx_dim, 0x3001, 0.7);
        let norm_w = dev.create_f32(
            &det_vec(idx_dim, 0x3002, 0.2)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>(),
        );
        let ik_raw_ref = dev.create_f32(&all_k);
        let ik_pool_ref = dev.empty_f32(idx_dim);
        indexer::qsa_pool_norm_rope_keys(
            &dev,
            &ik_raw_ref,
            Some(&norm_w),
            &ik_pool_ref,
            0,
            1,
            ratio,
            idx_dim,
            rot_dim,
            theta,
            eps,
            true,
        );
        let ik_raw_hip = dev.empty_f32(ratio * idx_dim);
        let ik_pool_hip = dev.empty_f32(idx_dim);
        let pos_buf = dev.empty_u32(1);
        for p in 0..ratio {
            sampling::write_u32_at(&dev, &pos_buf, 0, p as u32);
            let k_step = dev.create_f32(&all_k[p * idx_dim..(p + 1) * idx_dim]);
            assert!(try_qsa_indexer_k_store_and_pool_b1_w32(
                &dev,
                &k_step,
                Some(&norm_w),
                &pos_buf,
                &ik_raw_hip,
                &ik_pool_hip,
                idx_dim,
                ratio,
                rot_dim,
                theta,
                eps,
                true,
            ));
        }
        let idx_md = dev
            .read_f32(&ik_pool_ref)
            .unwrap()
            .iter()
            .zip(dev.read_f32(&ik_pool_hip).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(idx_md < 1e-5, "qsa_indexer_k_store_and_pool diff {idx_md}");

        // 5. qsa_flash_attn_q8_splitk_gpu_pos_b1_w32 + fused reduce_sigmoid_fwht_q8_1 vs CubeCL
        let (nh, nkv, hd, kv_len, blk_sz, n_splits) =
            (16usize, 2usize, 256usize, 97usize, 16usize, 20usize);
        let n_blks = kv_len.div_ceil(blk_sz);
        let bt: Vec<u32> = (0..n_blks as u32).rev().collect();
        let bt_g = dev.create_u32(&bt);
        let q_g = dev.create_f32(&det_vec(nh * hd, 0x4001, 0.5));
        let q_gate_g = dev.create_f32(&det_vec(nh * hd, 0x4002, 0.8));
        let scale = 1.0f32 / (hd as f32).sqrt();
        for kv_q8 in [true, false] {
            let row_stride_u32 = if kv_q8 { (hd / 32) * 9 } else { hd / 2 };
            let cache_u32 = n_blks * blk_sz * nkv * row_stride_u32;
            let k_cache = dev.empty_u32(cache_u32);
            let v_cache = dev.empty_u32(cache_u32);
            let k_all = dev.create_f32(&det_vec(kv_len * nkv * hd, 0x4100 + kv_q8 as u64, 0.5));
            let v_all = dev.create_f32(&det_vec(kv_len * nkv * hd, 0x4200 + kv_q8 as u64, 0.5));
            let qg_dummy = dev.empty_f32(kv_len * 2 * nh * hd);
            let qo_dummy = dev.empty_f32(kv_len * nh * hd);
            let g_dummy = dev.empty_f32(kv_len * nh * hd);
            rope::fused_qwen4_qsa_qkv_norm_rope_kv_write(
                &dev,
                &qg_dummy,
                &k_all,
                &v_all,
                &qo_dummy,
                &g_dummy,
                None,
                None,
                &bt_g,
                &k_cache,
                &v_cache,
                0,
                kv_len,
                nh,
                nkv,
                hd,
                hd,
                blk_sz,
                row_stride_u32,
                theta,
                eps,
                true,
                kv_q8,
            );

            let split_out = dev.empty_f32(64 * nh * (hd + 2));
            let attn_ref = dev.empty_f32(nh * hd);
            attention::flash_attention_ex_with_split(
                &dev,
                &q_g,
                &bt_g,
                &k_cache,
                &v_cache,
                &attn_ref,
                Some(&split_out),
                kv_len - 1,
                1,
                nh,
                nkv,
                hd,
                blk_sz,
                row_stride_u32,
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
            let sig_ref = dev.empty_f32(nh * hd);
            activation::sigmoid_mul(&dev, &attn_ref, &q_gate_g, &sig_ref, nh * hd);
            let qblks = (nh * hd) / 32;
            let (fqs_r, fsc_r, fsm_r) = (
                dev.empty_u32(qblks * 8),
                dev.empty_f32(qblks),
                dev.empty_u32(qblks),
            );
            quant::fwht_rows_block32_q8_1_blocksum(&dev, &sig_ref, &fqs_r, &fsc_r, &fsm_r, nh * hd);

            let seq_len_buf = dev.empty_u32(1);
            sampling::write_u32_at(&dev, &seq_len_buf, 0, kv_len as u32);
            assert!(try_qsa_flash_attn_q8_splitk_gpu_pos_b1_w32(
                &dev,
                &q_g,
                &bt_g,
                &seq_len_buf,
                &k_cache,
                &v_cache,
                &split_out,
                nh,
                nkv,
                hd,
                blk_sz,
                row_stride_u32,
                n_splits,
                kv_q8,
                scale,
            ));
            let sig_hip = dev.empty_f32(nh * hd);
            let (fqs_h, fsc_h, fsm_h) = (
                dev.empty_u32(qblks * 8),
                dev.empty_f32(qblks),
                dev.empty_u32(qblks),
            );
            assert!(try_qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32(
                &dev,
                &split_out,
                &q_gate_g,
                Some(&sig_hip),
                Some((&fqs_h, &fsc_h, Some(&fsm_h))),
                nh,
                hd,
                n_splits,
                true,
            ));
            let sig_md = dev
                .read_f32(&sig_ref)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&sig_hip).unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sig_md < 1e-4,
                "qsa_flash_attn_splitk kv_q8={kv_q8} f32 diff {sig_md}"
            );
            let dq_r = dequant_q8_1(
                &dev.read_u32(&fqs_r).unwrap(),
                &dev.read_f32(&fsc_r).unwrap(),
            );
            let dq_h = dequant_q8_1(
                &dev.read_u32(&fqs_h).unwrap(),
                &dev.read_f32(&fsc_h).unwrap(),
            );
            let dq_md = dq_r
                .iter()
                .zip(&dq_h)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                dq_md < 5e-3,
                "qsa_flash_attn_splitk kv_q8={kv_q8} fwht_q8_1 diff {dq_md}"
            );
        }

        // 6. UProg45 Pass 2 high-occupancy paths: mw (rows=260, cols=2048), half-wave (rows=256, cols=512), gate_up_swiglu_mw (rows=256, cols=2048)
        let uprog45_ref = |wp: &crate::core::RepackedUProg45,
                           xqs: &[u32],
                           xsc: &[f32],
                           r: usize,
                           c: usize|
         -> Vec<f32> {
            let bpr = c / 32;
            let x_dq = dequant_q8_1(xqs, xsc);
            let mut out = vec![0.0f32; r];
            for row in 0..r {
                let rq = row / 4;
                let ri = row % 4;
                let mut acc = 0.0f64;
                for b in 0..bpr {
                    let base = rq * bpr + b;
                    let sp = wp.scales[base];
                    let ws = ue5m3_f32(sp >> (ri * 8)) as f64;
                    let v1 = wp.plane_b1[base * 4 + ri];
                    for chunk in 0..4 {
                        let v4 = wp.plane_b4[(base * 4 + chunk) * 4 + ri];
                        for k in 0..8 {
                            let q4 = (v4 >> (k * 4)) & 0xF;
                            let q1 = (v1 >> (chunk * 8 + k)) & 1;
                            let q = ((q4 << 1) | q1) as f64 - 15.5;
                            acc += (ws * q) * (x_dq[b * 32 + chunk * 8 + k] as f64);
                        }
                    }
                }
                out[row] = acc as f32;
            }
            out
        };

        let (u45_r, u45_c) = (260usize, 2048usize);
        let u45_w = det_vec(u45_r * u45_c, 0x5001, 0.35);
        let u45_p = crate::core::quantize_uprog45(&u45_w, u45_r, u45_c).unwrap();
        let (u45_b4, u45_b1, u45_sc) = (
            dev.create_u32(&u45_p.plane_b4),
            dev.create_u32(&u45_p.plane_b1),
            dev.create_u32(&u45_p.scales),
        );
        let x2k_g = dev.create_f32(&det_vec(u45_c, 0x5002, 0.7));
        let b2k = u45_c / 32;
        let (x2qs, x2sc, x2sm) = (
            dev.empty_u32(b2k * 8),
            dev.empty_f32(b2k),
            dev.empty_u32(b2k),
        );
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &x2k_g, &x2qs, &x2sc, &x2sm, u45_c);
        let x2qs_h = dev.read_u32(&x2qs).unwrap();
        let x2sc_h = dev.read_f32(&x2sc).unwrap();
        let out_mw = dev.empty_f32(u45_r);
        assert!(try_gemv_uprog45_sdot4(
            &dev, &u45_b4, &u45_b1, &u45_sc, &x2qs, &x2sc, &x2sm, &out_mw, u45_r, u45_c, false,
        ));
        let out_mw_ref = uprog45_ref(&u45_p, &x2qs_h, &x2sc_h, u45_r, u45_c);
        let mw_md = out_mw_ref
            .iter()
            .zip(dev.read_f32(&out_mw).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(mw_md < 1e-3, "gemv_uprog45_mw_sdot4_w32 diff {mw_md}");

        // Half-wave bpr=16 path (cols=512, rows=256)
        let (hw_r, hw_c) = (256usize, 512usize);
        let hw_w = det_vec(hw_r * hw_c, 0x5101, 0.35);
        let hw_p = crate::core::quantize_uprog45(&hw_w, hw_r, hw_c).unwrap();
        let (hw_b4, hw_b1, hw_sc) = (
            dev.create_u32(&hw_p.plane_b4),
            dev.create_u32(&hw_p.plane_b1),
            dev.create_u32(&hw_p.scales),
        );
        let x512_g = dev.create_f32(&det_vec(hw_c, 0x5102, 0.7));
        let b512 = hw_c / 32;
        let (x5qs, x5sc, x5sm) = (
            dev.empty_u32(b512 * 8),
            dev.empty_f32(b512),
            dev.empty_u32(b512),
        );
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &x512_g, &x5qs, &x5sc, &x5sm, hw_c);
        let x5qs_h = dev.read_u32(&x5qs).unwrap();
        let x5sc_h = dev.read_f32(&x5sc).unwrap();
        let out_hw = dev.empty_f32(hw_r);
        assert!(try_gemv_uprog45_sdot4(
            &dev, &hw_b4, &hw_b1, &hw_sc, &x5qs, &x5sc, &x5sm, &out_hw, hw_r, hw_c, false,
        ));
        let out_hw_ref = uprog45_ref(&hw_p, &x5qs_h, &x5sc_h, hw_r, hw_c);
        let hw_md = out_hw_ref
            .iter()
            .zip(dev.read_f32(&out_hw).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(hw_md < 1e-3, "gemv_uprog45_sdot4_w32 bpr=16 diff {hw_md}");

        // Multi-wave gate_up_swiglu_mw (rows=256, cols=2048)
        let (gu_r, gu_c) = (256usize, 2048usize);
        let gp45 =
            crate::core::quantize_uprog45(&det_vec(gu_r * gu_c, 0x5201, 0.3), gu_r, gu_c).unwrap();
        let up45 =
            crate::core::quantize_uprog45(&det_vec(gu_r * gu_c, 0x5202, 0.3), gu_r, gu_c).unwrap();
        let (gb4, gb1, gsc) = (
            dev.create_u32(&gp45.plane_b4),
            dev.create_u32(&gp45.plane_b1),
            dev.create_u32(&gp45.scales),
        );
        let (ub4, ub1, usc) = (
            dev.create_u32(&up45.plane_b4),
            dev.create_u32(&up45.plane_b1),
            dev.create_u32(&up45.scales),
        );
        let gu_hip = dev.empty_f32(gu_r);
        assert!(try_gemv_uprog45_gate_up_swiglu_sdot4(
            &dev, &gb4, &gb1, &gsc, &ub4, &ub1, &usc, &x2qs, &x2sc, &x2sm, &gu_hip, gu_r, gu_c,
        ));
        let g_v = uprog45_ref(&gp45, &x2qs_h, &x2sc_h, gu_r, gu_c);
        let u_v = uprog45_ref(&up45, &x2qs_h, &x2sc_h, gu_r, gu_c);
        let gu_ref: Vec<f32> = g_v
            .iter()
            .zip(&u_v)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let gu_md = gu_ref
            .iter()
            .zip(dev.read_f32(&gu_hip).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            gu_md < 2e-3,
            "gemv_uprog45_gate_up_swiglu_mw_sdot4_w32 diff {gu_md}"
        );

        // 7. Multi-wave UProg45 wide-K (block=128, rows=260, cols=8192)
        let (wk_r, wk_c) = (260usize, 8192usize);
        let wk_p =
            crate::core::quantize_uprog45(&det_vec(wk_r * wk_c, 0x5301, 0.25), wk_r, wk_c).unwrap();
        let (wk_b4, wk_b1, wk_sc) = (
            dev.create_u32(&wk_p.plane_b4),
            dev.create_u32(&wk_p.plane_b1),
            dev.create_u32(&wk_p.scales),
        );
        let x8k_g = dev.create_f32(&det_vec(wk_c, 0x5302, 0.6));
        let b8k = wk_c / 32;
        let (x8qs, x8sc, x8sm) = (
            dev.empty_u32(b8k * 8),
            dev.empty_f32(b8k),
            dev.empty_u32(b8k),
        );
        assert!(try_fwht32_q8_1_blocksum_w32(
            &dev, &x8k_g, &x8qs, &x8sc, &x8sm, wk_c
        ));
        let (x8qs_ref, x8sc_ref, x8sm_ref) = (
            dev.empty_u32(b8k * 8),
            dev.empty_f32(b8k),
            dev.empty_u32(b8k),
        );
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &x8k_g, &x8qs_ref, &x8sc_ref, &x8sm_ref, wk_c);
        assert_eq!(
            dev.read_u32(&x8qs).unwrap(),
            dev.read_u32(&x8qs_ref).unwrap()
        );
        assert_eq!(
            dev.read_u32(&x8sm).unwrap(),
            dev.read_u32(&x8sm_ref).unwrap()
        );
        let x8qs_h = dev.read_u32(&x8qs).unwrap();
        let x8sc_h = dev.read_f32(&x8sc).unwrap();
        let out_wk = dev.empty_f32(wk_r);
        assert!(try_gemv_uprog45_sdot4(
            &dev, &wk_b4, &wk_b1, &wk_sc, &x8qs, &x8sc, &x8sm, &out_wk, wk_r, wk_c, false,
        ));
        let out_wk_ref = uprog45_ref(&wk_p, &x8qs_h, &x8sc_h, wk_r, wk_c);
        let wk_md = out_wk_ref
            .iter()
            .zip(dev.read_f32(&out_wk).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(wk_md < 2e-3, "gemv_uprog45_mw_sdot4_w32 8192 diff {wk_md}");

        // 8. Multi-wave F32 router GEMV (+ extra shared gate) & qsa_set_pos_b1_w32
        let (fr, fc) = (256usize, 2048usize);
        let fw = det_vec(fr * fc, 0x5401, 0.35);
        let fx = det_vec(fc, 0x5402, 0.65);
        let few = det_vec(fc, 0x5403, 0.35);
        let (fw_g, fx_g, few_g) = (
            dev.create_f32(&fw),
            dev.create_f32(&fx),
            dev.create_f32(&few),
        );
        let (fo_g, feo_g) = (dev.empty_f32(fr), dev.empty_f32(1));
        assert!(try_gemv_f32_mw_b1_w32(
            &dev,
            &fw_g,
            &fx_g,
            &fo_g,
            Some((&few_g, &feo_g)),
            fr,
            fc,
        ));
        let fo_h = dev.read_f32(&fo_g).unwrap();
        let feo_h = dev.read_f32(&feo_g).unwrap();
        let mut f_md = 0.0f32;
        for r in 0..fr {
            let expected: f64 = (0..fc)
                .map(|c| (fw[r * fc + c] as f64) * (fx[c] as f64))
                .sum();
            f_md = f_md.max((fo_h[r] - expected as f32).abs());
        }
        let ex_ref: f64 = (0..fc).map(|c| (few[c] as f64) * (fx[c] as f64)).sum();
        let ex_md = (feo_h[0] - ex_ref as f32).abs();
        assert!(
            f_md < 1e-3 && ex_md < 1e-3,
            "gemv_f32_mw_b1_w32 diff {f_md} extra {ex_md}"
        );

        let (pbuf, slbuf) = (dev.empty_u32(1), dev.empty_u32(1));
        assert!(try_qsa_set_pos_b1_w32(&dev, &pbuf, &slbuf, 777));
        assert_eq!(dev.read_u32(&pbuf).unwrap()[0], 777);
        assert_eq!(dev.read_u32(&slbuf).unwrap()[0], 778);

        // 9. Multi-wave uint4 UProg24 (rows=260, cols=8192 -> gemv_uprog24_mw_sdot4_w32)
        let (u24_r, u24_c) = (260usize, 8192usize);
        let u24_p =
            crate::core::quantize_uprog24(&det_vec(u24_r * u24_c, 0x5501, 0.25), u24_r, u24_c)
                .unwrap();
        let (u24_hi, u24_lo, u24_sc) = (
            dev.create_u32(&u24_p.plane_hi),
            dev.create_u32(&u24_p.plane_lo),
            dev.create_u32(&u24_p.scales),
        );
        let out_u24_mw = dev.empty_f32(u24_r);
        assert!(try_gemv_uprog24_sdot4(
            &dev,
            &u24_hi,
            &u24_lo,
            &u24_sc,
            &x8qs,
            &x8sc,
            &x8sm,
            &out_u24_mw,
            u24_r,
            u24_c,
            0,
            0,
        ));
        let out_u24_mw_ref = uprog24_q8_matvec_ref(&u24_p, &x8qs_h, &x8sc_h, u24_r, u24_c);
        let u24_mw_md = out_u24_mw_ref
            .iter()
            .zip(dev.read_f32(&out_u24_mw).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            u24_mw_md < 2e-3,
            "gemv_uprog24_mw_sdot4_w32 8192 diff {u24_mw_md}"
        );
    }
}
