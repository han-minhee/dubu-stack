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
