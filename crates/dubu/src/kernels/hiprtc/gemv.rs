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

/// HIPRTC Wave32 dense `B=1` Row-Pair single-pass combined-`sudot4` GEMV for `UProg24`.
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
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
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
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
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
            rt.launch_on_stream(
                stream,
                "gemv_uprog45_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uprog45_sdot4_w32 failed"))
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
