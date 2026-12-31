use super::*;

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
