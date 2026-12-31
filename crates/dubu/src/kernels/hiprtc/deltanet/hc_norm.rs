use super::*;

/// Fused Wave32 HIPRTC `B=1` Qwen4 HC inject (optional) + per-stream grouped RMSNorm + optional FWHT-32 + Q8_1.
/// Graph-capture safe via `enqueue_noscratch(..., allow_capture=true)`.
#[allow(clippy::too_many_arguments)]
pub fn try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
    dev: &Device,
    streams: &GpuBuffer,
    block_out: Option<&GpuBuffer>,
    inject_logits: Option<&GpuBuffer>,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    x_q8_sums: Option<&GpuBuffer>,
    hc: usize,
    h: usize,
    eps: f32,
    apply_fwht: bool,
) -> bool {
    let write_q8 = x_q8_qs.is_some() && x_q8_scales.is_some();
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || hc == 0
        || h == 0
        || (write_q8 && !h.is_multiple_of(32))
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("qwen4_hc_inject_grouped_rms_norm_b1_w32") {
        return false;
    }
    let do_inject = block_out.is_some() && inject_logits.is_some();
    let write_f32 = xn_out.is_some();
    let write_sums = write_q8 && x_q8_sums.is_some();
    let flags = (do_inject as c_int)
        | ((write_f32 as c_int) << 1)
        | ((write_q8 as c_int) << 2)
        | (((write_q8 && apply_fwht) as c_int) << 3)
        | ((write_sums as c_int) << 4);
    let bo_buf = block_out.unwrap_or(weight);
    let inj_buf = inject_logits.unwrap_or(weight);
    let xn_buf = xn_out.unwrap_or(streams);
    let qs_buf = x_q8_qs.unwrap_or(streams);
    let sc_buf = x_q8_scales.unwrap_or(streams);
    let sm_buf = x_q8_sums.unwrap_or(streams);
    let inputs = [
        bo_buf.handle.clone(),
        inj_buf.handle.clone(),
        weight.handle.clone(),
    ];
    let outputs = [
        streams.handle.clone(),
        xn_buf.handle.clone(),
        qs_buf.handle.clone(),
        sc_buf.handle.clone(),
        sm_buf.handle.clone(),
    ];
    let grid = (hc as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_bo = ins[0];
            let mut p_inj = ins[1];
            let mut p_w = ins[2];
            let mut p_st = outs[0];
            let mut p_xn = outs[1];
            let mut p_qs = outs[2];
            let mut p_sc = outs[3];
            let mut p_sm = outs[4];
            let mut p_h = h as c_int;
            let mut p_eps = eps;
            let mut p_fl = flags;
            let mut params: [*mut c_void; 11] = [
                (&mut p_st as *mut HipDevicePtr).cast(),
                (&mut p_bo as *mut HipDevicePtr).cast(),
                (&mut p_inj as *mut HipDevicePtr).cast(),
                (&mut p_w as *mut HipDevicePtr).cast(),
                (&mut p_xn as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_eps as *mut f32).cast(),
                (&mut p_fl as *mut c_int).cast(),
            ];
            let hc_block = if h <= 2048 && h.is_multiple_of(32) {
                (512u32, 1u32, 1u32)
            } else {
                (256u32, 1u32, 1u32)
            };
            rt.launch_on_stream(
                stream,
                "qwen4_hc_inject_grouped_rms_norm_b1_w32",
                grid,
                hc_block,
                &mut params,
            )
            .map_err(|()| hiprtc_err("qwen4_hc_inject_grouped_rms_norm_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused Wave32 HIPRTC `B=1` Qwen4 PLE two-buffer residual accumulate + grouped RMSNorm + optional FWHT-32 + Q8_1.
#[allow(clippy::too_many_arguments)]
pub fn try_qwen4_hc_add2_grouped_rms_norm_b1_w32(
    dev: &Device,
    streams: &GpuBuffer,
    add_a: &GpuBuffer,
    add_b: &GpuBuffer,
    weight: &GpuBuffer,
    xn_out: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    x_q8_sums: Option<&GpuBuffer>,
    hc: usize,
    h: usize,
    eps: f32,
    apply_fwht: bool,
) -> bool {
    let write_q8 = x_q8_qs.is_some() && x_q8_scales.is_some();
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || hc == 0
        || h == 0
        || (write_q8 && !h.is_multiple_of(32))
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("qwen4_hc_add2_grouped_rms_norm_b1_w32") {
        return false;
    }
    let write_f32 = xn_out.is_some();
    let write_sums = write_q8 && x_q8_sums.is_some();
    let flags = ((write_f32 as c_int) << 1)
        | ((write_q8 as c_int) << 2)
        | (((write_q8 && apply_fwht) as c_int) << 3)
        | ((write_sums as c_int) << 4);
    let xn_buf = xn_out.unwrap_or(streams);
    let qs_buf = x_q8_qs.unwrap_or(streams);
    let sc_buf = x_q8_scales.unwrap_or(streams);
    let sm_buf = x_q8_sums.unwrap_or(streams);
    let inputs = [
        add_a.handle.clone(),
        add_b.handle.clone(),
        weight.handle.clone(),
    ];
    let outputs = [
        streams.handle.clone(),
        xn_buf.handle.clone(),
        qs_buf.handle.clone(),
        sc_buf.handle.clone(),
        sm_buf.handle.clone(),
    ];
    let grid = (hc as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_a = ins[0];
            let mut p_b = ins[1];
            let mut p_w = ins[2];
            let mut p_st = outs[0];
            let mut p_xn = outs[1];
            let mut p_qs = outs[2];
            let mut p_sc = outs[3];
            let mut p_sm = outs[4];
            let mut p_h = h as c_int;
            let mut p_eps = eps;
            let mut p_fl = flags;
            let mut params: [*mut c_void; 11] = [
                (&mut p_st as *mut HipDevicePtr).cast(),
                (&mut p_a as *mut HipDevicePtr).cast(),
                (&mut p_b as *mut HipDevicePtr).cast(),
                (&mut p_w as *mut HipDevicePtr).cast(),
                (&mut p_xn as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_eps as *mut f32).cast(),
                (&mut p_fl as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "qwen4_hc_add2_grouped_rms_norm_b1_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("qwen4_hc_add2_grouped_rms_norm_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Zero-LDS, zero-barrier Wave32 HIPRTC `B=1` HC scale `(1/hc)` + split + SiLU + optional FWHT-32 + Q8_1.
#[allow(clippy::too_many_arguments)]
pub fn try_qwen4_hc_silu_scale_q8_1_b1_w32(
    dev: &Device,
    lo_inject: &GpuBuffer,
    lo_out: Option<&GpuBuffer>,
    inj_out: &GpuBuffer,
    lo_q8_qs: Option<&GpuBuffer>,
    lo_q8_scales: Option<&GpuBuffer>,
    lo_q8_sums: Option<&GpuBuffer>,
    hc_lr: usize,
    inj_dim: usize,
    hc: usize,
    apply_fwht: bool,
) -> bool {
    let write_q8 = lo_q8_qs.is_some() && lo_q8_scales.is_some();
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || hc == 0
        || hc_lr == 0
        || inj_dim > 256
        || (write_q8 && !hc_lr.is_multiple_of(32))
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("qwen4_hc_silu_scale_q8_1_b1_w32") {
        return false;
    }
    let write_f32 = lo_out.is_some();
    let write_sums = write_q8 && lo_q8_sums.is_some();
    let flags = (write_f32 as c_int)
        | ((write_q8 as c_int) << 1)
        | (((write_q8 && apply_fwht) as c_int) << 2)
        | ((write_sums as c_int) << 3);
    let lo_buf = lo_out.unwrap_or(inj_out);
    let qs_buf = lo_q8_qs.unwrap_or(inj_out);
    let sc_buf = lo_q8_scales.unwrap_or(inj_out);
    let sm_buf = lo_q8_sums.unwrap_or(inj_out);
    let inputs = [lo_inject.handle.clone()];
    let outputs = [
        lo_buf.handle.clone(),
        inj_out.handle.clone(),
        qs_buf.handle.clone(),
        sc_buf.handle.clone(),
        sm_buf.handle.clone(),
    ];
    let inv_hc = 1.0f32 / (hc as f32);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_in = ins[0];
            let mut p_lo = outs[0];
            let mut p_inj = outs[1];
            let mut p_qs = outs[2];
            let mut p_sc = outs[3];
            let mut p_sm = outs[4];
            let mut p_lr = hc_lr as c_int;
            let mut p_id = inj_dim as c_int;
            let mut p_ihc = inv_hc;
            let mut p_fl = flags;
            let mut params: [*mut c_void; 10] = [
                (&mut p_in as *mut HipDevicePtr).cast(),
                (&mut p_lo as *mut HipDevicePtr).cast(),
                (&mut p_inj as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_lr as *mut c_int).cast(),
                (&mut p_id as *mut c_int).cast(),
                (&mut p_ihc as *mut f32).cast(),
                (&mut p_fl as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "qwen4_hc_silu_scale_q8_1_b1_w32",
                (1, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("qwen4_hc_silu_scale_q8_1_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused Wave32 HIPRTC `B=1` Qwen4 PLE key/query RMSNorm + signed-sqrt dot gate * value + conv RMSNorm.
#[allow(clippy::too_many_arguments)]
pub fn try_qwen4_ple_gated_norm_conv_in_b1_w32(
    dev: &Device,
    ple_k: &GpuBuffer,
    streams: &GpuBuffer,
    ple_v: &GpuBuffer,
    norm_key: &GpuBuffer,
    norm_query: &GpuBuffer,
    norm_conv: &GpuBuffer,
    hc_gate_out: &GpuBuffer,
    ple_conv_out: &GpuBuffer,
    hc: usize,
    h: usize,
    eps: f32,
) -> bool {
    if !qwen4_deltanet_b1_hiprtc_enabled() || !can_use_hiprtc_in_graph(dev) || hc == 0 || h == 0 {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("qwen4_ple_gated_norm_conv_in_b1_w32") {
        return false;
    }
    let inputs = [
        ple_k.handle.clone(),
        streams.handle.clone(),
        ple_v.handle.clone(),
        norm_key.handle.clone(),
        norm_query.handle.clone(),
        norm_conv.handle.clone(),
    ];
    let outputs = [hc_gate_out.handle.clone(), ple_conv_out.handle.clone()];
    let grid = (hc as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_pk = ins[0];
            let mut p_st = ins[1];
            let mut p_pv = ins[2];
            let mut p_nk = ins[3];
            let mut p_nq = ins[4];
            let mut p_nc = ins[5];
            let mut p_hg = outs[0];
            let mut p_pc = outs[1];
            let mut p_h = h as c_int;
            let mut p_eps = eps;
            let mut params: [*mut c_void; 10] = [
                (&mut p_pk as *mut HipDevicePtr).cast(),
                (&mut p_st as *mut HipDevicePtr).cast(),
                (&mut p_pv as *mut HipDevicePtr).cast(),
                (&mut p_nk as *mut HipDevicePtr).cast(),
                (&mut p_nq as *mut HipDevicePtr).cast(),
                (&mut p_nc as *mut HipDevicePtr).cast(),
                (&mut p_hg as *mut HipDevicePtr).cast(),
                (&mut p_pc as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_eps as *mut f32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "qwen4_ple_gated_norm_conv_in_b1_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("qwen4_ple_gated_norm_conv_in_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Zero-LDS Wave32 HIPRTC `B=1` causal dilated depthwise Conv1D + optional SiLU.
#[allow(clippy::too_many_arguments)]
pub fn try_ssm_conv1d_b1_w32(
    dev: &Device,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) -> bool {
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || channels == 0
        || kernel_size == 0
        || dilation == 0
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("ssm_conv1d_b1_w32") {
        return false;
    }
    let inputs = [x.handle.clone(), conv_weight.handle.clone()];
    let outputs = [conv_state.handle.clone(), out.handle.clone()];
    let grid = ((channels as u32).div_ceil(256), 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_w = ins[1];
            let mut p_cs = outs[0];
            let mut p_o = outs[1];
            let mut p_ch = channels as c_int;
            let mut p_ks = kernel_size as c_int;
            let mut p_dil = dilation as c_int;
            let mut p_silu = apply_silu as c_int;
            let mut params: [*mut c_void; 8] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_cs as *mut HipDevicePtr).cast(),
                (&mut p_w as *mut HipDevicePtr).cast(),
                (&mut p_o as *mut HipDevicePtr).cast(),
                (&mut p_ch as *mut c_int).cast(),
                (&mut p_ks as *mut c_int).cast(),
                (&mut p_dil as *mut c_int).cast(),
                (&mut p_silu as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, "ssm_conv1d_b1_w32", grid, (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("ssm_conv1d_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Zero-LDS, zero-barrier Wave32 HIPRTC `B=1` Qwen4 HC collapse + optional Q8_1 quantization.
#[allow(clippy::too_many_arguments)]
pub fn try_qwen4_hc_collapse_gated_q8_1_b1_w32(
    dev: &Device,
    xn: &GpuBuffer,
    gate: &GpuBuffer,
    out: Option<&GpuBuffer>,
    out_q8_qs: Option<&GpuBuffer>,
    out_q8_scales: Option<&GpuBuffer>,
    hc: usize,
    hidden: usize,
    full_channel_gate: bool,
) -> bool {
    let write_q8 = out_q8_qs.is_some() && out_q8_scales.is_some();
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || hc == 0
        || hidden == 0
        || (write_q8 && !hidden.is_multiple_of(32))
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("qwen4_hc_collapse_gated_q8_1_b1_w32") {
        return false;
    }
    let write_f32 = out.is_some();
    let flags =
        (full_channel_gate as c_int) | ((write_f32 as c_int) << 1) | ((write_q8 as c_int) << 2);
    let o_buf = out.unwrap_or(xn);
    let qs_buf = out_q8_qs.unwrap_or(xn);
    let sc_buf = out_q8_scales.unwrap_or(xn);
    let inputs = [xn.handle.clone(), gate.handle.clone()];
    let outputs = [
        o_buf.handle.clone(),
        qs_buf.handle.clone(),
        sc_buf.handle.clone(),
    ];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_xn = ins[0];
            let mut p_g = ins[1];
            let mut p_o = outs[0];
            let mut p_qs = outs[1];
            let mut p_sc = outs[2];
            let mut p_hc = hc as c_int;
            let mut p_h = hidden as c_int;
            let mut p_fl = flags;
            let mut params: [*mut c_void; 8] = [
                (&mut p_xn as *mut HipDevicePtr).cast(),
                (&mut p_g as *mut HipDevicePtr).cast(),
                (&mut p_o as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_hc as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_fl as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "qwen4_hc_collapse_gated_q8_1_b1_w32",
                (1, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("qwen4_hc_collapse_gated_q8_1_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}
