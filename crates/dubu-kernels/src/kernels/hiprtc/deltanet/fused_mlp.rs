use super::*;

#[inline]
pub(super) fn qwen4_hc_di_fuse_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DUBU_HIPRTC_HC_DI_FUSE")
            .ok()
            .as_deref()
            .map(str::trim)
            != Some("0")
    })
}

/// Vectorized `float4` Wave32 HIPRTC `B=1` F32 GEMV with optional fused 1-row extra dot product
/// (e.g., MoE router `[n_exp, h]` + shared-expert scalar gate `[1, h]`, or DeltaNet `ssm_beta_alpha`).
/// Graph-capture safe via `enqueue_noscratch(..., allow_capture=true)`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_f32_b1_w32(
    dev: &Device,
    w: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    extra: Option<(&GpuBuffer, &GpuBuffer)>,
    rows: usize,
    cols: usize,
) -> bool {
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || cols == 0
        || !cols.is_multiple_of(4)
        || !w.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
        || extra.is_some_and(|(ew, _)| !ew.len.is_multiple_of(4))
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("gemv_f32_b1_w32") {
        return false;
    }
    let has_extra = extra.is_some();
    let (ew_buf, eo_buf) = extra.unwrap_or((w, out));
    let row_blocks = rows.div_ceil(4);
    let cols4 = cols / 4;
    let inputs = [w.handle.clone(), x.handle.clone(), ew_buf.handle.clone()];
    let outputs = [out.handle.clone(), eo_buf.handle.clone()];
    let grid = ((row_blocks + usize::from(has_extra)) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_w = ins[0];
            let mut p_x = ins[1];
            let mut p_ew = ins[2];
            let mut p_o = outs[0];
            let mut p_eo = outs[1];
            let mut p_r = rows as c_int;
            let mut p_c4 = cols4 as c_int;
            let mut p_rb = row_blocks as c_int;
            let mut p_he = i32::from(has_extra) as c_int;
            let mut params: [*mut c_void; 9] = [
                (&mut p_w as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_o as *mut HipDevicePtr).cast(),
                (&mut p_ew as *mut HipDevicePtr).cast(),
                (&mut p_eo as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c4 as *mut c_int).cast(),
                (&mut p_rb as *mut c_int).cast(),
                (&mut p_he as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, "gemv_f32_b1_w32", grid, (128, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("gemv_f32_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Single-WG Wave32 HIPRTC `B=1` MoE softmax + top-k + optional tail skip + renorm + scale + shared_gate copy.
/// Graph-capture safe via `enqueue_noscratch(..., allow_capture=true)`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_topk_softmax_b1_w32(
    dev: &Device,
    logits: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_gate_out: Option<&GpuBuffer>,
    n_experts: usize,
    k_used: usize,
    renorm: bool,
    weight_scale: f32,
    tail_skip_ratio: f32,
) -> bool {
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || n_experts == 0
        || n_experts > 512
        || k_used == 0
        || k_used > 32
        || k_used > n_experts
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("moe_topk_softmax_b1_w32") {
        return false;
    }
    let write_sh = shared_gate_out.is_some();
    let sh_buf = shared_gate_out.unwrap_or(top_w);
    let flags = (renorm as c_int) | ((write_sh as c_int) << 1);
    let inputs = [logits.handle.clone()];
    let outputs = [
        top_idx.handle.clone(),
        top_w.handle.clone(),
        sh_buf.handle.clone(),
    ];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_l = ins[0];
            let mut p_ti = outs[0];
            let mut p_tw = outs[1];
            let mut p_sh = outs[2];
            let mut p_ne = n_experts as c_int;
            let mut p_k = k_used as c_int;
            let mut p_ws = weight_scale;
            let mut p_ts = tail_skip_ratio;
            let mut p_fl = flags;
            let mut params: [*mut c_void; 9] = [
                (&mut p_l as *mut HipDevicePtr).cast(),
                (&mut p_ti as *mut HipDevicePtr).cast(),
                (&mut p_tw as *mut HipDevicePtr).cast(),
                (&mut p_sh as *mut HipDevicePtr).cast(),
                (&mut p_ne as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_ws as *mut f32).cast(),
                (&mut p_ts as *mut f32).cast(),
                (&mut p_fl as *mut c_int).cast(),
            ];
            let topk_block = if n_experts <= 256 && k_used <= 16 {
                (32u32, 1u32, 1u32)
            } else {
                (256u32, 1u32, 1u32)
            };
            rt.launch_on_stream(
                stream,
                "moe_topk_softmax_b1_w32",
                (1, 1, 1),
                topk_block,
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_topk_softmax_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gemv_uprog_gate_up_swiglu_fwht_q8_1_b1_w32_impl(
    dev: &Device,
    kernel_name: &'static str,
    g_p0: &GpuBuffer,
    g_p1: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_p0: &GpuBuffer,
    u_p1: &GpuBuffer,
    u_sc: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    out_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || cols == 0
        || !rows.is_multiple_of(32)
        || !cols.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn(kernel_name) {
        return false;
    }
    let inputs = [
        g_p0.handle.clone(),
        g_p1.handle.clone(),
        g_sc.handle.clone(),
        u_p0.handle.clone(),
        u_p1.handle.clone(),
        u_sc.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [
        out_q8_qs.handle.clone(),
        out_q8_scales.handle.clone(),
        out_q8_sums.handle.clone(),
    ];
    let grid = ((rows / 32) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_gp0 = ins[0];
            let mut p_gp1 = ins[1];
            let mut p_gsc = ins[2];
            let mut p_up0 = ins[3];
            let mut p_up1 = ins[4];
            let mut p_usc = ins[5];
            let mut p_xqs = ins[6];
            let mut p_xsc = ins[7];
            let mut p_xsm = ins[8];
            let mut p_oqs = outs[0];
            let mut p_osc = outs[1];
            let mut p_osm = outs[2];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 14] = [
                (&mut p_gp0 as *mut HipDevicePtr).cast(),
                (&mut p_gp1 as *mut HipDevicePtr).cast(),
                (&mut p_gsc as *mut HipDevicePtr).cast(),
                (&mut p_up0 as *mut HipDevicePtr).cast(),
                (&mut p_up1 as *mut HipDevicePtr).cast(),
                (&mut p_usc as *mut HipDevicePtr).cast(),
                (&mut p_xqs as *mut HipDevicePtr).cast(),
                (&mut p_xsc as *mut HipDevicePtr).cast(),
                (&mut p_xsm as *mut HipDevicePtr).cast(),
                (&mut p_oqs as *mut HipDevicePtr).cast(),
                (&mut p_osc as *mut HipDevicePtr).cast(),
                (&mut p_osm as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kernel_name, grid, (512, 1, 1), &mut params)
                .map_err(|()| hiprtc_err(kernel_name))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused Wave32 HIPRTC `B=1` `UProg24` (`DQ4`) Gate + Up + SwiGLU + FWHT-32 + `Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_gate_up_swiglu_fwht_q8_1_b1_w32(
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
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    out_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    try_gemv_uprog_gate_up_swiglu_fwht_q8_1_b1_w32_impl(
        dev,
        "gemv_uprog24_gate_up_swiglu_fwht_q8_1_b1_w32",
        g_hi,
        g_lo,
        g_sc,
        u_hi,
        u_lo,
        u_sc,
        x_qs,
        x_scales,
        x_sums,
        out_q8_qs,
        out_q8_scales,
        out_q8_sums,
        rows,
        cols,
    )
}

/// Fused Wave32 HIPRTC `B=1` `UProg45` (`DQ5`) Gate + Up + SwiGLU + FWHT-32 + `Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32(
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
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    out_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    try_gemv_uprog_gate_up_swiglu_fwht_q8_1_b1_w32_impl(
        dev,
        "gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32",
        g_b4,
        g_b1,
        g_sc,
        u_b4,
        u_b1,
        u_sc,
        x_qs,
        x_scales,
        x_sums,
        out_q8_qs,
        out_q8_scales,
        out_q8_sums,
        rows,
        cols,
    )
}

/// Fused Wave32 HIPRTC `B=1` `UProg46` (`DQ6`) Gate + Up + SwiGLU + FWHT-32 + `Q8_1_BlockSum`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog46_gate_up_swiglu_fwht_q8_1_b1_w32(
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
    out_q8_qs: &GpuBuffer,
    out_q8_scales: &GpuBuffer,
    out_q8_sums: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    try_gemv_uprog_gate_up_swiglu_fwht_q8_1_b1_w32_impl(
        dev,
        "gemv_uprog46_gate_up_swiglu_fwht_q8_1_b1_w32",
        g_b4,
        g_b2,
        g_sc,
        u_b4,
        u_b2,
        u_sc,
        x_qs,
        x_scales,
        x_sums,
        out_q8_qs,
        out_q8_scales,
        out_q8_sums,
        rows,
        cols,
    )
}

/// Fused Wave32 HIPRTC `B=1` `UProg45` (`DQ5`) Qwen4 HC `down_inject` + `(1/hc)` scale + SiLU + FWHT-32 + `Q8_1_BlockSum` + `inj_out`.
/// Graph-capture safe via `enqueue_noscratch(..., allow_capture=true)`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    inj_out: &GpuBuffer,
    lo_q8_qs: &GpuBuffer,
    lo_q8_scales: &GpuBuffer,
    lo_q8_sums: &GpuBuffer,
    hc_lr: usize,
    hc: usize,
    cols: usize,
) -> bool {
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !qwen4_hc_di_fuse_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || hc_lr == 0
        || hc == 0
        || hc > 32
        || cols == 0
        || !hc_lr.is_multiple_of(32)
        || !cols.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32") {
        return false;
    }
    let inputs = [
        plane_b4.handle.clone(),
        plane_b1.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [
        inj_out.handle.clone(),
        lo_q8_qs.handle.clone(),
        lo_q8_scales.handle.clone(),
        lo_q8_sums.handle.clone(),
    ];
    let grid = ((hc_lr / 32 + 1) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b4 = ins[0];
            let mut p_b1 = ins[1];
            let mut p_sc = ins[2];
            let mut p_xqs = ins[3];
            let mut p_xsc = ins[4];
            let mut p_xsm = ins[5];
            let mut p_inj = outs[0];
            let mut p_lqs = outs[1];
            let mut p_lsc = outs[2];
            let mut p_lsm = outs[3];
            let mut p_lr = hc_lr as c_int;
            let mut p_hc = hc as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 13] = [
                (&mut p_b4 as *mut HipDevicePtr).cast(),
                (&mut p_b1 as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xqs as *mut HipDevicePtr).cast(),
                (&mut p_xsc as *mut HipDevicePtr).cast(),
                (&mut p_xsm as *mut HipDevicePtr).cast(),
                (&mut p_inj as *mut HipDevicePtr).cast(),
                (&mut p_lqs as *mut HipDevicePtr).cast(),
                (&mut p_lsc as *mut HipDevicePtr).cast(),
                (&mut p_lsm as *mut HipDevicePtr).cast(),
                (&mut p_lr as *mut c_int).cast(),
                (&mut p_hc as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32",
                grid,
                (512, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused Wave32 HIPRTC `B=1` `UProg24` (`DQ4`) Qwen4 HC `down_inject` + `(1/hc)` scale + SiLU + FWHT-32 + `Q8_1_BlockSum` + `inj_out`.
/// Graph-capture safe via `enqueue_noscratch(..., allow_capture=true)`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    inj_out: &GpuBuffer,
    lo_q8_qs: &GpuBuffer,
    lo_q8_scales: &GpuBuffer,
    lo_q8_sums: &GpuBuffer,
    hc_lr: usize,
    hc: usize,
    cols: usize,
) -> bool {
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !qwen4_hc_di_fuse_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || hc_lr == 0
        || hc == 0
        || hc > 32
        || cols == 0
        || !hc_lr.is_multiple_of(32)
        || !cols.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32") {
        return false;
    }
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [
        inj_out.handle.clone(),
        lo_q8_qs.handle.clone(),
        lo_q8_scales.handle.clone(),
        lo_q8_sums.handle.clone(),
    ];
    let grid = ((hc_lr / 32 + 1) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_hi = ins[0];
            let mut p_lo = ins[1];
            let mut p_sc = ins[2];
            let mut p_xqs = ins[3];
            let mut p_xsc = ins[4];
            let mut p_xsm = ins[5];
            let mut p_inj = outs[0];
            let mut p_lqs = outs[1];
            let mut p_lsc = outs[2];
            let mut p_lsm = outs[3];
            let mut p_lr = hc_lr as c_int;
            let mut p_hc = hc as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 13] = [
                (&mut p_hi as *mut HipDevicePtr).cast(),
                (&mut p_lo as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xqs as *mut HipDevicePtr).cast(),
                (&mut p_xsc as *mut HipDevicePtr).cast(),
                (&mut p_xsm as *mut HipDevicePtr).cast(),
                (&mut p_inj as *mut HipDevicePtr).cast(),
                (&mut p_lqs as *mut HipDevicePtr).cast(),
                (&mut p_lsc as *mut HipDevicePtr).cast(),
                (&mut p_lsm as *mut HipDevicePtr).cast(),
                (&mut p_lr as *mut c_int).cast(),
                (&mut p_hc as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32",
                grid,
                (512, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}
