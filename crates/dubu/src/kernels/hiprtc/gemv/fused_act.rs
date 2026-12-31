use super::*;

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
pub(super) fn try_gemv_uma_gate_up_swiglu_sdot4(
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
