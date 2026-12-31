use super::*;

pub(super) fn resolve_lazy_fn(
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

pub(super) unsafe fn launch_resolved_on_stream(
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
