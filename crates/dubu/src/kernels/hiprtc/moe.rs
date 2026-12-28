use super::*;

/// HIPRTC Wave32 single-pass combined-`sudot4` Stage-1 MoE kernel for `U3Sliced`/`U2I8`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage1_u3_u2_sdot4(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_b2_stride: usize,
    gu_b1_stride: usize,
    gu_sc_stride: usize,
    alpha: f32,
    limit: f32,
    has_b1: bool,
    act_type: u32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || k_used == 0
        || !d_ff.is_multiple_of(32)
        || !h.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        gate_b2.handle.clone(),
        gate_b1.handle.clone(),
        gate_sc.handle.clone(),
        up_b2.handle.clone(),
        up_b1.handle.clone(),
        up_sc.handle.clone(),
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        x_q8_sums.handle.clone(),
        top_idx.handle.clone(),
    ];
    let outputs = [
        act_q8_qs.handle.clone(),
        act_q8_scales.handle.clone(),
        act_q8_sums.handle.clone(),
    ];
    let grid = ((d_ff / 32) as u32, (batch * k_used) as u32, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_gb2 = ins[0];
            let mut p_gb1 = ins[1];
            let mut p_gsc = ins[2];
            let mut p_ub2 = ins[3];
            let mut p_ub1 = ins[4];
            let mut p_usc = ins[5];
            let mut p_xq = ins[6];
            let mut p_xs = ins[7];
            let mut p_xsum = ins[8];
            let mut p_tidx = ins[9];
            let mut p_aq = outs[0];
            let mut p_as = outs[1];
            let mut p_asum = outs[2];
            let mut p_dff = d_ff as c_int;
            let mut p_h = h as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_gb2s = gu_b2_stride as u32;
            let mut p_gb1s = gu_b1_stride as u32;
            let mut p_gscs = gu_sc_stride as u32;
            let mut p_alpha = alpha;
            let mut p_limit = limit;
            let mut p_hb1 = has_b1 as c_int;
            let mut p_act = act_type as c_int;
            let mut params: [*mut c_void; 23] = [
                (&mut p_gb2 as *mut HipDevicePtr).cast(),
                (&mut p_gb1 as *mut HipDevicePtr).cast(),
                (&mut p_gsc as *mut HipDevicePtr).cast(),
                (&mut p_ub2 as *mut HipDevicePtr).cast(),
                (&mut p_ub1 as *mut HipDevicePtr).cast(),
                (&mut p_usc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_tidx as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_asum as *mut HipDevicePtr).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_gb2s as *mut u32).cast(),
                (&mut p_gb1s as *mut u32).cast(),
                (&mut p_gscs as *mut u32).cast(),
                (&mut p_alpha as *mut f32).cast(),
                (&mut p_limit as *mut f32).cast(),
                (&mut p_hb1 as *mut c_int).cast(),
                (&mut p_act as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_stage1_u3_u2_sdot4_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_stage1_u3_u2_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 single-pass combined-`sudot4` Stage-2 MoE kernel for `U3Sliced`/`U2I8`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage2_u3_u2_sdot4(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: &GpuBuffer,
    shared_gate: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    dn_b2_v4_stride: usize,
    dn_b1_v4_stride: usize,
    dn_sc_stride: usize,
    has_b1: bool,
    has_shared: bool,
    has_shared_gate: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || k_used == 0
        || !h.is_multiple_of(32)
        || !d_ff.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        down_b2.handle.clone(),
        down_b1.handle.clone(),
        down_sc.handle.clone(),
        act_q8_qs.handle.clone(),
        act_q8_scales.handle.clone(),
        act_q8_sums.handle.clone(),
        top_idx.handle.clone(),
        top_w.handle.clone(),
        shared_out.handle.clone(),
        shared_gate.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_quads = h.div_ceil(4);
    let grid = (row_quads.div_ceil(4) as u32, 1, batch as u32);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_db2 = ins[0];
            let mut p_db1 = ins[1];
            let mut p_dsc = ins[2];
            let mut p_aq = ins[3];
            let mut p_as = ins[4];
            let mut p_asum = ins[5];
            let mut p_tidx = ins[6];
            let mut p_tw = ins[7];
            let mut p_so = ins[8];
            let mut p_sg = ins[9];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_db2s = dn_b2_v4_stride as u32;
            let mut p_db1s = dn_b1_v4_stride as u32;
            let mut p_dscs = dn_sc_stride as u32;
            let mut p_hb1 = has_b1 as c_int;
            let mut p_hsh = has_shared as c_int;
            let mut p_hsg = has_shared_gate as c_int;
            let mut params: [*mut c_void; 20] = [
                (&mut p_db2 as *mut HipDevicePtr).cast(),
                (&mut p_db1 as *mut HipDevicePtr).cast(),
                (&mut p_dsc as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_asum as *mut HipDevicePtr).cast(),
                (&mut p_tidx as *mut HipDevicePtr).cast(),
                (&mut p_tw as *mut HipDevicePtr).cast(),
                (&mut p_so as *mut HipDevicePtr).cast(),
                (&mut p_sg as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_db2s as *mut u32).cast(),
                (&mut p_db1s as *mut u32).cast(),
                (&mut p_dscs as *mut u32).cast(),
                (&mut p_hb1 as *mut c_int).cast(),
                (&mut p_hsh as *mut c_int).cast(),
                (&mut p_hsg as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_stage2_u3_u2_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_stage2_u3_u2_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 single-pass combined-`sudot4` Stage-1 MoE kernel for `UProg24`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage1_uprog24_sdot4(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_bp_v2_stride: usize,
    gu_sc_stride: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || k_used == 0
        || !d_ff.is_multiple_of(32)
        || !h.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        gate_hi.handle.clone(),
        gate_lo.handle.clone(),
        gate_sc.handle.clone(),
        up_hi.handle.clone(),
        up_lo.handle.clone(),
        up_sc.handle.clone(),
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        x_q8_sums.handle.clone(),
        top_idx.handle.clone(),
    ];
    let outputs = [
        act_q8_qs.handle.clone(),
        act_q8_scales.handle.clone(),
        act_q8_sums.handle.clone(),
    ];
    let grid = ((d_ff / 32) as u32, (batch * k_used) as u32, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_gh = ins[0];
            let mut p_gl = ins[1];
            let mut p_gs = ins[2];
            let mut p_uh = ins[3];
            let mut p_ul = ins[4];
            let mut p_us = ins[5];
            let mut p_xq = ins[6];
            let mut p_xs = ins[7];
            let mut p_xsum = ins[8];
            let mut p_tidx = ins[9];
            let mut p_aq = outs[0];
            let mut p_as = outs[1];
            let mut p_asum = outs[2];
            let mut p_dff = d_ff as c_int;
            let mut p_h = h as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_gbps = gu_bp_v2_stride as u32;
            let mut p_gscs = gu_sc_stride as u32;
            let mut p_alpha = alpha;
            let mut p_limit = limit;
            let mut p_act = act_type as c_int;
            let mut params: [*mut c_void; 21] = [
                (&mut p_gh as *mut HipDevicePtr).cast(),
                (&mut p_gl as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_uh as *mut HipDevicePtr).cast(),
                (&mut p_ul as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_tidx as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_asum as *mut HipDevicePtr).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_gbps as *mut u32).cast(),
                (&mut p_gscs as *mut u32).cast(),
                (&mut p_alpha as *mut f32).cast(),
                (&mut p_limit as *mut f32).cast(),
                (&mut p_act as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_stage1_uprog24_sdot4_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_stage1_uprog24_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 single-pass combined-`sudot4` Stage-2 MoE kernel for `UProg24`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage2_uprog24_sdot4(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: &GpuBuffer,
    shared_gate: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    dn_bp_v2_stride: usize,
    dn_sc_stride: usize,
    has_shared: bool,
    has_shared_gate: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || k_used == 0
        || !h.is_multiple_of(32)
        || !d_ff.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        down_hi.handle.clone(),
        down_lo.handle.clone(),
        down_sc.handle.clone(),
        act_q8_qs.handle.clone(),
        act_q8_scales.handle.clone(),
        act_q8_sums.handle.clone(),
        top_idx.handle.clone(),
        top_w.handle.clone(),
        shared_out.handle.clone(),
        shared_gate.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = h.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, batch as u32);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_dh = ins[0];
            let mut p_dl = ins[1];
            let mut p_ds = ins[2];
            let mut p_aq = ins[3];
            let mut p_as = ins[4];
            let mut p_asum = ins[5];
            let mut p_tidx = ins[6];
            let mut p_tw = ins[7];
            let mut p_so = ins[8];
            let mut p_sg = ins[9];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_dbps = dn_bp_v2_stride as u32;
            let mut p_dscs = dn_sc_stride as u32;
            let mut p_hsh = has_shared as c_int;
            let mut p_hsg = has_shared_gate as c_int;
            let mut params: [*mut c_void; 18] = [
                (&mut p_dh as *mut HipDevicePtr).cast(),
                (&mut p_dl as *mut HipDevicePtr).cast(),
                (&mut p_ds as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_asum as *mut HipDevicePtr).cast(),
                (&mut p_tidx as *mut HipDevicePtr).cast(),
                (&mut p_tw as *mut HipDevicePtr).cast(),
                (&mut p_so as *mut HipDevicePtr).cast(),
                (&mut p_sg as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_dbps as *mut u32).cast(),
                (&mut p_dscs as *mut u32).cast(),
                (&mut p_hsh as *mut c_int).cast(),
                (&mut p_hsg as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_stage2_uprog24_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_stage2_uprog24_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused TP2 BF16 RDMA exchange + DeepSeek V4.1 mHC post update reading zero-copy `recv_dptr`
/// directly after `exchange_peer_mr_raw` (eliminates `copy_u32_fast` launch & 4x redundant reads).
#[allow(clippy::too_many_arguments)]
/// Single-CTA parallel super-tile + legacy tile16 metadata builder (Qwen4 DQ4/DQ3 MoE).
/// Writes 68-stride super-tile metadata (`super_meta`/`super_count`) and 34-stride
/// legacy tile16 metadata (`legacy_meta`/`legacy_count`) from `top_idx`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_build(
    dev: &Device,
    top_idx: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    n_slots: usize,
    k_used: usize,
    n_experts: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || n_slots == 0
        || k_used == 0
        || n_experts == 0
        || n_experts > 512
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    let inputs = [top_idx.handle.clone()];
    let outputs = [
        super_meta.handle.clone(),
        super_count.handle.clone(),
        legacy_meta.handle.clone(),
        legacy_count.handle.clone(),
    ];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_top = ins[0];
            let mut p_sm = outs[0];
            let mut p_sc = outs[1];
            let mut p_lm = outs[2];
            let mut p_lc = outs[3];
            let mut p_ns = n_slots as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_ne = n_experts as c_int;
            let mut params: [*mut c_void; 8] = [
                (&mut p_top as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_lm as *mut HipDevicePtr).cast(),
                (&mut p_lc as *mut HipDevicePtr).cast(),
                (&mut p_ns as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_ne as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_build_kernel",
                (1, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_build_kernel failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Qwen4 DQ4 gate+up+SwiGLU+FWHT-32 super-tile stage-1 kernel (HIPRTC).
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_stage1_uprog24(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    act_out: &GpuBuffer,
    d_ff: usize,
    h: usize,
    k_used: usize,
    nb_blocks: usize,
    gu_bp_stride_u32: usize,
    gu_sc_stride_u32: usize,
    max_tiles: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || nb_blocks == 0
        || max_tiles == 0
        || h == 0
        || d_ff == 0
        || k_used == 0
        || !h.is_multiple_of(128)
        || !d_ff.is_multiple_of(128)
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    if !rt.has_wmma() {
        return false;
    }
    let inputs = [
        gate_hi.handle.clone(),
        gate_lo.handle.clone(),
        gate_sc.handle.clone(),
        up_hi.handle.clone(),
        up_lo.handle.clone(),
        up_sc.handle.clone(),
        x_rot.handle.clone(),
        super_meta.handle.clone(),
        super_count.handle.clone(),
    ];
    let outputs = [act_out.handle.clone()];
    let grid_x = (nb_blocks * max_tiles) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_gh = ins[0];
            let mut p_gl = ins[1];
            let mut p_gs = ins[2];
            let mut p_uh = ins[3];
            let mut p_ul = ins[4];
            let mut p_us = ins[5];
            let mut p_x = ins[6];
            let mut p_sm = ins[7];
            let mut p_tc = ins[8];
            let mut p_out = outs[0];
            let mut p_dff = d_ff as c_int;
            let mut p_h = h as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_bps = gu_bp_stride_u32 as u32;
            let mut p_scs = gu_sc_stride_u32 as u32;
            let mut params: [*mut c_void; 16] = [
                (&mut p_gh as *mut HipDevicePtr).cast(),
                (&mut p_gl as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_uh as *mut HipDevicePtr).cast(),
                (&mut p_ul as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bps as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_stage1_uprog24_wmma",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_stage1_uprog24_wmma failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Qwen4 DQ4 down_proj super-tile stage-2 kernel (HIPRTC), writes `slot_out`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_stage2_uprog24(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    nb_blocks: usize,
    dn_bp_stride_u32: usize,
    dn_sc_stride_u32: usize,
    max_tiles: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || nb_blocks == 0
        || max_tiles == 0
        || h == 0
        || d_ff == 0
        || k_used == 0
        || !h.is_multiple_of(128)
        || !d_ff.is_multiple_of(128)
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    if !rt.has_wmma() {
        return false;
    }
    let inputs = [
        down_hi.handle.clone(),
        down_lo.handle.clone(),
        down_sc.handle.clone(),
        act_rot.handle.clone(),
        super_meta.handle.clone(),
        super_count.handle.clone(),
    ];
    let outputs = [slot_out.handle.clone()];
    let grid_x = (nb_blocks * max_tiles) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_dh = ins[0];
            let mut p_dl = ins[1];
            let mut p_ds = ins[2];
            let mut p_act = ins[3];
            let mut p_sm = ins[4];
            let mut p_tc = ins[5];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_bps = dn_bp_stride_u32 as u32;
            let mut p_scs = dn_sc_stride_u32 as u32;
            let mut params: [*mut c_void; 13] = [
                (&mut p_dh as *mut HipDevicePtr).cast(),
                (&mut p_dl as *mut HipDevicePtr).cast(),
                (&mut p_ds as *mut HipDevicePtr).cast(),
                (&mut p_act as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bps as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_stage2_uprog24_wmma",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_stage2_uprog24_wmma failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Qwen4 DQ3/U3Sliced down_proj super-tile stage-2 kernel (HIPRTC), writes `slot_out`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_stage2_u3(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    nb_blocks: usize,
    dn_b2_u32_stride: usize,
    dn_b1_u32_stride: usize,
    dn_sc_stride_u32: usize,
    max_tiles: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || nb_blocks == 0
        || max_tiles == 0
        || h == 0
        || d_ff == 0
        || k_used == 0
        || !h.is_multiple_of(128)
        || !d_ff.is_multiple_of(128)
        || !dn_sc_stride_u32.is_multiple_of(2)
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    if !rt.has_wmma() {
        return false;
    }
    let inputs = [
        down_b2.handle.clone(),
        down_b1.handle.clone(),
        down_sc.handle.clone(),
        act_rot.handle.clone(),
        super_meta.handle.clone(),
        super_count.handle.clone(),
    ];
    let outputs = [slot_out.handle.clone()];
    let grid_x = (nb_blocks * max_tiles) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b2 = ins[0];
            let mut p_b1 = ins[1];
            let mut p_ds = ins[2];
            let mut p_act = ins[3];
            let mut p_sm = ins[4];
            let mut p_tc = ins[5];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_b2s = dn_b2_u32_stride as u32;
            let mut p_b1s = dn_b1_u32_stride as u32;
            let mut p_scs = dn_sc_stride_u32 as u32;
            let mut params: [*mut c_void; 14] = [
                (&mut p_b2 as *mut HipDevicePtr).cast(),
                (&mut p_b1 as *mut HipDevicePtr).cast(),
                (&mut p_ds as *mut HipDevicePtr).cast(),
                (&mut p_act as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_b2s as *mut u32).cast(),
                (&mut p_b1s as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_stage2_u3_wmma",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_stage2_u3_wmma failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Pre-quantize `total_blocks` contiguous 32-element f32 blocks into Q8_1 `(qs, scales)`
/// (no blocksums) using the strict-IEEE HIPRTC module (single Wave32 per block).
pub fn try_quantize_f32_to_q8_1_w32(
    dev: &Device,
    x: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    total_blocks: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev) || total_blocks == 0 {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    let inputs = [x.handle.clone()];
    let outputs = [q8_qs.handle.clone(), q8_scales.handle.clone()];
    let grid_x = total_blocks.div_ceil(8) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_q = outs[0];
            let mut p_s = outs[1];
            let mut p_nb = total_blocks as c_int;
            let mut params: [*mut c_void; 4] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_q as *mut HipDevicePtr).cast(),
                (&mut p_s as *mut HipDevicePtr).cast(),
                (&mut p_nb as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "quantize_f32_to_q8_1_w32",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("quantize_f32_to_q8_1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Qwen4 DQ4 gate+up+SwiGLU+FWHT-32+Q8_1 INT8 WMMA super-tile stage-1 kernel (BM=32, BN=64, BK=64).
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_stage1_uprog24_i8(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    d_ff: usize,
    h: usize,
    k_used: usize,
    nb_blocks: usize,
    gu_bp_stride_u32: usize,
    gu_sc_stride_u32: usize,
    max_tiles: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || nb_blocks == 0
        || max_tiles == 0
        || h == 0
        || d_ff == 0
        || k_used == 0
        || !h.is_multiple_of(128)
        || !d_ff.is_multiple_of(128)
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    if !rt.has_wmma_i8() {
        return false;
    }
    let inputs = [
        gate_hi.handle.clone(),
        gate_lo.handle.clone(),
        gate_sc.handle.clone(),
        up_hi.handle.clone(),
        up_lo.handle.clone(),
        up_sc.handle.clone(),
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        super_meta.handle.clone(),
        super_count.handle.clone(),
    ];
    let outputs = [act_q8_qs.handle.clone(), act_q8_scales.handle.clone()];
    let eff_nb = d_ff / 64;
    let grid_x = (eff_nb * max_tiles) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_gh = ins[0];
            let mut p_gl = ins[1];
            let mut p_gs = ins[2];
            let mut p_uh = ins[3];
            let mut p_ul = ins[4];
            let mut p_us = ins[5];
            let mut p_xq = ins[6];
            let mut p_xs = ins[7];
            let mut p_sm = ins[8];
            let mut p_tc = ins[9];
            let mut p_aq = outs[0];
            let mut p_as = outs[1];
            let mut p_dff = d_ff as c_int;
            let mut p_h = h as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = eff_nb as c_int;
            let mut p_bps = gu_bp_stride_u32 as u32;
            let mut p_scs = gu_sc_stride_u32 as u32;
            let mut params: [*mut c_void; 18] = [
                (&mut p_gh as *mut HipDevicePtr).cast(),
                (&mut p_gl as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_uh as *mut HipDevicePtr).cast(),
                (&mut p_ul as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bps as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_stage1_uprog24_wmma_i8",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_stage1_uprog24_wmma_i8 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// NemoChonk ungated DQ3 (U3Sliced) up_proj + relu_sqr_tanh_clamp + FWHT-32 + Q8_1 INT8 WMMA
/// super-tile stage-1 kernel (BM=32, BN=64, K_BIG=256, 21.0 KiB LDS -> 3 WGs/CU).
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_stage1_u3_ungated_i8(
    dev: &Device,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    d_ff: usize,
    h: usize,
    k_used: usize,
    nb_blocks: usize,
    up_b2_u32_stride: usize,
    up_b1_u32_stride: usize,
    up_sc_stride_u32: usize,
    max_tiles: usize,
    limit: f32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || nb_blocks == 0
        || max_tiles == 0
        || h == 0
        || d_ff == 0
        || k_used == 0
        || !h.is_multiple_of(128)
        || !d_ff.is_multiple_of(128)
        || !up_sc_stride_u32.is_multiple_of(2)
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    if !rt.has_wmma_i8() || !rt.has_fn("moe_supertile_stage1_u3_ungated_wmma_i8") {
        return false;
    }
    let inputs = [
        up_b2.handle.clone(),
        up_b1.handle.clone(),
        up_sc.handle.clone(),
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        super_meta.handle.clone(),
        super_count.handle.clone(),
    ];
    let outputs = [act_q8_qs.handle.clone(), act_q8_scales.handle.clone()];
    let grid_x = (nb_blocks * max_tiles) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b2 = ins[0];
            let mut p_b1 = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_sm = ins[5];
            let mut p_tc = ins[6];
            let mut p_aq = outs[0];
            let mut p_as = outs[1];
            let mut p_dff = d_ff as c_int;
            let mut p_h = h as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_b2s = up_b2_u32_stride as u32;
            let mut p_b1s = up_b1_u32_stride as u32;
            let mut p_scs = up_sc_stride_u32 as u32;
            let mut p_lim = limit;
            let mut params: [*mut c_void; 17] = [
                (&mut p_b2 as *mut HipDevicePtr).cast(),
                (&mut p_b1 as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_b2s as *mut u32).cast(),
                (&mut p_b1s as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
                (&mut p_lim as *mut f32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_stage1_u3_ungated_wmma_i8",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_stage1_u3_ungated_wmma_i8 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Qwen4 DQ4 down_proj INT8 WMMA super-tile stage-2 kernel (BM=32, BN=128, BK=64).
/// When `use_atomic_reduce` is true, fuses weighted `atomicAdd` into `out_buf`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_stage2_uprog24_i8(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    top_w: &GpuBuffer,
    out_buf: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    nb_blocks: usize,
    dn_bp_stride_u32: usize,
    dn_sc_stride_u32: usize,
    max_tiles: usize,
    use_atomic_reduce: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || nb_blocks == 0
        || max_tiles == 0
        || h == 0
        || d_ff == 0
        || k_used == 0
        || !h.is_multiple_of(128)
        || !d_ff.is_multiple_of(128)
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    if !rt.has_wmma_i8() {
        return false;
    }
    let use_k256 = d_ff >= 512
        && d_ff.is_multiple_of(256)
        && h.is_multiple_of(64)
        && rt.has_fn("moe_supertile_stage2_uprog24_k256_wmma_i8");
    let (kname, eff_nb) = if use_k256 {
        ("moe_supertile_stage2_uprog24_k256_wmma_i8", h / 64)
    } else {
        ("moe_supertile_stage2_uprog24_wmma_i8", nb_blocks)
    };
    let inputs = [
        down_hi.handle.clone(),
        down_lo.handle.clone(),
        down_sc.handle.clone(),
        act_q8_qs.handle.clone(),
        act_q8_scales.handle.clone(),
        super_meta.handle.clone(),
        super_count.handle.clone(),
        top_w.handle.clone(),
    ];
    let outputs = [out_buf.handle.clone()];
    let grid_x = (eff_nb * max_tiles) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_dh = ins[0];
            let mut p_dl = ins[1];
            let mut p_ds = ins[2];
            let mut p_aq = ins[3];
            let mut p_as = ins[4];
            let mut p_sm = ins[5];
            let mut p_tc = ins[6];
            let mut p_tw = ins[7];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = eff_nb as c_int;
            let mut p_bps = dn_bp_stride_u32 as u32;
            let mut p_scs = dn_sc_stride_u32 as u32;
            let mut p_atm = use_atomic_reduce as c_int;
            let mut params: [*mut c_void; 16] = [
                (&mut p_dh as *mut HipDevicePtr).cast(),
                (&mut p_dl as *mut HipDevicePtr).cast(),
                (&mut p_ds as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_tw as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bps as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
                (&mut p_atm as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, (grid_x, 1, 1), (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("moe_supertile_stage2_uprog24_wmma_i8 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Qwen4 DQ3/U3Sliced down_proj INT8 WMMA super-tile stage-2 kernel (BM=32, BN=128, BK=64).
/// When `use_atomic_reduce` is true, fuses weighted `atomicAdd` into `out_buf`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_stage2_u3_i8(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    top_w: &GpuBuffer,
    out_buf: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    nb_blocks: usize,
    dn_b2_u32_stride: usize,
    dn_b1_u32_stride: usize,
    dn_sc_stride_u32: usize,
    max_tiles: usize,
    use_atomic_reduce: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || nb_blocks == 0
        || max_tiles == 0
        || h == 0
        || d_ff == 0
        || k_used == 0
        || !h.is_multiple_of(128)
        || !d_ff.is_multiple_of(128)
        || !dn_sc_stride_u32.is_multiple_of(2)
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    if !rt.has_wmma_i8() {
        return false;
    }
    let inputs = [
        down_b2.handle.clone(),
        down_b1.handle.clone(),
        down_sc.handle.clone(),
        act_q8_qs.handle.clone(),
        act_q8_scales.handle.clone(),
        super_meta.handle.clone(),
        super_count.handle.clone(),
        top_w.handle.clone(),
    ];
    let outputs = [out_buf.handle.clone()];
    let grid_x = (nb_blocks * max_tiles) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b2 = ins[0];
            let mut p_b1 = ins[1];
            let mut p_ds = ins[2];
            let mut p_aq = ins[3];
            let mut p_as = ins[4];
            let mut p_sm = ins[5];
            let mut p_tc = ins[6];
            let mut p_tw = ins[7];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_b2s = dn_b2_u32_stride as u32;
            let mut p_b1s = dn_b1_u32_stride as u32;
            let mut p_scs = dn_sc_stride_u32 as u32;
            let mut p_atm = use_atomic_reduce as c_int;
            let mut params: [*mut c_void; 17] = [
                (&mut p_b2 as *mut HipDevicePtr).cast(),
                (&mut p_b1 as *mut HipDevicePtr).cast(),
                (&mut p_ds as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_tw as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_b2s as *mut u32).cast(),
                (&mut p_b1s as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
                (&mut p_atm as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_stage2_u3_wmma_i8",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_stage2_u3_wmma_i8 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}
