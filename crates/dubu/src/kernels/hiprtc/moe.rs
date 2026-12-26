use super::gemm::q8_1_scratch_layout;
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

// =========================================================================
// Wave 2C: Grouped Tile-16 Double-Buffered INT8 WMMA MoE Wrappers (gfx11*)
// =========================================================================

#[inline]
pub fn moe_wmma_i8_enabled() -> bool {
    hiprtc_gemm_enabled() && std::env::var_os("DUBU_DEV_HIPRTC_MOE_WMMA").is_some()
}

/// Fused `quantize(x) -> MoE Stage-1 UProg24 INT8 WMMA (FWHT_32+Q8_1) -> Stage-2 UProg24 INT8 WMMA`.
/// Writes `slot_out` (`[batch*k_used, h] f32`); caller runs `launch_moe_reduce_slots_with_shared`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_forward_uprog24_wmma_i8(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    gu_bp_stride: usize,
    gu_sc_stride: usize,
    dn_bp_stride: usize,
    dn_sc_stride: usize,
    alpha: f32,
    limit: f32,
    act_type: i32,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !h.is_multiple_of(64)
        || !d_ff.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11
        || !rt.has_fn("moe_stage1_uprog24_wmma_tile16_k64_i8")
        || !rt.has_fn("moe_stage2_uprog24_wmma_tile16_k64_i8")
    {
        return false;
    }
    let n_slots = batch * k_used;
    let Some((x_blks, x_qs_bytes, x_raw)) = q8_1_scratch_layout(batch, h) else {
        return false;
    };
    let x_end = x_raw.next_multiple_of(16);
    let Some((act_blks, act_qs_bytes, act_raw)) = q8_1_scratch_layout(n_slots, d_ff) else {
        return false;
    };
    let Some(scratch_bytes) = x_end.checked_add(act_raw) else {
        return false;
    };
    let inputs = [
        gate_hi.handle.clone(),
        gate_lo.handle.clone(),
        gate_sc.handle.clone(),
        up_hi.handle.clone(),
        up_lo.handle.clone(),
        up_sc.handle.clone(),
        down_hi.handle.clone(),
        down_lo.handle.clone(),
        down_sc.handle.clone(),
        x_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g1 = (d_ff.div_ceil(64) as u32, max_tiles as u32, 1);
    let g2 = (h.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            slot_out,
            scratch_bytes,
            move |stream, [gh, gl, gs, uh, ul, us, dh, dl, ds, xr, tm, tc], so_ptr, scratch| {
                let mut p_x = xr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(x_qs_bytes).cast::<c_void>();
                let mut p_nb = x_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((x_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe quantize_x failed"))?;

                let mut p_aq = scratch.cast::<u8>().add(x_end).cast::<c_void>();
                let mut p_as = scratch
                    .cast::<u8>()
                    .add(x_end + act_qs_bytes)
                    .cast::<c_void>();
                let mut p_gh = gh;
                let mut p_gl = gl;
                let mut p_gs = gs;
                let mut p_uh = uh;
                let mut p_ul = ul;
                let mut p_us = us;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_af32: HipDevicePtr = std::ptr::null_mut();
                let mut p_dff = d_ff as c_int;
                let mut p_h = h as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_gubs = gu_bp_stride as c_uint;
                let mut p_guss = gu_sc_stride as c_uint;
                let mut p_alpha = alpha;
                let mut p_limit = limit;
                let mut p_act = act_type as c_int;
                let mut p_fwht: c_int = 1;
                let mut p_mode: c_int = 1;
                let mut s1p: [*mut c_void; 23] = [
                    (&mut p_gh as *mut HipDevicePtr).cast(),
                    (&mut p_gl as *mut HipDevicePtr).cast(),
                    (&mut p_gs as *mut HipDevicePtr).cast(),
                    (&mut p_uh as *mut HipDevicePtr).cast(),
                    (&mut p_ul as *mut HipDevicePtr).cast(),
                    (&mut p_us as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_af32 as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_gubs as *mut c_uint).cast(),
                    (&mut p_guss as *mut c_uint).cast(),
                    (&mut p_alpha as *mut f32).cast(),
                    (&mut p_limit as *mut f32).cast(),
                    (&mut p_act as *mut c_int).cast(),
                    (&mut p_fwht as *mut c_int).cast(),
                    (&mut p_mode as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "moe_stage1_uprog24_wmma_tile16_k64_i8",
                    g1,
                    (128, 1, 1),
                    &mut s1p,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_stage1_uprog24_wmma_i8 failed"))?;

                let _ = act_blks;
                let mut p_dh = dh;
                let mut p_dl = dl;
                let mut p_ds = ds;
                let mut p_so = so_ptr;
                let mut p_dnbs = dn_bp_stride as c_uint;
                let mut p_dnss = dn_sc_stride as c_uint;
                let mut s2p: [*mut c_void; 13] = [
                    (&mut p_dh as *mut HipDevicePtr).cast(),
                    (&mut p_dl as *mut HipDevicePtr).cast(),
                    (&mut p_ds as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_so as *mut HipDevicePtr).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_dnbs as *mut c_uint).cast(),
                    (&mut p_dnss as *mut c_uint).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "moe_stage2_uprog24_wmma_tile16_k64_i8",
                    g2,
                    (128, 1, 1),
                    &mut s2p,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_stage2_uprog24_wmma_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// MoE Stage-1 `UProg24` `M16xN64xK64` INT8 WMMA writing `f32` `act_out` (supports `fuse_fwht`).
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage1_uprog24_wmma_i8(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    gu_bp_stride: usize,
    gu_sc_stride: usize,
    alpha: f32,
    limit: f32,
    act_type: i32,
    fuse_fwht: bool,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !h.is_multiple_of(64)
        || !d_ff.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn("moe_stage1_uprog24_wmma_tile16_k64_i8") {
        return false;
    }
    let Some((x_blks, x_qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, h) else {
        return false;
    };
    let inputs = [
        gate_hi.handle.clone(),
        gate_lo.handle.clone(),
        gate_sc.handle.clone(),
        up_hi.handle.clone(),
        up_lo.handle.clone(),
        up_sc.handle.clone(),
        x_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g1 = (d_ff.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            act_out,
            scratch_bytes,
            move |stream, [gh, gl, gs, uh, ul, us, xr, tm, tc], ao_ptr, scratch| {
                let mut p_x = xr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(x_qs_bytes).cast::<c_void>();
                let mut p_nb = x_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((x_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_s1 quantize_x failed"))?;
                let mut p_gh = gh;
                let mut p_gl = gl;
                let mut p_gs = gs;
                let mut p_uh = uh;
                let mut p_ul = ul;
                let mut p_us = us;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_af32 = ao_ptr;
                let mut p_aq: HipDevicePtr = std::ptr::null_mut();
                let mut p_as: HipDevicePtr = std::ptr::null_mut();
                let mut p_dff = d_ff as c_int;
                let mut p_h = h as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_gubs = gu_bp_stride as c_uint;
                let mut p_guss = gu_sc_stride as c_uint;
                let mut p_alpha = alpha;
                let mut p_limit = limit;
                let mut p_act = act_type as c_int;
                let mut p_fwht: c_int = if fuse_fwht { 1 } else { 0 };
                let mut p_mode: c_int = 0;
                let mut s1p: [*mut c_void; 23] = [
                    (&mut p_gh as *mut HipDevicePtr).cast(),
                    (&mut p_gl as *mut HipDevicePtr).cast(),
                    (&mut p_gs as *mut HipDevicePtr).cast(),
                    (&mut p_uh as *mut HipDevicePtr).cast(),
                    (&mut p_ul as *mut HipDevicePtr).cast(),
                    (&mut p_us as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_af32 as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_gubs as *mut c_uint).cast(),
                    (&mut p_guss as *mut c_uint).cast(),
                    (&mut p_alpha as *mut f32).cast(),
                    (&mut p_limit as *mut f32).cast(),
                    (&mut p_act as *mut c_int).cast(),
                    (&mut p_fwht as *mut c_int).cast(),
                    (&mut p_mode as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "moe_stage1_uprog24_wmma_tile16_k64_i8",
                    g1,
                    (128, 1, 1),
                    &mut s1p,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_stage1_uprog24_wmma_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// MoE Stage-2 `UProg24` `M16xN64xK64` INT8 WMMA consuming `f32` `act_rot` -> `slot_out`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage2_uprog24_wmma_i8(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    dn_bp_stride: usize,
    dn_sc_stride: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !d_ff.is_multiple_of(64)
        || !h.is_multiple_of(64)
        || !act_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn("moe_stage2_uprog24_wmma_tile16_k64_i8") {
        return false;
    }
    let n_slots = batch * k_used;
    let Some((act_blks, act_qs_bytes, scratch_bytes)) = q8_1_scratch_layout(n_slots, d_ff) else {
        return false;
    };
    let inputs = [
        down_hi.handle.clone(),
        down_lo.handle.clone(),
        down_sc.handle.clone(),
        act_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g2 = (h.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            slot_out,
            scratch_bytes,
            move |stream, [dh, dl, ds, ar, tm, tc], so_ptr, scratch| {
                let mut p_x = ar;
                let mut p_aq = scratch;
                let mut p_as = scratch.cast::<u8>().add(act_qs_bytes).cast::<c_void>();
                let mut p_nb = act_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((act_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_s2 quantize_act failed"))?;
                let mut p_dh = dh;
                let mut p_dl = dl;
                let mut p_ds = ds;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_so = so_ptr;
                let mut p_h = h as c_int;
                let mut p_dff = d_ff as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_dnbs = dn_bp_stride as c_uint;
                let mut p_dnss = dn_sc_stride as c_uint;
                let mut s2p: [*mut c_void; 13] = [
                    (&mut p_dh as *mut HipDevicePtr).cast(),
                    (&mut p_dl as *mut HipDevicePtr).cast(),
                    (&mut p_ds as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_so as *mut HipDevicePtr).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_dnbs as *mut c_uint).cast(),
                    (&mut p_dnss as *mut c_uint).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "moe_stage2_uprog24_wmma_tile16_k64_i8",
                    g2,
                    (128, 1, 1),
                    &mut s2p,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_stage2_uprog24_wmma_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// MoE Stage-1 Row-Quad `U3_SLICED`/`U2_I8` `M16xN64xK64` INT8 WMMA writing `f32` `act_out`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage1_rq_wmma_i8(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    gu_b2_v4_stride: usize,
    gu_b1_v4_stride: usize,
    gu_sc_stride: usize,
    alpha: f32,
    limit: f32,
    act_type: i32,
    has_b1: bool,
    fuse_fwht: bool,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !h.is_multiple_of(64)
        || !d_ff.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let kname = if has_b1 {
        "moe_stage1_rq_fmt1_wmma_tile16_k64_i8"
    } else {
        "moe_stage1_rq_fmt0_wmma_tile16_k64_i8"
    };
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn(kname) {
        return false;
    }
    let Some((x_blks, x_qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, h) else {
        return false;
    };
    let inputs = [
        gate_b2.handle.clone(),
        gate_b1.handle.clone(),
        gate_sc.handle.clone(),
        up_b2.handle.clone(),
        up_b1.handle.clone(),
        up_sc.handle.clone(),
        x_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g1 = (d_ff.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            act_out,
            scratch_bytes,
            move |stream, [gb2, gb1, gsc, ub2, ub1, usc, xr, tm, tc], ao_ptr, scratch| {
                let mut p_x = xr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(x_qs_bytes).cast::<c_void>();
                let mut p_nb = x_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((x_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_rq_s1 quantize_x failed"))?;
                let mut p_gb2 = gb2;
                let mut p_gb1 = gb1;
                let mut p_gsc = gsc;
                let mut p_ub2 = ub2;
                let mut p_ub1 = ub1;
                let mut p_usc = usc;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_af32 = ao_ptr;
                let mut p_aq: HipDevicePtr = std::ptr::null_mut();
                let mut p_as: HipDevicePtr = std::ptr::null_mut();
                let mut p_dff = d_ff as c_int;
                let mut p_h = h as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_b2s = gu_b2_v4_stride as c_uint;
                let mut p_b1s = gu_b1_v4_stride as c_uint;
                let mut p_scs = gu_sc_stride as c_uint;
                let mut p_alpha = alpha;
                let mut p_limit = limit;
                let mut p_act = act_type as c_int;
                let mut p_fwht: c_int = if fuse_fwht { 1 } else { 0 };
                let mut p_mode: c_int = 0;
                let mut s1p: [*mut c_void; 24] = [
                    (&mut p_gb2 as *mut HipDevicePtr).cast(),
                    (&mut p_gb1 as *mut HipDevicePtr).cast(),
                    (&mut p_gsc as *mut HipDevicePtr).cast(),
                    (&mut p_ub2 as *mut HipDevicePtr).cast(),
                    (&mut p_ub1 as *mut HipDevicePtr).cast(),
                    (&mut p_usc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_af32 as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_b2s as *mut c_uint).cast(),
                    (&mut p_b1s as *mut c_uint).cast(),
                    (&mut p_scs as *mut c_uint).cast(),
                    (&mut p_alpha as *mut f32).cast(),
                    (&mut p_limit as *mut f32).cast(),
                    (&mut p_act as *mut c_int).cast(),
                    (&mut p_fwht as *mut c_int).cast(),
                    (&mut p_mode as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, kname, g1, (128, 1, 1), &mut s1p)
                    .map_err(|()| hiprtc_err("hiprtc moe_stage1_rq_wmma_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// MoE Stage-2 Row-Quad `U3_SLICED`/`U2_I8` `M16xN64xK64` INT8 WMMA consuming `f32` `act_rot` -> `slot_out`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage2_rq_wmma_i8(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    dn_b2_v4_stride: usize,
    dn_b1_v4_stride: usize,
    dn_sc_stride: usize,
    has_b1: bool,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !d_ff.is_multiple_of(64)
        || !h.is_multiple_of(64)
        || !act_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let kname = if has_b1 {
        "moe_stage2_rq_fmt1_wmma_tile16_k64_i8"
    } else {
        "moe_stage2_rq_fmt0_wmma_tile16_k64_i8"
    };
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn(kname) {
        return false;
    }
    let n_slots = batch * k_used;
    let Some((act_blks, act_qs_bytes, scratch_bytes)) = q8_1_scratch_layout(n_slots, d_ff) else {
        return false;
    };
    let inputs = [
        down_b2.handle.clone(),
        down_b1.handle.clone(),
        down_sc.handle.clone(),
        act_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g2 = (h.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            slot_out,
            scratch_bytes,
            move |stream, [db2, db1, dsc, ar, tm, tc], so_ptr, scratch| {
                let mut p_x = ar;
                let mut p_aq = scratch;
                let mut p_as = scratch.cast::<u8>().add(act_qs_bytes).cast::<c_void>();
                let mut p_nb = act_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((act_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_rq_s2 quantize_act failed"))?;
                let mut p_db2 = db2;
                let mut p_db1 = db1;
                let mut p_dsc = dsc;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_so = so_ptr;
                let mut p_h = h as c_int;
                let mut p_dff = d_ff as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_b2s = dn_b2_v4_stride as c_uint;
                let mut p_b1s = dn_b1_v4_stride as c_uint;
                let mut p_scs = dn_sc_stride as c_uint;
                let mut s2p: [*mut c_void; 14] = [
                    (&mut p_db2 as *mut HipDevicePtr).cast(),
                    (&mut p_db1 as *mut HipDevicePtr).cast(),
                    (&mut p_dsc as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_so as *mut HipDevicePtr).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_b2s as *mut c_uint).cast(),
                    (&mut p_b1s as *mut c_uint).cast(),
                    (&mut p_scs as *mut c_uint).cast(),
                ];
                rt.launch_on_stream(stream, kname, g2, (128, 1, 1), &mut s2p)
                    .map_err(|()| hiprtc_err("hiprtc moe_stage2_rq_wmma_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Fused `quantize(x) -> MoE Stage-1 RQ INT8 WMMA (FWHT_32+Q8_1) -> Stage-2 RQ INT8 WMMA`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_forward_rq_wmma_i8(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    gu_b2_v4_stride: usize,
    gu_b1_v4_stride: usize,
    gu_sc_stride: usize,
    dn_b2_v4_stride: usize,
    dn_b1_v4_stride: usize,
    dn_sc_stride: usize,
    alpha: f32,
    limit: f32,
    act_type: i32,
    has_b1: bool,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !h.is_multiple_of(64)
        || !d_ff.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let (k1, k2) = if has_b1 {
        (
            "moe_stage1_rq_fmt1_wmma_tile16_k64_i8",
            "moe_stage2_rq_fmt1_wmma_tile16_k64_i8",
        )
    } else {
        (
            "moe_stage1_rq_fmt0_wmma_tile16_k64_i8",
            "moe_stage2_rq_fmt0_wmma_tile16_k64_i8",
        )
    };
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn(k1) || !rt.has_fn(k2) {
        return false;
    }
    let n_slots = batch * k_used;
    let Some((x_blks, x_qs_bytes, x_raw)) = q8_1_scratch_layout(batch, h) else {
        return false;
    };
    let x_end = x_raw.next_multiple_of(16);
    let Some((_act_blks, act_qs_bytes, act_raw)) = q8_1_scratch_layout(n_slots, d_ff) else {
        return false;
    };
    let Some(scratch_bytes) = x_end.checked_add(act_raw) else {
        return false;
    };
    let inputs = [
        gate_b2.handle.clone(),
        gate_b1.handle.clone(),
        gate_sc.handle.clone(),
        up_b2.handle.clone(),
        up_b1.handle.clone(),
        up_sc.handle.clone(),
        down_b2.handle.clone(),
        down_b1.handle.clone(),
        down_sc.handle.clone(),
        x_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g1 = (d_ff.div_ceil(64) as u32, max_tiles as u32, 1);
    let g2 = (h.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            slot_out,
            scratch_bytes,
            move |stream,
                  [gb2, gb1, gsc, ub2, ub1, usc, db2, db1, dsc, xr, tm, tc],
                  so_ptr,
                  scratch| {
                let mut p_x = xr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(x_qs_bytes).cast::<c_void>();
                let mut p_nb = x_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((x_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_rq_fwd quantize_x failed"))?;

                let mut p_aq = scratch.cast::<u8>().add(x_end).cast::<c_void>();
                let mut p_as = scratch
                    .cast::<u8>()
                    .add(x_end + act_qs_bytes)
                    .cast::<c_void>();
                let mut p_gb2 = gb2;
                let mut p_gb1 = gb1;
                let mut p_gsc = gsc;
                let mut p_ub2 = ub2;
                let mut p_ub1 = ub1;
                let mut p_usc = usc;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_af32: HipDevicePtr = std::ptr::null_mut();
                let mut p_dff = d_ff as c_int;
                let mut p_h = h as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_gb2s = gu_b2_v4_stride as c_uint;
                let mut p_gb1s = gu_b1_v4_stride as c_uint;
                let mut p_gscs = gu_sc_stride as c_uint;
                let mut p_alpha = alpha;
                let mut p_limit = limit;
                let mut p_act = act_type as c_int;
                let mut p_fwht: c_int = 1;
                let mut p_mode: c_int = 1;
                let mut s1p: [*mut c_void; 24] = [
                    (&mut p_gb2 as *mut HipDevicePtr).cast(),
                    (&mut p_gb1 as *mut HipDevicePtr).cast(),
                    (&mut p_gsc as *mut HipDevicePtr).cast(),
                    (&mut p_ub2 as *mut HipDevicePtr).cast(),
                    (&mut p_ub1 as *mut HipDevicePtr).cast(),
                    (&mut p_usc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_af32 as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_gb2s as *mut c_uint).cast(),
                    (&mut p_gb1s as *mut c_uint).cast(),
                    (&mut p_gscs as *mut c_uint).cast(),
                    (&mut p_alpha as *mut f32).cast(),
                    (&mut p_limit as *mut f32).cast(),
                    (&mut p_act as *mut c_int).cast(),
                    (&mut p_fwht as *mut c_int).cast(),
                    (&mut p_mode as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, k1, g1, (128, 1, 1), &mut s1p)
                    .map_err(|()| hiprtc_err("hiprtc moe_rq_fwd s1 failed"))?;

                let mut p_db2 = db2;
                let mut p_db1 = db1;
                let mut p_dsc = dsc;
                let mut p_so = so_ptr;
                let mut p_db2s = dn_b2_v4_stride as c_uint;
                let mut p_db1s = dn_b1_v4_stride as c_uint;
                let mut p_dscs = dn_sc_stride as c_uint;
                let mut s2p: [*mut c_void; 14] = [
                    (&mut p_db2 as *mut HipDevicePtr).cast(),
                    (&mut p_db1 as *mut HipDevicePtr).cast(),
                    (&mut p_dsc as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_so as *mut HipDevicePtr).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_db2s as *mut c_uint).cast(),
                    (&mut p_db1s as *mut c_uint).cast(),
                    (&mut p_dscs as *mut c_uint).cast(),
                ];
                rt.launch_on_stream(stream, k2, g2, (128, 1, 1), &mut s2p)
                    .map_err(|()| hiprtc_err("hiprtc moe_rq_fwd s2 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
    }
    ok
}
