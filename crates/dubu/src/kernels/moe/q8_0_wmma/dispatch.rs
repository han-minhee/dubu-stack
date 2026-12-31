use super::*;

/// Grouped tile-16 hardware WMMA Stage 1 for `Q8_0SoA` MoE prefill.
/// Returns `false` if alignment/batch/device preconditions are not met.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_q8_0_soa_grouped_wmma(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
    fuse_fwht: bool,
) -> bool {
    if batch == 0 || k_used == 0 {
        return true;
    }
    if !moe_rq_wmma_tile16_eligible(dev, batch, h, d_ff, k_used)
        || !x.len.is_multiple_of(4)
        || !gate_qs.len.is_multiple_of(4)
        || !up_qs.len.is_multiple_of(4)
        || !qs_row_stride_u32.is_multiple_of(4)
    {
        return false;
    }
    let n_slots = batch * k_used;
    let n_experts = (gate_sc.len / (d_ff * scales_per_row_u32).max(1)).clamp(1, MAX_EXPERTS_GPU);
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf, build_now) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc, true)
        }
    };
    if build_now {
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
    }
    unsafe {
        moe_stage1_q8_0_soa_wmma_tile16_k128_w256_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            gate_qs.as_vec4_arg(),
            gate_sc.as_arg(),
            up_qs.as_vec4_arg(),
            up_sc.as_arg(),
            x.as_vec4_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            act_out.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            alpha,
            limit,
            act_kind,
            fuse_fwht,
            dev.wmma_f16_stride(128),
        );
    }
    dev.record_launch();
    true
}

/// Grouped tile-16 hardware WMMA Stage 2 for `Q8_0SoA` MoE prefill.
/// Returns `false` if alignment/batch/device preconditions are not met.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_q8_0_soa_grouped_wmma(
    dev: &Device,
    down_qs: &GpuBuffer,
    down_sc: &GpuBuffer,
    act: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if batch == 0 || k_used == 0 {
        return true;
    }
    if !moe_rq_wmma_tile16_eligible(dev, batch, d_ff, h, k_used)
        || !act.len.is_multiple_of(4)
        || !down_qs.len.is_multiple_of(4)
        || !qs_row_stride_u32.is_multiple_of(4)
    {
        return false;
    }
    let n_slots = batch * k_used;
    let n_experts = (down_sc.len / (h * scales_per_row_u32).max(1)).clamp(1, MAX_EXPERTS_GPU);
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf, build_now) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc, !tiles_prebuilt),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc, true)
        }
    };
    if build_now {
        moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
    }
    let needed_slots = n_slots * h;
    let owned_slot_out;
    let slot_out = match slot_scratch {
        Some(s) if s.len >= needed_slots => s,
        _ => {
            owned_slot_out = dev.empty_f32(needed_slots);
            &owned_slot_out
        }
    };
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    unsafe {
        moe_down_q8_0_soa_wmma_tile16_k128_w256_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
            CubeDim::new_1d(256),
            down_qs.as_vec4_arg(),
            down_sc.as_arg(),
            act.as_vec4_arg(),
            tm_buf.as_arg(),
            tc_buf.as_arg(),
            slot_out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            qs_row_stride_u32 as u32,
            scales_per_row_u32 as u32,
            dev.wmma_f16_stride(128),
        );
    }
    dev.record_launch();
    launch_moe_reduce_slots_with_shared(
        dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
    );
    true
}

/// Grouped tile-16 hardware WMMA forward for `Q8_0SoA` MoE prefill.
/// Returns `false` if alignment/batch/device preconditions are not met.
#[allow(clippy::too_many_arguments)]
pub fn moe_forward_q8_0_soa_grouped_wmma(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_qs: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_qs: &GpuBuffer,
    down_sc: &GpuBuffer,
    x: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_scratch: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_qs_row_stride_u32: usize,
    gu_scales_per_row_u32: usize,
    dn_qs_row_stride_u32: usize,
    dn_scales_per_row_u32: usize,
    alpha: f32,
    limit: f32,
    act_kind: u32,
) -> bool {
    if !moe_rq_wmma_tile16_eligible(dev, batch, h, d_ff, k_used)
        || !moe_rq_wmma_tile16_eligible(dev, batch, d_ff, h, k_used)
        || !x.len.is_multiple_of(4)
        || !act_scratch.len.is_multiple_of(4)
        || !gate_qs.len.is_multiple_of(4)
        || !up_qs.len.is_multiple_of(4)
        || !down_qs.len.is_multiple_of(4)
        || !gu_qs_row_stride_u32.is_multiple_of(4)
        || !dn_qs_row_stride_u32.is_multiple_of(4)
    {
        return false;
    }
    let n_slots = batch * k_used;
    let n_experts = (gate_sc.len / (d_ff * gu_scales_per_row_u32).max(1)).clamp(1, MAX_EXPERTS_GPU);
    let max_tiles = (n_slots / 16 + n_experts).min(n_slots).max(1);
    let needed_meta = max_tiles * 34;
    let owned_tm;
    let owned_tc;
    let (tm_buf, tc_buf) = match tile_scratch {
        Some((tm, tc)) if tm.len >= needed_meta && tc.len >= 1 => (tm, tc),
        _ => {
            owned_tm = dev.empty_u32(needed_meta);
            owned_tc = dev.empty_u32(1);
            (&owned_tm, &owned_tc)
        }
    };
    moe_build_tiles16_gpu(dev, top_idx, tm_buf, tc_buf, n_slots, k_used);
    let ok1 = moe_stage1_q8_0_soa_grouped_wmma(
        dev,
        gate_qs,
        gate_sc,
        up_qs,
        up_sc,
        x,
        top_idx,
        Some((tm_buf, tc_buf)),
        true,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        gu_qs_row_stride_u32,
        gu_scales_per_row_u32,
        alpha,
        limit,
        act_kind,
        false,
    );
    if !ok1 {
        return false;
    }
    moe_stage2_q8_0_soa_grouped_wmma(
        dev,
        down_qs,
        down_sc,
        act_scratch,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        Some((tm_buf, tc_buf)),
        true,
        out,
        batch,
        h,
        d_ff,
        k_used,
        dn_qs_row_stride_u32,
        dn_scales_per_row_u32,
    )
}
