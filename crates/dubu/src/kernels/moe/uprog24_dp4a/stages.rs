use super::super::router::*;
use super::super::uprog24_vec::*;
use super::super::uprog24_wmma::*;
use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};

/// Stage 1 for `U_PROG24` MoE (`gate` & `up` + `SwiGLU` / `SwiGLU-OAI`), supporting fused FWHT,
/// draft `plane_hi`-only mode, and GPU tile16 RDNA 3.5 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24_ex(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
    draft_hi_only: bool,
    fuse_fwht: bool,
) {
    moe_stage1_uprog24_with_tiles(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        tile_scratch,
        false,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        if use_oai { 1 } else { 0 },
        alpha,
        limit,
        draft_hi_only,
        fuse_fwht,
    );
}
/// Stage 1 for `U_PROG24` MoE with selectable activation (`0`=SwiGLU, `1`=SwiGLU-OAI, `2`=SiTU),
/// supporting fused FWHT, draft `plane_hi`-only mode, and GPU tile16 RDNA 3.5 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24_act(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    act_scratch: &GpuBuffer,
    act_rot_scratch: Option<&GpuBuffer>,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    p0: f32,
    p1: f32,
    act_kind: u32,
    draft_hi_only: bool,
) {
    let want_fwht = act_rot_scratch.is_some();
    let fused = if let Some(rot) = act_rot_scratch {
        let can_wmma = !draft_hi_only
            && batch >= moe_wmma_min_batch()
            && dev.supports_cmma_f16_f32
            && dev.profile.plane_dim == 32
            && h.is_multiple_of(128)
            && d_ff.is_multiple_of(64)
            && x_rot.len.is_multiple_of(4);
        let can_sparse = act_kind != 4u32
            && !draft_hi_only
            && batch >= 2
            && batch < moe_wmma_min_batch()
            && dev.profile.plane_dim == 32
            && dev.cube_dim_1d(256) >= 32
            && d_ff.is_multiple_of(32);
        let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
        let n_experts = gate_sc.len / gu_sc_stride.max(1);
        let can_tiled_vec2 = act_kind != 4u32
            && !draft_hi_only
            && !can_sparse
            && !can_wmma
            && !dev.supports_cmma_f16_f32
            && dev.plane_size_min >= 16
            && batch >= 8
            && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
            && h.is_multiple_of(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2);
        let can_w16 = act_kind != 4u32
            && !can_sparse
            && !can_wmma
            && !can_tiled_vec2
            && x_rot.len.is_multiple_of(4)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2)
            && !dev.has_fixed_plane_dim(32)
            && dev.plane_size_min >= 16
            && dev.profile.plane_dim != 64
            && d_ff.is_multiple_of(32);
        let can_vec4 = !can_sparse
            && !can_wmma
            && !can_tiled_vec2
            && !can_w16
            && dev.has_fixed_plane_dim(32)
            && d_ff.is_multiple_of(32)
            && x_rot.len.is_multiple_of(4)
            && gate_hi.len.is_multiple_of(2)
            && gate_lo.len.is_multiple_of(2)
            && up_hi.len.is_multiple_of(2)
            && up_lo.len.is_multiple_of(2);
        let will_fuse = want_fwht && (can_wmma || can_sparse || can_w16 || can_vec4);
        moe_stage1_uprog24_with_tiles(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            top_idx,
            tile_scratch,
            false,
            if will_fuse { rot } else { act_scratch },
            batch,
            h,
            d_ff,
            k_used,
            act_kind,
            p0,
            p1,
            draft_hi_only,
            will_fuse,
        );
        if !will_fuse {
            crate::kernels::quant::fwht_rows_block32(dev, act_scratch, rot, batch * k_used * d_ff);
        }
        return;
    } else {
        false
    };
    moe_stage1_uprog24_with_tiles(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        tile_scratch,
        false,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        act_kind,
        p0,
        p1,
        draft_hi_only,
        fused,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24_with_tiles(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    tiles_prebuilt: bool,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    act_kind: u32,
    alpha: f32,
    limit: f32,
    draft_hi_only: bool,
    fuse_fwht: bool,
) {
    assert!(
        h.is_multiple_of(32) && d_ff.is_multiple_of(32),
        "moe_stage1_uprog24 requires h % 32 == 0 and d_ff % 32 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_slots = batch * k_used;
    let wmma_min = moe_wmma_min_batch();
    if !draft_hi_only
        && batch >= 2
        && batch < wmma_min
        && dev.profile.plane_dim == 32
        && dev.cube_dim_1d(256) >= 32
    {
        let n_experts = (gate_sc.len / gu_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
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
        let do_fuse = fuse_fwht && d_ff.is_multiple_of(32);
        let cube_dim = if do_fuse { 256 } else { dev.cube_dim_1d(256) };
        let planes_per_cube = (cube_dim / pdim).max(1);
        let cubes_x = if do_fuse {
            d_ff.div_ceil(32) as u32
        } else {
            (d_ff.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1)
        };
        unsafe {
            moe_gate_up_uprog24_sparse_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, max_tiles as u32, 1),
                CubeDim::new_1d(cube_dim),
                gate_hi.as_arg(),
                gate_lo.as_arg(),
                gate_sc.as_arg(),
                up_hi.as_arg(),
                up_lo.as_arg(),
                up_sc.as_arg(),
                x_rot.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                gu_bp_stride as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                do_fuse,
            );
        }
        dev.record_launch();
        return;
    }
    if !draft_hi_only
        && batch >= wmma_min
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(64)
        && x_rot.len.is_multiple_of(4)
    {
        let n_experts = (gate_sc.len / gu_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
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
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if crate::kernels::hiprtc::try_moe_stage1_uprog24_wmma_i8(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            tm_buf,
            tc_buf,
            act_scratch,
            batch,
            h,
            d_ff,
            k_used,
            max_tiles,
            gu_bp_stride,
            gu_sc_stride,
            alpha,
            limit,
            act_kind as i32,
            fuse_fwht,
        ) {
            return;
        }
        unsafe {
            moe_gate_up_uprog24_wmma_tile16_k128_w256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(d_ff.div_ceil(64) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(256),
                gate_hi.as_arg(),
                gate_lo.as_arg(),
                gate_sc.as_arg(),
                up_hi.as_arg(),
                up_lo.as_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                gu_bp_stride as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                fuse_fwht,
                // 136 = 128 + 8: 16-byte aligned rows for the vectorized 128-bit LDS commits.
                136usize,
            );
        }
        dev.record_launch();
        return;
    }
    let n_experts = gate_sc.len / gu_sc_stride.max(1);
    if act_kind != 4u32
        && !draft_hi_only
        && !fuse_fwht
        && !dev.supports_cmma_f16_f32
        && dev.plane_size_min >= 16
        && batch >= 8
        && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
    {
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
        unsafe {
            moe_build_tiles16_any_gpu_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(256),
                top_idx.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                n_slots as u32,
                k_used as u32,
                n_experts as u32,
            );
            moe_gate_up_swiglu_uprog24_tiled_vec2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(d_ff.div_ceil(16) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(128),
                gate_hi.as_vec2_arg(),
                gate_lo.as_vec2_arg(),
                gate_sc.as_arg(),
                up_hi.as_vec2_arg(),
                up_lo.as_vec2_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                (gu_bp_stride / 2) as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
            );
        }
        dev.record_launch();
        dev.record_launch();
        return;
    }
    if act_kind != 4u32
        && x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
        && !dev.has_fixed_plane_dim(32)
        && dev.plane_size_min >= 16
        && dev.profile.plane_dim != 64
        && (!fuse_fwht || d_ff.is_multiple_of(32))
    {
        let cubes_x = d_ff.div_ceil(32) as u32;
        unsafe {
            moe_gate_up_swiglu_uprog24_w16_vec2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, k_used as u32, batch as u32),
                CubeDim::new_1d(128),
                gate_hi.as_vec2_arg(),
                gate_lo.as_vec2_arg(),
                gate_sc.as_arg(),
                up_hi.as_vec2_arg(),
                up_lo.as_vec2_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                top_idx.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                (gu_bp_stride / 2) as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                draft_hi_only,
                fuse_fwht,
            );
        }
        dev.record_launch();
        return;
    }
    if x_rot.len.is_multiple_of(4)
        && gate_hi.len.is_multiple_of(2)
        && gate_lo.len.is_multiple_of(2)
        && up_hi.len.is_multiple_of(2)
        && up_lo.len.is_multiple_of(2)
        && dev.cube_dim_1d(256) >= pdim
    {
        let do_fuse = fuse_fwht && dev.has_fixed_plane_dim(32) && d_ff.is_multiple_of(32);
        let cube_dim = if do_fuse { 256 } else { dev.cube_dim_1d(256) };
        let planes_per_cube = (cube_dim / pdim).max(1);
        let rq_count = d_ff.div_ceil(4) as u32;
        let cubes_x = if do_fuse {
            d_ff.div_ceil(32) as u32
        } else {
            rq_count.div_ceil(planes_per_cube).max(1)
        };
        unsafe {
            moe_gate_up_swiglu_uprog24_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, k_used as u32, batch as u32),
                CubeDim::new_1d(cube_dim),
                gate_hi.as_vec2_arg(),
                gate_lo.as_vec2_arg(),
                gate_sc.as_arg(),
                up_hi.as_vec2_arg(),
                up_lo.as_vec2_arg(),
                up_sc.as_arg(),
                x_rot.as_vec4_arg(),
                top_idx.as_arg(),
                act_scratch.as_arg(),
                d_ff as u32,
                h as u32,
                k_used as u32,
                (gu_bp_stride / 2) as u32,
                gu_sc_stride as u32,
                alpha,
                limit,
                act_kind,
                draft_hi_only,
                do_fuse,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        moe_gate_up_swiglu_uprog24_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(d_ff.div_ceil(4) as u32, k_used as u32, batch as u32),
            CubeDim::new_1d(pdim),
            gate_hi.as_arg(),
            gate_lo.as_arg(),
            gate_sc.as_arg(),
            up_hi.as_arg(),
            up_lo.as_arg(),
            up_sc.as_arg(),
            x_rot.as_arg(),
            top_idx.as_arg(),
            act_scratch.as_arg(),
            d_ff as u32,
            h as u32,
            k_used as u32,
            gu_bp_stride as u32,
            gu_sc_stride as u32,
            alpha,
            limit,
            act_kind,
        );
    }
    dev.record_launch();
}
/// Stage 1 for `U_PROG24` MoE (`gate` & `up` + `SwiGLU` / `SwiGLU-OAI`).
#[allow(clippy::too_many_arguments)]
pub fn moe_stage1_uprog24(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_scratch: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    use_oai: bool,
    alpha: f32,
    limit: f32,
) {
    moe_stage1_uprog24_ex(
        dev,
        gate_hi,
        gate_lo,
        gate_sc,
        up_hi,
        up_lo,
        up_sc,
        x_rot,
        top_idx,
        None,
        act_scratch,
        batch,
        h,
        d_ff,
        k_used,
        use_oai,
        alpha,
        limit,
        false,
        false,
    );
}
/// Stage 2 for `U_PROG24` MoE supporting draft `plane_hi`-only mode and GPU tile16 RDNA 3.5 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_uprog24_ex(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    slot_scratch: Option<&GpuBuffer>,
    tile_scratch: Option<(&GpuBuffer, &GpuBuffer)>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    draft_hi_only: bool,
) {
    moe_stage2_uprog24_with_tiles(
        dev,
        down_hi,
        down_lo,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        slot_scratch,
        tile_scratch,
        false,
        out,
        batch,
        h,
        d_ff,
        k_used,
        draft_hi_only,
    );
}
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_uprog24_with_tiles(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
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
    draft_hi_only: bool,
) {
    assert!(
        h.is_multiple_of(32) && d_ff.is_multiple_of(32),
        "moe_stage2_uprog24 requires h % 32 == 0 and d_ff % 32 == 0"
    );
    let pdim = dev.profile.plane_dim.max(32);
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let (has_shared, sh_buf) = match shared_out {
        Some(s) => (true, s),
        None => (false, out),
    };
    let n_slots = batch * k_used;
    let wmma_min = moe_wmma_min_batch();
    if !draft_hi_only
        && batch >= 2
        && batch < wmma_min
        && dev.profile.plane_dim == 32
        && dev.cube_dim_1d(256) >= 32
    {
        let needed_slots = n_slots * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let n_experts = (down_sc.len / dn_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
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
        let cube_dim = dev.cube_dim_1d(256);
        let planes_per_cube = (cube_dim / pdim).max(1);
        let cubes_x = (h.div_ceil(4) as u32).div_ceil(planes_per_cube).max(1);
        unsafe {
            moe_down_uprog24_sparse_tile16_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, max_tiles as u32, 1),
                CubeDim::new_1d(cube_dim),
                down_hi.as_arg(),
                down_lo.as_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_bp_stride as u32,
                dn_sc_stride as u32,
            );
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    if !draft_hi_only
        && batch >= wmma_min
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && d_ff.is_multiple_of(128)
        && h.is_multiple_of(64)
        && act_rot_scratch.len.is_multiple_of(4)
    {
        let needed_slots = batch * k_used * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
        let n_experts = (down_sc.len / dn_sc_stride.max(1)).clamp(1, MAX_EXPERTS_GPU);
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
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if crate::kernels::hiprtc::try_moe_stage2_uprog24_wmma_i8(
            dev,
            down_hi,
            down_lo,
            down_sc,
            act_rot_scratch,
            tm_buf,
            tc_buf,
            slot_out,
            batch,
            h,
            d_ff,
            k_used,
            max_tiles,
            dn_bp_stride,
            dn_sc_stride,
        ) {
            launch_moe_reduce_slots_with_shared(
                dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
            );
            return;
        }
        unsafe {
            moe_down_uprog24_wmma_tile16_k128_w256_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(64) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(256),
                down_hi.as_arg(),
                down_lo.as_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                dn_bp_stride as u32,
                dn_sc_stride as u32,
                // 136 = 128 + 8: 16-byte aligned rows for the vectorized 128-bit LDS commits.
                136usize,
            );
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    let n_experts = down_sc.len / dn_sc_stride.max(1);
    if !draft_hi_only
        && !dev.supports_cmma_f16_f32
        && dev.plane_size_min >= 16
        && batch >= 8
        && (1..=MAX_EXPERTS_GPU).contains(&n_experts)
        && h.is_multiple_of(32)
        && d_ff.is_multiple_of(32)
        && act_rot_scratch.len.is_multiple_of(4)
        && down_hi.len.is_multiple_of(2)
        && down_lo.len.is_multiple_of(2)
    {
        let needed_slots = batch * k_used * h;
        let owned_slot_out;
        let slot_out = match slot_scratch {
            Some(s) if s.len >= needed_slots => s,
            _ => {
                owned_slot_out = dev.empty_f32(needed_slots);
                &owned_slot_out
            }
        };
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
        let has_pre_tiles =
            tile_scratch.is_some_and(|(tm, tc)| tm.len >= needed_meta && tc.len >= 1);
        unsafe {
            if !tiles_prebuilt || !has_pre_tiles {
                moe_build_tiles16_any_gpu_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(256),
                    top_idx.as_arg(),
                    tm_buf.as_arg(),
                    tc_buf.as_arg(),
                    n_slots as u32,
                    k_used as u32,
                    n_experts as u32,
                );
            }
            moe_down_uprog24_tiled_vec2_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(h.div_ceil(16) as u32, max_tiles as u32, 1),
                CubeDim::new_1d(128),
                down_hi.as_vec2_arg(),
                down_lo.as_vec2_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                tm_buf.as_arg(),
                tc_buf.as_arg(),
                slot_out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                (dn_bp_stride / 2) as u32,
                dn_sc_stride as u32,
            );
        }
        if !tiles_prebuilt || !has_pre_tiles {
            dev.record_launch();
        }
        dev.record_launch();
        launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, sh_buf, out, batch, h, k_used, has_shared,
        );
        return;
    }
    if act_rot_scratch.len.is_multiple_of(4)
        && down_hi.len.is_multiple_of(2)
        && down_lo.len.is_multiple_of(2)
        && dev.cube_dim_1d(256) >= pdim
    {
        let cube_dim = dev.cube_dim_1d(256);
        let planes_per_cube = (cube_dim / pdim).max(1);
        let rq_count = h.div_ceil(4) as u32;
        let cubes_x = rq_count.div_ceil(planes_per_cube).max(1);
        unsafe {
            moe_down_weighted_uprog24_vec4_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(cubes_x, batch as u32, 1),
                CubeDim::new_1d(cube_dim),
                down_hi.as_vec2_arg(),
                down_lo.as_vec2_arg(),
                down_sc.as_arg(),
                act_rot_scratch.as_vec4_arg(),
                top_idx.as_arg(),
                top_w.as_arg(),
                sh_buf.as_arg(),
                out.as_arg(),
                h as u32,
                d_ff as u32,
                k_used as u32,
                (dn_bp_stride / 2) as u32,
                dn_sc_stride as u32,
                has_shared,
                draft_hi_only,
            );
        }
        dev.record_launch();
        return;
    }
    unsafe {
        moe_down_weighted_uprog24_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(h.div_ceil(4) as u32, batch as u32, 1),
            CubeDim::new_1d(pdim),
            down_hi.as_arg(),
            down_lo.as_arg(),
            down_sc.as_arg(),
            act_rot_scratch.as_arg(),
            top_idx.as_arg(),
            top_w.as_arg(),
            sh_buf.as_arg(),
            out.as_arg(),
            h as u32,
            d_ff as u32,
            k_used as u32,
            dn_bp_stride as u32,
            dn_sc_stride as u32,
            has_shared,
        );
    }
    dev.record_launch();
}
/// Stage 2 for `U_PROG24` MoE: weighted `down` accumulation from FWHT-rotated `act_rot_scratch`.
#[allow(clippy::too_many_arguments)]
pub fn moe_stage2_uprog24(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: Option<&GpuBuffer>,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) {
    moe_stage2_uprog24_ex(
        dev,
        down_hi,
        down_lo,
        down_sc,
        act_rot_scratch,
        top_idx,
        top_w,
        shared_out,
        None,
        None,
        out,
        batch,
        h,
        d_ff,
        k_used,
        false,
    );
}
