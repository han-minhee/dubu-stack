use cubecl::prelude::*;

use crate::kernels::backend::{Device, GpuBuffer};

pub const ARGMAX_BLOCK_DIM: usize = 256;
pub const ARGMAX_MAX_STAGE1_CUBES: usize = 128;

#[cube]
fn tree_reduce_argmax(
    sh_val: &mut Shared<[f32]>,
    sh_idx: &mut Shared<[u32]>,
    tid: usize,
    cube_dim: usize,
) {
    let mut stride = cube_dim / 2usize;
    while stride > 0usize {
        if tid < stride {
            let rv = sh_val[tid + stride];
            let lv = sh_val[tid];
            let ri = sh_idx[tid + stride];
            let li = sh_idx[tid];
            if rv > lv || (rv == lv && ri < li) {
                sh_val[tid] = rv;
                sh_idx[tid] = ri;
            }
        }
        sync_cube();
        stride /= 2usize;
    }
}

/// Single-cube GPU argmax over `vocab_size` logits -> writes 1 `u32` token ID (2 KiB LDS tree reduction).
#[cube(launch_unchecked)]
fn argmax_f32_kernel(logits: &[f32], out_idx: &mut [u32], len: u32) {
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let len_u = len as usize;

    let mut best_val = f32::new(-1.0e30);
    let mut best_i = 0u32;
    let mut i = tid;
    while i < len_u {
        let v = logits[i];
        if v > best_val {
            best_val = v;
            best_i = i as u32;
        }
        i += cube_dim;
    }

    let mut sh_val = Shared::<[f32]>::new_slice(ARGMAX_BLOCK_DIM);
    let mut sh_idx = Shared::<[u32]>::new_slice(ARGMAX_BLOCK_DIM);
    sh_val[tid] = best_val;
    sh_idx[tid] = best_i;
    sync_cube();

    tree_reduce_argmax(&mut sh_val, &mut sh_idx, tid, cube_dim);

    if tid == 0usize {
        out_idx[0usize] = sh_idx[0usize];
    }
}

/// Single-cube GPU argmax over `len` logits -> writes `[max_val_bits, offset + max_idx]`.
#[cube(launch_unchecked)]
fn argmax_f32_val_idx_kernel(logits: &[f32], out_pair: &mut [u32], len: u32, idx_offset: u32) {
    let tid = UNIT_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let len_u = len as usize;

    let mut best_val = f32::new(-1.0e30);
    let mut best_i = 0u32;
    let mut i = tid;
    while i < len_u {
        let v = logits[i];
        if v > best_val {
            best_val = v;
            best_i = i as u32;
        }
        i += cube_dim;
    }

    let mut sh_val = Shared::<[f32]>::new_slice(ARGMAX_BLOCK_DIM);
    let mut sh_idx = Shared::<[u32]>::new_slice(ARGMAX_BLOCK_DIM);
    sh_val[tid] = best_val;
    sh_idx[tid] = best_i;
    sync_cube();

    tree_reduce_argmax(&mut sh_val, &mut sh_idx, tid, cube_dim);

    if tid == 0usize {
        out_pair[0usize] = u32::reinterpret(sh_val[0usize]);
        out_pair[1usize] = sh_idx[0usize] + idx_offset;
    }
}

/// Stage 1 of two-stage parallel GPU argmax across `[batch, len]` logits.
/// Dispatches `num_cubes` WGs per batch row (`CUBE_POS_Y = b`, `CUBE_POS_X = c`).
#[cube(launch_unchecked)]
fn argmax_f32_stage1_kernel(
    logits: &[f32],
    stage1_vals: &mut [f32],
    stage1_idxs: &mut [u32],
    len: u32,
    num_cubes: u32,
    seed: u32,
    inv_temp: f32,
    #[comptime] use_gumbel: bool,
) {
    let tid = UNIT_POS_X as usize;
    let cid = CUBE_POS_X as usize;
    let b = CUBE_POS_Y as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let n_cubes = num_cubes as usize;
    let len_u = len as usize;
    let row_off = b * len_u;
    let grid_stride = n_cubes * cube_dim;

    let mut best_val = f32::new(-1.0e30);
    let mut best_i = 0u32;
    let mut i = cid * cube_dim + tid;
    while i < len_u {
        let raw = logits[row_off + i];
        let v = if use_gumbel {
            // Deterministic Murmur-style integer hash -> uniform (0, 1) -> Gumbel(0, 1)
            let mut h = (i as u32) ^ seed ^ (b as u32);
            h ^= h >> 16u32;
            h = h * 0x7FEB_352Du32;
            h ^= h >> 15u32;
            h = h * 0x846C_A68Bu32;
            h ^= h >> 16u32;
            let u = (f32::cast_from(h & 0x00FF_FFFFu32) + 0.5f32) * (1.0f32 / 16777216.0f32);
            let g = -f32::ln(-f32::ln(u));
            raw * inv_temp + g
        } else {
            raw
        };
        if v > best_val {
            best_val = v;
            best_i = i as u32;
        }
        i += grid_stride;
    }

    let mut sh_val = Shared::<[f32]>::new_slice(ARGMAX_BLOCK_DIM);
    let mut sh_idx = Shared::<[u32]>::new_slice(ARGMAX_BLOCK_DIM);
    sh_val[tid] = best_val;
    sh_idx[tid] = best_i;
    sync_cube();

    tree_reduce_argmax(&mut sh_val, &mut sh_idx, tid, cube_dim);

    if tid == 0usize {
        let out_off = b * n_cubes + cid;
        stage1_vals[out_off] = sh_val[0usize];
        stage1_idxs[out_off] = sh_idx[0usize];
    }
}

/// Stage 2 of two-stage parallel GPU argmax: reduces `num_cubes` partials per batch row -> `out_idx[b]`.
#[cube(launch_unchecked)]
fn argmax_f32_stage2_kernel(
    stage1_vals: &[f32],
    stage1_idxs: &[u32],
    out_idx: &mut [u32],
    num_cubes: u32,
    #[comptime] write_val_idx_pair: bool,
) {
    let tid = UNIT_POS_X as usize;
    let b = CUBE_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let n_cubes = num_cubes as usize;
    let row_off = b * n_cubes;

    let mut best_val = f32::new(-1.0e30);
    let mut best_i = 0u32;
    let mut i = tid;
    while i < n_cubes {
        let v = stage1_vals[row_off + i];
        let idx = stage1_idxs[row_off + i];
        if v > best_val || (v == best_val && idx < best_i) {
            best_val = v;
            best_i = idx;
        }
        i += cube_dim;
    }

    let mut sh_val = Shared::<[f32]>::new_slice(ARGMAX_MAX_STAGE1_CUBES);
    let mut sh_idx = Shared::<[u32]>::new_slice(ARGMAX_MAX_STAGE1_CUBES);
    sh_val[tid] = best_val;
    sh_idx[tid] = best_i;
    sync_cube();

    tree_reduce_argmax(&mut sh_val, &mut sh_idx, tid, cube_dim);

    if tid == 0usize {
        if write_val_idx_pair {
            out_idx[b * 2usize] = u32::reinterpret(sh_val[0usize]);
            out_idx[b * 2usize + 1usize] = sh_idx[0usize];
        } else {
            out_idx[b] = sh_idx[0usize];
        }
    }
}

/// Pass 1 of atomic-free GPU candidate filtering: counts logits >= `max_logit - window` per WG.
#[cube(launch_unchecked)]
fn count_top_candidates_kernel(
    logits: &[f32],
    max_val_pair: &[u32],
    wg_counts: &mut [u32],
    len: u32,
    num_cubes: u32,
    window: f32,
) {
    let tid = UNIT_POS_X as usize;
    let cid = CUBE_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let n_cubes = num_cubes as usize;
    let len_u = len as usize;
    let grid_stride = n_cubes * cube_dim;
    let thresh = f32::reinterpret(max_val_pair[0usize]) - window;

    let mut cnt = 0u32;
    let mut i = cid * cube_dim + tid;
    while i < len_u {
        if logits[i] >= thresh {
            cnt += 1u32;
        }
        i += grid_stride;
    }

    let mut sh_cnt = Shared::<[u32]>::new_slice(ARGMAX_BLOCK_DIM);
    sh_cnt[tid] = cnt;
    sync_cube();

    let mut stride = cube_dim / 2usize;
    while stride > 0usize {
        if tid < stride {
            sh_cnt[tid] = sh_cnt[tid] + sh_cnt[tid + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    if tid == 0usize {
        wg_counts[cid] = sh_cnt[0usize];
    }
}

/// Pass 2 of atomic-free GPU candidate filtering: prefix-sums `wg_counts` into `wg_offsets` and writes `total`.
#[cube(launch_unchecked)]
fn prefix_sum_wg_counts_kernel(
    wg_counts: &[u32],
    wg_offsets: &mut [u32],
    total_out: &mut [u32],
    num_cubes: u32,
) {
    if UNIT_POS_X == 0u32 {
        let mut acc = 0u32;
        for c in 0..(num_cubes as usize) {
            wg_offsets[c] = acc;
            acc += wg_counts[c];
        }
        total_out[0usize] = acc;
    }
}

/// Pass 3 of atomic-free GPU candidate filtering: scatters `(token_id, logit)` pairs >= `max_logit - window`.
#[cube(launch_unchecked)]
fn scatter_top_candidates_kernel(
    logits: &[f32],
    max_val_pair: &[u32],
    wg_offsets: &[u32],
    cand_ids: &mut [u32],
    cand_vals: &mut [f32],
    len: u32,
    num_cubes: u32,
    max_cands: u32,
    window: f32,
) {
    let tid = UNIT_POS_X as usize;
    let cid = CUBE_POS_X as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let n_cubes = num_cubes as usize;
    let len_u = len as usize;
    let grid_stride = n_cubes * cube_dim;
    let thresh = f32::reinterpret(max_val_pair[0usize]) - window;
    let base_off = wg_offsets[cid] as usize;
    let cap = max_cands as usize;

    let mut sh_flag = Shared::<[u32]>::new_slice(ARGMAX_BLOCK_DIM);
    let mut wg_cursor = base_off;

    let mut base_i = cid * cube_dim;
    while base_i < len_u {
        let i = base_i + tid;
        let hit = i < len_u && logits[i] >= thresh;
        sh_flag[tid] = select(hit, 1u32, 0u32);
        sync_cube();

        // Compute exclusive prefix in shared memory (only 256 threads, deterministic).
        if tid == 0usize {
            let mut run = 0u32;
            for t in 0..cube_dim {
                let f = sh_flag[t];
                sh_flag[t] = run;
                run += f;
            }
        }
        sync_cube();

        let local_off = sh_flag[tid] as usize;
        if hit {
            let dst = wg_cursor + local_off;
            if dst < cap {
                cand_ids[dst] = i as u32;
                cand_vals[dst] = logits[i];
            }
        }
        // Advance wg_cursor by total hits in this tile: last thread's prefix + its own hit.
        let last_off = sh_flag[cube_dim - 1usize] as usize;
        let last_i = base_i + cube_dim - 1usize;
        let last_hit = if last_i < len_u && logits[last_i] >= thresh {
            1usize
        } else {
            0usize
        };
        wg_cursor += last_off + last_hit;
        sync_cube();

        base_i += grid_stride;
    }
}

/// Write a single `u32` element `dst[idx] = val` without host buffer allocation.
#[cube(launch_unchecked)]
fn write_u32_at_kernel(dst: &mut [u32], idx: u32, val: u32) {
    if UNIT_POS_X == 0u32 {
        dst[idx as usize] = val;
    }
}

/// Elementwise vector scale-accumulate: `dst[i] += weight * src[i]` (used for MoE expert combining).
#[cube(launch_unchecked)]
fn scale_add_f32_kernel(dst: &mut [f32], src: &[f32], weight: f32, len: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (len as usize) {
        dst[idx] = dst[idx] + weight * src[idx];
    }
}

#[cube(launch_unchecked)]
fn zero_f32_kernel(dst: &mut [f32], len: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (len as usize) {
        dst[idx] = 0.0f32;
    }
}

#[cube(launch_unchecked)]
fn copy_u32_range_kernel(src: &[u32], dst: &mut [u32], src_off: u32, dst_off: u32, len: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (len as usize) {
        dst[(dst_off as usize) + idx] = src[(src_off as usize) + idx];
    }
}

pub fn argmax_f32(dev: &Device, logits: &GpuBuffer, out_idx: &GpuBuffer, len: usize) {
    let cube_dim = dev.cube_dim_1d(ARGMAX_BLOCK_DIM as u32);
    unsafe {
        argmax_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            logits.as_arg(),
            out_idx.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
}

pub fn argmax_f32_val_idx(
    dev: &Device,
    logits: &GpuBuffer,
    out_pair: &GpuBuffer,
    len: usize,
    idx_offset: usize,
) {
    let cube_dim = dev.cube_dim_1d(ARGMAX_BLOCK_DIM as u32);
    unsafe {
        argmax_f32_val_idx_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(cube_dim),
            logits.as_arg(),
            out_pair.as_arg(),
            len as u32,
            idx_offset as u32,
        );
    }
    dev.record_launch();
}

#[allow(clippy::too_many_arguments)]
fn argmax_f32_batch_inner(
    dev: &Device,
    logits: &GpuBuffer,
    stage1_vals: &GpuBuffer,
    stage1_idxs: &GpuBuffer,
    out_buf: &GpuBuffer,
    batch: usize,
    len: usize,
    write_val_idx_pair: bool,
) {
    if batch == 0 || len == 0 {
        return;
    }
    if crate::kernels::metal::metal_argmax_f32_vec4(
        dev,
        logits,
        stage1_vals,
        stage1_idxs,
        out_buf,
        batch,
        len,
        write_val_idx_pair,
    ) {
        return;
    }
    let max_cubes_by_scratch = (stage1_vals.len / batch)
        .min(stage1_idxs.len / batch)
        .min(ARGMAX_MAX_STAGE1_CUBES);
    let num_cubes = len
        .div_ceil(ARGMAX_BLOCK_DIM * 4)
        .clamp(1, max_cubes_by_scratch.max(1)) as u32;
    if num_cubes <= 1 && batch == 1 {
        if write_val_idx_pair {
            argmax_f32_val_idx(dev, logits, out_buf, len, 0);
        } else {
            argmax_f32(dev, logits, out_buf, len);
        }
        return;
    }
    unsafe {
        argmax_f32_stage1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(num_cubes, batch as u32, 1),
            CubeDim::new_1d(dev.cube_dim_1d(ARGMAX_BLOCK_DIM as u32)),
            logits.as_arg(),
            stage1_vals.as_arg(),
            stage1_idxs.as_arg(),
            len as u32,
            num_cubes,
            0u32,
            1.0f32,
            false,
        );
        argmax_f32_stage2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(dev.cube_dim_1d(ARGMAX_MAX_STAGE1_CUBES as u32)),
            stage1_vals.as_arg(),
            stage1_idxs.as_arg(),
            out_buf.as_arg(),
            num_cubes,
            write_val_idx_pair,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Two-stage parallel GPU argmax across `batch` rows of `[len]` logits -> `out_idx[0..batch]`.
#[allow(clippy::too_many_arguments)]
pub fn argmax_f32_batch_with_scratch(
    dev: &Device,
    logits: &GpuBuffer,
    stage1_vals: &GpuBuffer,
    stage1_idxs: &GpuBuffer,
    out_idx: &GpuBuffer,
    batch: usize,
    len: usize,
) {
    argmax_f32_batch_inner(
        dev,
        logits,
        stage1_vals,
        stage1_idxs,
        out_idx,
        batch,
        len,
        false,
    );
}

/// Two-stage parallel GPU argmax across `batch` rows returning `[val_bits, idx]` `u32` pairs per row
/// (`out_pairs.len >= batch * 2`) for distributed TP vocab-sharded verification.
#[allow(clippy::too_many_arguments)]
pub fn argmax_f32_batch_val_idx_with_scratch(
    dev: &Device,
    logits: &GpuBuffer,
    stage1_vals: &GpuBuffer,
    stage1_idxs: &GpuBuffer,
    out_pairs: &GpuBuffer,
    batch: usize,
    len: usize,
) {
    argmax_f32_batch_inner(
        dev,
        logits,
        stage1_vals,
        stage1_idxs,
        out_pairs,
        batch,
        len,
        true,
    );
}

/// GPU-side temperature + Gumbel-max sampling (`top_k == 0 && top_p >= 1.0`), transferring only 4 bytes.
#[allow(clippy::too_many_arguments)]
pub fn sample_gumbel_argmax_f32(
    dev: &Device,
    logits: &GpuBuffer,
    stage1_vals: &GpuBuffer,
    stage1_idxs: &GpuBuffer,
    out_idx: &GpuBuffer,
    len: usize,
    temperature: f32,
    seed: u32,
) {
    let max_cubes_by_scratch = stage1_vals
        .len
        .min(stage1_idxs.len)
        .min(ARGMAX_MAX_STAGE1_CUBES);
    let num_cubes = len
        .div_ceil(ARGMAX_BLOCK_DIM * 4)
        .clamp(1, max_cubes_by_scratch.max(1)) as u32;
    let inv_temp = 1.0f32 / temperature.max(1e-5);
    unsafe {
        argmax_f32_stage1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(num_cubes, 1, 1),
            CubeDim::new_1d(dev.cube_dim_1d(ARGMAX_BLOCK_DIM as u32)),
            logits.as_arg(),
            stage1_vals.as_arg(),
            stage1_idxs.as_arg(),
            len as u32,
            num_cubes,
            seed,
            inv_temp,
            true,
        );
        argmax_f32_stage2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(dev.cube_dim_1d(ARGMAX_MAX_STAGE1_CUBES as u32)),
            stage1_vals.as_arg(),
            stage1_idxs.as_arg(),
            out_idx.as_arg(),
            num_cubes,
            false,
        );
    }
    dev.record_launch();
    dev.record_launch();
}

/// Filter GPU logits within `[max_logit - window, max_logit]` into compact `(cand_ids, cand_vals)`.
/// Returns `Some(count)` if `count <= max_cands` (avoiding copying full vocab logits to CPU),
/// or `None` if more than `max_cands` logits fell inside the window.
#[allow(clippy::too_many_arguments)]
pub fn filter_top_candidates_f32(
    dev: &Device,
    logits: &GpuBuffer,
    stage1_vals: &GpuBuffer,
    stage1_idxs: &GpuBuffer,
    max_val_pair: &GpuBuffer,
    wg_counts: &GpuBuffer,
    wg_offsets: &GpuBuffer,
    cand_total: &GpuBuffer,
    cand_ids: &GpuBuffer,
    cand_vals: &GpuBuffer,
    len: usize,
    window: f32,
) -> crate::kernels::Result<Option<usize>> {
    let max_cands = cand_ids.len.min(cand_vals.len);
    let num_cubes_1 = len
        .div_ceil(ARGMAX_BLOCK_DIM * 4)
        .clamp(1, stage1_vals.len.min(ARGMAX_MAX_STAGE1_CUBES)) as u32;
    let filter_cubes = wg_counts.len.min(wg_offsets.len).min(64).max(1) as u32;
    unsafe {
        argmax_f32_stage1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(num_cubes_1, 1, 1),
            CubeDim::new_1d(dev.cube_dim_1d(ARGMAX_BLOCK_DIM as u32)),
            logits.as_arg(),
            stage1_vals.as_arg(),
            stage1_idxs.as_arg(),
            len as u32,
            num_cubes_1,
            0u32,
            1.0f32,
            false,
        );
        argmax_f32_stage2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(dev.cube_dim_1d(ARGMAX_MAX_STAGE1_CUBES as u32)),
            stage1_vals.as_arg(),
            stage1_idxs.as_arg(),
            max_val_pair.as_arg(),
            num_cubes_1,
            true,
        );
        count_top_candidates_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(filter_cubes, 1, 1),
            CubeDim::new_1d(dev.cube_dim_1d(ARGMAX_BLOCK_DIM as u32)),
            logits.as_arg(),
            max_val_pair.as_arg(),
            wg_counts.as_arg(),
            len as u32,
            filter_cubes,
            window,
        );
        prefix_sum_wg_counts_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            wg_counts.as_arg(),
            wg_offsets.as_arg(),
            cand_total.as_arg(),
            filter_cubes,
        );
    }
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();
    dev.record_launch();

    let total = dev.read_u32(cand_total)?[0] as usize;
    if total == 0 || total > max_cands {
        return Ok(None);
    }

    unsafe {
        scatter_top_candidates_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(filter_cubes, 1, 1),
            CubeDim::new_1d(dev.cube_dim_1d(ARGMAX_BLOCK_DIM as u32)),
            logits.as_arg(),
            max_val_pair.as_arg(),
            wg_offsets.as_arg(),
            cand_ids.as_arg(),
            cand_vals.as_arg(),
            len as u32,
            filter_cubes,
            max_cands as u32,
            window,
        );
    }
    dev.record_launch();
    Ok(Some(total))
}

pub fn write_u32_at(dev: &Device, dst: &GpuBuffer, idx: usize, val: u32) {
    unsafe {
        write_u32_at_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            dst.as_arg(),
            idx as u32,
            val,
        );
    }
    dev.record_launch();
}

pub fn scale_add_f32(dev: &Device, dst: &GpuBuffer, src: &GpuBuffer, weight: f32, len: usize) {
    let cube_dim = 256u32;
    let cubes = (len as u32).div_ceil(cube_dim);
    unsafe {
        scale_add_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            dst.as_arg(),
            src.as_arg(),
            weight,
            len as u32,
        );
    }
    dev.record_launch();
}

pub fn zero_f32(dev: &Device, dst: &GpuBuffer, len: usize) {
    let cube_dim = 256u32;
    let cubes = (len as u32).div_ceil(cube_dim);
    unsafe {
        zero_f32_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            dst.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
}

pub fn copy_u32_range(
    dev: &Device,
    src: &GpuBuffer,
    dst: &GpuBuffer,
    src_off: usize,
    dst_off: usize,
    len: usize,
) {
    if len == 0 {
        return;
    }
    let cube_dim = 256u32;
    let cubes = (len as u32).div_ceil(cube_dim);
    unsafe {
        copy_u32_range_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            src.as_arg(),
            dst.as_arg(),
            src_off as u32,
            dst_off as u32,
            len as u32,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
fn copy_rows_strided_2d_kernel(
    src: &[f32],
    dst: &mut [f32],
    batch: u32,
    c_rows: u32,
    total_rows: u32,
    row_off: u32,
) {
    let tid = (CUBE_POS_X as usize) * (CUBE_DIM_X as usize) + (UNIT_POS_X as usize);
    let c_u = c_rows as usize;
    let total_elems = (batch as usize) * c_u;
    if tid < total_elems {
        let b = tid / c_u;
        let r = tid % c_u;
        dst[b * (total_rows as usize) + (row_off as usize) + r] = src[tid];
    }
}

/// Scatter `[batch, c_rows]` row-major chunks into `[batch, total_rows]` starting at column `row_off`.
pub fn copy_rows_strided_2d(
    dev: &Device,
    src: &GpuBuffer,
    dst: &GpuBuffer,
    batch: usize,
    c_rows: usize,
    total_rows: usize,
    row_off: usize,
) {
    let total_elems = batch * c_rows;
    if total_elems == 0 {
        return;
    }
    let cube_dim = 256u32;
    let cubes = (total_elems as u32).div_ceil(cube_dim);
    unsafe {
        copy_rows_strided_2d_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(cube_dim),
            src.as_arg(),
            dst.as_arg(),
            batch as u32,
            c_rows as u32,
            total_rows as u32,
            row_off as u32,
        );
    }
    dev.record_launch();
}
