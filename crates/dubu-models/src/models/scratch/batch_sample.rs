//! Batched multi-slot GPU sampling kernels (`B = 1..=MAX_DECODE_BATCH`) avoiding `[B, vocab]`
//! full-vocabulary CPU readback on `temperature > 0` decode batches.

use cubecl::prelude::*;

use dubu_kernels::kernels::backend::{Device, GpuBuffer};
use dubu_kernels::kernels::sampling::{self, ARGMAX_BLOCK_DIM, ARGMAX_MAX_STAGE1_CUBES};

/// Number of workgroups per batch slot for batched GPU top-candidate window filtering.
pub const BATCH_SAMPLE_FILTER_CUBES: usize = 32;
/// Maximum candidate `(token_id, logit)` pairs stored per `(slot, workgroup)` tile
/// (`32 * 16 = 512` candidate slots per sequence; `264 KiB` total readback at `B = 64`).
pub const BATCH_SAMPLE_CAP_PER_CUBE: usize = 16;

/// Output of [`batch_filter_top_candidates_f32`].
pub struct BatchCandidateFilterOutput {
    /// Exact greedy argmax token ID for every slot `0..batch`.
    pub max_ids: Vec<u32>,
    /// Per-slot filtered `(token_id, logit)` candidates for slots requested with `window >= 0.0`.
    /// `Some(pairs)` means zero workgroup overflow across the full vocabulary; `None` means the
    /// slot was skipped (`window < 0.0`) or overflowed `BATCH_SAMPLE_CAP_PER_CUBE` in some tile
    /// and must fall back to full-row logits.
    pub candidates: Vec<Option<Vec<(u32, f32)>>>,
}

#[cube]
fn batch_tree_reduce_argmax(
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

/// Stage 1 of batched per-slot Gumbel-max / greedy argmax across `[batch, len]` logits.
/// Slots with `inv_temps[b] <= 0.0` perform exact greedy argmax; slots with `inv_temps[b] > 0.0`
/// perform exact temperature + Gumbel-max sampling using `seeds[b]`.
#[cube(launch_unchecked)]
fn batch_gumbel_argmax_stage1_kernel(
    logits: &[f32],
    inv_temps: &[f32],
    seeds: &[u32],
    stage1_vals: &mut [f32],
    stage1_idxs: &mut [u32],
    len: u32,
    num_cubes: u32,
) {
    let tid = UNIT_POS_X as usize;
    let cid = CUBE_POS_X as usize;
    let b = CUBE_POS_Y as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let n_cubes = num_cubes as usize;
    let len_u = len as usize;
    let row_off = b * len_u;
    let grid_stride = n_cubes * cube_dim;
    let inv_temp = inv_temps[b];
    let seed = seeds[b];
    let use_gumbel = inv_temp > 0.0f32;

    let mut best_val = f32::new(-1.0e30);
    let mut best_i = 0u32;
    let mut i = cid * cube_dim + tid;
    while i < len_u {
        let raw = logits[row_off + i];
        let v = if use_gumbel {
            let mut h = (i as u32) ^ seed ^ (b as u32);
            h ^= h >> 16u32;
            h *= 0x7FEB_352Du32;
            h ^= h >> 15u32;
            h *= 0x846C_A68Bu32;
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

    batch_tree_reduce_argmax(&mut sh_val, &mut sh_idx, tid, cube_dim);

    if tid == 0usize {
        let out_off = b * n_cubes + cid;
        stage1_vals[out_off] = sh_val[0usize];
        stage1_idxs[out_off] = sh_idx[0usize];
    }
}

/// Stage 2 of batched per-slot Gumbel-max / greedy argmax: reduces `num_cubes` partials per slot.
#[cube(launch_unchecked)]
fn batch_gumbel_argmax_stage2_kernel(
    stage1_vals: &[f32],
    stage1_idxs: &[u32],
    out_idx: &mut [u32],
    num_cubes: u32,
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

    batch_tree_reduce_argmax(&mut sh_val, &mut sh_idx, tid, cube_dim);

    if tid == 0usize {
        out_idx[b] = sh_idx[0usize];
    }
}

/// Single-pass atomic-free batched GPU candidate filter: for each `(slot b, tile cid)`, collects
/// up to `BATCH_SAMPLE_CAP_PER_CUBE` `(token_id, logit)` pairs satisfying
/// `logit >= max_val[b] - windows[b]` directly into tile-local slots without a prefix-sum pass.
/// Records the exact total tile match count in `wg_counts[b * num_cubes + cid]` so the host can
/// detect any tile overflow (`count > BATCH_SAMPLE_CAP_PER_CUBE`) per slot.
#[cube(launch_unchecked)]
fn batch_filter_top_candidates_kernel(
    logits: &[f32],
    max_val_pairs: &[u32],
    windows: &[f32],
    wg_counts: &mut [u32],
    cand_ids: &mut [u32],
    cand_vals: &mut [f32],
    len: u32,
    num_cubes: u32,
) {
    let tid = UNIT_POS_X as usize;
    let cid = CUBE_POS_X as usize;
    let b = CUBE_POS_Y as usize;
    let cube_dim = CUBE_DIM_X as usize;
    let n_cubes = num_cubes as usize;
    let len_u = len as usize;
    let tile_id = b * n_cubes + cid;
    let win = windows[b];

    if win < 0.0f32 {
        if tid == 0usize {
            wg_counts[tile_id] = 0u32;
        }
    } else {
        let row_off = b * len_u;
        let grid_stride = n_cubes * cube_dim;
        let thresh = f32::reinterpret(max_val_pairs[b * 2usize]) - win;
        let cap = BATCH_SAMPLE_CAP_PER_CUBE;
        let tile_out_base = tile_id * cap;

        let mut sh_flag = Shared::<[u32]>::new_slice(ARGMAX_BLOCK_DIM);
        let mut wg_cursor = 0usize;

        let mut base_i = cid * cube_dim;
        while base_i < len_u {
            let i = base_i + tid;
            let hit = i < len_u && logits[row_off + i] >= thresh;
            sh_flag[tid] = select(hit, 1u32, 0u32);
            sync_cube();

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
                    cand_ids[tile_out_base + dst] = i as u32;
                    cand_vals[tile_out_base + dst] = logits[row_off + i];
                }
            }
            let last_off = sh_flag[cube_dim - 1usize] as usize;
            let last_i = base_i + cube_dim - 1usize;
            let last_hit = if last_i < len_u && logits[row_off + last_i] >= thresh {
                1usize
            } else {
                0usize
            };
            wg_cursor += last_off + last_hit;
            sync_cube();

            base_i += grid_stride;
        }

        if tid == 0usize {
            wg_counts[tile_id] = wg_cursor as u32;
        }
    }
}

/// Batched GPU-side per-slot greedy (`inv_temps[b] <= 0.0`) + temperature/Gumbel-max
/// (`inv_temps[b] > 0.0`) sampling across `[batch, vocab_size]` logits.
/// Transfers only `batch * 4` bytes back to CPU (`256 B` at `B = 64`).
#[allow(clippy::too_many_arguments)]
pub fn batch_gumbel_argmax_f32(
    dev: &Device,
    logits: &GpuBuffer,
    inv_temps_buf: &GpuBuffer,
    seeds_buf: &GpuBuffer,
    stage1_vals: &GpuBuffer,
    stage1_idxs: &GpuBuffer,
    out_idx: &GpuBuffer,
    inv_temps: &[f32],
    seeds: &[u32],
    len: usize,
) -> dubu_kernels::kernels::Result<Vec<u32>> {
    let batch = inv_temps.len();
    if batch == 0 || len == 0 {
        return Ok(Vec::new());
    }
    debug_assert_eq!(batch, seeds.len());
    dev.write_f32_inplace(inv_temps_buf, inv_temps);
    dev.write_u32(seeds_buf, seeds);

    let is_cpu = dev.profile.backend_name == "cpu";
    let cube_dim1 = if is_cpu {
        1u32
    } else {
        dev.cube_dim_1d(ARGMAX_BLOCK_DIM as u32)
    };
    let cube_dim2 = if is_cpu {
        1u32
    } else {
        dev.cube_dim_1d(ARGMAX_MAX_STAGE1_CUBES as u32)
    };
    let max_cubes_by_scratch = (stage1_vals.len / batch)
        .min(stage1_idxs.len / batch)
        .min(ARGMAX_MAX_STAGE1_CUBES);
    let num_cubes = if is_cpu {
        1u32
    } else {
        len.div_ceil(ARGMAX_BLOCK_DIM * 4)
            .clamp(1, max_cubes_by_scratch.max(1)) as u32
    };

    unsafe {
        batch_gumbel_argmax_stage1_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(num_cubes, batch as u32, 1),
            CubeDim::new_1d(cube_dim1),
            logits.as_arg(),
            inv_temps_buf.as_arg(),
            seeds_buf.as_arg(),
            stage1_vals.as_arg(),
            stage1_idxs.as_arg(),
            len as u32,
            num_cubes,
        );
        batch_gumbel_argmax_stage2_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(cube_dim2),
            stage1_vals.as_arg(),
            stage1_idxs.as_arg(),
            out_idx.as_arg(),
            num_cubes,
        );
    }
    dev.record_launch();
    dev.record_launch();

    let ids = dev.read_u32(out_idx)?;
    Ok(ids[..batch].to_vec())
}

/// Single-thread-per-slot barrier-free argmax `(max_val_bits, max_idx)` for `cubecl-cpu`
/// to avoid 256-thread `sync_cube()` oversubscription on CPU test backends.
#[cube(launch_unchecked)]
fn batch_argmax_val_idx_cpu_kernel(logits: &[f32], out_pairs: &mut [u32], len: u32) {
    let b = CUBE_POS_X as usize;
    let len_u = len as usize;
    let row_off = b * len_u;
    let mut best_val = f32::new(-1.0e30);
    let mut best_i = 0u32;
    for i in 0..len_u {
        let v = logits[row_off + i];
        if v > best_val {
            best_val = v;
            best_i = i as u32;
        }
    }
    out_pairs[b * 2usize] = u32::reinterpret(best_val);
    out_pairs[b * 2usize + 1usize] = best_i;
}

/// Barrier-free CPU-backend batched argmax (`CubeDim(1)` per slot) avoiding 256-thread spin barriers.
pub fn batch_argmax_cpu_f32(
    dev: &Device,
    logits: &GpuBuffer,
    out_pairs: &GpuBuffer,
    batch: usize,
    len: usize,
) -> dubu_kernels::kernels::Result<Vec<u32>> {
    if batch == 0 || len == 0 {
        return Ok(Vec::new());
    }
    unsafe {
        batch_argmax_val_idx_cpu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, 1, 1),
            CubeDim::new_1d(1),
            logits.as_arg(),
            out_pairs.as_arg(),
            len as u32,
        );
    }
    dev.record_launch();
    let pairs = dev.read_u32(out_pairs)?;
    Ok((0..batch).map(|b| pairs[b * 2 + 1]).collect())
}

/// Batched GPU top-candidate window filter across `[batch, vocab_size]` logits.
///
/// Computes exact per-slot greedy argmax `(max_val, max_idx)` for all `batch` slots and filters
/// candidates within `[max_val[b] - windows[b], max_val[b]]` for every slot where `windows[b] >= 0.0`.
#[allow(clippy::too_many_arguments)]
pub fn batch_filter_top_candidates_f32(
    dev: &Device,
    logits: &GpuBuffer,
    stage1_vals: &GpuBuffer,
    stage1_idxs: &GpuBuffer,
    max_val_pairs: &GpuBuffer,
    windows_buf: &GpuBuffer,
    wg_counts: &GpuBuffer,
    cand_ids: &GpuBuffer,
    cand_vals: &GpuBuffer,
    windows: &[f32],
    len: usize,
) -> dubu_kernels::kernels::Result<BatchCandidateFilterOutput> {
    let batch = windows.len();
    if batch == 0 || len == 0 {
        return Ok(BatchCandidateFilterOutput {
            max_ids: Vec::new(),
            candidates: Vec::new(),
        });
    }

    let is_cpu = dev.profile.backend_name == "cpu";
    if is_cpu {
        unsafe {
            batch_argmax_val_idx_cpu_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(batch as u32, 1, 1),
                CubeDim::new_1d(1),
                logits.as_arg(),
                max_val_pairs.as_arg(),
                len as u32,
            );
        }
        dev.record_launch();
    } else {
        sampling::argmax_f32_batch_val_idx_with_scratch(
            dev,
            logits,
            stage1_vals,
            stage1_idxs,
            max_val_pairs,
            batch,
            len,
        );
    }

    let any_window = windows.iter().any(|&w| w >= 0.0);
    if !any_window {
        let pairs = dev.read_u32(max_val_pairs)?;
        let max_ids = (0..batch).map(|b| pairs[b * 2 + 1]).collect();
        return Ok(BatchCandidateFilterOutput {
            max_ids,
            candidates: vec![None; batch],
        });
    }

    dev.write_f32_inplace(windows_buf, windows);
    let cube_dim = if is_cpu {
        1u32
    } else {
        dev.cube_dim_1d(ARGMAX_BLOCK_DIM as u32)
    };
    let filter_cubes = BATCH_SAMPLE_FILTER_CUBES
        .min(wg_counts.len / batch)
        .min(cand_ids.len / (batch * BATCH_SAMPLE_CAP_PER_CUBE))
        .min(cand_vals.len / (batch * BATCH_SAMPLE_CAP_PER_CUBE))
        .max(1);

    unsafe {
        batch_filter_top_candidates_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(filter_cubes as u32, batch as u32, 1),
            CubeDim::new_1d(cube_dim),
            logits.as_arg(),
            max_val_pairs.as_arg(),
            windows_buf.as_arg(),
            wg_counts.as_arg(),
            cand_ids.as_arg(),
            cand_vals.as_arg(),
            len as u32,
            filter_cubes as u32,
        );
    }
    dev.record_launch();

    let pairs_raw = dev.read_u32(max_val_pairs)?;
    let counts_raw = dev.read_u32(wg_counts)?;
    let ids_raw = dev.read_u32(cand_ids)?;
    let vals_raw = dev.read_f32(cand_vals)?;

    let mut max_ids = Vec::with_capacity(batch);
    let mut candidates = Vec::with_capacity(batch);
    for (b, &win) in windows.iter().enumerate() {
        max_ids.push(pairs_raw[b * 2 + 1]);
        if win < 0.0 {
            candidates.push(None);
            continue;
        }
        let mut overflow = false;
        let mut total = 0usize;
        for c in 0..filter_cubes {
            let cnt = counts_raw[b * filter_cubes + c] as usize;
            if cnt > BATCH_SAMPLE_CAP_PER_CUBE {
                overflow = true;
                break;
            }
            total += cnt;
        }
        if overflow || total == 0 {
            candidates.push(None);
            continue;
        }
        let mut slot_pairs = Vec::with_capacity(total);
        for c in 0..filter_cubes {
            let tile_id = b * filter_cubes + c;
            let cnt = counts_raw[tile_id] as usize;
            let base = tile_id * BATCH_SAMPLE_CAP_PER_CUBE;
            for k in 0..cnt {
                slot_pairs.push((ids_raw[base + k], vals_raw[base + k]));
            }
        }
        candidates.push(Some(slot_pairs));
    }

    Ok(BatchCandidateFilterOutput {
        max_ids,
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_kernels::kernels::BackendPreference;

    #[test]
    fn batch_gumbel_argmax_matches_cpu_reference_up_to_batch64() {
        let dev = Device::init(BackendPreference::Auto).expect("device");
        let vocab = 128usize;
        let batch = 64usize;
        let mut host_logits = vec![0.0f32; batch * vocab];
        let mut expected_greedy = Vec::with_capacity(batch);
        let mut inv_temps = Vec::with_capacity(batch);
        let mut seeds = Vec::with_capacity(batch);

        for b in 0..batch {
            let peak = (b * 7 + 5) % vocab;
            for v in 0..vocab {
                host_logits[b * vocab + v] = -3.0 + ((v * 13 + b * 3) % 17) as f32 * 0.1;
            }
            host_logits[b * vocab + peak] = 12.0;
            expected_greedy.push(peak as u32);
            if b % 2 == 0 {
                inv_temps.push(0.0);
                seeds.push(0);
            } else {
                // Sharp peak at `peak` (delta > 12) still wins with high probability, while
                // testing the Gumbel branch executes cleanly across all 64 slots.
                inv_temps.push(1.0 / 0.8);
                seeds.push(0xA5A5_0000u32 ^ (b as u32));
            }
        }

        let logits_buf = dev.create_f32(&host_logits);
        let inv_buf = dev.empty_f32(batch);
        let seed_buf = dev.empty_u32(batch);
        let s1_vals = dev.empty_f32(batch * ARGMAX_MAX_STAGE1_CUBES);
        let s1_idxs = dev.empty_u32(batch * ARGMAX_MAX_STAGE1_CUBES);
        let out_idx = dev.empty_u32(batch * 2);

        let ids = batch_gumbel_argmax_f32(
            &dev,
            &logits_buf,
            &inv_buf,
            &seed_buf,
            &s1_vals,
            &s1_idxs,
            &out_idx,
            &inv_temps,
            &seeds,
            vocab,
        )
        .expect("batch_gumbel_argmax_f32");
        assert_eq!(ids.len(), batch);
        for b in 0..batch {
            assert!((ids[b] as usize) < vocab);
            if b % 2 == 0 {
                assert_eq!(ids[b], expected_greedy[b], "greedy slot {b} mismatch");
            }
        }
    }

    #[test]
    fn batch_filter_top_candidates_matches_exact_cpu_window_and_overflow() {
        let dev = Device::init(BackendPreference::Auto).expect("device");
        let vocab = 1024usize;
        let batch = 64usize;
        let mut host_logits = vec![-20.0f32; batch * vocab];
        let mut windows = vec![-1.0f32; batch];

        // Slot 0: greedy only (window < 0)
        host_logits[17] = 9.5;
        // Slots 1..=62: sparse top candidates within window (exact capture, zero overflow)
        windows[1..63].fill(5.0);
        for b in 1..63 {
            let base = b * vocab;
            let p0 = (b * 3) % vocab;
            let p1 = (b * 3 + 37) % vocab;
            let p2 = (b * 3 + 111) % vocab;
            host_logits[base + p0] = 10.0;
            host_logits[base + p1] = 8.5;
            host_logits[base + p2] = 6.0;
        }
        // Slot 63: completely flat logits -> triggers per-slot tile overflow -> None fallback
        for v in 0..vocab {
            host_logits[63 * vocab + v] = 5.0;
        }
        windows[63] = 2.0;

        let logits_buf = dev.create_f32(&host_logits);
        let s1_vals = dev.empty_f32(batch * ARGMAX_MAX_STAGE1_CUBES);
        let s1_idxs = dev.empty_u32(batch * ARGMAX_MAX_STAGE1_CUBES);
        let max_pairs = dev.empty_u32(batch * 2);
        let win_buf = dev.empty_f32(batch);
        let wg_counts = dev.empty_u32(batch * BATCH_SAMPLE_FILTER_CUBES);
        let cand_ids = dev.empty_u32(batch * BATCH_SAMPLE_FILTER_CUBES * BATCH_SAMPLE_CAP_PER_CUBE);
        let cand_vals =
            dev.empty_f32(batch * BATCH_SAMPLE_FILTER_CUBES * BATCH_SAMPLE_CAP_PER_CUBE);

        let res = batch_filter_top_candidates_f32(
            &dev,
            &logits_buf,
            &s1_vals,
            &s1_idxs,
            &max_pairs,
            &win_buf,
            &wg_counts,
            &cand_ids,
            &cand_vals,
            &windows,
            vocab,
        )
        .expect("batch_filter_top_candidates_f32");

        assert_eq!(res.max_ids[0], 17);
        assert!(res.candidates[0].is_none());
        for b in 1..63 {
            let p0 = ((b * 3) % vocab) as u32;
            let p1 = ((b * 3 + 37) % vocab) as u32;
            let p2 = ((b * 3 + 111) % vocab) as u32;
            assert_eq!(res.max_ids[b], p0);
            let mut got = res.candidates[b]
                .clone()
                .unwrap_or_else(|| panic!("slot {b} unexpectedly overflowed"));
            got.sort_by_key(|&(id, _)| id);
            let mut exp = vec![(p0, 10.0f32), (p1, 8.5f32), (p2, 6.0f32)];
            exp.sort_by_key(|&(id, _)| id);
            assert_eq!(got, exp, "slot {b} candidate mismatch");
        }
        assert!(
            res.candidates[63].is_none(),
            "flat distribution slot 63 must signal overflow fallback"
        );
    }
}
