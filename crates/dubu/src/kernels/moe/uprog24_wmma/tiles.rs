use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};

#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_swiglu_tile_elem(
    tile_meta: &[u32],
    sh_out: &Shared<[f32]>,
    act_out: &mut [f32],
    tm: usize,
    sh_base: usize,
    m_off: usize,
    out_row_base: usize,
    cnt: usize,
    dff_u: usize,
    ku: usize,
    lane: usize,
    e: usize,
    gv: f32,
    alpha: f32,
    limit: f32,
) {
    let idx = lane + e * 32usize;
    let lm = m_off + (idx / 16usize);
    let gr = out_row_base + (idx % 16usize);
    if lm < cnt && gr < dff_u {
        let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + lm * 2usize] as usize);
        act_out[sl * dff_u + gr] = swiglu_oai_val(gv, sh_out[sh_base + idx], alpha, limit);
    }
}
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_swiglu_splitk_elem(
    tile_meta: &[u32],
    sh_out: &mut Shared<[f32]>,
    act_out: &mut [f32],
    tm: usize,
    p_lo: usize,
    p_hi: usize,
    out_row_base: usize,
    cnt: usize,
    dff_u: usize,
    ku: usize,
    lane: usize,
    e: usize,
    gv: f32,
    alpha: f32,
    limit: f32,
    #[comptime] act_kind: u32,
) {
    let idx = lane + e * 32usize;
    let lm = idx / 16usize;
    let gr = out_row_base + (idx % 16usize);
    if lm < cnt && gr < dff_u {
        let sl = (tile_meta[tm + 2usize + lm * 2usize] as usize) * ku
            + (tile_meta[tm + 3usize + lm * 2usize] as usize);
        let uv = sh_out[p_lo + idx] + sh_out[p_hi + idx];
        act_out[sl * dff_u + gr] = moe_act_val(gv, uv, alpha, limit, act_kind);
    }
}
/// Builds up to 16-slot expert tile metadata directly on GPU (`CubeDim=256`, 1 WG, up to 512 experts)
/// via chunked LDS `sh_top[2048]` (supports arbitrary `n_slots`).
#[cube(launch_unchecked)]
#[allow(clippy::manual_div_ceil)]
pub(crate) fn moe_build_tiles16_gpu_kernel(
    top_idx: &[u32],
    tile_meta: &mut [u32],
    tile_count: &mut [u32],
    n_slots: u32,
    k_used: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ns = n_slots as usize;
    let ku = k_used as usize;
    let e0 = tid;
    let e1 = tid + 256usize;
    let e0_u = e0 as u32;
    let e1_u = e1 as u32;

    let mut sh_top = Shared::<[u32]>::new_slice(2048usize);
    let mut sh_cnt = Shared::<[u32]>::new_slice(512usize);
    let mut sh_off = Shared::<[u32]>::new_slice(512usize);

    let mut cnt0 = 0usize;
    let mut cnt1 = 0usize;
    let mut base = 0usize;
    while base < ns {
        let rem_ns = ns - base;
        let chunk = select(rem_ns < 2048usize, rem_ns, 2048usize);
        let mut li = tid;
        while li < chunk {
            sh_top[li] = top_idx[base + li];
            li += 256usize;
        }
        sync_cube();
        for i in 0..chunk {
            let ex = sh_top[i];
            if ex == e0_u {
                cnt0 += 1usize;
            } else if ex == e1_u {
                cnt1 += 1usize;
            }
        }
        sync_cube();
        base += 2048usize;
    }
    sh_cnt[e0] = ((cnt0 + 15usize) / 16usize) as u32;
    sh_cnt[e1] = ((cnt1 + 15usize) / 16usize) as u32;
    sync_cube();

    // Parallel Hillis-Steele inclusive scan across 256 pairs (512 experts) reusing `sh_top[0..512]`.
    let pair_s0 = sh_cnt[tid * 2usize];
    let pair_s1 = sh_cnt[tid * 2usize + 1usize];
    let pair_sum = pair_s0 + pair_s1;
    sh_top[tid] = pair_sum;
    sync_cube();
    #[unroll]
    for d in 0..8usize {
        let step = 1usize << d;
        let src_base = (d & 1usize) * 256usize;
        let dst_base = (1usize - (d & 1usize)) * 256usize;
        let cur = sh_top[src_base + tid];
        let add = if tid >= step {
            sh_top[src_base + tid - step]
        } else {
            0u32
        };
        sh_top[dst_base + tid] = cur + add;
        sync_cube();
    }
    let pair_incl = sh_top[tid];
    let pair_excl = pair_incl - pair_sum;
    sh_off[tid * 2usize] = pair_excl;
    sh_off[tid * 2usize + 1usize] = pair_excl + pair_s0;
    if tid == 255usize {
        tile_count[0] = pair_incl;
    }
    sync_cube();

    let base_tile0 = sh_off[e0] as usize;
    let base_tile1 = sh_off[e1] as usize;
    let mut seen0 = 0usize;
    let mut seen1 = 0usize;
    base = 0usize;
    while base < ns {
        let rem_ns = ns - base;
        let chunk = select(rem_ns < 2048usize, rem_ns, 2048usize);
        let mut li = tid;
        while li < chunk {
            sh_top[li] = top_idx[base + li];
            li += 256usize;
        }
        sync_cube();
        if cnt0 > 0usize || cnt1 > 0usize {
            for i in 0..chunk {
                let ex = sh_top[i];
                if ex == e0_u {
                    let g = base + i;
                    let tile_idx = base_tile0 + (seen0 / 16usize);
                    let pos = seen0 % 16usize;
                    let tm = tile_idx * 34usize;
                    if pos == 0usize {
                        let rem = cnt0 - seen0;
                        let tcnt = if rem >= 16usize { 16u32 } else { rem as u32 };
                        tile_meta[tm] = e0_u;
                        tile_meta[tm + 1usize] = tcnt;
                    }
                    tile_meta[tm + 2usize + pos * 2usize] = (g / ku) as u32;
                    tile_meta[tm + 3usize + pos * 2usize] = (g % ku) as u32;
                    seen0 += 1usize;
                } else if ex == e1_u {
                    let g = base + i;
                    let tile_idx = base_tile1 + (seen1 / 16usize);
                    let pos = seen1 % 16usize;
                    let tm = tile_idx * 34usize;
                    if pos == 0usize {
                        let rem = cnt1 - seen1;
                        let tcnt = if rem >= 16usize { 16u32 } else { rem as u32 };
                        tile_meta[tm] = e1_u;
                        tile_meta[tm + 1usize] = tcnt;
                    }
                    tile_meta[tm + 2usize + pos * 2usize] = (g / ku) as u32;
                    tile_meta[tm + 3usize + pos * 2usize] = (g % ku) as u32;
                    seen1 += 1usize;
                }
            }
        }
        sync_cube();
        base += 2048usize;
    }
}
pub fn moe_build_tiles16_gpu(
    dev: &Device,
    top_idx: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    n_slots: usize,
    k_used: usize,
) {
    unsafe {
        moe_build_tiles16_gpu_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(256),
            top_idx.as_arg(),
            tile_meta.as_arg(),
            tile_count.as_arg(),
            n_slots as u32,
            k_used as u32,
        );
    }
    dev.record_launch();
}
#[cube]
pub(crate) fn moe_shuffle_fwht32_lane(mut v: f32, lane32: u32) -> f32 {
    let p1 = plane_shuffle_xor(v, 1u32);
    v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
    let p2 = plane_shuffle_xor(v, 2u32);
    v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
    let p4 = plane_shuffle_xor(v, 4u32);
    v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
    let p8 = plane_shuffle_xor(v, 8u32);
    v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);
    let p16 = plane_shuffle_xor(v, 16u32);
    v = select((lane32 & 16u32) != 0u32, p16 - v, v + p16);
    v * 0.176_776_7_f32
}
/// Minimum batch size for GPU tile16 WMMA MoE weight-reuse (tunable via `DUBU_MOE_WMMA_MIN_BATCH`, default 8).
pub fn moe_wmma_min_batch() -> usize {
    static VAL: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VAL.get_or_init(|| {
        std::env::var("DUBU_MOE_WMMA_MIN_BATCH")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(2, 64))
            .unwrap_or(8)
    })
}
/// Returns `true` when Wave32 hardware WMMA `tile16` (`M16 x N64 x K128`) can run on `dev`.
pub fn moe_wmma_tile16_eligible(
    dev: &Device,
    batch: usize,
    h: usize,
    d_ff: usize,
    _k_used: usize,
    vec4_buf_len: usize,
) -> bool {
    batch >= moe_wmma_min_batch()
        && dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(128)
        && vec4_buf_len.is_multiple_of(4)
}
/// GPU tile-16 builder supporting up to `MAX_EXPERTS_GPU` (512) experts (used by Qwen4 256-expert tiled MoE).
#[allow(clippy::manual_div_ceil)]
#[cube(launch_unchecked)]
pub(crate) fn moe_build_tiles16_any_gpu_kernel(
    top_idx: &[u32],
    tile_meta: &mut [u32],
    tile_count: &mut [u32],
    n_slots: u32,
    k_used: u32,
    n_experts: u32,
) {
    let tid = UNIT_POS_X as usize;
    let ns = n_slots as usize;
    let ku = k_used as usize;
    let n_exp = n_experts as usize;

    let mut sh_top = Shared::<[u32]>::new_slice(2048usize);
    let mut sh_cnt = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_off = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut sh_exact = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);

    let mut e_init = tid;
    while e_init < n_exp {
        sh_exact[e_init] = 0u32;
        e_init += 256usize;
    }
    sync_cube();

    let mut base = 0usize;
    while base < ns {
        let rem_ns = ns - base;
        let chunk = select(rem_ns < 2048usize, rem_ns, 2048usize);
        let mut li = tid;
        while li < chunk {
            sh_top[li] = top_idx[base + li];
            li += 256usize;
        }
        sync_cube();
        let mut e = tid;
        while e < n_exp {
            let exp_u = e as u32;
            let mut cnt = 0u32;
            for i in 0..chunk {
                if sh_top[i] == exp_u {
                    cnt += 1u32;
                }
            }
            sh_exact[e] += cnt;
            e += 256usize;
        }
        sync_cube();
        base += 2048usize;
    }

    let mut e_t = tid;
    while e_t < n_exp {
        let cnt = sh_exact[e_t] as usize;
        sh_cnt[e_t] = ((cnt + 15usize) / 16usize) as u32;
        e_t += 256usize;
    }
    sync_cube();

    if tid == 0usize {
        let mut acc = 0u32;
        for ex in 0..n_exp {
            sh_off[ex] = acc;
            acc += sh_cnt[ex];
        }
        tile_count[0] = acc;
    }
    sync_cube();

    let mut sh_seen = Shared::<[u32]>::new_slice(MAX_EXPERTS_GPU);
    let mut e_s = tid;
    while e_s < n_exp {
        sh_seen[e_s] = 0u32;
        e_s += 256usize;
    }
    sync_cube();

    base = 0usize;
    while base < ns {
        let rem_ns = ns - base;
        let chunk = select(rem_ns < 2048usize, rem_ns, 2048usize);
        let mut li = tid;
        while li < chunk {
            sh_top[li] = top_idx[base + li];
            li += 256usize;
        }
        sync_cube();
        let mut ew = tid;
        while ew < n_exp {
            let cnt = sh_exact[ew] as usize;
            if cnt > 0usize {
                let exp_u = ew as u32;
                let base_tile = sh_off[ew] as usize;
                let mut seen = sh_seen[ew] as usize;
                for i in 0..chunk {
                    if sh_top[i] == exp_u {
                        let g = base + i;
                        let tile_idx = base_tile + (seen / 16usize);
                        let pos = seen % 16usize;
                        let tm = tile_idx * 34usize;
                        if pos == 0usize {
                            let rem = cnt - seen;
                            let tcnt = if rem >= 16usize { 16u32 } else { rem as u32 };
                            tile_meta[tm] = exp_u;
                            tile_meta[tm + 1usize] = tcnt;
                        }
                        tile_meta[tm + 2usize + pos * 2usize] = (g / ku) as u32;
                        tile_meta[tm + 3usize + pos * 2usize] = (g % ku) as u32;
                        seen += 1usize;
                    }
                }
                sh_seen[ew] = seen as u32;
            }
            ew += 256usize;
        }
        sync_cube();
        base += 2048usize;
    }
}
