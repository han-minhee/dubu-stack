use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::unpack_q6k_compact_pair;

/// Metal-tuned `Q6_K` SoA GEMV (`batch == 1`, `1 row/simdgroup`, 128-bit `vec4` loads).
/// Halves register pressure vs `row_pair` to boost active simdgroups per Apple M4 GPU core.
#[cube(launch_unchecked)]
pub(crate) fn gemv_q6k_soa_row1_b1_vec4_kernel(
    ql: &[Vector<u32, Const<4>>],
    qh: &[u32],
    scales: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    cubes_x: u32,
    #[comptime] compact: bool,
) {
    let n_planes = CUBE_DIM_X / PLANE_DIM;
    let row = ((CUBE_POS_Y * cubes_x + CUBE_POS_X) * n_planes + PLANE_POS) as usize;
    let lane = UNIT_POS_PLANE as usize;
    let stride = PLANE_DIM as usize;
    let cols_u = cols as usize;
    let rows_u = rows as usize;
    let blocks_per_row = cols_u / 256usize;
    let v_end = blocks_per_row * 8usize;
    let sc_row = blocks_per_row * if compact { 5usize } else { 8usize };

    let mut acc = 0.0f32;
    let has_r = row < rows_u;

    if has_r {
        let r_v = row * v_end;
        let r_sc = row * sc_row;
        let r_qh = r_v * 2usize;

        let mut v_idx = lane;
        while v_idx < v_end {
            let (s0, s1) = if compact {
                unpack_q6k_compact_pair(scales, r_sc + (v_idx >> 3usize) * 5usize, v_idx & 7usize)
            } else {
                let sc = scales[r_sc + v_idx];
                (unpack_f16_lo(sc), unpack_f16_hi(sc))
            };
            let qh_a = qh[r_qh + v_idx * 2usize];
            let qh_b = qh[r_qh + v_idx * 2usize + 1usize];
            let ql_v = ql[r_v + v_idx];
            let xv_base = v_idx * 8usize;

            #[unroll]
            for half in 0..2usize {
                let d = select(half == 0usize, s0, s1);
                let hw = select(half == 0usize, qh_a, qh_b);
                let mut x_sum = 0.0f32;
                let mut qd = 0.0f32;

                #[unroll]
                for sub in 0..2usize {
                    let wi = half * 2usize + sub;
                    let lw = ql_v.extract(wi);
                    let xv0 = x[xv_base + wi * 2usize];
                    let xv1 = x[xv_base + wi * 2usize + 1usize];

                    #[unroll]
                    for ni in 0..4usize {
                        let xf = xv0.extract(ni);
                        x_sum += xf;
                        let sh4 = (ni * 4usize) as u32;
                        let sh2 = ((sub * 8usize + ni) * 2usize) as u32;
                        let q_u6 = ((lw >> sh4) & 0x0Fu32) | (((hw >> sh2) & 3u32) << 4u32);
                        qd = fma(f32::cast_from(q_u6), xf, qd);
                    }
                    #[unroll]
                    for ni in 0..4usize {
                        let xf = xv1.extract(ni);
                        x_sum += xf;
                        let sh4 = ((ni + 4usize) * 4usize) as u32;
                        let sh2 = ((sub * 8usize + ni + 4usize) * 2usize) as u32;
                        let q_u6 = ((lw >> sh4) & 0x0Fu32) | (((hw >> sh2) & 3u32) << 4u32);
                        qd = fma(f32::cast_from(q_u6), xf, qd);
                    }
                }
                acc += d * (qd - 32.0f32 * x_sum);
            }
            v_idx += stride;
        }
    }

    let s = plane_sum(acc);
    if UNIT_POS_PLANE == 0u32 && has_r {
        out[row] = s;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_gemv_q6k_metal_rpp1(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    compact: bool,
) -> bool {
    if dev.profile.backend_name != "metal-native"
        || rows < 32
        || cols < 256
        || !ql.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    static CFG: std::sync::OnceLock<(u32, Option<u32>)> = std::sync::OnceLock::new();
    let (rpp, cdim_override) = *CFG.get_or_init(|| {
        let r = match std::env::var("DUBU_METAL_Q6K_RPP")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("0") | Some("off") => 0u32,
            Some("1") => 1u32,
            Some("2") => 2u32,
            _ => 2u32,
        };
        let c = std::env::var("DUBU_METAL_Q6K_CDIM")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| matches!(v, 64 | 128 | 256 | 512));
        (r, c)
    });
    if rpp == 0 {
        return false;
    }
    if rpp == 2
        && crate::kernels::metal::try_gemv_q6k_metal_rowpair(
            dev, ql, qh, scales, x, out, rows, cols, compact,
        )
    {
        return true;
    }
    let cdim = crate::kernels::metal::metal_gemv_cdim_for_tier(
        rows,
        dev.profile.estimated_bandwidth_gbs,
        dev.profile.last_level_cache_bytes,
        cdim_override,
    );
    let (cube_dim, cubes_x, cubes_y) = gemv_grid_rows_per_plane(dev, rows, cdim, 1);
    unsafe {
        gemv_q6k_soa_row1_b1_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(cube_dim),
            ql.as_vec4_arg(),
            qh.as_arg(),
            scales.as_arg(),
            x.as_vec4_arg(),
            out.as_arg(),
            rows as u32,
            cols as u32,
            cubes_x,
            compact,
        );
    }
    dev.record_launch();
    true
}
