//! Cooperative all-256-thread weight-dequant Intel XMX (`8x16x16`) `Q4_K` prefill kernels.
//!
//! At small batch sizes (`BM = 16, 32`), the legacy split `tid < 128` (`X`) / `tid >= 128` (`W`)
//! leaves half the workgroup idle at `sync_cube()` while 128 threads decode 64 rows of `Q4_K`
//! weights (32 `u32 -> f32 -> fma -> f16` conversions + 32 scalar SLM stores per thread).
//!
//! These kernels put ALL 256 threads on both `X` loading (1 `vec4<f32>`/thread at `BM=16`) and
//! `Q4_K` weight dequantization (16 `f16` weights/thread instead of 32), halving critical-path
//! dequant ALU and SLM write traffic with zero extra barriers (`14 KiB` SLM at `BM=16`,
//! `16 KiB` at `BM=32`, `20 KiB` at `BM=64`).

use super::*;

/// Policy mode for cooperative all-256-thread `W` dequant in Intel XMX `Q4_K` prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntelXmxCoopWMode {
    /// Disable cooperative `W` loader (`DUBU_INTEL_XMX_COOP_W=0`), keeping split `128/128`.
    Off,
    /// Enable for small-M tiles (`BM <= 32`), default.
    SmallM,
    /// Enable for all tiles including `BM == 64` (`DUBU_INTEL_XMX_COOP_W=all`).
    All,
}

impl IntelXmxCoopWMode {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("0") | Some("off") | Some("false") => Self::Off,
            Some("all") | Some("1") | Some("on") => Self::All,
            _ => Self::SmallM,
        }
    }

    #[inline]
    pub const fn enabled_for_bm(self, bm: usize) -> bool {
        match self {
            Self::Off => false,
            Self::SmallM => bm <= 32,
            Self::All => true,
        }
    }
}

pub fn intel_xmx_coop_w_mode() -> IntelXmxCoopWMode {
    static MODE: std::sync::OnceLock<IntelXmxCoopWMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        IntelXmxCoopWMode::parse(std::env::var("DUBU_INTEL_XMX_COOP_W").ok().as_deref())
    })
}

/// Cooperative `256`-thread loader for raw GGML `Q4_K` (`144 B = 9 x vec4<u32>`).
///
/// Maps `256` threads to `64 rows x 4 quarters` (`half in 0..2`, `wi_pair in 0..2`), so each
/// thread unpacks just 2 `u32` words (`16` weights: 8 lo + 8 hi) instead of 4 `u32` words (`32`
/// weights), cutting critical-path dequant ALU and SLM stores by `2x`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn load_q4k_direct_tile_64x64_pad0_coop256(
    raw_v4: &[Vector<u32, Const<4>>],
    sh_w: &mut Shared<[f16]>,
    tid: usize,
    r_base: usize,
    rows_u: usize,
    row_stride_v4: usize,
    blk: usize,
) {
    let w_r = tid / 4usize; // 0..64
    let q_idx = tid % 4usize; // 0..4
    let half = q_idx / 2usize; // 0..2 (selects 16-byte q_v4 word)
    let wi_pair = q_idx % 2usize; // 0..2 (selects u32 pair 0..1 or 2..3)
    let gr = r_base + w_r;
    let valid = gr < rows_u;
    let sb = blk / 4usize;
    let chunk = blk % 4usize;
    let rb = gr * row_stride_v4;
    let sb_off = sb * 9usize;
    let q_off = sb_off + 1usize + chunk * 2usize + half;
    let hdr = if valid {
        raw_v4[rb + sb_off]
    } else {
        Vector::new(0u32)
    };
    let qv = if valid {
        raw_v4[rb + q_off]
    } else {
        Vector::new(0u32)
    };
    let dm = unpack_f16_pair(hdr.extract(0usize));
    let d = dm.extract(0usize);
    let dmin = dm.extract(1usize);
    let (sc0, m0, sc1, m1) = decode_q4k_direct_scales_gemm(
        hdr.extract(1usize),
        hdr.extract(2usize),
        hdr.extract(3usize),
        chunk,
    );
    let dd0 = d * f32::cast_from(sc0);
    let mm0 = dmin * f32::cast_from(m0);
    let dd1 = d * f32::cast_from(sc1);
    let mm1 = dmin * f32::cast_from(m1);
    let row_base = w_r * 64usize + half * 16usize + wi_pair * 8usize;
    let w_lo = select(wi_pair == 0usize, qv.extract(0usize), qv.extract(2usize));
    let w_hi = select(wi_pair == 0usize, qv.extract(1usize), qv.extract(3usize));
    #[unroll]
    for p_i in 0..2usize {
        let qw = select(p_i == 0usize, w_lo, w_hi);
        let b0 = qw & 0xFFu32;
        let b1 = (qw >> 8u32) & 0xFFu32;
        let b2 = (qw >> 16u32) & 0xFFu32;
        let b3 = (qw >> 24u32) & 0xFFu32;
        let off = row_base + p_i * 4usize;
        sh_w[off] = f16::cast_from(f32::cast_from(b0 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 1usize] = f16::cast_from(f32::cast_from(b1 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 2usize] = f16::cast_from(f32::cast_from(b2 & 0x0Fu32) * dd0 - mm0);
        sh_w[off + 3usize] = f16::cast_from(f32::cast_from(b3 & 0x0Fu32) * dd0 - mm0);
        let off_hi = off + 32usize;
        sh_w[off_hi] = f16::cast_from(f32::cast_from(b0 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 1usize] = f16::cast_from(f32::cast_from(b1 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 2usize] = f16::cast_from(f32::cast_from(b2 >> 4u32) * dd1 - mm1);
        sh_w[off_hi + 3usize] = f16::cast_from(f32::cast_from(b3 >> 4u32) * dd1 - mm1);
    }
}

/// Cooperative all-256-thread `W`-dequant Intel XMX GEMM for raw GGML `Q4_K` (`BMx64x64`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_direct_xmx_64x64_bk64_coop_256t_kernel(
    raw_v4: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] bm: usize,
    #[comptime] two_m: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * bm;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let row_stride_v4 = (cols_u / 256usize) * 9usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(bm * 64usize));
    let mut sh_w = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();

    for blk in 0..k_tiles {
        cmma_xmx_load_x_bm_64_pad0(
            x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, bm, 256usize,
        );
        load_q4k_direct_tile_64x64_pad0_coop256(
            raw_v4,
            &mut sh_w,
            tid,
            r_base,
            rows_u,
            row_stride_v4,
            blk,
        );
        sync_cube();
        cmma_xmx_step_bm_bk64_256t(&sh_x, &sh_w, &c0, &c1, &c2, &c3, p, bm, two_m);
        sync_cube();
    }
    store_xmx_bm_2x2_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        p,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        bm,
        two_m,
    );
}

/// Cooperative all-256-thread `W`-dequant Intel XMX GEMM for `Q4_K` SoA (`BMx64x64`).
///
/// Maps `256` threads to `32 rows x 8 u32-words` (2 passes instead of 4), halving critical-path
/// scale lookups, nibble shifts, `f32 -> f16` casts, and SLM writes versus the 128/128 split.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in crate::kernels::gemm) fn gemm_q4k_soa_xmx_64x64_bk64_coop_256t_kernel(
    qs: &[u32],
    scales_mins: &[u32],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    #[comptime] bm: usize,
    #[comptime] two_m: bool,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let plane_dim = PLANE_DIM as usize;
    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 64usize;
    let b_base = (swz / n_tiles) * bm;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 64usize;
    let sb_per_row = cols_u / 256usize;
    let qs_stride = sb_per_row * 32usize;
    let spr_u32 = sb_per_row * 8usize;
    let compact_sm_row = sb_per_row * 5usize;

    let mut sh_x = Shared::<[f16]>::new_slice(comptime!(bm * 64usize));
    let mut sh_w = Shared::<[f16]>::new_slice(4096usize);
    let mut sh_out = Shared::<[f32]>::new_slice(8usize * 128usize);

    let c0 = zero_xmx_acc();
    let c1 = zero_xmx_acc();
    let c2 = zero_xmx_acc();
    let c3 = zero_xmx_acc();

    let w_r0 = tid / 8usize; // 0..32
    let w_kc = tid % 8usize; // 0..8

    for blk in 0..k_tiles {
        cmma_xmx_load_x_bm_64_pad0(
            x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32, bm, 256usize,
        );
        let sb = blk / 4usize;
        let chunk = blk % 4usize;
        let sm_off = sb * 8usize + chunk * 2usize;
        let q_off = sb * 32usize + chunk * 8usize + w_kc;
        #[unroll]
        for pass in 0..2usize {
            let lr = pass * 32usize + w_r0;
            let gr = r_base + lr;
            let valid = gr < rows_u;
            let (d0, m0, d1, m1) = if valid {
                if compact {
                    unpack_q4k_compact_chunk(scales_mins, gr * compact_sm_row + sb * 5usize, chunk)
                } else {
                    let w0 = scales_mins[gr * spr_u32 + sm_off];
                    let w1 = scales_mins[gr * spr_u32 + sm_off + 1usize];
                    (
                        unpack_f16_lo(w0),
                        unpack_f16_hi(w0),
                        unpack_f16_lo(w1),
                        unpack_f16_hi(w1),
                    )
                }
            } else {
                (0.0f32, 0.0f32, 0.0f32, 0.0f32)
            };
            let qw = if valid {
                qs[gr * qs_stride + q_off]
            } else {
                0u32
            };
            let b0 = qw & 0xFFu32;
            let b1 = (qw >> 8u32) & 0xFFu32;
            let b2 = (qw >> 16u32) & 0xFFu32;
            let b3 = (qw >> 24u32) & 0xFFu32;
            let off = lr * 64usize + w_kc * 4usize;
            sh_w[off] = f16::cast_from(f32::cast_from(b0 & 0x0Fu32) * d0 - m0);
            sh_w[off + 1usize] = f16::cast_from(f32::cast_from(b1 & 0x0Fu32) * d0 - m0);
            sh_w[off + 2usize] = f16::cast_from(f32::cast_from(b2 & 0x0Fu32) * d0 - m0);
            sh_w[off + 3usize] = f16::cast_from(f32::cast_from(b3 & 0x0Fu32) * d0 - m0);
            sh_w[off + 32usize] = f16::cast_from(f32::cast_from(b0 >> 4u32) * d1 - m1);
            sh_w[off + 33usize] = f16::cast_from(f32::cast_from(b1 >> 4u32) * d1 - m1);
            sh_w[off + 34usize] = f16::cast_from(f32::cast_from(b2 >> 4u32) * d1 - m1);
            sh_w[off + 35usize] = f16::cast_from(f32::cast_from(b3 >> 4u32) * d1 - m1);
        }
        sync_cube();
        cmma_xmx_step_bm_bk64_256t(&sh_x, &sh_w, &c0, &c1, &c2, &c3, p, bm, two_m);
        sync_cube();
    }
    store_xmx_bm_2x2_tiles(
        &mut sh_out,
        out,
        &c0,
        &c1,
        &c2,
        &c3,
        p,
        lane,
        plane_dim,
        b_base,
        r_base,
        batch_u,
        rows_u,
        1.0f32,
        bm,
        two_m,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intel_xmx_coop_w_mode_defaults_to_small_m_only() {
        let def = IntelXmxCoopWMode::parse(None);
        assert_eq!(def, IntelXmxCoopWMode::SmallM);
        assert!(def.enabled_for_bm(16));
        assert!(def.enabled_for_bm(32));
        assert!(!def.enabled_for_bm(64));

        let off = IntelXmxCoopWMode::parse(Some("0"));
        assert!(!off.enabled_for_bm(16));
        assert!(!off.enabled_for_bm(64));

        let all = IntelXmxCoopWMode::parse(Some("all"));
        assert!(all.enabled_for_bm(16));
        assert!(all.enabled_for_bm(64));
    }
}
