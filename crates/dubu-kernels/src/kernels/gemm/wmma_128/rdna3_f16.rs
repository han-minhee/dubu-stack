use super::*;

// RDNA3/3.5 (gfx1151) Wave32 manual WMMA 128x128x32 kernels using 16 B-aligned
// `Shared<[Vector<f16, Const<8>>]>` (stride 5 vec8 = 80 B = 20 banks, zero bank
// conflicts on `ds_read_b128` / `ds_write_b128`) and direct register-to-global
// epilogue (zero `sh_out`, 20 KiB LDS total).

pub(super) const LDK32_V8: usize = 5;

#[inline]
pub(super) fn is_rdna3_hip(dev: &Device) -> bool {
    dev.profile.backend_name == "rocm-hip"
        && matches!(
            dev.profile.family,
            dubu_core::core::TargetFamily::AmdRdnaUma
        )
        && dev.profile.plane_dim == 32
        && dev.plane_size_min >= 32
        && !crate::kernels::tunables::disable_rdna3_manual_wmma()
}

#[cube]
fn pack_f16x8(
    v0: f16,
    v1: f16,
    v2: f16,
    v3: f16,
    v4: f16,
    v5: f16,
    v6: f16,
    v7: f16,
) -> Vector<f16, Const<8>> {
    let mut out = Vector::<f16, Const<8>>::empty();
    out.insert(0usize, v0);
    out.insert(1usize, v1);
    out.insert(2usize, v2);
    out.insert(3usize, v3);
    out.insert(4usize, v4);
    out.insert(5usize, v5);
    out.insert(6usize, v6);
    out.insert(7usize, v7);
    out
}

#[cube]
fn zero_f16x8() -> Vector<f16, Const<8>> {
    Vector::new(f16::cast_from(0.0f32))
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn load_x_128x32_bk32_v8(
    x: &[Vector<f32, Const<4>>],
    sh_x: &mut Shared<[Vector<f16, Const<8>>]>,
    tid: usize,
    k_blk32: usize,
    b_base: usize,
    batch_u: usize,
    vec4_cols: usize,
    x_scale: f32,
) {
    // 256 threads = 64 rows × 4 vec8 (each thread loads 2 consecutive vec4<f32> = 8 f32 -> 1 ds_write_b128).
    let x_kv = tid % 4usize;
    let x_r0 = tid / 4usize;
    let sv = Vector::new(x_scale);
    let col_base = k_blk32 * 8usize + x_kv * 2usize;
    #[unroll]
    for pass in 0..2usize {
        let m = pass * 64usize + x_r0;
        let gb = b_base + m;
        let packed = if gb < batch_u {
            let row_off = gb * vec4_cols + col_base;
            let v0 = x[row_off] * sv;
            let v1 = x[row_off + 1usize] * sv;
            pack_f16x8(
                f16::cast_from(v0.extract(0usize)),
                f16::cast_from(v0.extract(1usize)),
                f16::cast_from(v0.extract(2usize)),
                f16::cast_from(v0.extract(3usize)),
                f16::cast_from(v1.extract(0usize)),
                f16::cast_from(v1.extract(1usize)),
                f16::cast_from(v1.extract(2usize)),
                f16::cast_from(v1.extract(3usize)),
            )
        } else {
            zero_f16x8()
        };
        sh_x[m * LDK32_V8 + x_kv] = packed;
    }
}

#[cube]
pub(super) fn zero_rdna3_acc() -> Array<Vector<f32, Const<1>>> {
    let mut c = Array::<Vector<f32, Const<1>>>::new(8usize);
    let z = Vector::<f32, Const<1>>::new(0.0f32);
    #[unroll]
    for i in 0..8usize {
        c[i] = z;
    }
    c
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn wmma_128x128_step_bk32_rdna3(
    sh_x: &Shared<[Vector<f16, Const<8>>]>,
    sh_w: &Shared<[Vector<f16, Const<8>>]>,
    c00: &mut Array<Vector<f32, Const<1>>>,
    c01: &mut Array<Vector<f32, Const<1>>>,
    c02: &mut Array<Vector<f32, Const<1>>>,
    c03: &mut Array<Vector<f32, Const<1>>>,
    c10: &mut Array<Vector<f32, Const<1>>>,
    c11: &mut Array<Vector<f32, Const<1>>>,
    c12: &mut Array<Vector<f32, Const<1>>>,
    c13: &mut Array<Vector<f32, Const<1>>>,
    wm: usize,
    wn: usize,
    lane16: usize,
) {
    let def = cmma::MmaDefinition::<f16, f16, f32>::new(16usize, 16usize, 16usize);
    let mut a0 = Array::<Vector<f16, Const<8>>>::new(2usize);
    let mut a1 = Array::<Vector<f16, Const<8>>>::new(2usize);
    let mut b0 = Array::<Vector<f16, Const<8>>>::new(2usize);

    let x_row0 = (wm * 32usize + lane16) * LDK32_V8;
    let x_row1 = (wm * 32usize + 16usize + lane16) * LDK32_V8;
    let w_row_base = (wn * 64usize + lane16) * LDK32_V8;

    #[unroll]
    for k_sub in 0..2usize {
        let k_v8 = k_sub * 2usize;
        a0[0usize] = sh_x[x_row0 + k_v8];
        a0[1usize] = sh_x[x_row0 + k_v8 + 1usize];
        a1[0usize] = sh_x[x_row1 + k_v8];
        a1[1usize] = sh_x[x_row1 + k_v8 + 1usize];

        b0[0usize] = sh_w[w_row_base + k_v8];
        b0[1usize] = sh_w[w_row_base + k_v8 + 1usize];
        def.execute_inplace(&a0, &b0, c00);
        def.execute_inplace(&a1, &b0, c10);

        let w1 = w_row_base + 16usize * LDK32_V8;
        b0[0usize] = sh_w[w1 + k_v8];
        b0[1usize] = sh_w[w1 + k_v8 + 1usize];
        def.execute_inplace(&a0, &b0, c01);
        def.execute_inplace(&a1, &b0, c11);

        let w2 = w_row_base + 32usize * LDK32_V8;
        b0[0usize] = sh_w[w2 + k_v8];
        b0[1usize] = sh_w[w2 + k_v8 + 1usize];
        def.execute_inplace(&a0, &b0, c02);
        def.execute_inplace(&a1, &b0, c12);

        let w3 = w_row_base + 48usize * LDK32_V8;
        b0[0usize] = sh_w[w3 + k_v8];
        b0[1usize] = sh_w[w3 + k_v8 + 1usize];
        def.execute_inplace(&a0, &b0, c03);
        def.execute_inplace(&a1, &b0, c13);
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn store_tile_rdna3(
    out: &mut [f32],
    c: &Array<Vector<f32, Const<1>>>,
    lane16: usize,
    half: usize,
    b_tile: usize,
    r_tile: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    let gn = r_tile + lane16;
    if gn < rows_u {
        #[unroll]
        for i in 0..8usize {
            let gm = b_tile + i * 2usize + half;
            if gm < batch_u {
                out[gm * rows_u + gn] = c[i].extract(0usize) * inv_x_scale;
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn store_all_rdna3(
    out: &mut [f32],
    c00: &Array<Vector<f32, Const<1>>>,
    c01: &Array<Vector<f32, Const<1>>>,
    c02: &Array<Vector<f32, Const<1>>>,
    c03: &Array<Vector<f32, Const<1>>>,
    c10: &Array<Vector<f32, Const<1>>>,
    c11: &Array<Vector<f32, Const<1>>>,
    c12: &Array<Vector<f32, Const<1>>>,
    c13: &Array<Vector<f32, Const<1>>>,
    lane: usize,
    b_base: usize,
    r_base: usize,
    wm: usize,
    wn: usize,
    batch_u: usize,
    rows_u: usize,
    inv_x_scale: f32,
) {
    let lane16 = lane & 15usize;
    let half = lane >> 4usize;
    let bm = b_base + wm * 32usize;
    let bm1 = bm + 16usize;
    let rn = r_base + wn * 64usize;
    store_tile_rdna3(out, c00, lane16, half, bm, rn, batch_u, rows_u, inv_x_scale);
    store_tile_rdna3(
        out,
        c01,
        lane16,
        half,
        bm,
        rn + 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_rdna3(
        out,
        c02,
        lane16,
        half,
        bm,
        rn + 32usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_rdna3(
        out,
        c03,
        lane16,
        half,
        bm,
        rn + 48usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_rdna3(
        out,
        c10,
        lane16,
        half,
        bm1,
        rn,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_rdna3(
        out,
        c11,
        lane16,
        half,
        bm1,
        rn + 16usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_rdna3(
        out,
        c12,
        lane16,
        half,
        bm1,
        rn + 32usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
    store_tile_rdna3(
        out,
        c13,
        lane16,
        half,
        bm1,
        rn + 48usize,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn gemm_bf16_packed_wmma_128x128_bk32_rdna3_kernel(
    w_packed: &[Vector<u32, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let lane16 = lane & 15usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_cols = cols_u / 8usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x =
        Shared::<[Vector<f16, Const<8>>]>::new_aligned_slice(128usize * LDK32_V8, 16usize);
    let mut sh_w =
        Shared::<[Vector<f16, Const<8>>]>::new_aligned_slice(128usize * LDK32_V8, 16usize);

    let wm = p / 2usize;
    let wn = p % 2usize;

    let mut c00 = zero_rdna3_acc();
    let mut c01 = zero_rdna3_acc();
    let mut c02 = zero_rdna3_acc();
    let mut c03 = zero_rdna3_acc();
    let mut c10 = zero_rdna3_acc();
    let mut c11 = zero_rdna3_acc();
    let mut c12 = zero_rdna3_acc();
    let mut c13 = zero_rdna3_acc();

    // 128 rows × 4 vec8 (each vec4<u32> holds 8 bf16 = 1 vec8<f16>) = 512 vec8 -> 2 passes/thread.
    let w_v4 = tid % 4usize;
    let w_r0 = tid / 4usize;
    let gr0 = r_base + w_r0;
    let gr1 = gr0 + 64usize;
    let ok0 = gr0 < rows_u;
    let ok1 = gr1 < rows_u;
    let sh_w0 = w_r0 * LDK32_V8 + w_v4;
    let sh_w1 = (w_r0 + 64usize) * LDK32_V8 + w_v4;

    for blk in 0..k_tiles {
        load_x_128x32_bk32_v8(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let wcol = blk * 4usize + w_v4;
        let q0 = if ok0 {
            w_packed[gr0 * vec4_w_cols + wcol]
        } else {
            Vector::new(0u32)
        };
        let q1 = if ok1 {
            w_packed[gr1 * vec4_w_cols + wcol]
        } else {
            Vector::new(0u32)
        };
        let u00 = q0.extract(0usize);
        let u01 = q0.extract(1usize);
        let u02 = q0.extract(2usize);
        let u03 = q0.extract(3usize);
        sh_w[sh_w0] = pack_f16x8(
            f16::cast_from(f32::reinterpret((u00 & 0xFFFFu32) << 16u32)),
            f16::cast_from(f32::reinterpret(u00 & 0xFFFF_0000u32)),
            f16::cast_from(f32::reinterpret((u01 & 0xFFFFu32) << 16u32)),
            f16::cast_from(f32::reinterpret(u01 & 0xFFFF_0000u32)),
            f16::cast_from(f32::reinterpret((u02 & 0xFFFFu32) << 16u32)),
            f16::cast_from(f32::reinterpret(u02 & 0xFFFF_0000u32)),
            f16::cast_from(f32::reinterpret((u03 & 0xFFFFu32) << 16u32)),
            f16::cast_from(f32::reinterpret(u03 & 0xFFFF_0000u32)),
        );
        let u10 = q1.extract(0usize);
        let u11 = q1.extract(1usize);
        let u12 = q1.extract(2usize);
        let u13 = q1.extract(3usize);
        sh_w[sh_w1] = pack_f16x8(
            f16::cast_from(f32::reinterpret((u10 & 0xFFFFu32) << 16u32)),
            f16::cast_from(f32::reinterpret(u10 & 0xFFFF_0000u32)),
            f16::cast_from(f32::reinterpret((u11 & 0xFFFFu32) << 16u32)),
            f16::cast_from(f32::reinterpret(u11 & 0xFFFF_0000u32)),
            f16::cast_from(f32::reinterpret((u12 & 0xFFFFu32) << 16u32)),
            f16::cast_from(f32::reinterpret(u12 & 0xFFFF_0000u32)),
            f16::cast_from(f32::reinterpret((u13 & 0xFFFFu32) << 16u32)),
            f16::cast_from(f32::reinterpret(u13 & 0xFFFF_0000u32)),
        );
        sync_cube();
        wmma_128x128_step_bk32_rdna3(
            &sh_x, &sh_w, &mut c00, &mut c01, &mut c02, &mut c03, &mut c10, &mut c11, &mut c12,
            &mut c13, wm, wn, lane16,
        );
        sync_cube();
    }

    store_all_rdna3(
        out, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, lane, b_base, r_base, wm, wn, batch_u,
        rows_u, 1.0f32,
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn gemm_f16_packed_wmma_128x128_bk32_rdna3_kernel(
    w_packed: &[Vector<f16, Const<4>>],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let lane16 = lane & 15usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x =
        Shared::<[Vector<f16, Const<8>>]>::new_aligned_slice(128usize * LDK32_V8, 16usize);
    let mut sh_w =
        Shared::<[Vector<f16, Const<8>>]>::new_aligned_slice(128usize * LDK32_V8, 16usize);

    let wm = p / 2usize;
    let wn = p % 2usize;

    let mut c00 = zero_rdna3_acc();
    let mut c01 = zero_rdna3_acc();
    let mut c02 = zero_rdna3_acc();
    let mut c03 = zero_rdna3_acc();
    let mut c10 = zero_rdna3_acc();
    let mut c11 = zero_rdna3_acc();
    let mut c12 = zero_rdna3_acc();
    let mut c13 = zero_rdna3_acc();

    let w_v8 = tid % 4usize;
    let w_r0 = tid / 4usize;

    for blk in 0..k_tiles {
        load_x_128x32_bk32_v8(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, 1.0f32);
        let col_base = blk * 8usize + w_v8 * 2usize;
        #[unroll]
        for pass in 0..2usize {
            let m = pass * 64usize + w_r0;
            let gr = r_base + m;
            let packed = if gr < rows_u {
                let off = gr * vec4_cols + col_base;
                let v0 = w_packed[off];
                let v1 = w_packed[off + 1usize];
                pack_f16x8(
                    v0.extract(0usize),
                    v0.extract(1usize),
                    v0.extract(2usize),
                    v0.extract(3usize),
                    v1.extract(0usize),
                    v1.extract(1usize),
                    v1.extract(2usize),
                    v1.extract(3usize),
                )
            } else {
                zero_f16x8()
            };
            sh_w[m * LDK32_V8 + w_v8] = packed;
        }
        sync_cube();
        wmma_128x128_step_bk32_rdna3(
            &sh_x, &sh_w, &mut c00, &mut c01, &mut c02, &mut c03, &mut c10, &mut c11, &mut c12,
            &mut c13, wm, wn, lane16,
        );
        sync_cube();
    }

    store_all_rdna3(
        out, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, lane, b_base, r_base, wm, wn, batch_u,
        rows_u, 1.0f32,
    );
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn gemm_q8_0_wmma_128x128_bk32_rdna3_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales: &[f16],
    x: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    qs_row_stride_u32: u32,
    scales_per_row_u32: u32,
    x_scale: f32,
    inv_x_scale: f32,
) {
    let tid = UNIT_POS_X as usize;
    let p = PLANE_POS as usize;
    let lane = UNIT_POS_PLANE as usize;
    let lane16 = lane & 15usize;

    let n_tiles = CUBE_COUNT_X as usize;
    let swz = swizzle_tile_packed();
    let r_base = (swz % n_tiles) * 128usize;
    let b_base = (swz / n_tiles) * 128usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let vec4_cols = cols_u / 4usize;
    let vec4_w_stride = (qs_row_stride_u32 as usize) / 4usize;
    let spr_f16 = (scales_per_row_u32 as usize) * 2usize;
    let k_tiles = cols_u / 32usize;

    let mut sh_x =
        Shared::<[Vector<f16, Const<8>>]>::new_aligned_slice(128usize * LDK32_V8, 16usize);
    let mut sh_w =
        Shared::<[Vector<f16, Const<8>>]>::new_aligned_slice(128usize * LDK32_V8, 16usize);

    let wm = p / 2usize;
    let wn = p % 2usize;

    let mut c00 = zero_rdna3_acc();
    let mut c01 = zero_rdna3_acc();
    let mut c02 = zero_rdna3_acc();
    let mut c03 = zero_rdna3_acc();
    let mut c10 = zero_rdna3_acc();
    let mut c11 = zero_rdna3_acc();
    let mut c12 = zero_rdna3_acc();
    let mut c13 = zero_rdna3_acc();

    // 256 threads = 128 rows × 2 halves (1 vec4<u32> = 16 i8 = 2 vec8<f16> ds_write_b128!).
    let w_r0 = tid / 2usize;
    let half = tid % 2usize;
    let gr = r_base + w_r0;
    let valid = gr < rows_u;
    let sh_off = w_r0 * LDK32_V8 + half * 2usize;

    for blk in 0..k_tiles {
        load_x_128x32_bk32_v8(x, &mut sh_x, tid, blk, b_base, batch_u, vec4_cols, x_scale);
        let d = if valid {
            f32::cast_from(scales[gr * spr_f16 + blk])
        } else {
            0.0f32
        };
        let qv = if valid {
            qs[gr * vec4_w_stride + blk * 2usize + half]
        } else {
            Vector::new(0u32)
        };
        let w0 = qv.extract(0usize);
        let w1 = qv.extract(1usize);
        sh_w[sh_off] = pack_f16x8(
            f16::cast_from(sign_extend_i8(w0 & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w0 >> 8u32) & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w0 >> 16u32) & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w0 >> 24u32) & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8(w1 & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w1 >> 8u32) & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w1 >> 16u32) & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w1 >> 24u32) & 0xFFu32) * d),
        );
        let w2 = qv.extract(2usize);
        let w3 = qv.extract(3usize);
        sh_w[sh_off + 1usize] = pack_f16x8(
            f16::cast_from(sign_extend_i8(w2 & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w2 >> 8u32) & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w2 >> 16u32) & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w2 >> 24u32) & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8(w3 & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w3 >> 8u32) & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w3 >> 16u32) & 0xFFu32) * d),
            f16::cast_from(sign_extend_i8((w3 >> 24u32) & 0xFFu32) * d),
        );
        sync_cube();
        wmma_128x128_step_bk32_rdna3(
            &sh_x, &sh_w, &mut c00, &mut c01, &mut c02, &mut c03, &mut c10, &mut c11, &mut c12,
            &mut c13, wm, wn, lane16,
        );
        sync_cube();
    }

    store_all_rdna3(
        out,
        &c00,
        &c01,
        &c02,
        &c03,
        &c10,
        &c11,
        &c12,
        &c13,
        lane,
        b_base,
        r_base,
        wm,
        wn,
        batch_u,
        rows_u,
        inv_x_scale,
    );
}
