use super::*;

#[cube]
#[allow(clippy::too_many_arguments)]
fn pack_bf16x8(
    v0: bf16,
    v1: bf16,
    v2: bf16,
    v3: bf16,
    v4: bf16,
    v5: bf16,
    v6: bf16,
    v7: bf16,
) -> Vector<bf16, Const<8>> {
    let mut out = Vector::<bf16, Const<8>>::empty();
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
#[allow(clippy::too_many_arguments)]
fn wmma_128x128_step_bk32_rdna3_bf16(
    sh_x: &Shared<[Vector<bf16, Const<8>>]>,
    sh_w: &Shared<[Vector<bf16, Const<8>>]>,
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
    let def = cmma::MmaDefinition::<bf16, bf16, f32>::new(16usize, 16usize, 16usize);
    let mut a0 = Array::<Vector<bf16, Const<8>>>::new(2usize);
    let mut a1 = Array::<Vector<bf16, Const<8>>>::new(2usize);
    let mut b0 = Array::<Vector<bf16, Const<8>>>::new(2usize);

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

/// Native `bf16` RDNA3/3.5 (`gfx1151`) Wave32 manual WMMA `128x128x32` GEMM with
/// register-prefetched next-tile global loads overlapping WMMA math (`20 KiB` LDS -> 3 WGs/WGP).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(in super::super) fn gemm_bf16_packed_wmma_128x128_bk32_rdna3_bf16_kernel(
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
        Shared::<[Vector<bf16, Const<8>>]>::new_aligned_slice(128usize * LDK32_V8, 16usize);
    let mut sh_w =
        Shared::<[Vector<bf16, Const<8>>]>::new_aligned_slice(128usize * LDK32_V8, 16usize);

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

    let x_kv = tid % 4usize;
    let x_r0 = tid / 4usize;
    let gx0 = b_base + x_r0;
    let gx1 = gx0 + 64usize;
    let x_ok0 = gx0 < batch_u;
    let x_ok1 = gx1 < batch_u;
    let sh_x0 = x_r0 * LDK32_V8 + x_kv;
    let sh_x1 = (x_r0 + 64usize) * LDK32_V8 + x_kv;

    let w_v4 = tid % 4usize;
    let w_r0 = tid / 4usize;
    let gr0 = r_base + w_r0;
    let gr1 = gr0 + 64usize;
    let w_ok0 = gr0 < rows_u;
    let w_ok1 = gr1 < rows_u;
    let sh_w0 = w_r0 * LDK32_V8 + w_v4;
    let sh_w1 = (w_r0 + 64usize) * LDK32_V8 + w_v4;

    if k_tiles > 0usize {
        let mut x0a = if x_ok0 {
            x[gx0 * vec4_cols + x_kv * 2usize]
        } else {
            Vector::new(0.0f32)
        };
        let mut x0b = if x_ok0 {
            x[gx0 * vec4_cols + x_kv * 2usize + 1usize]
        } else {
            Vector::new(0.0f32)
        };
        let mut x1a = if x_ok1 {
            x[gx1 * vec4_cols + x_kv * 2usize]
        } else {
            Vector::new(0.0f32)
        };
        let mut x1b = if x_ok1 {
            x[gx1 * vec4_cols + x_kv * 2usize + 1usize]
        } else {
            Vector::new(0.0f32)
        };
        let mut q0 = if w_ok0 {
            w_packed[gr0 * vec4_w_cols + w_v4]
        } else {
            Vector::new(0u32)
        };
        let mut q1 = if w_ok1 {
            w_packed[gr1 * vec4_w_cols + w_v4]
        } else {
            Vector::new(0u32)
        };

        for blk in 0..k_tiles {
            sh_x[sh_x0] = pack_bf16x8(
                bf16::cast_from(x0a.extract(0usize)),
                bf16::cast_from(x0a.extract(1usize)),
                bf16::cast_from(x0a.extract(2usize)),
                bf16::cast_from(x0a.extract(3usize)),
                bf16::cast_from(x0b.extract(0usize)),
                bf16::cast_from(x0b.extract(1usize)),
                bf16::cast_from(x0b.extract(2usize)),
                bf16::cast_from(x0b.extract(3usize)),
            );
            sh_x[sh_x1] = pack_bf16x8(
                bf16::cast_from(x1a.extract(0usize)),
                bf16::cast_from(x1a.extract(1usize)),
                bf16::cast_from(x1a.extract(2usize)),
                bf16::cast_from(x1a.extract(3usize)),
                bf16::cast_from(x1b.extract(0usize)),
                bf16::cast_from(x1b.extract(1usize)),
                bf16::cast_from(x1b.extract(2usize)),
                bf16::cast_from(x1b.extract(3usize)),
            );
            sh_w[sh_w0] = Vector::<bf16, Const<8>>::reinterpret(q0);
            sh_w[sh_w1] = Vector::<bf16, Const<8>>::reinterpret(q1);
            sync_cube();

            let next_blk = blk + 1usize;
            if next_blk < k_tiles {
                let xcol = next_blk * 8usize + x_kv * 2usize;
                let wcol = next_blk * 4usize + w_v4;
                x0a = if x_ok0 {
                    x[gx0 * vec4_cols + xcol]
                } else {
                    Vector::new(0.0f32)
                };
                x0b = if x_ok0 {
                    x[gx0 * vec4_cols + xcol + 1usize]
                } else {
                    Vector::new(0.0f32)
                };
                x1a = if x_ok1 {
                    x[gx1 * vec4_cols + xcol]
                } else {
                    Vector::new(0.0f32)
                };
                x1b = if x_ok1 {
                    x[gx1 * vec4_cols + xcol + 1usize]
                } else {
                    Vector::new(0.0f32)
                };
                q0 = if w_ok0 {
                    w_packed[gr0 * vec4_w_cols + wcol]
                } else {
                    Vector::new(0u32)
                };
                q1 = if w_ok1 {
                    w_packed[gr1 * vec4_w_cols + wcol]
                } else {
                    Vector::new(0u32)
                };
            }

            wmma_128x128_step_bk32_rdna3_bf16(
                &sh_x, &sh_w, &mut c00, &mut c01, &mut c02, &mut c03, &mut c10, &mut c11, &mut c12,
                &mut c13, wm, wn, lane16,
            );
            sync_cube();
        }
    }

    store_all_rdna3(
        out, &c00, &c01, &c02, &c03, &c10, &c11, &c12, &c13, lane, b_base, r_base, wm, wn, batch_u,
        rows_u, 1.0f32,
    );
}
