use super::exact::scalar::*;

fn spread_2bit_scalar(v: u32) -> u32 {
    let v8 = v & 0xFF;
    let t = v8 | (v8 << 12);
    (t | (t << 6)) & 0x0303_0303
}

/// Bit-exact scalar mirror of the GPU `uprog24_s8x4` and `uprog24_draft_s8x4` helpers.
fn full_s8x4_scalar(hh: u32, ll: u32) -> u32 {
    let q = (spread_2bit_scalar(hh) << 2) | spread_2bit_scalar(ll);
    let seven = 0x0707_0707u32;
    let one = 0x0101_0101u32;
    let sign_bits = (q >> 3) & one;
    let neg = (sign_bits ^ one) * 0xF8;
    (q & seven) | neg
}

fn draft_s8x4_scalar(hh: u32) -> u32 {
    let t = spread_2bit_scalar(hh);
    let one = 0x0101_0101u32;
    let sign_bits = (t >> 1) & one;
    let neg = (sign_bits ^ one) * 0xFC;
    let low = one | ((t & one) << 1);
    low | neg
}

#[test]
fn uprog24_dp4a_exact_i32_parity_clamp_nibbles_and_large_sums() {
    // Negative activation hitting the -128 boundary must clamp to -127.
    assert_eq!(clamp_q8_scaled(-128.0), -127);
    assert_eq!(clamp_q8_scaled(-128.9), -127);
    assert_eq!(clamp_q8_scaled(127.0), 127);
    assert_eq!(clamp_q8_scaled(255.5), 127);
    assert_eq!(clamp_q8_scaled(f32::NAN), 0);
    assert_eq!(clamp_q8_scaled(f32::INFINITY), 0);

    let mut x = [1.0f32; 32];
    x[0] = -1.0;
    let rms = row_rms(&x);
    let block = quantize_block(&x, rms);
    assert_eq!(block.q[0], -127);
    assert!(block.q.iter().all(|&v| (-127..=127).contains(&v)));
    for word in pack_block(&block.q) {
        for lane in 0..4 {
            assert_ne!(((word >> (lane * 8)) & 0xFF) as u8, 0x80);
        }
    }

    // Full signed nibble range [-8, +7] covers all 16 U_PROG24 codes and matches the
    // bitwise GPU unpack helper mapping.
    let mut w_signed = [0i32; 32];
    let mut q_codes = [0u32; 32];
    let mut hi_codes = [0u32; 32];
    let mut lo_codes = [0u32; 32];
    for i in 0..32 {
        let q = ((i * 5 + 3) % 16) as u32;
        let h = q >> 2;
        let l = q & 3;
        q_codes[i] = q;
        hi_codes[i] = h;
        lo_codes[i] = l;
        w_signed[i] = full_signed_code(h, l);
        assert_eq!(w_signed[i], q as i32 - 8);
    }
    assert!(w_signed.contains(&-8));
    assert!(w_signed.contains(&7));

    // Verify bitwise packed helper for all 16 codes in each of the four byte lanes.
    for lane_pos in 0..4usize {
        for q in 0..16u32 {
            let mut code_arr = [0u32; 4];
            code_arr[lane_pos] = q;
            let mut pack_hi = 0u32;
            let mut pack_lo = 0u32;
            for (pos, &c) in code_arr.iter().enumerate() {
                pack_hi |= (c >> 2) << (pos * 2);
                pack_lo |= (c & 3) << (pos * 2);
            }
            let got = full_s8x4_scalar(pack_hi, pack_lo);
            assert_eq!(
                got,
                pack_full_signed_codes(code_arr),
                "full helper mismatch code={q} lane={lane_pos}"
            );
        }
    }

    // Draft helper maps h in 0..=3 to s = 2h - 3 in {-3,-1,1,3}, across all four lanes.
    for lane_pos in 0..4usize {
        for h in 0..4u32 {
            let mut code_arr = [0u32; 4];
            code_arr[lane_pos] = h;
            let mut pack_hi = 0u32;
            for (pos, &c) in code_arr.iter().enumerate() {
                pack_hi |= c << (pos * 2);
            }
            assert_eq!(
                draft_s8x4_scalar(pack_hi),
                pack_draft_signed_codes(code_arr),
                "draft helper mismatch h={h} lane={lane_pos}"
            );
        }
    }
    let draft_range: Vec<i32> = (0..4).map(draft_signed_code).collect();
    assert_eq!(draft_range, vec![-3, -1, 1, 3]);

    // Strict i32 accumulation across the 32-element block matches scalar oracle bits.
    let mut q_extreme = [0i32; 32];
    for (i, slot) in q_extreme.iter_mut().enumerate() {
        *slot = if i % 2 == 0 { 127 } else { -127 };
    }
    let w_packed = pack_block(&w_signed);
    let q_packed = pack_block(&q_extreme);
    let kernel_dot = kernel_dot_block_i32(&w_packed, &q_packed);
    let oracle_dot = oracle_dot_block_i32(&w_signed, &q_extreme);
    assert_eq!(kernel_dot, oracle_dot);
    let sum_q = oracle_sum_i32(&q_extreme);

    let scale_w = 0.015_625f32;
    let scale_x = 0.007_812_5f32;
    let kernel_term = kernel_block_term_full(scale_w, scale_x, kernel_dot, sum_q);
    let oracle_term = oracle_block_term_full(scale_w, scale_x, oracle_dot, sum_q);
    assert_eq!(
        kernel_term.to_bits(),
        oracle_term.to_bits(),
        "full U_PROG24 kernel/oracle two-level term must be 0-bit delta"
    );
    // Single-promote integer bias combination: 2*dot_s + sum_q = 0 -> exact +0.0.
    let zero_kernel = kernel_block_term_full(scale_w, scale_x, -127, 254);
    let zero_oracle = oracle_block_term_full(scale_w, scale_x, -127, 254);
    assert_eq!(zero_kernel.to_bits(), 0u32);
    assert_eq!(zero_oracle.to_bits(), 0u32);
    // Compare against direct dequantized reference within rounding tolerance.
    let mut reference = 0.0f32;
    for i in 0..32 {
        let w = (q_codes[i] as f32 - 7.5f32) * scale_w;
        reference += w * (scale_x * q_extreme[i] as f32);
    }
    assert!(
        (kernel_term - reference).abs() <= 1e-4,
        "full signed centered {kernel_term} vs dequant ref {reference}"
    );

    // Draft exact term: 2 * s = 4h - 6, no bias term needed.
    let mut draft_signed = [0i32; 32];
    for i in 0..32 {
        draft_signed[i] = draft_signed_code(hi_codes[i]);
    }
    let draft_packed = pack_block(&draft_signed);
    let draft_dot = kernel_dot_block_i32(&draft_packed, &q_packed);
    assert_eq!(draft_dot, oracle_dot_block_i32(&draft_signed, &q_extreme));
    let draft_kernel = kernel_block_term_draft(scale_w, scale_x, draft_dot);
    let draft_oracle = oracle_block_term_draft(scale_w, scale_x, draft_dot);
    assert_eq!(draft_kernel.to_bits(), draft_oracle.to_bits());
    let mut draft_ref = 0.0f32;
    for i in 0..32 {
        let w = dequant_draft(hi_codes[i], scale_w);
        draft_ref += w * (scale_x * q_extreme[i] as f32);
    }
    assert!((draft_kernel - draft_ref).abs() <= 1e-4);

    // Maximal magnitude block sums remain exact in i32.
    let w_neg8 = [-8i32; 32];
    let q_neg127 = [-127i32; 32];
    let max_dot = kernel_dot_block_i32(&pack_block(&w_neg8), &pack_block(&q_neg127));
    assert_eq!(max_dot, 32 * 8 * 127);
    assert_eq!(oracle_dot_block_i32(&w_neg8, &q_neg127), max_dot);

    let draft_most_neg = [-3i32; 32];
    let draft_max = kernel_dot_block_i32(&pack_block(&draft_most_neg), &pack_block(&q_neg127));
    assert_eq!(draft_max, 32 * 3 * 127);

    // Multi-block non-contracted accumulation matches scalar oracle bit-for-bit.
    let mut kernel_acc = 0.0f32;
    let mut oracle_acc = 0.0f32;
    for blk in 0..8usize {
        let mut wb = [0i32; 32];
        let mut qb = [0i32; 32];
        for i in 0..32 {
            let q = ((blk * 7 + i * 3) % 16) as u32;
            wb[i] = q as i32 - 8;
            qb[i] = if (i + blk) % 3 == 0 {
                -127
            } else {
                127 - ((i * blk) % 11) as i32
            };
        }
        let sw = 0.0078125f32 * (blk as f32 + 1.0);
        let sx = 0.003_906_25f32 * (blk as f32 + 1.0);
        let kd = kernel_dot_block_i32(&pack_block(&wb), &pack_block(&qb));
        let od = oracle_dot_block_i32(&wb, &qb);
        let sum = oracle_sum_i32(&qb);
        kernel_acc = kernel_acc + kernel_block_term_full(sw, sx, kd, sum);
        oracle_acc = oracle_acc + oracle_block_term_full(sw, sx, od, sum);
        assert_eq!(kernel_acc.to_bits(), oracle_acc.to_bits(), "blk={blk}");
    }
}

#[test]
fn uprog24_dp4a_outlier_sideband_exact_and_no_double_count() {
    // Non-finite / zero RMS guards.
    assert!(!is_outlier(100.0, 0.0));
    assert!(!is_outlier(100.0, f32::NAN));
    assert!(!is_outlier(100.0, f32::INFINITY));
    assert!(!is_outlier(f32::NAN, 1.0));
    assert!(!is_outlier(f32::INFINITY, 1.0));
    assert!(is_outlier(12.0, 1.0));
    assert!(!is_outlier(11.999_9, 1.0));

    // Row of 512 lanes with one 100.0 outlier at lane 7 of block 0; RMS ~= 4.53.
    let mut row = [1.0f32; 512];
    row[7] = 100.0;
    let rms = row_rms(&row);
    assert!(is_outlier(row[7], rms));
    assert!(!is_outlier(row[6], rms));

    let row_block: [f32; 32] = row[0..32].try_into().unwrap();
    let row_q = quantize_block(&row_block, rms);
    assert_eq!(row_q.outlier_mask, 1u32 << 7);
    assert_eq!(row_q.q[7], 0);
    assert_eq!(row_q.sum, row_q.q.iter().sum::<i32>());
    assert!(
        row_q
            .q
            .iter()
            .filter(|&&v| v != 0)
            .all(|&v| (-127..=127).contains(&v))
    );
    assert!(row_q.q[0].abs() >= 120);

    // U_PROG24 full weight codes covering all 16 levels.
    let mut hi = [0u32; 32];
    let mut lo = [0u32; 32];
    let mut w_signed = [0i32; 32];
    for i in 0..32 {
        let q = ((i * 11 + 5) % 16) as u32;
        hi[i] = q >> 2;
        lo[i] = q & 3;
        w_signed[i] = full_signed_code(hi[i], lo[i]);
    }
    let scale_w = 0.03125f32;
    let scale_x = row_q.scale;
    let dot_s = kernel_dot_block_i32(&pack_block(&w_signed), &pack_block(&row_q.q));
    assert_eq!(dot_s, oracle_dot_block_i32(&w_signed, &row_q.q));
    let quant_term = kernel_block_term_full(scale_w, scale_x, dot_s, row_q.sum);
    assert_eq!(
        quant_term.to_bits(),
        oracle_block_term_full(
            scale_w,
            scale_x,
            oracle_dot_block_i32(&w_signed, &row_q.q),
            oracle_sum_i32(&row_q.q)
        )
        .to_bits()
    );

    // Sideband exactness: sparse FMA outlier loop matches strict scalar oracle bit-for-bit.
    let x_block: [f32; 32] = row[0..32].try_into().unwrap();
    let side_kernel =
        kernel_outlier_full(quant_term, &x_block, &hi, &lo, scale_w, row_q.outlier_mask);
    let side_oracle =
        oracle_outlier_full(quant_term, &x_block, &hi, &lo, scale_w, row_q.outlier_mask);
    assert_eq!(side_kernel.to_bits(), side_oracle.to_bits());

    // Zero double-counting: quantized path contributes zero at lane 7, sideband adds exact
    // dequantized weight * x_7.
    let w_out = dequant_full(hi[7], lo[7], scale_w);
    let outlier_exact = w_out.mul_add(row[7], 0.0);
    assert_eq!(
        side_kernel.to_bits(),
        (quant_term + outlier_exact).to_bits()
    );
    let double_count_probe = quant_term
        + kernel_block_term_full(scale_w, scale_x, full_signed_code(hi[7], lo[7]) * 127, 127)
        + outlier_exact;
    assert_ne!(side_kernel.to_bits(), double_count_probe.to_bits());
    assert!((side_kernel - quant_term).abs() > 0.5);

    // Non-finite and all-zero inputs produce clean zero masks / zero lanes.
    let nan_q = quantize_block(&[f32::NAN; 32], 1.0);
    assert_eq!(nan_q.outlier_mask, 0);
    assert!(nan_q.q.iter().all(|&v| v == 0));
    let zero_row = [0.0f32; 512];
    let zero_rms = row_rms(&zero_row);
    assert_eq!(zero_rms, 0.0);
    let zero_block: [f32; 32] = zero_row[0..32].try_into().unwrap();
    let zero_q = quantize_block(&zero_block, zero_rms);
    assert_eq!(zero_q.outlier_mask, 0);
    assert_eq!(zero_q.sum, 0);
    assert_eq!(zero_q.scale, 0.0);
}
