use super::super::common::*;
use crate::kernels::*;

#[test]
fn moe_mixed_u3_uprog24_parity() {
    let dev = test_device();
    let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    };

    // 1. NemoChonk ungated (act_kind = 4): U3Sliced stage1 -> Q8_1_BlockSum -> UProg24 stage2
    if dev.has_fixed_plane_dim(32) {
        let (in_dim, d_ff, n_exp, k_used) = (256usize, 256usize, 6usize, 4usize);
        let e_idx = [0u32, 2, 4, 5];
        let e_w = [0.35f32, 0.25, 0.22, 0.18];
        let x: Vec<f32> = (0..in_dim)
            .map(|i| (((i * 23 + 5) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let (mut u3_b2, mut u3_b1, mut u3_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut d24_hi, mut d24_lo, mut d24_sc) = (Vec::new(), Vec::new(), Vec::new());
        for e in 0..n_exp {
            let uw: Vec<f32> = (0..d_ff * in_dim)
                .map(|i| (((i + e * 13) * 19 % 53) as f32 - 26.0) * 0.02)
                .collect();
            let dw: Vec<f32> = (0..in_dim * d_ff)
                .map(|i| (((i + e * 17) * 11 % 47) as f32 - 23.0) * 0.02)
                .collect();
            let q3 = dubu_core::core::quantize_u3_sliced(&uw, d_ff, in_dim).unwrap();
            u3_b2.extend_from_slice(&q3.plane_b2);
            u3_b1.extend_from_slice(&q3.plane_b1);
            u3_sc.extend_from_slice(&q3.scales);
            let q24 = dubu_core::core::quantize_uprog24(&dw, in_dim, d_ff).unwrap();
            d24_hi.extend_from_slice(&q24.plane_hi);
            d24_lo.extend_from_slice(&q24.plane_lo);
            d24_sc.extend_from_slice(&q24.scales);
        }
        let g_u3_b2 = dev.create_u32(&u3_b2);
        let g_u3_b1 = dev.create_u32(&u3_b1);
        let g_u3_sc = dev.create_u32(&u3_sc);
        let g_d_hi = dev.create_u32(&d24_hi);
        let g_d_lo = dev.create_u32(&d24_lo);
        let g_d_sc = dev.create_u32(&d24_sc);
        let g_x = dev.create_f32(&x);
        let g_x_rot = dev.empty_f32(in_dim);
        quant::fwht_rows_block32(&dev, &g_x, &g_x_rot, in_dim);
        let g_idx = dev.create_u32(&e_idx);
        let g_w = dev.create_f32(&e_w);

        let g_act = dev.empty_f32(k_used * d_ff);
        let g_act_rot = dev.empty_f32(k_used * d_ff);
        let g_ref = dev.empty_f32(in_dim);
        moe::moe_stage1_u3_sliced_act(
            &dev,
            &g_u3_b2,
            &g_u3_b1,
            &g_u3_sc,
            &g_u3_b2,
            &g_u3_b1,
            &g_u3_sc,
            &g_x_rot,
            &g_idx,
            &g_act,
            Some(&g_act_rot),
            1,
            in_dim,
            d_ff,
            k_used,
            0.0,
            10.0,
            4,
        );
        moe::moe_stage2_uprog24_ex(
            &dev, &g_d_hi, &g_d_lo, &g_d_sc, &g_act_rot, &g_idx, &g_w, None, None, None, &g_ref, 1,
            in_dim, d_ff, k_used, false,
        );

        let g_a_qs = dev.empty_u32((k_used * d_ff / 4).next_multiple_of(4));
        let g_a_sc = dev.empty_f32(k_used * d_ff / 32);
        let g_a_sm = dev.empty_u32(k_used * d_ff / 32);
        let g_out = dev.empty_f32(in_dim);
        moe::moe_stage1_u3_sliced_act_q8_1_blocksum(
            &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_x_rot, &g_idx,
            &g_a_qs, &g_a_sc, &g_a_sm, 1, in_dim, d_ff, k_used, 0.0, 10.0, 4,
        );
        moe::moe_stage2_uprog24_q8_1_blocksum(
            &dev, &g_d_hi, &g_d_lo, &g_d_sc, &g_a_qs, &g_a_sc, &g_a_sm, &g_idx, &g_w, None, None,
            &g_out, 1, in_dim, d_ff, k_used,
        );
        let got = dev.read_f32(&g_out).unwrap();
        let exp = dev.read_f32(&g_ref).unwrap();
        let d = max_abs_diff(&got, &exp);
        let c = cos_sim(&got, &exp);
        let a_ref = dev.read_f32(&g_act_rot).unwrap();
        let a_qs = dev.read_u32(&g_a_qs).unwrap();
        let a_sc = dev.read_f32(&g_a_sc).unwrap();
        let a_sm = dev.read_u32(&g_a_sm).unwrap();
        let mut a_deq = vec![0.0f32; k_used * d_ff];
        for blk in 0..(k_used * d_ff / 32) {
            let mut sum_check = 0i32;
            for w_i in 0..8 {
                let word = a_qs[blk * 8 + w_i];
                for b_i in 0..4 {
                    let qi = ((word >> (b_i * 8)) as u8 as i8) as i32;
                    sum_check += qi;
                    a_deq[blk * 32 + w_i * 4 + b_i] = (qi as f32) * a_sc[blk];
                }
            }
            assert_eq!(a_sm[blk] as i32, sum_check, "q8 sum mismatch blk={blk}");
        }
        let a_cos = cos_sim(&a_deq, &a_ref);
        // Compare Q8_1 dp4a stage2 against FP32 stage2 given the exact same dequantized activations!
        let g_a_deq = dev.create_f32(&a_deq);
        let g_deq_ref = dev.empty_f32(in_dim);
        moe::moe_stage2_uprog24_ex(
            &dev, &g_d_hi, &g_d_lo, &g_d_sc, &g_a_deq, &g_idx, &g_w, None, None, None, &g_deq_ref,
            1, in_dim, d_ff, k_used, false,
        );
        let deq_ref = dev.read_f32(&g_deq_ref).unwrap();
        let d_exact = max_abs_diff(&got, &deq_ref);
        let c_exact = cos_sim(&got, &deq_ref);
        let max_ref = exp.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        eprintln!(
            "mixed ungated u3->uprog24: diff={d:.6} max_ref={max_ref:.6} cos={c:.6} act_cos={a_cos:.6} exact_deq_diff={d_exact:.6} exact_deq_cos={c_exact:.6}"
        );
        assert!(
            a_cos > 0.9999 && d_exact < 1e-4 && c_exact > 0.99999,
            "mixed ungated u3->uprog24 diff={d} max_ref={max_ref} cos={c} act_cos={a_cos} exact_deq_diff={d_exact}"
        );
    }

    // 2. Qwen4 gated (act_kind = 0): UProg24 stage1 q8_1 -> f32_rot -> U3Sliced splitk stage2 (+shared)
    if dev.has_fixed_plane_dim(32) {
        let (h, d_ff, n_exp, k_used) = (256usize, 128usize, 8usize, 8usize);
        let e_idx = [0u32, 3, 5, 7, 1, 2, 4, 6];
        let e_w = [0.20f32, 0.15, 0.12, 0.13, 0.10, 0.10, 0.09, 0.11];
        let x: Vec<f32> = (0..h)
            .map(|i| (((i * 19 + 3) % 43) as f32 - 21.0) * 0.025)
            .collect();
        let sh_out: Vec<f32> = (0..h)
            .map(|i| (((i * 11 + 7) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let sh_gate_val = 0.5f32;
        let (mut g_hi, mut g_lo, mut g_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut u_hi, mut u_lo, mut u_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut d_b2, mut d_b1, mut d_sc) = (Vec::new(), Vec::new(), Vec::new());
        for e in 0..n_exp {
            let gw: Vec<f32> = (0..d_ff * h)
                .map(|i| (((i + e * 7) * 13 % 47) as f32 - 23.0) * 0.02)
                .collect();
            let uw: Vec<f32> = (0..d_ff * h)
                .map(|i| (((i + e * 11) * 17 % 53) as f32 - 26.0) * 0.02)
                .collect();
            let dw: Vec<f32> = (0..h * d_ff)
                .map(|i| (((i + e * 19) * 23 % 41) as f32 - 20.0) * 0.02)
                .collect();
            let qg = dubu_core::core::quantize_uprog24(&gw, d_ff, h).unwrap();
            let qu = dubu_core::core::quantize_uprog24(&uw, d_ff, h).unwrap();
            let qd = dubu_core::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
            g_hi.extend_from_slice(&qg.plane_hi);
            g_lo.extend_from_slice(&qg.plane_lo);
            g_sc.extend_from_slice(&qg.scales);
            u_hi.extend_from_slice(&qu.plane_hi);
            u_lo.extend_from_slice(&qu.plane_lo);
            u_sc.extend_from_slice(&qu.scales);
            d_b2.extend_from_slice(&qd.plane_b2);
            d_b1.extend_from_slice(&qd.plane_b1);
            d_sc.extend_from_slice(&qd.scales);
        }
        let g_g_hi = dev.create_u32(&g_hi);
        let g_g_lo = dev.create_u32(&g_lo);
        let g_g_sc = dev.create_u32(&g_sc);
        let g_u_hi = dev.create_u32(&u_hi);
        let g_u_lo = dev.create_u32(&u_lo);
        let g_u_sc = dev.create_u32(&u_sc);
        let g_d_b2 = dev.create_u32(&d_b2);
        let g_d_b1 = dev.create_u32(&d_b1);
        let g_d_sc = dev.create_u32(&d_sc);
        let g_x = dev.create_f32(&x);
        let g_x_rot = dev.empty_f32(h);
        quant::fwht_rows_block32(&dev, &g_x, &g_x_rot, h);
        let g_x_qs = dev.empty_u32((h / 4).next_multiple_of(4));
        let g_x_sc = dev.empty_f32(h / 32);
        let g_x_sm = dev.empty_u32(h / 32);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &g_x, &g_x_qs, &g_x_sc, &g_x_sm, h);
        let g_idx = dev.create_u32(&e_idx);
        let g_w = dev.create_f32(&e_w);
        let g_sh = dev.create_f32(&sh_out);
        let g_sg = dev.create_f32(&[sh_gate_val]);
        let g_partial = dev.empty_f32(4 * h);
        let g_act = dev.empty_f32(k_used * d_ff);
        let g_act_rot_ref = dev.empty_f32(k_used * d_ff);
        let g_act_rot_q8 = dev.empty_f32(k_used * d_ff);
        let g_ref = dev.empty_f32(h);
        let g_out = dev.empty_f32(h);

        moe::moe_stage1_uprog24_act(
            &dev,
            &g_g_hi,
            &g_g_lo,
            &g_g_sc,
            &g_u_hi,
            &g_u_lo,
            &g_u_sc,
            &g_x_rot,
            &g_idx,
            None,
            &g_act,
            Some(&g_act_rot_ref),
            1,
            h,
            d_ff,
            k_used,
            1.0,
            0.0,
            0,
            false,
        );
        moe::moe_stage2_u3_sliced_splitk(
            &dev,
            &g_d_b2,
            &g_d_b1,
            &g_d_sc,
            &g_act_rot_ref,
            &g_idx,
            &g_w,
            Some(&g_sh),
            Some(&g_sg),
            &g_partial,
            &g_ref,
            1,
            h,
            d_ff,
            k_used,
            0,
        );

        moe::moe_stage1_uprog24_q8_1_blocksum_f32_rot(
            &dev,
            &g_g_hi,
            &g_g_lo,
            &g_g_sc,
            &g_u_hi,
            &g_u_lo,
            &g_u_sc,
            &g_x_qs,
            &g_x_sc,
            &g_x_sm,
            &g_idx,
            &g_act_rot_q8,
            1,
            h,
            d_ff,
            k_used,
            1.0,
            0.0,
            0,
        );
        moe::moe_stage2_u3_sliced_splitk(
            &dev,
            &g_d_b2,
            &g_d_b1,
            &g_d_sc,
            &g_act_rot_q8,
            &g_idx,
            &g_w,
            Some(&g_sh),
            Some(&g_sg),
            &g_partial,
            &g_out,
            1,
            h,
            d_ff,
            k_used,
            0,
        );
        let got = dev.read_f32(&g_out).unwrap();
        let exp = dev.read_f32(&g_ref).unwrap();
        let d = max_abs_diff(&got, &exp);
        let c = cos_sim(&got, &exp);
        let max_ref = exp.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        eprintln!("mixed gated uprog24->u3: diff={d:.6} max_ref={max_ref:.6} cos={c:.6}");
        assert!(
            c > 0.999 && d < 2e-2,
            "mixed gated uprog24->u3 diff={d} max_ref={max_ref} cos={c}"
        );
    }

    // 3. Fused weightless rms_norm_no_weight_fwht_q8_1_blocksum parity
    {
        let cols = 1024usize;
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 31 + 11) % 73) as f32 - 36.0) * 0.04)
            .collect();
        let gx = dev.create_f32(&x);
        let g_norm = dev.empty_f32(cols);
        let r_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
        let r_sc = dev.empty_f32(cols / 32);
        let r_sm = dev.empty_u32(cols / 32);
        let f_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
        let f_sc = dev.empty_f32(cols / 32);
        let f_sm = dev.empty_u32(cols / 32);
        norm::rms_norm_no_weight(&dev, &gx, &g_norm, 1, cols, 1e-6);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &g_norm, &r_qs, &r_sc, &r_sm, cols);
        norm::rms_norm_no_weight_fwht_q8_1_blocksum(&dev, &gx, &f_qs, &f_sc, &f_sm, 1, cols, 1e-6);
        assert_eq!(dev.read_u32(&f_qs).unwrap(), dev.read_u32(&r_qs).unwrap());
        assert_eq!(dev.read_u32(&f_sm).unwrap(), dev.read_u32(&r_sm).unwrap());
        let d_sc = max_abs_diff(&dev.read_f32(&f_sc).unwrap(), &dev.read_f32(&r_sc).unwrap());
        assert!(
            d_sc < 1e-5,
            "rms_norm_no_weight_fwht_q8_1_blocksum scale diff={d_sc}"
        );
    }
}

#[test]
fn moe_stage1_fp32_to_stage2_rp_dp4a_parity() {
    let dev = test_device();
    if !dev.has_fixed_plane_dim(32) {
        return;
    }
    let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    };

    // DeepSeek-like k=6, non-power-of-two bpr=3 (d_ff=96), fused shared_out across U3->U3, U3->U2, U2->U2
    let (h, d_ff, n_exp, k_used) = (256usize, 96usize, 8usize, 6usize);
    let e_idx = [0u32, 2, 5, 1, 7, 4];
    let e_w = [0.28f32, 0.20, 0.17, 0.14, 0.12, 0.09];
    let x: Vec<f32> = (0..h)
        .map(|i| (((i * 29 + 7) % 53) as f32 - 26.0) * 0.025)
        .collect();
    let sh_out: Vec<f32> = (0..h)
        .map(|i| (((i * 13 + 3) % 41) as f32 - 20.0) * 0.02)
        .collect();

    let (mut g3_b2, mut g3_b1, mut g3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut u3_b2, mut u3_b1, mut u3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut d3_b2, mut d3_b1, mut d3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut g2_b2, mut g2_sc) = (Vec::new(), Vec::new());
    let (mut u2_b2, mut u2_sc) = (Vec::new(), Vec::new());
    let (mut d2_b2, mut d2_sc) = (Vec::new(), Vec::new());
    for e in 0..n_exp {
        let gw: Vec<f32> = (0..d_ff * h)
            .map(|i| (((i + e * 7) * 17 % 47) as f32 - 23.0) * 0.02)
            .collect();
        let uw: Vec<f32> = (0..d_ff * h)
            .map(|i| (((i + e * 11) * 19 % 53) as f32 - 26.0) * 0.02)
            .collect();
        let dw: Vec<f32> = (0..h * d_ff)
            .map(|i| (((i + e * 13) * 23 % 43) as f32 - 21.0) * 0.02)
            .collect();
        let qg3 = dubu_core::core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
        let qu3 = dubu_core::core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
        let qd3 = dubu_core::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
        g3_b2.extend_from_slice(&qg3.plane_b2);
        g3_b1.extend_from_slice(&qg3.plane_b1);
        g3_sc.extend_from_slice(&qg3.scales);
        u3_b2.extend_from_slice(&qu3.plane_b2);
        u3_b1.extend_from_slice(&qu3.plane_b1);
        u3_sc.extend_from_slice(&qu3.scales);
        d3_b2.extend_from_slice(&qd3.plane_b2);
        d3_b1.extend_from_slice(&qd3.plane_b1);
        d3_sc.extend_from_slice(&qd3.scales);

        let qg2 = dubu_core::core::quantize_u2_i8(&gw, d_ff, h).unwrap();
        let qu2 = dubu_core::core::quantize_u2_i8(&uw, d_ff, h).unwrap();
        let qd2 = dubu_core::core::quantize_u2_i8(&dw, h, d_ff).unwrap();
        g2_b2.extend_from_slice(&qg2.plane_b2);
        g2_sc.extend_from_slice(&qg2.scales);
        u2_b2.extend_from_slice(&qu2.plane_b2);
        u2_sc.extend_from_slice(&qu2.scales);
        d2_b2.extend_from_slice(&qd2.plane_b2);
        d2_sc.extend_from_slice(&qd2.scales);
    }

    let g_g3_b2 = dev.create_u32(&g3_b2);
    let g_g3_b1 = dev.create_u32(&g3_b1);
    let g_g3_sc = dev.create_u32(&g3_sc);
    let g_u3_b2 = dev.create_u32(&u3_b2);
    let g_u3_b1 = dev.create_u32(&u3_b1);
    let g_u3_sc = dev.create_u32(&u3_sc);
    let g_d3_b2 = dev.create_u32(&d3_b2);
    let g_d3_b1 = dev.create_u32(&d3_b1);
    let g_d3_sc = dev.create_u32(&d3_sc);
    let g_g2_b2 = dev.create_u32(&g2_b2);
    let g_g2_sc = dev.create_u32(&g2_sc);
    let g_u2_b2 = dev.create_u32(&u2_b2);
    let g_u2_sc = dev.create_u32(&u2_sc);
    let g_d2_b2 = dev.create_u32(&d2_b2);
    let g_d2_sc = dev.create_u32(&d2_sc);

    let g_x = dev.create_f32(&x);
    let g_x_rot = dev.empty_f32(h);
    quant::fwht_rows_block32(&dev, &g_x, &g_x_rot, h);
    let g_idx = dev.create_u32(&e_idx);
    let g_w = dev.create_f32(&e_w);
    let g_sh = dev.create_f32(&sh_out);
    let g_act = dev.empty_f32(k_used * d_ff);
    let g_act_rot = dev.empty_f32(k_used * d_ff);
    let g_a_qs = dev.empty_u32((k_used * d_ff / 4).next_multiple_of(4));
    let g_a_sc = dev.empty_f32(k_used * d_ff / 32);
    let g_a_sm = dev.empty_u32(k_used * d_ff / 32);
    let g_ref = dev.empty_f32(h);
    let g_out = dev.empty_f32(h);

    for (tag, s1_u3, s2_u3) in [
        ("u3->u3", true, true),
        ("u3->u2", true, false),
        ("u2->u2", false, false),
    ] {
        if s1_u3 {
            moe::moe_stage1_u3_sliced_act(
                &dev,
                &g_g3_b2,
                &g_g3_b1,
                &g_g3_sc,
                &g_u3_b2,
                &g_u3_b1,
                &g_u3_sc,
                &g_x_rot,
                &g_idx,
                &g_act,
                Some(&g_act_rot),
                1,
                h,
                d_ff,
                k_used,
                0.0,
                0.0,
                0,
            );
            moe::moe_stage1_u3_sliced_act_q8_1_blocksum(
                &dev, &g_g3_b2, &g_g3_b1, &g_g3_sc, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_x_rot, &g_idx,
                &g_a_qs, &g_a_sc, &g_a_sm, 1, h, d_ff, k_used, 0.0, 0.0, 0,
            );
        } else {
            moe::moe_stage1_u2_i8_act(
                &dev,
                &g_g2_b2,
                &g_g2_sc,
                &g_u2_b2,
                &g_u2_sc,
                &g_x_rot,
                &g_idx,
                &g_act,
                Some(&g_act_rot),
                1,
                h,
                d_ff,
                k_used,
                0.0,
                0.0,
                0,
            );
            moe::moe_stage1_u2_i8_act_q8_1_blocksum(
                &dev, &g_g2_b2, &g_g2_sc, &g_u2_b2, &g_u2_sc, &g_x_rot, &g_idx, &g_a_qs, &g_a_sc,
                &g_a_sm, 1, h, d_ff, k_used, 0.0, 0.0, 0,
            );
        }
        if s2_u3 {
            moe::moe_stage2_u3_sliced(
                &dev,
                &g_d3_b2,
                &g_d3_b1,
                &g_d3_sc,
                &g_act_rot,
                &g_idx,
                &g_w,
                Some(&g_sh),
                &g_ref,
                1,
                h,
                d_ff,
                k_used,
            );
            moe::moe_stage2_u3_sliced_q8_1_blocksum(
                &dev,
                &g_d3_b2,
                &g_d3_b1,
                &g_d3_sc,
                &g_a_qs,
                &g_a_sc,
                &g_a_sm,
                &g_idx,
                &g_w,
                Some(&g_sh),
                None,
                &g_out,
                1,
                h,
                d_ff,
                k_used,
            );
        } else {
            moe::moe_stage2_u2_i8(
                &dev,
                &g_d2_b2,
                &g_d2_sc,
                &g_act_rot,
                &g_idx,
                &g_w,
                Some(&g_sh),
                &g_ref,
                1,
                h,
                d_ff,
                k_used,
            );
            moe::moe_stage2_u2_i8_q8_1_blocksum(
                &dev,
                &g_d2_b2,
                &g_d2_sc,
                &g_a_qs,
                &g_a_sc,
                &g_a_sm,
                &g_idx,
                &g_w,
                Some(&g_sh),
                None,
                &g_out,
                1,
                h,
                d_ff,
                k_used,
            );
        }
        let got = dev.read_f32(&g_out).unwrap();
        let exp = dev.read_f32(&g_ref).unwrap();
        let c = cos_sim(&got, &exp);
        let d = max_abs_diff(&got, &exp);
        assert!(c > 0.999, "{tag} cos={c} diff={d}");
    }
}

#[test]
fn moe_topk_sqrtsoftplus_bias_384_w32_parity() {
    let dev = test_device();
    let (n_experts, k_used) = (384usize, 6usize);
    let logits: Vec<f32> = (0..n_experts)
        .map(|i| (((i * 73 + 19) % 251) as f32 - 125.0) * 0.03)
        .collect();
    let bias: Vec<f32> = (0..n_experts)
        .map(|i| (((i * 41 + 7) % 97) as f32 - 48.0) * 0.005)
        .collect();

    let g_logits = dev.create_f32(&logits);
    let g_bias = dev.create_f32(&bias);
    let g_idx = dev.empty_u32(k_used);
    let g_w = dev.empty_f32(k_used);
    moe::moe_topk_sqrtsoftplus_bias(
        &dev,
        &g_logits,
        Some(&g_bias),
        &g_idx,
        &g_w,
        1,
        n_experts,
        k_used,
        true,
        2.5,
    );
    let got_idx = dev.read_u32(&g_idx).unwrap();
    let got_w = dev.read_f32(&g_w).unwrap();

    let probs: Vec<f32> = logits
        .iter()
        .map(|&l| {
            let sp = if l > 20.0 { l } else { (1.0 + l.exp()).ln() };
            sp.max(0.0).sqrt()
        })
        .collect();
    let mut scores: Vec<f32> = probs
        .iter()
        .zip(bias.iter())
        .map(|(&p, &b)| p + b)
        .collect();
    let mut ref_idx = Vec::with_capacity(k_used);
    let mut ref_w = Vec::with_capacity(k_used);
    for _ in 0..k_used {
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &s) in scores.iter().enumerate() {
            if s > bv {
                bv = s;
                bi = i;
            }
        }
        ref_idx.push(bi as u32);
        ref_w.push(probs[bi]);
        scores[bi] = f32::NEG_INFINITY;
    }
    let w_sum: f32 = ref_w.iter().sum::<f32>().max(1e-9);
    for w in &mut ref_w {
        *w = (*w / w_sum) * 2.5;
    }
    assert_eq!(got_idx, ref_idx, "384-expert w32 top-k indices mismatch");
    let d = max_abs_diff(&got_w, &ref_w);
    assert!(d < 1e-4, "384-expert w32 top-k weights diff={d}");
}

#[test]
fn moe_u3_sliced_rq_s2_and_dp4a_s1_shapes_parity() {
    let dev = test_device();
    if !dev.supports_native_dp4a || !dev.supports_f16 || !dev.has_fixed_plane_dim(32) {
        return;
    }
    let (n_exp, h, k_used) = (8usize, 128usize, 6usize);
    let top_idx: Vec<u32> = vec![0, 2, 3, 5, 6, 7];
    let top_w: Vec<f32> = vec![0.30, 0.22, 0.18, 0.12, 0.10, 0.08];
    let x: Vec<f32> = (0..h)
        .map(|i| (((i * 29 + 11) % 83) as f32 - 41.0) * 0.04)
        .collect();
    let shared: Vec<f32> = (0..h)
        .map(|i| (((i * 17 + 3) % 53) as f32 - 26.0) * 0.02)
        .collect();

    let g_x = dev.create_f32(&x);
    let g_sh = dev.create_f32(&shared);
    let g_idx = dev.create_u32(&top_idx);
    let g_w = dev.create_f32(&top_w);
    let g_xqs = dev.empty_u32((h / 4).next_multiple_of(4));
    let g_xsc = dev.empty_f32(h / 32);
    let g_xsm = dev.empty_u32(h / 32);
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &g_x, &g_xqs, &g_xsc, &g_xsm, h);

    let mut x_rot = x.clone();
    dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();
    let g_xr = dev.create_f32(&x_rot);

    // Cover both two-per-wave (`d_ff=512`, `bpr=16`) and DeepSeek TP2 (`d_ff=1152`, `bpr=36`).
    for d_ff in [512usize, 1152usize] {
        let mut g3_b2 = Vec::new();
        let mut g3_b1 = Vec::new();
        let mut g3_sc = Vec::new();
        let mut u3_b2 = Vec::new();
        let mut u3_b1 = Vec::new();
        let mut u3_sc = Vec::new();
        let mut d3_b2 = Vec::new();
        let mut d3_b1 = Vec::new();
        let mut d3_sc = Vec::new();
        for e in 0..n_exp {
            let gw: Vec<f32> = (0..d_ff * h)
                .map(|i| ((((i + e * 31) * 19 + 5) % 61) as f32 - 30.0) * 0.015)
                .collect();
            let uw: Vec<f32> = (0..d_ff * h)
                .map(|i| ((((i + e * 37) * 23 + 7) % 59) as f32 - 29.0) * 0.015)
                .collect();
            let dw: Vec<f32> = (0..h * d_ff)
                .map(|i| ((((i + e * 43) * 13 + 9) % 67) as f32 - 33.0) * 0.012)
                .collect();
            let gq = dubu_core::core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
            let uq = dubu_core::core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
            let dq = dubu_core::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
            g3_b2.extend_from_slice(&gq.plane_b2);
            g3_b1.extend_from_slice(&gq.plane_b1);
            g3_sc.extend_from_slice(&gq.scales);
            u3_b2.extend_from_slice(&uq.plane_b2);
            u3_b1.extend_from_slice(&uq.plane_b1);
            u3_sc.extend_from_slice(&uq.scales);
            d3_b2.extend_from_slice(&dq.plane_b2);
            d3_b1.extend_from_slice(&dq.plane_b1);
            d3_sc.extend_from_slice(&dq.scales);
        }
        let (gg2, gg1, ggs) = (
            dev.create_u32(&g3_b2),
            dev.create_u32(&g3_b1),
            dev.create_u32(&g3_sc),
        );
        let (gu2, gu1, gus) = (
            dev.create_u32(&u3_b2),
            dev.create_u32(&u3_b1),
            dev.create_u32(&u3_sc),
        );
        let (gd2, gd1, gds) = (
            dev.create_u32(&d3_b2),
            dev.create_u32(&d3_b1),
            dev.create_u32(&d3_sc),
        );
        let g_act = dev.empty_f32(k_used * d_ff);
        let g_act_rot = dev.empty_f32(k_used * d_ff);
        let g_aqs = dev.empty_u32((k_used * d_ff / 4).next_multiple_of(4));
        let g_asc = dev.empty_f32(k_used * d_ff / 32);
        let g_asm = dev.empty_u32(k_used * d_ff / 32);
        let g_ref = dev.empty_f32(h);
        let g_out = dev.empty_f32(h);

        moe::moe_stage1_u3_sliced_act(
            &dev,
            &gg2,
            &gg1,
            &ggs,
            &gu2,
            &gu1,
            &gus,
            &g_xr,
            &g_idx,
            &g_act,
            Some(&g_act_rot),
            1,
            h,
            d_ff,
            k_used,
            0.0,
            0.0,
            0,
        );
        moe::moe_stage2_u3_sliced(
            &dev,
            &gd2,
            &gd1,
            &gds,
            &g_act_rot,
            &g_idx,
            &g_w,
            Some(&g_sh),
            &g_ref,
            1,
            h,
            d_ff,
            k_used,
        );

        moe::moe_forward_u3_sliced_q8_1_blocksum(
            &dev,
            &gg2,
            &gg1,
            &ggs,
            &gu2,
            &gu1,
            &gus,
            &gd2,
            &gd1,
            &gds,
            &g_xqs,
            &g_xsc,
            &g_xsm,
            &g_idx,
            &g_w,
            &g_aqs,
            &g_asc,
            &g_asm,
            Some(&g_sh),
            None,
            &g_out,
            1,
            h,
            d_ff,
            k_used,
            0.0,
            0.0,
            0,
        );
        let got = dev.read_f32(&g_out).unwrap();
        let exp = dev.read_f32(&g_ref).unwrap();
        let dot: f64 = got
            .iter()
            .zip(exp.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let na: f64 = got
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = exp
            .iter()
            .map(|&b| (b as f64) * (b as f64))
            .sum::<f64>()
            .sqrt();
        let c = if na > 0.0 && nb > 0.0 {
            dot / (na * nb)
        } else {
            0.0
        };
        let d = max_abs_diff(&got, &exp);
        assert!(c > 0.999, "d_ff={d_ff} u3 rq s2 + dp4a s1 cos={c} diff={d}");
    }
}
