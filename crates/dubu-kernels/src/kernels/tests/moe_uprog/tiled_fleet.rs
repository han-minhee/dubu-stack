use super::*;

#[test]
fn moe_uprog24_tiled_dp4a_and_draft_parity() {
    let dev = test_device();
    if !dev.supports_native_dp4a || !dev.supports_f16 || dev.plane_size_min < 16 {
        return;
    }
    let n_exp = 256usize;
    let k_used = 8usize;
    let h = 64usize;
    let d_ff = 64usize;

    let mk_w = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i * 19 + seed * 37) % 101) as f32 - 50.0) * 0.015)
            .collect()
    };

    let mut g_hi = Vec::new();
    let mut g_lo = Vec::new();
    let mut g_sc = Vec::new();
    let mut u_hi = Vec::new();
    let mut u_lo = Vec::new();
    let mut u_sc = Vec::new();
    let mut d_hi = Vec::new();
    let mut d_lo = Vec::new();
    let mut d_sc = Vec::new();
    for e in 0..n_exp {
        let qg = dubu_core::core::quantize_uprog24(&mk_w(d_ff, h, 3 + e), d_ff, h).unwrap();
        let qu = dubu_core::core::quantize_uprog24(&mk_w(d_ff, h, 17 + e), d_ff, h).unwrap();
        let qd = dubu_core::core::quantize_uprog24(&mk_w(h, d_ff, 31 + e), h, d_ff).unwrap();
        g_hi.extend_from_slice(&qg.plane_hi);
        g_lo.extend_from_slice(&qg.plane_lo);
        g_sc.extend_from_slice(&qg.scales);
        u_hi.extend_from_slice(&qu.plane_hi);
        u_lo.extend_from_slice(&qu.plane_lo);
        u_sc.extend_from_slice(&qu.scales);
        d_hi.extend_from_slice(&qd.plane_hi);
        d_lo.extend_from_slice(&qd.plane_lo);
        d_sc.extend_from_slice(&qd.scales);
    }

    let gg_hi = dev.create_u32(&g_hi);
    let gg_lo = dev.create_u32(&g_lo);
    let gg_sc = dev.create_u32(&g_sc);
    let gu_hi = dev.create_u32(&u_hi);
    let gu_lo = dev.create_u32(&u_lo);
    let gu_sc = dev.create_u32(&u_sc);
    let gd_hi = dev.create_u32(&d_hi);
    let gd_lo = dev.create_u32(&d_lo);
    let gd_sc = dev.create_u32(&d_sc);

    // 1. Draft DP4A B=1 parity vs moe_forward_uprog24_draft
    {
        let x: Vec<f32> = (0..h)
            .map(|i| (((i * 23 + 7) % 83) as f32 - 41.0) * 0.025)
            .collect();
        let tidx: Vec<u32> = (0..k_used).map(|s| ((s * 29 + 5) % n_exp) as u32).collect();
        let tw: Vec<f32> = (0..k_used)
            .map(|s| 1.0 / (k_used as f32) + (s as f32) * 0.01)
            .collect();
        let sh = vec![0.12f32; h];
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(h);
        let gx_q8_qs = dev.empty_u32((h / 4).next_multiple_of(4));
        let gx_q8_sc = dev.empty_f32(h / 32);
        let gtidx = dev.create_u32(&tidx);
        let gtw = dev.create_f32(&tw);
        let gsh = dev.create_f32(&sh);
        let gact = dev.empty_f32((k_used * d_ff).next_multiple_of(4));
        let gact_rot = dev.empty_f32(k_used * d_ff);
        let gact_qs = dev.empty_u32((k_used * d_ff / 4).next_multiple_of(4));
        let gact_sc = dev.empty_f32(k_used * d_ff / 32);
        let g_ref = dev.empty_f32(h);
        let g_got = dev.empty_f32(h);

        quant::fwht_rows_block32(&dev, &gx, &gx_rot, h);
        moe::moe_forward_uprog24_draft(
            &dev,
            &gg_hi,
            &gg_sc,
            &gu_hi,
            &gu_sc,
            &gd_hi,
            &gd_sc,
            &gx_rot,
            &gtidx,
            &gtw,
            &gact,
            &gact_rot,
            Some(&gsh),
            &g_ref,
            1,
            h,
            d_ff,
            k_used,
            false,
            1.0,
            0.0,
        );
        quant::fwht_rows_block32_q8_1(&dev, &gx, &gx_q8_qs, &gx_q8_sc, h);
        moe::moe_forward_uprog24_draft_q8_1(
            &dev,
            &gg_hi,
            &gg_sc,
            &gu_hi,
            &gu_sc,
            &gd_hi,
            &gd_sc,
            &gx_q8_qs,
            &gx_q8_sc,
            &gtidx,
            &gtw,
            &gact_qs,
            &gact_sc,
            Some(&gsh),
            None,
            &g_got,
            h,
            d_ff,
            k_used,
            false,
            1.0,
            0.0,
        );
        let ref_v = dev.read_f32(&g_ref).unwrap();
        let got_v = dev.read_f32(&g_got).unwrap();
        let diff = max_abs_diff(&got_v, &ref_v);
        assert!(diff < 0.08, "moe uprog24 draft dp4a diff={diff}");
    }

    // 2. Tiled DP4A batch=4 & batch=16 (256 experts, k_used=8) parity vs FP32 reference
    for batch in [4usize, 16usize] {
        let x: Vec<f32> = (0..batch * h)
            .map(|i| (((i * 23 + 7) % 83) as f32 - 41.0) * 0.025)
            .collect();
        let mut tidx = Vec::with_capacity(batch * k_used);
        let mut tw = Vec::with_capacity(batch * k_used);
        for t in 0..batch {
            for s in 0..k_used {
                tidx.push(((t * 17 + s * 31) % n_exp) as u32);
                tw.push(0.10 + (s as f32) * 0.01);
            }
        }
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(batch * h);
        let gx_q8_qs = dev.empty_u32((batch * h / 4).next_multiple_of(4));
        let gx_q8_sc = dev.empty_f32(batch * h / 32);
        let gtidx = dev.create_u32(&tidx);
        let gtw = dev.create_f32(&tw);
        let gact = dev.empty_f32((batch * k_used * d_ff).next_multiple_of(4));
        let gact_rot = dev.empty_f32(batch * k_used * d_ff);
        let gact_qs = dev.empty_u32((batch * k_used * d_ff / 4).next_multiple_of(4));
        let gact_sc = dev.empty_f32(batch * k_used * d_ff / 32);
        let gslot = dev.empty_f32(batch * k_used * h);
        let gtm = dev.empty_u32(896 * 34);
        let gtc = dev.empty_u32(1);
        let g_ref = dev.empty_f32(batch * h);
        let g_got = dev.empty_f32(batch * h);

        quant::fwht_rows_block32(&dev, &gx, &gx_rot, batch * h);
        // Reference via FP32 Stage 1 + FWHT + Stage 2
        moe::moe_stage1_uprog24(
            &dev, &gg_hi, &gg_lo, &gg_sc, &gu_hi, &gu_lo, &gu_sc, &gx_rot, &gtidx, &gact, batch, h,
            d_ff, k_used, false, 1.0, 0.0,
        );
        quant::fwht_rows_block32(&dev, &gact, &gact_rot, batch * k_used * d_ff);
        moe::moe_stage2_uprog24(
            &dev, &gd_hi, &gd_lo, &gd_sc, &gact_rot, &gtidx, &gtw, None, &g_ref, batch, h, d_ff,
            k_used,
        );

        quant::fwht_rows_block32_q8_1(&dev, &gx, &gx_q8_qs, &gx_q8_sc, batch * h);
        moe::moe_forward_uprog24_q8_1_batch(
            &dev,
            &gg_hi,
            &gg_lo,
            &gg_sc,
            &gu_hi,
            &gu_lo,
            &gu_sc,
            &gd_hi,
            &gd_lo,
            &gd_sc,
            &gx_q8_qs,
            &gx_q8_sc,
            &gtidx,
            &gtw,
            &gact_qs,
            &gact_sc,
            None,
            Some(&gslot),
            Some((&gtm, &gtc)),
            &g_got,
            batch,
            h,
            d_ff,
            k_used,
            false,
            1.0,
            0.0,
        );

        let ref_v = dev.read_f32(&g_ref).unwrap();
        let got_v = dev.read_f32(&g_got).unwrap();
        let diff = max_abs_diff(&got_v, &ref_v);
        let rmse = (got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (ref_v.len() as f32))
            .sqrt();
        assert!(
            diff < 0.12 && rmse < 0.03,
            "moe uprog24 tiled dp4a batch={batch} diff={diff} rmse={rmse}"
        );
    }
}

#[test]
fn fleet_opt_q4k_q6k_and_ggml_raw_moe_parity() {
    let dev = test_device();
    let rows = 128usize;
    let cols = 512usize;

    // 1. Q4_K row_pair / row4 + fused gate_up_geglu & gate_up_swiglu parity
    {
        let mut g_raw = Vec::new();
        let mut u_raw = Vec::new();
        let mut g_deq = vec![0.0f32; rows * cols];
        let mut u_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let vg: Vec<f32> = (0..cols)
                .map(|c| ((((r * 13 + c * 7) % 89) as f32) - 44.0) * 0.015)
                .collect();
            let vu: Vec<f32> = (0..cols)
                .map(|c| ((((r * 17 + c * 11) % 79) as f32) - 39.0) * 0.015)
                .collect();
            let rg = quantize_q4_k_row(&vg).unwrap();
            let ru = quantize_q4_k_row(&vu).unwrap();
            dequantize_row(DType::Q4_K, &rg, &mut g_deq[r * cols..(r + 1) * cols]).unwrap();
            dequantize_row(DType::Q4_K, &ru, &mut u_deq[r * cols..(r + 1) * cols]).unwrap();
            g_raw.extend_from_slice(&rg);
            u_raw.extend_from_slice(&ru);
        }
        let rep_g = repack_q4_k(&g_raw, rows, cols).unwrap();
        let rep_u = repack_q4_k(&u_raw, rows, cols).unwrap();
        let gg_qs = dev.create_u32(&rep_g.qs);
        let gg_sm = dev.create_u32(&rep_g.scales_mins);
        let gu_qs = dev.create_u32(&rep_u.qs);
        let gu_sm = dev.create_u32(&rep_u.scales_mins);

        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let gx = dev.create_f32(&x);

        let exp_g_raw = dubu_core::core::cpu_matvec_f32(&g_deq, &x, rows, cols, 1);
        let exp_u_raw = dubu_core::core::cpu_matvec_f32(&u_deq, &x, rows, cols, 1);

        let g_partial = dev.empty_f32(rows * 2);
        let gout_ref_g = dev.empty_f32(rows);
        gemv::gemv_q4k_soa(
            &dev,
            &gg_qs,
            &gg_sm,
            &gx,
            &gout_ref_g,
            Some(&g_partial),
            rows,
            cols,
            1,
            2,
        );
        let exp_g = dev.read_f32(&gout_ref_g).unwrap();
        let gout_ref_u = dev.empty_f32(rows);
        gemv::gemv_q4k_soa(
            &dev,
            &gu_qs,
            &gu_sm,
            &gx,
            &gout_ref_u,
            Some(&g_partial),
            rows,
            cols,
            1,
            2,
        );
        let exp_u = dev.read_f32(&gout_ref_u).unwrap();
        assert!(max_abs_diff(&exp_g, &exp_g_raw) < 5e-2);
        assert!(max_abs_diff(&exp_u, &exp_u_raw) < 5e-2);

        let gout_soa = dev.empty_f32(rows);
        gemv::gemv_q4k_soa(&dev, &gg_qs, &gg_sm, &gx, &gout_soa, None, rows, cols, 1, 1);
        let got_soa = dev.read_f32(&gout_soa).unwrap();
        assert!(
            max_abs_diff(&got_soa, &exp_g) < 1e-3,
            "q4k soa diff={}",
            max_abs_diff(&got_soa, &exp_g)
        );

        let gout_pair = dev.empty_f32(rows);
        gemv::gemv_q4k_soa_row_pair(&dev, &gg_qs, &gg_sm, &gx, &gout_pair, rows, cols, 1);
        let got_pair = dev.read_f32(&gout_pair).unwrap();
        assert!(
            max_abs_diff(&got_pair, &exp_g) < 1e-3,
            "q4k row_pair diff={}",
            max_abs_diff(&got_pair, &exp_g)
        );

        let c_gelu = 0.797_884_6_f32;
        let exp_geglu: Vec<f32> = exp_g
            .iter()
            .zip(exp_u.iter())
            .map(|(&g, &u)| {
                let gelu = 0.5 * g * (1.0 + (c_gelu * (g + 0.044715 * g * g * g)).tanh());
                gelu * u
            })
            .collect();
        let gout_geglu = dev.empty_f32(rows);
        gemv::gemv_q4k_soa_gate_up_geglu_b1(
            &dev,
            &gg_qs,
            &gg_sm,
            &gu_qs,
            &gu_sm,
            &gx,
            &gout_geglu,
            rows,
            cols,
        );
        let got_geglu = dev.read_f32(&gout_geglu).unwrap();
        assert!(
            max_abs_diff(&got_geglu, &exp_geglu) < 1e-3,
            "q4k fused geglu diff={}",
            max_abs_diff(&got_geglu, &exp_geglu)
        );

        let exp_swiglu: Vec<f32> = exp_g
            .iter()
            .zip(exp_u.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let gout_swiglu = dev.empty_f32(rows);
        gemv::gemv_q4k_soa_gate_up_swiglu_b1(
            &dev,
            &gg_qs,
            &gg_sm,
            &gu_qs,
            &gu_sm,
            &gx,
            &gout_swiglu,
            rows,
            cols,
        );
        let got_swiglu = dev.read_f32(&gout_swiglu).unwrap();
        assert!(
            max_abs_diff(&got_swiglu, &exp_swiglu) < 1e-3,
            "q4k fused swiglu diff={}",
            max_abs_diff(&got_swiglu, &exp_swiglu)
        );

        if dev.supports_native_dp4a && dev.supports_f16 {
            let x_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(cols / 32);
            gemv::quantize_f32_to_q8_1(&dev, &gx, &x_qs, &x_scales, 1, cols);

            let gout_q81 = dev.empty_f32(rows);
            gemv::gemv_q4k_soa_q8_1_b1(
                &dev, &gg_qs, &gg_sm, &x_qs, &x_scales, &gout_q81, rows, cols,
            );
            let got_q81 = dev.read_f32(&gout_q81).unwrap();
            let diff_q81 = max_abs_diff(&got_q81, &exp_g);
            assert!(diff_q81 < 5e-2, "q4k q8_1 b1 diff={diff_q81}");

            let gout_geglu_q81 = dev.empty_f32(rows);
            gemv::gemv_q4k_soa_q8_1_gate_up_geglu_b1(
                &dev,
                &gg_qs,
                &gg_sm,
                &gu_qs,
                &gu_sm,
                &x_qs,
                &x_scales,
                &gout_geglu_q81,
                rows,
                cols,
            );
            let got_geglu_q81 = dev.read_f32(&gout_geglu_q81).unwrap();
            let diff_geglu_q81 = max_abs_diff(&got_geglu_q81, &exp_geglu);
            assert!(
                diff_geglu_q81 < 1e-1,
                "q4k q8_1 gate_up_geglu diff={diff_geglu_q81}"
            );
        }
    }

    // 2. Q6_K row4 / factored row_pair parity
    {
        let blocks_per_row = cols / 256;
        let raw_blocks = rows * blocks_per_row;
        let mut raw = vec![0u8; raw_blocks * 210];
        for b in 0..raw_blocks {
            let base = b * 210;
            for i in 0..128 {
                raw[base + i] = ((b * 13 + i * 7) & 0xFF) as u8;
            }
            for i in 0..64 {
                raw[base + 128 + i] = ((b * 11 + i * 5) & 0xFF) as u8;
            }
            for i in 0..16 {
                raw[base + 192 + i] = (((i as i32 * 5 + b as i32) % 21) - 10) as i8 as u8;
            }
            let d = half::f16::from_f32(0.05 + ((b % 7) as f32) * 0.015).to_le_bytes();
            raw[base + 208] = d[0];
            raw[base + 209] = d[1];
        }
        let soa = repack_q6_k(&raw, rows, cols).unwrap();
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_repacked_q6_k_row(
                &soa,
                r,
                &mut w_deq[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let gql = dev.create_u32(&soa.ql);
        let gqh = dev.create_u32(&soa.qh);
        let gsc = dev.create_u32(&soa.scales);
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.4)
            .collect();
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(rows);
        gemv::gemv_q6k_soa(&dev, &gql, &gqh, &gsc, &gx, &gout, rows, cols, 1);
        let got = dev.read_f32(&gout).unwrap();
        let exp = dubu_core::core::cpu_matvec_f32(&w_deq, &x, rows, cols, 1);
        assert!(
            max_abs_diff(&got, &exp) < 1e-3,
            "q6k soa gemv diff={}",
            max_abs_diff(&got, &exp)
        );
    }

    // 3. Unclamped moe_forward_ggml_raw_grouped with fused shared-expert add parity
    // Exercise guarded tails and full-width HIP dots with a one-row tail.
    let mut dev = dev;
    dev.profile.backend_name = "rocm-hip".into();
    for batch in [8usize, 49] {
        let h = 256usize;
        let d_ff = 256usize;
        let n_exp = 6usize;
        let k_used = 2usize;
        let mut g_bytes = Vec::new();
        let mut u_bytes = Vec::new();
        let mut d_bytes = Vec::new();
        let mut g_deq = vec![0.0f32; n_exp * d_ff * h];
        let mut u_deq = vec![0.0f32; n_exp * d_ff * h];
        let mut d_deq = vec![0.0f32; n_exp * h * d_ff];
        for r in 0..(n_exp * d_ff) {
            let vg: Vec<f32> = (0..h)
                .map(|c| ((((r * 13 + c * 7) % 89) as f32) - 44.0) * 0.015)
                .collect();
            let vu: Vec<f32> = (0..h)
                .map(|c| ((((r * 17 + c * 11) % 79) as f32) - 39.0) * 0.015)
                .collect();
            let rg = quantize_q4_k_row(&vg).unwrap();
            let ru = quantize_q4_k_row(&vu).unwrap();
            dequantize_row(DType::Q4_K, &rg, &mut g_deq[r * h..(r + 1) * h]).unwrap();
            dequantize_row(DType::Q4_K, &ru, &mut u_deq[r * h..(r + 1) * h]).unwrap();
            g_bytes.extend_from_slice(&rg);
            u_bytes.extend_from_slice(&ru);
        }
        for r in 0..(n_exp * h) {
            let vd: Vec<f32> = (0..d_ff)
                .map(|c| ((((r * 19 + c * 5) % 83) as f32) - 41.0) * 0.015)
                .collect();
            let rd = quantize_q4_k_row(&vd).unwrap();
            dequantize_row(DType::Q4_K, &rd, &mut d_deq[r * d_ff..(r + 1) * d_ff]).unwrap();
            d_bytes.extend_from_slice(&rd);
        }
        let bytes_to_u32 = |b: &[u8]| -> Vec<u32> {
            b.chunks(4)
                .map(|c| {
                    let mut a = [0u8; 4];
                    a[..c.len()].copy_from_slice(c);
                    u32::from_le_bytes(a)
                })
                .collect()
        };
        let gg_raw = dev.create_u32(&bytes_to_u32(&g_bytes));
        let gu_raw = dev.create_u32(&bytes_to_u32(&u_bytes));
        let gd_raw = dev.create_u32(&bytes_to_u32(&d_bytes));

        let x: Vec<f32> = (0..batch * h)
            .map(|i| (((i * 23 + 5) % 67) as f32 - 33.0) * 0.04)
            .collect();
        let sh_out: Vec<f32> = (0..batch * h)
            .map(|i| ((i as f32) * 0.037).sin() * 0.3)
            .collect();
        let sh_gate: Vec<f32> = (0..batch).map(|t| (t as f32 - 3.5) * 0.25).collect();
        let mut top_idx = Vec::with_capacity(batch * k_used);
        let mut top_w = Vec::with_capacity(batch * k_used);
        for t in 0..batch {
            for s in 0..k_used {
                top_idx.push(((t * 3 + s * 2) % n_exp) as u32);
                top_w.push(0.15 + 0.05 * (s as f32));
            }
        }
        let gx = dev.create_f32(&x);
        let gti = dev.create_u32(&top_idx);
        let gtw = dev.create_f32(&top_w);
        let g_off = dev.empty_u32(n_exp + 1);
        let g_st = dev.empty_u32(batch * k_used);
        let g_sw = dev.empty_f32(batch * k_used);
        let g_sts = dev.empty_u32(batch * k_used);
        let g_act = dev.empty_f32(batch * k_used * d_ff);
        let g_go = dev.empty_f32(batch * k_used * h);
        let g_sh_out = dev.create_f32(&sh_out);
        let g_sh_gate = dev.create_f32(&sh_gate);
        let gout = dev.empty_f32(batch * h);

        moe::moe_forward_ggml_raw_grouped(
            &dev,
            &gg_raw,
            DType::Q4_K,
            &gu_raw,
            DType::Q4_K,
            &gd_raw,
            DType::Q4_K,
            &gx,
            &gti,
            &gtw,
            &g_off,
            &g_st,
            &g_sw,
            &g_sts,
            &g_act,
            &g_go,
            Some((&g_sh_out, &g_sh_gate)),
            &gout,
            batch,
            n_exp,
            h,
            d_ff,
            k_used,
        );
        let got = dev.read_f32(&gout).unwrap();
        for t in 0..batch {
            let xt = &x[t * h..(t + 1) * h];
            let sig = 1.0f32 / (1.0f32 + (-sh_gate[t]).exp());
            let mut exp = vec![0.0f32; h];
            for r in 0..h {
                exp[r] = sig * sh_out[t * h + r];
            }
            for s in 0..k_used {
                let ex = top_idx[t * k_used + s] as usize;
                let w = top_w[t * k_used + s];
                let mut act = vec![0.0f32; d_ff];
                for r in 0..d_ff {
                    let gr: f32 = g_deq[(ex * d_ff + r) * h..(ex * d_ff + r + 1) * h]
                        .iter()
                        .zip(xt)
                        .map(|(a, b)| a * b)
                        .sum();
                    let ur: f32 = u_deq[(ex * d_ff + r) * h..(ex * d_ff + r + 1) * h]
                        .iter()
                        .zip(xt)
                        .map(|(a, b)| a * b)
                        .sum();
                    act[r] = (gr / (1.0 + (-gr).exp())) * ur;
                }
                for r in 0..h {
                    let dr: f32 = d_deq[(ex * h + r) * d_ff..(ex * h + r + 1) * d_ff]
                        .iter()
                        .zip(&act)
                        .map(|(a, b)| a * b)
                        .sum();
                    exp[r] += w * dr;
                }
            }
            let diff = max_abs_diff(&got[t * h..(t + 1) * h], &exp);
            assert!(diff < 1e-3, "ggml_raw grouped + shared t={t} diff={diff}");
        }
    }
}
