use super::*;

#[test]
fn moe_situ_parity_uprog24_q8() {
    let dev = test_device();
    let n_exp = 6usize;
    let h = 128usize;
    let d_ff = 128usize;
    let k_used = 2usize;
    let beta = 4.0f32;
    let linear_beta = 25.0f32;

    let mk_w = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i * 19 + seed * 37) % 101) as f32 - 50.0) * 0.015)
            .collect()
    };
    let cpu_situ = |g: f32, u: f32| -> f32 {
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        let act = beta * (g / beta).tanh() * sig;
        let lin = if linear_beta > 0.0 {
            linear_beta * (u / linear_beta).tanh()
        } else {
            u
        };
        act * lin
    };
    let dot =
        |row: &[f32], v: &[f32]| -> f32 { row.iter().zip(v).map(|(&a, &b)| a * b).sum::<f32>() };
    let cpu_moe = |x: &[f32],
                   idx: &[u32],
                   w: &[f32],
                   gd: &[Vec<f32>],
                   ud: &[Vec<f32>],
                   dd: &[Vec<f32>],
                   batch: usize|
     -> Vec<f32> {
        let mut out = vec![0.0f32; batch * h];
        for t in 0..batch {
            let xr = &x[t * h..(t + 1) * h];
            for s in 0..k_used {
                let e = idx[t * k_used + s] as usize;
                let rw = w[t * k_used + s];
                let mut act = vec![0.0f32; d_ff];
                for r in 0..d_ff {
                    let g = dot(&gd[e][r * h..(r + 1) * h], xr);
                    let u = dot(&ud[e][r * h..(r + 1) * h], xr);
                    act[r] = cpu_situ(g, u);
                }
                for r in 0..h {
                    out[t * h + r] += rw * dot(&dd[e][r * d_ff..(r + 1) * d_ff], &act);
                }
            }
        }
        out
    };

    let mut g_f32 = Vec::new();
    let mut u_f32 = Vec::new();
    let mut d_f32 = Vec::new();
    let mut g_p24_hi = Vec::new();
    let mut g_p24_lo = Vec::new();
    let mut g_p24_sc = Vec::new();
    let mut u_p24_hi = Vec::new();
    let mut u_p24_lo = Vec::new();
    let mut u_p24_sc = Vec::new();
    let mut d_p24_hi = Vec::new();
    let mut d_p24_lo = Vec::new();
    let mut d_p24_sc = Vec::new();
    let mut g_p24_deq = Vec::new();
    let mut u_p24_deq = Vec::new();
    let mut d_p24_deq = Vec::new();
    let mut g_q8_raw = Vec::new();
    let mut u_q8_raw = Vec::new();
    let mut d_q8_raw = Vec::new();
    let mut g_q8_deq = Vec::new();
    let mut u_q8_deq = Vec::new();
    let mut d_q8_deq = Vec::new();

    for e in 0..n_exp {
        let wg = mk_w(d_ff, h, 11 + e);
        let wu = mk_w(d_ff, h, 23 + e);
        let wd = mk_w(h, d_ff, 37 + e);
        g_f32.push(wg.clone());
        u_f32.push(wu.clone());
        d_f32.push(wd.clone());

        let gp24 = dubu_core::core::quantize_uprog24(&wg, d_ff, h).unwrap();
        let up24 = dubu_core::core::quantize_uprog24(&wu, d_ff, h).unwrap();
        let dp24 = dubu_core::core::quantize_uprog24(&wd, h, d_ff).unwrap();
        g_p24_hi.extend_from_slice(&gp24.plane_hi);
        g_p24_lo.extend_from_slice(&gp24.plane_lo);
        g_p24_sc.extend_from_slice(&gp24.scales);
        u_p24_hi.extend_from_slice(&up24.plane_hi);
        u_p24_lo.extend_from_slice(&up24.plane_lo);
        u_p24_sc.extend_from_slice(&up24.scales);
        d_p24_hi.extend_from_slice(&dp24.plane_hi);
        d_p24_lo.extend_from_slice(&dp24.plane_lo);
        d_p24_sc.extend_from_slice(&dp24.scales);

        let mut dg = vec![0.0f32; d_ff * h];
        let mut du = vec![0.0f32; d_ff * h];
        let mut dd = vec![0.0f32; h * d_ff];
        for r in 0..d_ff {
            dubu_core::core::dequantize_uprog24_row(&gp24, r, &mut dg[r * h..(r + 1) * h], false)
                .unwrap();
            dubu_core::core::dequantize_uprog24_row(&up24, r, &mut du[r * h..(r + 1) * h], false)
                .unwrap();
        }
        for r in 0..h {
            dubu_core::core::dequantize_uprog24_row(
                &dp24,
                r,
                &mut dd[r * d_ff..(r + 1) * d_ff],
                false,
            )
            .unwrap();
        }
        g_p24_deq.push(dg);
        u_p24_deq.push(du);
        d_p24_deq.push(dd);

        let q_rows = |src: &[f32], rows: usize, cols: usize| -> (Vec<u8>, Vec<f32>) {
            let rb = dubu_core::core::DType::Q8_0.row_bytes(cols).unwrap();
            let mut raw = vec![0u8; rows * rb];
            let mut deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let row = &src[r * cols..(r + 1) * cols];
                for (sb, blk) in raw[r * rb..(r + 1) * rb]
                    .as_chunks_mut::<34>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    let sl = &row[sb * 32..(sb + 1) * 32];
                    let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    blk[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    for (j, &v) in sl.iter().enumerate() {
                        blk[2 + j] = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                    }
                }
                dubu_core::core::dequantize_row(
                    dubu_core::core::DType::Q8_0,
                    &raw[r * rb..(r + 1) * rb],
                    &mut deq[r * cols..(r + 1) * cols],
                )
                .unwrap();
            }
            (raw, deq)
        };
        let (gq_r, gq_d) = q_rows(&wg, d_ff, h);
        let (uq_r, uq_d) = q_rows(&wu, d_ff, h);
        let (dq_r, dq_d) = q_rows(&wd, h, d_ff);
        g_q8_raw.extend_from_slice(&gq_r);
        u_q8_raw.extend_from_slice(&uq_r);
        d_q8_raw.extend_from_slice(&dq_r);
        g_q8_deq.push(gq_d);
        u_q8_deq.push(uq_d);
        d_q8_deq.push(dq_d);
    }

    let rep_g = dubu_core::core::repack_q8_0_multi_into(
        &[(&g_q8_raw, n_exp * d_ff)],
        h,
        false,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let rep_u = dubu_core::core::repack_q8_0_multi_into(
        &[(&u_q8_raw, n_exp * d_ff)],
        h,
        false,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let rep_d = dubu_core::core::repack_q8_0_multi_into(
        &[(&d_q8_raw, n_exp * h)],
        d_ff,
        false,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();

    let gg_p24_hi = dev.create_u32(&g_p24_hi);
    let gg_p24_lo = dev.create_u32(&g_p24_lo);
    let gg_p24_sc = dev.create_u32(&g_p24_sc);
    let gu_p24_hi = dev.create_u32(&u_p24_hi);
    let gu_p24_lo = dev.create_u32(&u_p24_lo);
    let gu_p24_sc = dev.create_u32(&u_p24_sc);
    let gd_p24_hi = dev.create_u32(&d_p24_hi);
    let gd_p24_lo = dev.create_u32(&d_p24_lo);
    let gd_p24_sc = dev.create_u32(&d_p24_sc);

    let gg_q8_qs = dev.create_u32_from_vec_u8(rep_g.qs);
    let gg_q8_sc = dev.create_u32_from_vec_u8(rep_g.scales);
    let gu_q8_qs = dev.create_u32_from_vec_u8(rep_u.qs);
    let gu_q8_sc = dev.create_u32_from_vec_u8(rep_u.scales);
    let gd_q8_qs = dev.create_u32_from_vec_u8(rep_d.qs);
    let gd_q8_sc = dev.create_u32_from_vec_u8(rep_d.scales);

    let gf32 = dev.create_f32(&g_f32.concat());
    let uf32 = dev.create_f32(&u_f32.concat());
    let df32 = dev.create_f32(&d_f32.concat());

    for batch in [2usize, 64usize] {
        let x: Vec<f32> = (0..batch * h)
            .map(|i| (((i * 13 + 5) % 61) as f32 - 30.0) * 0.05)
            .collect();
        let mut tidx = Vec::with_capacity(batch * k_used);
        let mut tw = Vec::with_capacity(batch * k_used);
        for t in 0..batch {
            tidx.push(((t * 3) % n_exp) as u32);
            tidx.push(((t * 3 + 2) % n_exp) as u32);
            tw.push(0.65);
            tw.push(0.35);
        }
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(batch * h);
        quant::fwht_rows_block32(&dev, &gx, &gx_rot, batch * h);
        let gtidx = dev.create_u32(&tidx);
        let gtw = dev.create_f32(&tw);
        let gact = dev.empty_f32(batch * k_used * d_ff);
        let gact_rot = dev.empty_f32(batch * k_used * d_ff);
        let gout = dev.empty_f32(batch * h);

        // 1) F32 SiTU parity
        moe::moe_forward_f32_packed_act(
            &dev,
            &gf32,
            &uf32,
            &df32,
            &gx,
            &gtidx,
            &gtw,
            &gact,
            None,
            &gout,
            batch,
            h,
            d_ff,
            k_used,
            beta,
            linear_beta,
            2,
        );
        let exp_f32 = cpu_moe(&x, &tidx, &tw, &g_f32, &u_f32, &d_f32, batch);
        let diff_f32 = max_abs_diff(&dev.read_f32(&gout).unwrap(), &exp_f32);
        assert!(diff_f32 < 1e-3, "f32 SiTU b={batch} diff={diff_f32}");

        // 2) Q8_0SoA SiTU parity
        moe::moe_stage1_q8_0_soa_f32_situ(
            &dev,
            &gg_q8_qs,
            &gg_q8_sc,
            &gu_q8_qs,
            &gu_q8_sc,
            &gx,
            &gtidx,
            &gact,
            batch,
            h,
            d_ff,
            k_used,
            rep_g.qs_row_stride_u32,
            rep_g.scales_per_row_u32,
            beta,
            linear_beta,
        );
        moe::moe_stage2_q8_0_soa_f32(
            &dev,
            &gd_q8_qs,
            &gd_q8_sc,
            &gact,
            &gtidx,
            &gtw,
            &gout,
            batch,
            h,
            d_ff,
            k_used,
            rep_d.qs_row_stride_u32,
            rep_d.scales_per_row_u32,
        );
        let exp_q8 = cpu_moe(&x, &tidx, &tw, &g_q8_deq, &u_q8_deq, &d_q8_deq, batch);
        let diff_q8 = max_abs_diff(&dev.read_f32(&gout).unwrap(), &exp_q8);
        assert!(diff_q8 < 2e-2, "q8_0_soa SiTU b={batch} diff={diff_q8}");

        // 3) U_PROG24 SiTU parity
        let gslot = dev.empty_f32(batch * k_used * h);
        moe::moe_stage1_uprog24_act(
            &dev,
            &gg_p24_hi,
            &gg_p24_lo,
            &gg_p24_sc,
            &gu_p24_hi,
            &gu_p24_lo,
            &gu_p24_sc,
            &gx_rot,
            &gtidx,
            None,
            &gact,
            Some(&gact_rot),
            batch,
            h,
            d_ff,
            k_used,
            beta,
            linear_beta,
            2,
            false,
        );
        moe::moe_stage2_uprog24_ex(
            &dev,
            &gd_p24_hi,
            &gd_p24_lo,
            &gd_p24_sc,
            &gact_rot,
            &gtidx,
            &gtw,
            None,
            Some(&gslot),
            None,
            &gout,
            batch,
            h,
            d_ff,
            k_used,
            false,
        );
        let exp_p24 = cpu_moe(&x, &tidx, &tw, &g_p24_deq, &u_p24_deq, &d_p24_deq, batch);
        let diff_p24 = max_abs_diff(&dev.read_f32(&gout).unwrap(), &exp_p24);
        assert!(diff_p24 < 0.08, "u_prog24 SiTU b={batch} diff={diff_p24}");
    }

    // Cover Wave32 WMMA tile16 path (h % 128 == 0, d_ff % 128 == 0, batch >= 8) on SiTU.
    let wh = 128usize;
    let wd_ff = 128usize;
    let wk = 2usize;
    let wn_exp = 4usize;
    let wbatch = 8usize;
    let mut wg_p24_hi = Vec::new();
    let mut wg_p24_lo = Vec::new();
    let mut wg_p24_sc = Vec::new();
    let mut wu_p24_hi = Vec::new();
    let mut wu_p24_lo = Vec::new();
    let mut wu_p24_sc = Vec::new();
    let mut wd_p24_hi = Vec::new();
    let mut wd_p24_lo = Vec::new();
    let mut wd_p24_sc = Vec::new();
    let mut wg_p24_d = Vec::new();
    let mut wu_p24_d = Vec::new();
    let mut wd_p24_d = Vec::new();

    for e in 0..wn_exp {
        let wg: Vec<f32> = (0..wd_ff * wh)
            .map(|i| (((i * 7 + e * 13) % 43) as f32 - 21.0) * 0.012)
            .collect();
        let wu: Vec<f32> = (0..wd_ff * wh)
            .map(|i| (((i * 11 + e * 5) % 41) as f32 - 20.0) * 0.012)
            .collect();
        let wd: Vec<f32> = (0..wh * wd_ff)
            .map(|i| (((i * 17 + e * 3) % 47) as f32 - 23.0) * 0.012)
            .collect();

        let gp = dubu_core::core::quantize_uprog24(&wg, wd_ff, wh).unwrap();
        let up = dubu_core::core::quantize_uprog24(&wu, wd_ff, wh).unwrap();
        let dp = dubu_core::core::quantize_uprog24(&wd, wh, wd_ff).unwrap();
        wg_p24_hi.extend_from_slice(&gp.plane_hi);
        wg_p24_lo.extend_from_slice(&gp.plane_lo);
        wg_p24_sc.extend_from_slice(&gp.scales);
        wu_p24_hi.extend_from_slice(&up.plane_hi);
        wu_p24_lo.extend_from_slice(&up.plane_lo);
        wu_p24_sc.extend_from_slice(&up.scales);
        wd_p24_hi.extend_from_slice(&dp.plane_hi);
        wd_p24_lo.extend_from_slice(&dp.plane_lo);
        wd_p24_sc.extend_from_slice(&dp.scales);
        let mut dgp = vec![0.0f32; wd_ff * wh];
        let mut dup = vec![0.0f32; wd_ff * wh];
        let mut ddp = vec![0.0f32; wh * wd_ff];
        for r in 0..wd_ff {
            dubu_core::core::dequantize_uprog24_row(&gp, r, &mut dgp[r * wh..(r + 1) * wh], false)
                .unwrap();
            dubu_core::core::dequantize_uprog24_row(&up, r, &mut dup[r * wh..(r + 1) * wh], false)
                .unwrap();
        }
        for r in 0..wh {
            dubu_core::core::dequantize_uprog24_row(
                &dp,
                r,
                &mut ddp[r * wd_ff..(r + 1) * wd_ff],
                false,
            )
            .unwrap();
        }
        wg_p24_d.push(dgp);
        wu_p24_d.push(dup);
        wd_p24_d.push(ddp);
    }

    let wgg_p_hi = dev.create_u32(&wg_p24_hi);
    let wgg_p_lo = dev.create_u32(&wg_p24_lo);
    let wgg_p_sc = dev.create_u32(&wg_p24_sc);
    let wgu_p_hi = dev.create_u32(&wu_p24_hi);
    let wgu_p_lo = dev.create_u32(&wu_p24_lo);
    let wgu_p_sc = dev.create_u32(&wu_p24_sc);
    let wgd_p_hi = dev.create_u32(&wd_p24_hi);
    let wgd_p_lo = dev.create_u32(&wd_p24_lo);
    let wgd_p_sc = dev.create_u32(&wd_p24_sc);
    let wgtile_meta = dev.empty_u32(896 * 34);
    let wgtile_cnt = dev.empty_u32(1);
    let _wgtiles = Some((&wgtile_meta, &wgtile_cnt));

    let wx: Vec<f32> = (0..wbatch * wh)
        .map(|i| (((i * 19 + 7) % 53) as f32 - 26.0) * 0.04)
        .collect();
    let mut wtidx = Vec::with_capacity(wbatch * wk);
    let mut wtw = Vec::with_capacity(wbatch * wk);
    for t in 0..wbatch {
        wtidx.push(((t * 3) % wn_exp) as u32);
        wtidx.push(((t * 3 + 2) % wn_exp) as u32);
        wtw.push(0.65);
        wtw.push(0.35);
    }
    let wgx = dev.create_f32(&wx);
    let wgx_rot = dev.empty_f32(wbatch * wh);
    quant::fwht_rows_block32(&dev, &wgx, &wgx_rot, wbatch * wh);
    let wgtidx = dev.create_u32(&wtidx);
    let wgtw = dev.create_f32(&wtw);
    let wgact = dev.empty_f32(wbatch * wk * wd_ff);
    let wgact_rot = dev.empty_f32(wbatch * wk * wd_ff);
    let wgslot = dev.empty_f32(wbatch * wk * wh);
    let wgout = dev.empty_f32(wbatch * wh);
    let _tiles_prebuilt = moe::moe_wmma_tile16_eligible(&dev, wbatch, wh, wd_ff, wk, wgx_rot.len);
    let wcpu = |g: &[Vec<f32>], u: &[Vec<f32>], d: &[Vec<f32>]| -> Vec<f32> {
        let mut out = vec![0.0f32; wbatch * wh];
        for t in 0..wbatch {
            let xrow = &wx[t * wh..(t + 1) * wh];
            for slot in 0..wk {
                let e = wtidx[t * wk + slot] as usize;
                let w = wtw[t * wk + slot];
                let mut act_row = vec![0.0f32; wd_ff];
                for r in 0..wd_ff {
                    let gs: f32 = (0..wh).map(|c| g[e][r * wh + c] * xrow[c]).sum();
                    let us: f32 = (0..wh).map(|c| u[e][r * wh + c] * xrow[c]).sum();
                    let gcap = beta * (gs / beta).tanh();
                    let sig = 1.0f32 / (1.0f32 + (-gs).exp());
                    let ucap = if linear_beta > 0.0 {
                        linear_beta * (us / linear_beta).tanh()
                    } else {
                        us
                    };
                    act_row[r] = gcap * sig * ucap;
                }
                for r in 0..wh {
                    let ds: f32 = (0..wd_ff).map(|c| d[e][r * wd_ff + c] * act_row[c]).sum();
                    out[t * wh + r] += w * ds;
                }
            }
        }
        out
    };

    moe::moe_stage1_uprog24_act(
        &dev,
        &wgg_p_hi,
        &wgg_p_lo,
        &wgg_p_sc,
        &wgu_p_hi,
        &wgu_p_lo,
        &wgu_p_sc,
        &wgx_rot,
        &wgtidx,
        None,
        &wgact,
        Some(&wgact_rot),
        wbatch,
        wh,
        wd_ff,
        wk,
        beta,
        linear_beta,
        2,
        false,
    );
    moe::moe_stage2_uprog24_ex(
        &dev,
        &wgd_p_hi,
        &wgd_p_lo,
        &wgd_p_sc,
        &wgact_rot,
        &wgtidx,
        &wgtw,
        None,
        Some(&wgslot),
        None,
        &wgout,
        wbatch,
        wh,
        wd_ff,
        wk,
        false,
    );
    let diff_wp = max_abs_diff(
        &dev.read_f32(&wgout).unwrap(),
        &wcpu(&wg_p24_d, &wu_p24_d, &wd_p24_d),
    );
    assert!(diff_wp < 0.08, "wmma tile16 u_prog24 SiTU diff={diff_wp}");
}
