use super::super::common::*;
use crate::kernels::*;

#[test]
fn gpu_prefill_and_decode_fusion_parity() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        return;
    }

    // 1. moe_build_tiles16_gpu with n_slots = 12288 (beyond legacy 6144 cap)
    {
        let batch = 1536usize;
        let k_used = 8usize;
        let n_slots = batch * k_used;
        let n_exp = 256usize;
        let top_idx: Vec<u32> = (0..n_slots)
            .map(|i| ((i * 37 + 13) % n_exp) as u32)
            .collect();
        let max_tiles = n_slots / 16 + 512;
        let g_ti = dev.create_u32(&top_idx);
        let g_tm = dev.empty_u32(max_tiles * 34);
        let g_tc = dev.empty_u32(1);
        moe::moe_build_tiles16_gpu(&dev, &g_ti, &g_tm, &g_tc, n_slots, k_used);
        let tc = dev.read_u32(&g_tc).unwrap()[0] as usize;
        let tm = dev.read_u32(&g_tm).unwrap();
        let mut counts = vec![0usize; n_exp];
        for &e in &top_idx {
            counts[e as usize] += 1;
        }
        let exp_tiles: usize = counts.iter().map(|c| c.div_ceil(16)).sum();
        assert_eq!(tc, exp_tiles, "tile count mismatch for n_slots=12288");
        let mut seen_slots = vec![false; n_slots];
        for ti in 0..tc {
            let base = ti * 34;
            let ex = tm[base] as usize;
            let cnt = tm[base + 1] as usize;
            assert!((1..=16).contains(&cnt));
            for j in 0..cnt {
                let tok = tm[base + 2 + j * 2] as usize;
                let s = tm[base + 3 + j * 2] as usize;
                let slot = tok * k_used + s;
                assert_eq!(top_idx[slot] as usize, ex);
                assert!(!seen_slots[slot]);
                seen_slots[slot] = true;
            }
        }
        assert!(seen_slots.iter().all(|&v| v));
    }

    // 2. moe_forward_q8_0_soa_grouped_wmma (gated + ungated + fuse_fwht)
    {
        let batch = 32usize;
        let h = 128usize;
        let d_ff = 128usize;
        let n_exp = 4usize;
        let k_used = 2usize;
        let make_q8 = |seed: usize, rows: usize, cols: usize| {
            let n_blk = rows * (cols / 32);
            let mut raw = vec![0u8; n_blk * 34];
            for b in 0..n_blk {
                let sc = half::f16::from_f32(0.015 + ((b + seed) % 5) as f32 * 0.004);
                raw[b * 34..b * 34 + 2].copy_from_slice(&sc.to_le_bytes());
                for j in 0..32 {
                    raw[b * 34 + 2 + j] =
                        ((((b * 7 + j * 13 + seed) % 31) as i32) - 15) as i8 as u8;
                }
            }
            let rep = dubu_core::core::repack_q8_0(&raw, rows, cols).unwrap();
            let mut f32w = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for cb in 0..(cols / 32) {
                    let b = r * (cols / 32) + cb;
                    let sc = half::f16::from_le_bytes([raw[b * 34], raw[b * 34 + 1]]).to_f32();
                    for j in 0..32 {
                        f32w[r * cols + cb * 32 + j] = sc * (raw[b * 34 + 2 + j] as i8 as f32);
                    }
                }
            }
            (
                dev.create_u32(&rep.qs),
                dev.create_u32(&rep.scales),
                cols / 4,
                rep.scales_per_row_u32,
                f32w,
            )
        };
        let (g_qs, g_sc, gu_qstr, gu_sstr, gw) = make_q8(3, n_exp * d_ff, h);
        let (u_qs, u_sc, _, _, uw) = make_q8(11, n_exp * d_ff, h);
        let (d_qs, d_sc, dn_qstr, dn_sstr, dw) = make_q8(19, n_exp * h, d_ff);
        let x: Vec<f32> = (0..batch * h)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let top_idx: Vec<u32> = (0..batch * k_used)
            .map(|i| ((i * 3) % n_exp) as u32)
            .collect();
        let top_w: Vec<f32> = (0..batch * k_used)
            .map(|i| if i % 2 == 0 { 0.65 } else { 0.35 })
            .collect();
        let gx = dev.create_f32(&x);
        let gti = dev.create_u32(&top_idx);
        let gtw = dev.create_f32(&top_w);
        let g_act = dev.empty_f32(batch * k_used * d_ff);
        let g_slot = dev.empty_f32(batch * k_used * h);
        let g_out = dev.empty_f32(batch * h);
        let max_tiles = batch * k_used / 16 + 512;
        let g_tm = dev.empty_u32(max_tiles * 34);
        let g_tc = dev.empty_u32(1);

        let ref_out = |ungated: bool| -> Vec<f32> {
            let mut out = vec![0.0f32; batch * h];
            for t in 0..batch {
                for s in 0..k_used {
                    let ex = top_idx[t * k_used + s] as usize;
                    let w = top_w[t * k_used + s];
                    let mut act = vec![0.0f32; d_ff];
                    for r in 0..d_ff {
                        let mut gd = 0.0f32;
                        let mut ud = 0.0f32;
                        for c in 0..h {
                            gd += gw[(ex * d_ff + r) * h + c] * x[t * h + c];
                            ud += uw[(ex * d_ff + r) * h + c] * x[t * h + c];
                        }
                        act[r] = if ungated {
                            let y = ud.max(0.0);
                            (y * y).tanh() * 10.0 // match limit only check below
                        } else {
                            (gd / (1.0 + (-gd).exp())) * ud
                        };
                    }
                    for r in 0..h {
                        let mut acc = 0.0f32;
                        for c in 0..d_ff {
                            acc += dw[(ex * h + r) * d_ff + c] * act[c];
                        }
                        out[t * h + r] += w * acc;
                    }
                }
            }
            out
        };
        assert!(moe::moe_forward_q8_0_soa_grouped_wmma(
            &dev,
            &g_qs,
            &g_sc,
            &u_qs,
            &u_sc,
            &d_qs,
            &d_sc,
            &gx,
            &gti,
            &gtw,
            &g_act,
            None,
            Some(&g_slot),
            Some((&g_tm, &g_tc)),
            &g_out,
            batch,
            h,
            d_ff,
            k_used,
            gu_qstr,
            gu_sstr,
            dn_qstr,
            dn_sstr,
            1.0,
            0.0,
            0,
        ));
        let dq8g = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_out(false));
        assert!(dq8g < 2e-2, "q8_0_soa grouped wmma gated diff={dq8g}");

        // Compare ungated WMMA vs existing q8_0_soa_f32_act
        assert!(moe::moe_stage1_q8_0_soa_grouped_wmma(
            &dev,
            &u_qs,
            &u_sc,
            &u_qs,
            &u_sc,
            &gx,
            &gti,
            Some((&g_tm, &g_tc)),
            true,
            &g_act,
            batch,
            h,
            d_ff,
            k_used,
            gu_qstr,
            gu_sstr,
            0.0,
            10.0,
            4,
            false,
        ));
        let g_act_ref = dev.empty_f32(batch * k_used * d_ff);
        moe::moe_stage1_q8_0_soa_f32_act(
            &dev, &u_qs, &u_sc, &u_qs, &u_sc, &gx, &gti, &g_act_ref, batch, h, d_ff, k_used,
            gu_qstr, gu_sstr, 0.0, 10.0, 4,
        );
        let dq8u = max_abs_diff(
            &dev.read_f32(&g_act).unwrap(),
            &dev.read_f32(&g_act_ref).unwrap(),
        );
        assert!(dq8u < 2e-2, "q8_0_soa grouped wmma ungated s1 diff={dq8u}");
    }

    // 3. gemm_uprog24_full and gemm_uma 64x128x64 WMMA (wgs_64x128 >= 40)
    {
        let rows = 512usize;
        let cols = 256usize;
        let batch = 640usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.2)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.25)
            .collect();
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);
        let gref = dev.empty_f32(batch * rows);

        let p24 = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
        let (phi, plo, sc) = (
            dev.create_u32(&p24.plane_hi),
            dev.create_u32(&p24.plane_lo),
            dev.create_u32(&p24.scales),
        );
        quant::gemm_uprog24_full(&dev, &phi, &plo, &sc, &gx, &gout, batch, rows, cols);
        quant::gemm_uprog24_full(&dev, &phi, &plo, &sc, &gx, &gref, 64, rows, cols);
        let got_full = dev.read_f32(&gout).unwrap();
        let got_64 = dev.read_f32(&gref).unwrap();
        let d24 = max_abs_diff(&got_full[..64 * rows], &got_64[..64 * rows]);
        assert!(d24 < 2e-2, "uprog24 64x128 wmma diff={d24}");

        let p46 = dubu_core::core::quantize_uprog46(&w, rows, cols).unwrap();
        let (pb4, pb2, psc) = (
            dev.create_u32(&p46.plane_b4),
            dev.create_u32(&p46.plane_b2),
            dev.create_u32(&p46.scales),
        );
        quant::gemm_uprog46(&dev, &pb4, &pb2, &psc, &gx, &gout, batch, rows, cols);
        quant::gemm_uprog46(&dev, &pb4, &pb2, &psc, &gx, &gref, 64, rows, cols);
        let got_full = dev.read_f32(&gout).unwrap();
        let got_64 = dev.read_f32(&gref).unwrap();
        let d46 = max_abs_diff(&got_full[..64 * rows], &got_64[..64 * rows]);
        assert!(d46 < 2e-2, "uprog46 64x128 wmma diff={d46}");
    }

    // 4. relu_sqr_tanh_clamp_fwht_q8_1_blocksum + wide_res_read_rms_norm_fwht_q8_1_blocksum
    {
        let h = 256usize;
        let hc = 4usize;
        let eps = 1e-5f32;
        let limit = 10.0f32;
        let x: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.11).sin() * 2.5).collect();
        let g_buf = dev.create_f32(&x);
        let g_qs0 = dev.empty_u32(h / 4);
        let g_sc0 = dev.empty_f32(h / 32);
        let g_su0 = dev.empty_u32(h / 32);
        activation::relu_sqr_tanh_clamp_fwht_q8_1_blocksum(
            &dev, &g_buf, &g_qs0, &g_sc0, &g_su0, h, limit,
        );
        activation::relu_sqr_tanh_clamp_inplace(&dev, &g_buf, h, limit);
        let g_qs1 = dev.empty_u32(h / 4);
        let g_sc1 = dev.empty_f32(h / 32);
        let g_su1 = dev.empty_u32(h / 32);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &g_buf, &g_qs1, &g_sc1, &g_su1, h);
        assert_eq!(
            dev.read_u32(&g_qs0).unwrap(),
            dev.read_u32(&g_qs1).unwrap(),
            "relu_sqr fwht q8_qs mismatch"
        );
        assert!(
            max_abs_diff(
                &dev.read_f32(&g_sc0).unwrap(),
                &dev.read_f32(&g_sc1).unwrap()
            ) < 1e-5
        );

        let streams: Vec<f32> = (0..hc * h).map(|i| ((i as f32) * 0.07).cos()).collect();
        let rw: Vec<f32> = vec![0.2, 0.3, 0.4, 0.1];
        let nw: Vec<f32> = (0..h).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
        let (gs, grw, gnw) = (
            dev.create_f32(&streams),
            dev.create_f32(&rw),
            dev.create_f32(&nw),
        );
        let (gn0, gn1, gtmp) = (dev.empty_f32(h), dev.empty_f32(h), dev.empty_f32(h));
        hyperconn::wide_res_read_rms_norm_fwht_q8_1_blocksum(
            &dev, &gs, &grw, &gnw, &gn0, &g_qs0, &g_sc0, &g_su0, h, hc, eps, true,
        );
        hyperconn::wide_res_read(&dev, &gs, &grw, &gtmp, 1, h, hc);
        norm::rms_norm(&dev, &gtmp, &gnw, &gn1, 1, h, eps);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &gn1, &g_qs1, &g_sc1, &g_su1, h);
        assert!(max_abs_diff(&dev.read_f32(&gn0).unwrap(), &dev.read_f32(&gn1).unwrap()) < 1e-5);
        assert_eq!(
            dev.read_u32(&g_qs0).unwrap(),
            dev.read_u32(&g_qs1).unwrap(),
            "wide_res fwht q8_qs mismatch"
        );
    }

    // 5. gdp_conv1d_split_l2norm_expand_b1 & gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1
    {
        let nh = 4usize;
        let dk = 64usize;
        let dv = 64usize;
        let r = 2usize;
        let ck = 4usize;
        let hist = ck - 1;
        let q_dim = nh * dk;
        let k_dim = r * nh * dk;
        let v_dim = r * nh * dv;
        let ch = q_dim + k_dim + v_dim;
        let qp: Vec<f32> = (0..q_dim).map(|i| ((i as f32) * 0.05).sin()).collect();
        let kp: Vec<f32> = (0..k_dim).map(|i| ((i as f32) * 0.07).cos()).collect();
        let vp: Vec<f32> = (0..v_dim).map(|i| ((i as f32) * 0.03).sin()).collect();
        let cs0: Vec<f32> = (0..hist * ch)
            .map(|i| ((i as f32) * 0.02).cos() * 0.3)
            .collect();
        let cw: Vec<f32> = (0..ch * ck)
            .map(|i| ((i as f32) * 0.04).sin() * 0.4)
            .collect();
        let alpha: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4];
        let beta_raw: Vec<f32> = (0..r * nh).map(|i| i as f32 * 0.1 - 0.3).collect();
        let dt_b: Vec<f32> = vec![0.5, 0.2, -0.1, 0.3];
        let ssm_a: Vec<f32> = vec![-0.5, -0.6, -0.4, -0.7];
        let (gqp, gkp, gvp, gcw) = (
            dev.create_f32(&qp),
            dev.create_f32(&kp),
            dev.create_f32(&vp),
            dev.create_f32(&cw),
        );
        let (ga, gbr, gdt, gsa) = (
            dev.create_f32(&alpha),
            dev.create_f32(&beta_raw),
            dev.create_f32(&dt_b),
            dev.create_f32(&ssm_a),
        );
        let gcs_f = dev.create_f32(&cs0);
        let gcs_u = dev.create_f32(&cs0);
        let (qe_f, ke_f, ve_f, ge_f, be_f) = (
            dev.empty_f32(r * q_dim),
            dev.empty_f32(k_dim),
            dev.empty_f32(v_dim),
            dev.empty_f32(r * nh),
            dev.empty_f32(r * nh),
        );
        let (qe_u, ke_u, ve_u, ge_u, be_u) = (
            dev.empty_f32(r * q_dim),
            dev.empty_f32(k_dim),
            dev.empty_f32(v_dim),
            dev.empty_f32(r * nh),
            dev.empty_f32(r * nh),
        );
        deltanet::gdp_conv1d_split_l2norm_expand_b1(
            &dev, &gqp, &gkp, &gvp, &gcs_f, &gcw, &ga, &gbr, &gdt, &gsa, &qe_f, &ke_f, &ve_f,
            &ge_f, &be_f, nh, dk, dv, r, ck, 1e-6, -5.0,
        );
        let mut qkv = vec![0.0f32; ch];
        qkv[..q_dim].copy_from_slice(&qp);
        qkv[q_dim..q_dim + k_dim].copy_from_slice(&kp);
        qkv[q_dim + k_dim..].copy_from_slice(&vp);
        let gqkv = dev.create_f32(&qkv);
        let gmix = dev.empty_f32(ch);
        deltanet::ssm_conv1d(&dev, &gqkv, &gcs_u, &gcw, &gmix, 1, ch, ck, 1, true);
        deltanet::gdp_split_l2norm_expand(
            &dev, &gmix, &ga, &gbr, &gdt, &gsa, &qe_u, &ke_u, &ve_u, &ge_u, &be_u, 1, nh, dk, dv,
            r, 1e-6, -5.0,
        );
        assert!(max_abs_diff(&dev.read_f32(&qe_f).unwrap(), &dev.read_f32(&qe_u).unwrap()) < 1e-5);
        assert!(max_abs_diff(&dev.read_f32(&ke_f).unwrap(), &dev.read_f32(&ke_u).unwrap()) < 1e-5);
        assert!(max_abs_diff(&dev.read_f32(&ve_f).unwrap(), &dev.read_f32(&ve_u).unwrap()) < 1e-5);
        assert!(max_abs_diff(&dev.read_f32(&ge_f).unwrap(), &dev.read_f32(&ge_u).unwrap()) < 1e-5);
        assert!(max_abs_diff(&dev.read_f32(&be_f).unwrap(), &dev.read_f32(&be_u).unwrap()) < 1e-5);
        assert!(
            max_abs_diff(
                &dev.read_f32(&gcs_f).unwrap(),
                &dev.read_f32(&gcs_u).unwrap()
            ) < 1e-5
        );

        let dn_out: Vec<f32> = (0..r * nh * dv)
            .map(|i| ((i as f32) * 0.09).sin())
            .collect();
        let gate_p: Vec<f32> = (0..nh * dv).map(|i| ((i as f32) * 0.06).cos()).collect();
        let sn: Vec<f32> = (0..nh * dv).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect();
        let (gdn, ggp, gsn) = (
            dev.create_f32(&dn_out),
            dev.create_f32(&gate_p),
            dev.create_f32(&sn),
        );
        let (gqs0, gsc0, gsu0) = (
            dev.empty_u32(nh * dv / 4),
            dev.empty_f32(nh * dv / 32),
            dev.empty_u32(nh * dv / 32),
        );
        let (gqs1, gsc1, gsu1) = (
            dev.empty_u32(nh * dv / 4),
            dev.empty_f32(nh * dv / 32),
            dev.empty_u32(nh * dv / 32),
        );
        let gtmp = dev.empty_f32(nh * dv);
        deltanet::gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1(
            &dev, &gdn, &ggp, &gsn, &gqs0, &gsc0, &gsu0, nh, dv, r, 1e-5,
        );
        deltanet::gdp_extract_gate_rmsnorm(&dev, &gdn, &ggp, &gsn, &gtmp, 1, nh, dv, r, 1e-5);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &gtmp, &gqs1, &gsc1, &gsu1, nh * dv);
        assert_eq!(
            dev.read_u32(&gqs0).unwrap(),
            dev.read_u32(&gqs1).unwrap(),
            "gdp extract fwht q8_qs mismatch"
        );
    }

    // 6. UProg45/46 fused HC collapse + UProg24/45/46 fused gate_up_swiglu_fwht_q8_1_blocksum_b1
    {
        let h = 128usize;
        let hc = 4usize;
        let hc_lr = 64usize;
        let inter = 64usize;
        let x: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.13).sin() * 0.6).collect();
        let x_lo: Vec<f32> = (0..hc_lr)
            .map(|i| ((i as f32) * 0.17).cos() * 0.7)
            .collect();
        let xn: Vec<f32> = (0..hc * h).map(|i| ((i as f32) * 0.05).sin()).collect();
        let gx = dev.create_f32(&x);
        let gxlo = dev.create_f32(&x_lo);
        let gxn = dev.create_f32(&xn);
        let (x_qs, x_sc, x_su) = (
            dev.empty_u32(h / 4),
            dev.empty_f32(h / 32),
            dev.empty_u32(h / 32),
        );
        let (lo_qs, lo_sc, lo_su) = (
            dev.empty_u32(hc_lr / 4),
            dev.empty_f32(hc_lr / 32),
            dev.empty_u32(hc_lr / 32),
        );
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &gx, &x_qs, &x_sc, &x_su, h);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &gxlo, &lo_qs, &lo_sc, &lo_su, hc_lr);

        let w_hc: Vec<f32> = (0..hc * h * hc_lr)
            .map(|i| ((i as f32) * 0.021).sin() * 0.25)
            .collect();
        let wg: Vec<f32> = (0..inter * h)
            .map(|i| ((i as f32) * 0.031).sin() * 0.25)
            .collect();
        let wu: Vec<f32> = (0..inter * h)
            .map(|i| ((i as f32) * 0.029).cos() * 0.25)
            .collect();

        for pb in [5u8, 6u8] {
            let (hb4, hb2, hsc) = if pb == 5 {
                let p = dubu_core::core::quantize_uprog45(&w_hc, hc * h, hc_lr).unwrap();
                (
                    dev.create_u32(&p.plane_b4),
                    dev.create_u32(&p.plane_b1),
                    dev.create_u32(&p.scales),
                )
            } else {
                let p = dubu_core::core::quantize_uprog46(&w_hc, hc * h, hc_lr).unwrap();
                (
                    dev.create_u32(&p.plane_b4),
                    dev.create_u32(&p.plane_b2),
                    dev.create_u32(&p.scales),
                )
            };
            let go_fused = dev.empty_f32(h);
            let g_gate = dev.empty_f32(hc * h);
            let go_ref = dev.empty_f32(h);
            quant::gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1(
                &dev,
                &hb4,
                &hb2,
                &hsc,
                &lo_qs,
                &lo_sc,
                &lo_su,
                &gxn,
                Some(&go_fused),
                None,
                None,
                hc,
                h,
                hc_lr,
                pb,
            );
            if pb == 5 {
                quant::gemv_uprog45_q8_1_dp4a(
                    &dev,
                    &hb4,
                    &hb2,
                    &hsc,
                    &lo_qs,
                    &lo_sc,
                    &lo_su,
                    &g_gate,
                    hc * h,
                    hc_lr,
                    false,
                );
            } else {
                quant::gemv_uprog46_q8_1_dp4a(
                    &dev,
                    &hb4,
                    &hb2,
                    &hsc,
                    &lo_qs,
                    &lo_sc,
                    &lo_su,
                    &g_gate,
                    hc * h,
                    hc_lr,
                    pb,
                );
            }
            hyperconn::qwen4_hc_collapse_gated_q8_1(
                &dev,
                &gxn,
                &g_gate,
                Some(&go_ref),
                None,
                None,
                1,
                hc,
                h,
                true,
            );
            let dhc = max_abs_diff(
                &dev.read_f32(&go_fused).unwrap(),
                &dev.read_f32(&go_ref).unwrap(),
            );
            assert!(dhc < 1e-4, "uprog46 pb={pb} hc collapse diff={dhc}");

            let (gb4, gb2, gsc, ub4, ub2, usc) = if pb == 5 {
                let pg = dubu_core::core::quantize_uprog45(&wg, inter, h).unwrap();
                let pu = dubu_core::core::quantize_uprog45(&wu, inter, h).unwrap();
                (
                    dev.create_u32(&pg.plane_b4),
                    dev.create_u32(&pg.plane_b1),
                    dev.create_u32(&pg.scales),
                    dev.create_u32(&pu.plane_b4),
                    dev.create_u32(&pu.plane_b1),
                    dev.create_u32(&pu.scales),
                )
            } else {
                let pg = dubu_core::core::quantize_uprog46(&wg, inter, h).unwrap();
                let pu = dubu_core::core::quantize_uprog46(&wu, inter, h).unwrap();
                (
                    dev.create_u32(&pg.plane_b4),
                    dev.create_u32(&pg.plane_b2),
                    dev.create_u32(&pg.scales),
                    dev.create_u32(&pu.plane_b4),
                    dev.create_u32(&pu.plane_b2),
                    dev.create_u32(&pu.scales),
                )
            };
            let (oqs0, osc0, osu0) = (
                dev.empty_u32(inter / 4),
                dev.empty_f32(inter / 32),
                dev.empty_u32(inter / 32),
            );
            let (oqs1, osc1, osu1) = (
                dev.empty_u32(inter / 4),
                dev.empty_f32(inter / 32),
                dev.empty_u32(inter / 32),
            );
            let (gg, gu) = (dev.empty_f32(inter), dev.empty_f32(inter));
            quant::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                &dev, &gb4, &gb2, &gsc, &ub4, &ub2, &usc, &x_qs, &x_sc, &x_su, &oqs0, &osc0, &osu0,
                inter, h, pb,
            );
            if pb == 5 {
                quant::gemv_uprog45_q8_1_dp4a(
                    &dev, &gb4, &gb2, &gsc, &x_qs, &x_sc, &x_su, &gg, inter, h, false,
                );
                quant::gemv_uprog45_q8_1_dp4a(
                    &dev, &ub4, &ub2, &usc, &x_qs, &x_sc, &x_su, &gu, inter, h, false,
                );
            } else {
                quant::gemv_uprog46_q8_1_dp4a(
                    &dev, &gb4, &gb2, &gsc, &x_qs, &x_sc, &x_su, &gg, inter, h, pb,
                );
                quant::gemv_uprog46_q8_1_dp4a(
                    &dev, &ub4, &ub2, &usc, &x_qs, &x_sc, &x_su, &gu, inter, h, pb,
                );
            }
            activation::fused_swiglu(&dev, &gg, &gu, &gg, inter);
            quant::fwht_rows_block32_q8_1_blocksum(&dev, &gg, &oqs1, &osc1, &osu1, inter);
            assert_eq!(
                dev.read_u32(&oqs0).unwrap(),
                dev.read_u32(&oqs1).unwrap(),
                "uprog46 pb={pb} gate_up_swiglu mismatch"
            );
        }

        let pg24 = dubu_core::core::quantize_uprog24(&wg, inter, h).unwrap();
        let pu24 = dubu_core::core::quantize_uprog24(&wu, inter, h).unwrap();
        let (ghi, glo, gsc) = (
            dev.create_u32(&pg24.plane_hi),
            dev.create_u32(&pg24.plane_lo),
            dev.create_u32(&pg24.scales),
        );
        let (uhi, ulo, usc) = (
            dev.create_u32(&pu24.plane_hi),
            dev.create_u32(&pu24.plane_lo),
            dev.create_u32(&pu24.scales),
        );
        let (oqs0, osc0, osu0) = (
            dev.empty_u32(inter / 4),
            dev.empty_f32(inter / 32),
            dev.empty_u32(inter / 32),
        );
        let (oqs1, osc1, osu1) = (
            dev.empty_u32(inter / 4),
            dev.empty_f32(inter / 32),
            dev.empty_u32(inter / 32),
        );
        let (gg, gu) = (dev.empty_f32(inter), dev.empty_f32(inter));
        quant::gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1(
            &dev, &ghi, &glo, &gsc, &uhi, &ulo, &usc, &x_qs, &x_sc, &x_su, &oqs0, &osc0, &osu0,
            inter, h,
        );
        quant::gemv_uprog24_full_q8_1_dp4a(&dev, &ghi, &glo, &gsc, &x_qs, &x_sc, &gg, inter, h);
        quant::gemv_uprog24_full_q8_1_dp4a(&dev, &uhi, &ulo, &usc, &x_qs, &x_sc, &gu, inter, h);
        activation::fused_swiglu(&dev, &gg, &gu, &gg, inter);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &gg, &oqs1, &osc1, &osu1, inter);
        assert_eq!(
            dev.read_u32(&oqs0).unwrap(),
            dev.read_u32(&oqs1).unwrap(),
            "uprog24 gate_up_swiglu mismatch"
        );
    }
}
