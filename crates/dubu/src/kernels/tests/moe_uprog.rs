use super::common::*;
use crate::core::{DType, dequantize_row, quantize_q4_k_row, repack_q4_k, repack_q6_k};
use crate::kernels::*;

#[test]
fn packed_frontier_experts_match_cpu() {
    let dev = test_device();
    let (batch, h, width, k) = (2, 512, 96, 2);
    let x: Vec<_> = (0..batch * h)
        .map(|i| (i as f32 * 0.731).sin() * 0.3)
        .collect();
    let idx = [1u32, 0, 0, 1];
    let weights = [0.75, 0.25, 0.4, 0.6];
    let input = dev.create_f32(&x);
    let indices = dev.create_u32(&idx);
    let mix = dev.create_f32(&weights);
    let act = dev.empty_f32(batch * k * width);
    let output = dev.empty_f32(batch * h);
    let matrix = |dt: DType, rows: usize, cols: usize, seed: u32| {
        let bytes = dt.row_bytes(cols).unwrap();
        let mut raw = vec![0; rows * bytes];
        let mut decoded = vec![0.0; rows * cols];
        let mut state = seed;
        for block in raw.chunks_exact_mut(dt.block_bytes()) {
            for b in &mut *block {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = (state >> 24) as u8;
            }
            let scale = if dt == DType::Q5_K { 0.0003 } else { 0.002 };
            block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
            if matches!(dt, DType::Q5_K | DType::Q5_1) {
                block[2..4].copy_from_slice(&half::f16::from_f32(-0.01).to_le_bytes());
            }
        }
        for (src, dst) in raw.chunks_exact(bytes).zip(decoded.chunks_exact_mut(cols)) {
            dequantize_row(dt, src, dst).unwrap();
        }
        (dev.create_u32_from_bytes(&raw), decoded)
    };
    let dot = |row: &[f32], x: &[f32]| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
    for down in [DType::IQ4_NL, DType::Q5_1, DType::Q8_0] {
        let flash = down == DType::IQ4_NL;
        let dt = if flash { DType::IQ3_XXS } else { DType::Q5_K };
        let (gate, g) = matrix(dt, if flash { 2 } else { 4 } * width, h, 17);
        let (up, u) = matrix(dt, 2 * width, h, 29);
        let (proj, d) = matrix(down, 2 * h, width, 41);
        if flash {
            moe::moe_stage1_ggml_raw(
                &dev, &gate, dt, &up, dt, &input, &indices, &act, batch, h, width, k,
            );
        } else {
            moe::inkling_gate_up(
                &dev, &gate, &input, &indices, &act, batch, h, width, k, 2.0, 3.0,
            );
        }
        moe::moe_stage2_ggml_raw(
            &dev, &proj, down, &act, &indices, &mix, &output, batch, h, width, k,
        );
        let got_act = dev.read_f32(&act).unwrap();
        let got = dev.read_f32(&output).unwrap();
        let mut expected = vec![0.0; batch * h];
        let mut acts = vec![0.0; batch * k * width];
        for (pick, &e) in idx.iter().enumerate() {
            let t = pick / k;
            let xr = &x[t * h..(t + 1) * h];
            let a = &mut acts[pick * width..(pick + 1) * width];
            for (r, y) in a.iter_mut().enumerate() {
                let offset = (e as usize * width * if flash { 1 } else { 2 } + r) * h;
                let gate = dot(&g[offset..offset + h], xr);
                let sig = 1.0 / (1.0 + (-gate).exp());
                *y = if flash {
                    gate * sig * dot(&u[offset..offset + h], xr)
                } else {
                    let j = offset + width * h;
                    2.0 * (gate / 2.0).tanh() * sig * 3.0 * (dot(&g[j..j + h], xr) / 3.0).tanh()
                };
            }
            for r in 0..h {
                let j = (e as usize * h + r) * width;
                expected[t * h + r] += weights[pick] * dot(&d[j..j + width], a);
            }
        }
        for (actual, reference) in [(&got_act, &acts), (&got, &expected)] {
            assert!(actual.iter().all(|v| v.is_finite()));
            let error = max_abs_diff(actual, reference);
            assert!(error < 0.001, "{dt:?}/{down:?} error {error}");
        }
    }
}

#[test]
fn moe_uprog24_wmma_and_fused_fwht_and_draft_parity() {
    let dev = test_device();
    let m_exp = 8usize;
    let m_k = 4usize;
    let m_h = 128usize;
    let m_dff = 128usize;

    let mk_w = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| (((i * 19 + seed * 37) % 101) as f32 - 50.0) * 0.015)
            .collect()
    };

    let mut gp_hi = Vec::new();
    let mut gp_lo = Vec::new();
    let mut gp_sc = Vec::new();
    let mut up_hi = Vec::new();
    let mut up_lo = Vec::new();
    let mut up_sc = Vec::new();
    let mut dp_hi = Vec::new();
    let mut dp_lo = Vec::new();
    let mut dp_sc = Vec::new();

    let mut gp_deq = Vec::new();
    let mut up_deq = Vec::new();
    let mut dp_deq = Vec::new();
    let mut gp_draft_deq = Vec::new();
    let mut up_draft_deq = Vec::new();
    let mut dp_draft_deq = Vec::new();

    for e in 0..m_exp {
        let wg = mk_w(m_dff, m_h, 11 + e);
        let wu = mk_w(m_dff, m_h, 23 + e);
        let wd = mk_w(m_h, m_dff, 37 + e);

        let qg = crate::core::quantize_uprog24(&wg, m_dff, m_h).unwrap();
        let qu = crate::core::quantize_uprog24(&wu, m_dff, m_h).unwrap();
        let qd = crate::core::quantize_uprog24(&wd, m_h, m_dff).unwrap();
        gp_hi.extend_from_slice(&qg.plane_hi);
        gp_lo.extend_from_slice(&qg.plane_lo);
        gp_sc.extend_from_slice(&qg.scales);
        up_hi.extend_from_slice(&qu.plane_hi);
        up_lo.extend_from_slice(&qu.plane_lo);
        up_sc.extend_from_slice(&qu.scales);
        dp_hi.extend_from_slice(&qd.plane_hi);
        dp_lo.extend_from_slice(&qd.plane_lo);
        dp_sc.extend_from_slice(&qd.scales);

        let mut d_g = vec![0.0f32; m_dff * m_h];
        let mut d_u = vec![0.0f32; m_dff * m_h];
        let mut d_d = vec![0.0f32; m_h * m_dff];
        let mut dr_g = vec![0.0f32; m_dff * m_h];
        let mut dr_u = vec![0.0f32; m_dff * m_h];
        let mut dr_d = vec![0.0f32; m_h * m_dff];
        for r in 0..m_dff {
            crate::core::dequantize_uprog24_row(&qg, r, &mut d_g[r * m_h..(r + 1) * m_h], false)
                .unwrap();
            crate::core::dequantize_uprog24_row(&qu, r, &mut d_u[r * m_h..(r + 1) * m_h], false)
                .unwrap();
            crate::core::dequantize_uprog24_row(&qg, r, &mut dr_g[r * m_h..(r + 1) * m_h], true)
                .unwrap();
            crate::core::dequantize_uprog24_row(&qu, r, &mut dr_u[r * m_h..(r + 1) * m_h], true)
                .unwrap();
        }
        for r in 0..m_h {
            crate::core::dequantize_uprog24_row(
                &qd,
                r,
                &mut d_d[r * m_dff..(r + 1) * m_dff],
                false,
            )
            .unwrap();
            crate::core::dequantize_uprog24_row(
                &qd,
                r,
                &mut dr_d[r * m_dff..(r + 1) * m_dff],
                true,
            )
            .unwrap();
        }
        gp_deq.push(d_g);
        up_deq.push(d_u);
        dp_deq.push(d_d);
        gp_draft_deq.push(dr_g);
        up_draft_deq.push(dr_u);
        dp_draft_deq.push(dr_d);
    }

    let ggp_hi = dev.create_u32(&gp_hi);
    let ggp_lo = dev.create_u32(&gp_lo);
    let ggp_sc = dev.create_u32(&gp_sc);
    let gup_hi = dev.create_u32(&up_hi);
    let gup_lo = dev.create_u32(&up_lo);
    let gup_sc = dev.create_u32(&up_sc);
    let gdp_hi = dev.create_u32(&dp_hi);
    let gdp_lo = dev.create_u32(&dp_lo);
    let gdp_sc = dev.create_u32(&dp_sc);

    let swiglu_oai = |g: f32, u: f32| -> f32 {
        let gc = g.min(7.0);
        let uc = u.clamp(-7.0, 7.0);
        let sig = 1.0 / (1.0 + (-1.702 * gc).exp());
        (gc * sig) * (uc + 1.0)
    };

    for &batch in &[1usize, 4usize, 16usize] {
        let mut mx = Vec::with_capacity(batch * m_h);
        let mut tidx = Vec::with_capacity(batch * m_k);
        let mut tw = Vec::with_capacity(batch * m_k);
        for t in 0..batch {
            for i in 0..m_h {
                mx.push(((t * 7 + i) as f32 * 0.04).sin() * 0.6);
            }
            for s in 0..m_k {
                tidx.push(((t * 3 + s * 2) % m_exp) as u32);
                tw.push(0.2 + 0.1 * (s as f32));
            }
        }
        let g_mx = dev.create_f32(&mx);
        let g_mx_rot = dev.empty_f32(batch * m_h);
        quant::fwht_rows_block32(&dev, &g_mx, &g_mx_rot, batch * m_h);
        let g_tidx = dev.create_u32(&tidx);
        let g_tw = dev.create_f32(&tw);
        let g_act = dev.empty_f32(batch * m_k * m_dff);
        let g_act_rot = dev.empty_f32(batch * m_k * m_dff);
        let g_sh = dev.create_f32(&vec![0.15f32; batch * m_h]);
        let g_slot = dev.empty_f32(batch * m_k * m_h);
        let g_tmeta = dev.empty_u32(512 * 34);
        let g_tcnt = dev.empty_u32(1);
        let g_out = dev.empty_f32(batch * m_h);

        // 1. U_PROG24 (batch=1 fused FWHT, batch=4 & 16 WMMA + fused FWHT)
        moe::moe_forward_uprog24_ex(
            &dev,
            &ggp_hi,
            &ggp_lo,
            &ggp_sc,
            &gup_hi,
            &gup_lo,
            &gup_sc,
            &gdp_hi,
            &gdp_lo,
            &gdp_sc,
            &g_mx_rot,
            &g_tidx,
            &g_tw,
            &g_act,
            &g_act_rot,
            Some(&g_sh),
            Some(&g_slot),
            Some((&g_tmeta, &g_tcnt)),
            &g_out,
            batch,
            m_h,
            m_dff,
            m_k,
            true,
            1.702,
            7.0,
            false,
        );
        let gpu_up = dev.read_f32(&g_out).unwrap();

        for t in 0..batch {
            let xr = &mx[t * m_h..(t + 1) * m_h];
            let mut acc_up = vec![0.15f32; m_h];
            for s in 0..m_k {
                let e = tidx[t * m_k + s] as usize;
                let w = tw[t * m_k + s];
                let act_up: Vec<f32> = (0..m_dff)
                    .map(|r| {
                        let gv: f32 = gp_deq[e][r * m_h..(r + 1) * m_h]
                            .iter()
                            .zip(xr.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        let uv: f32 = up_deq[e][r * m_h..(r + 1) * m_h]
                            .iter()
                            .zip(xr.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        swiglu_oai(gv, uv)
                    })
                    .collect();
                for r in 0..m_h {
                    let d_up: f32 = dp_deq[e][r * m_dff..(r + 1) * m_dff]
                        .iter()
                        .zip(act_up.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    acc_up[r] += w * d_up;
                }
            }
            let up_tol = if batch == 1
                && dev.supports_native_dp4a
                && dev.supports_f16
                && dev.plane_size_min >= 16
            {
                0.08
            } else {
                0.05
            };
            assert!(
                max_abs_diff(&gpu_up[t * m_h..(t + 1) * m_h], &acc_up) < up_tol,
                "uprog24 batch={batch} tok={t} diff={}",
                max_abs_diff(&gpu_up[t * m_h..(t + 1) * m_h], &acc_up)
            );
        }

        if batch == 1 {
            if dev.supports_native_dp4a && dev.supports_f16 && dev.plane_size_min >= 16 {
                let sh_gate_val = 0.6f32;
                let sg = 1.0f32 / (1.0f32 + (-sh_gate_val).exp());
                let g_sh_gate = dev.create_f32(&[sh_gate_val]);
                gemv::quantize_f32_to_q8_1(&dev, &g_mx_rot, &g_tmeta, &g_slot, 1, m_h);
                moe::moe_forward_uprog24_q8_1(
                    &dev,
                    &ggp_hi,
                    &ggp_lo,
                    &ggp_sc,
                    &gup_hi,
                    &gup_lo,
                    &gup_sc,
                    &gdp_hi,
                    &gdp_lo,
                    &gdp_sc,
                    &g_tmeta,
                    &g_slot,
                    &g_tidx,
                    &g_tw,
                    &g_act,
                    &g_act_rot,
                    Some(&g_sh),
                    Some(&g_sh_gate),
                    &g_out,
                    m_h,
                    m_dff,
                    m_k,
                    true,
                    1.702,
                    7.0,
                );
                let gpu_sg = dev.read_f32(&g_out).unwrap();
                let mut ref_sg = vec![0.15f32 * sg; m_h];
                for s in 0..m_k {
                    let e = tidx[s] as usize;
                    let w = tw[s];
                    let act_up: Vec<f32> = (0..m_dff)
                        .map(|r| {
                            let gv: f32 = gp_deq[e][r * m_h..(r + 1) * m_h]
                                .iter()
                                .zip(mx.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            let uv: f32 = up_deq[e][r * m_h..(r + 1) * m_h]
                                .iter()
                                .zip(mx.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            swiglu_oai(gv, uv)
                        })
                        .collect();
                    for r in 0..m_h {
                        let d_up: f32 = dp_deq[e][r * m_dff..(r + 1) * m_dff]
                            .iter()
                            .zip(act_up.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        ref_sg[r] += w * d_up;
                    }
                }
                let diff_sg = max_abs_diff(&gpu_sg, &ref_sg);
                assert!(diff_sg < 0.08, "uprog24_q8_1 shared_gate diff={diff_sg}");
                let g_x_sm = dev.empty_u32(m_h / 32);
                let g_act_sm = dev.empty_u32(m_k * m_dff / 32);
                quant::fwht_rows_block32_q8_1_blocksum(
                    &dev, &g_mx, &g_tmeta, &g_slot, &g_x_sm, m_h,
                );
                moe::moe_forward_uprog24_q8_1_blocksum(
                    &dev,
                    &ggp_hi,
                    &ggp_lo,
                    &ggp_sc,
                    &gup_hi,
                    &gup_lo,
                    &gup_sc,
                    &gdp_hi,
                    &gdp_lo,
                    &gdp_sc,
                    &g_tmeta,
                    &g_slot,
                    &g_x_sm,
                    &g_tidx,
                    &g_tw,
                    &g_act,
                    &g_act_rot,
                    &g_act_sm,
                    Some(&g_sh),
                    Some(&g_sh_gate),
                    &g_out,
                    1,
                    m_h,
                    m_dff,
                    m_k,
                    1.702,
                    7.0,
                    1,
                );
                let gpu_bs = dev.read_f32(&g_out).unwrap();
                let diff_bs = max_abs_diff(&gpu_bs, &ref_sg);
                assert!(diff_bs < 0.12, "uprog24_q8_1_blocksum diff={diff_bs}");
            }
            moe::moe_forward_uprog24_draft(
                &dev,
                &ggp_hi,
                &ggp_sc,
                &gup_hi,
                &gup_sc,
                &gdp_hi,
                &gdp_sc,
                &g_mx_rot,
                &g_tidx,
                &g_tw,
                &g_act,
                &g_act_rot,
                Some(&g_sh),
                &g_out,
                1,
                m_h,
                m_dff,
                m_k,
                true,
                1.702,
                7.0,
            );
            let gpu_dr = dev.read_f32(&g_out).unwrap();
            let mut acc_dr = vec![0.15f32; m_h];
            for s in 0..m_k {
                let e = tidx[s] as usize;
                let w = tw[s];
                let act_dr: Vec<f32> = (0..m_dff)
                    .map(|r| {
                        let gv: f32 = gp_draft_deq[e][r * m_h..(r + 1) * m_h]
                            .iter()
                            .zip(mx.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        let uv: f32 = up_draft_deq[e][r * m_h..(r + 1) * m_h]
                            .iter()
                            .zip(mx.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        swiglu_oai(gv, uv)
                    })
                    .collect();
                for r in 0..m_h {
                    let d_dr: f32 = dp_draft_deq[e][r * m_dff..(r + 1) * m_dff]
                        .iter()
                        .zip(act_dr.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    acc_dr[r] += w * d_dr;
                }
            }
            assert!(
                max_abs_diff(&gpu_dr, &acc_dr) < 0.05,
                "uprog24_draft diff={}",
                max_abs_diff(&gpu_dr, &acc_dr)
            );
        }
    }

    // 256-expert batch=24 tiled U_PROG24 parity (exercises moe_build_tiles16_any_gpu_kernel
    // and non-WMMA Wave16 tiled kernels up to Qwen4's 256-expert count).
    {
        let e256 = 256usize;
        let k256 = 8usize;
        let h256 = 64usize;
        let dff256 = 64usize;
        let b256 = 24usize;
        let mut g_hi = Vec::new();
        let mut g_lo = Vec::new();
        let mut g_sc = Vec::new();
        let mut u_hi = Vec::new();
        let mut u_lo = Vec::new();
        let mut u_sc = Vec::new();
        let mut d_hi = Vec::new();
        let mut d_lo = Vec::new();
        let mut d_sc = Vec::new();
        let mut gd = Vec::with_capacity(e256);
        let mut ud = Vec::with_capacity(e256);
        let mut dd = Vec::with_capacity(e256);
        for e in 0..e256 {
            let wg = mk_w(dff256, h256, 3 + e);
            let wu = mk_w(dff256, h256, 17 + e);
            let wd = mk_w(h256, dff256, 31 + e);
            let qg = crate::core::quantize_uprog24(&wg, dff256, h256).unwrap();
            let qu = crate::core::quantize_uprog24(&wu, dff256, h256).unwrap();
            let qd = crate::core::quantize_uprog24(&wd, h256, dff256).unwrap();
            g_hi.extend_from_slice(&qg.plane_hi);
            g_lo.extend_from_slice(&qg.plane_lo);
            g_sc.extend_from_slice(&qg.scales);
            u_hi.extend_from_slice(&qu.plane_hi);
            u_lo.extend_from_slice(&qu.plane_lo);
            u_sc.extend_from_slice(&qu.scales);
            d_hi.extend_from_slice(&qd.plane_hi);
            d_lo.extend_from_slice(&qd.plane_lo);
            d_sc.extend_from_slice(&qd.scales);
            let mut dg = vec![0.0f32; dff256 * h256];
            let mut du = vec![0.0f32; dff256 * h256];
            let mut dw = vec![0.0f32; h256 * dff256];
            for r in 0..dff256 {
                crate::core::dequantize_uprog24_row(
                    &qg,
                    r,
                    &mut dg[r * h256..(r + 1) * h256],
                    false,
                )
                .unwrap();
                crate::core::dequantize_uprog24_row(
                    &qu,
                    r,
                    &mut du[r * h256..(r + 1) * h256],
                    false,
                )
                .unwrap();
            }
            for r in 0..h256 {
                crate::core::dequantize_uprog24_row(
                    &qd,
                    r,
                    &mut dw[r * dff256..(r + 1) * dff256],
                    false,
                )
                .unwrap();
            }
            gd.push(dg);
            ud.push(du);
            dd.push(dw);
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

        let mut mx = Vec::with_capacity(b256 * h256);
        let mut tidx = Vec::with_capacity(b256 * k256);
        let mut tw = Vec::with_capacity(b256 * k256);
        for t in 0..b256 {
            for i in 0..h256 {
                mx.push(((t * 13 + i) as f32 * 0.05).sin() * 0.5);
            }
            for s in 0..k256 {
                // Cluster several tokens on high (>=128) experts and spread others.
                let exp_id = if s < 4 {
                    128 + ((t / 4 + s * 17) % 128)
                } else {
                    (t * 5 + s * 29) % e256
                };
                tidx.push(exp_id as u32);
                tw.push(0.1 + 0.05 * (s as f32));
            }
        }
        let g_mx = dev.create_f32(&mx);
        let g_mx_rot = dev.empty_f32(b256 * h256);
        quant::fwht_rows_block32(&dev, &g_mx, &g_mx_rot, b256 * h256);
        let g_tidx = dev.create_u32(&tidx);
        let g_tw = dev.create_f32(&tw);
        let g_act = dev.empty_f32(b256 * k256 * dff256);
        let g_act_rot = dev.empty_f32(b256 * k256 * dff256);
        let g_slot = dev.empty_f32(b256 * k256 * h256);
        let g_tmeta = dev.empty_u32(896 * 34);
        let g_tcnt = dev.empty_u32(1);
        let g_out = dev.empty_f32(b256 * h256);

        moe::moe_forward_uprog24_ex(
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
            &g_mx_rot,
            &g_tidx,
            &g_tw,
            &g_act,
            &g_act_rot,
            None,
            Some(&g_slot),
            Some((&g_tmeta, &g_tcnt)),
            &g_out,
            b256,
            h256,
            dff256,
            k256,
            false,
            1.0,
            0.0,
            false,
        );
        let gpu_out = dev.read_f32(&g_out).unwrap();
        let silu = |v: f32| v / (1.0 + (-v).exp());
        for t in 0..b256 {
            let xr = &mx[t * h256..(t + 1) * h256];
            let mut acc = vec![0.0f32; h256];
            for s in 0..k256 {
                let e = tidx[t * k256 + s] as usize;
                let w = tw[t * k256 + s];
                let act: Vec<f32> = (0..dff256)
                    .map(|r| {
                        let gv: f32 = gd[e][r * h256..(r + 1) * h256]
                            .iter()
                            .zip(xr.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        let uv: f32 = ud[e][r * h256..(r + 1) * h256]
                            .iter()
                            .zip(xr.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        silu(gv) * uv
                    })
                    .collect();
                for r in 0..h256 {
                    let dv: f32 = dd[e][r * dff256..(r + 1) * dff256]
                        .iter()
                        .zip(act.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    acc[r] += w * dv;
                }
            }
            let diff = max_abs_diff(&gpu_out[t * h256..(t + 1) * h256], &acc);
            assert!(
                diff < 0.05,
                "uprog24 256-expert tiled batch={b256} tok={t} diff={diff}"
            );
        }
    }
}

#[test]
fn wmma_lds_requirements_and_auto_grouped_moe_thresholds() {
    assert_eq!(attention::wmma_flash_attn_required_lds(128), 24 * 1024);
    assert_eq!(attention::wmma_flash_attn_required_lds(256), 40 * 1024);
    assert_eq!(attention::wmma_flash_attn_required_lds(512), 62 * 1024);

    let mut dev = test_device();
    dev.supports_cmma_f16_f32 = true;
    dev.profile.plane_dim = 32;
    dev.profile.max_shared_mem_bytes = 64 * 1024;
    // Small/medium sparse batches (< 24 avg tokens/expert) stay on the vector/dp4a grouped path.
    assert!(!moe::should_use_wmma_grouped_moe(&dev, 8, 64, 8));
    assert!(!moe::should_use_wmma_grouped_moe(&dev, 64, 64, 8));
    assert!(moe::should_use_wmma_grouped_moe(&dev, 256, 64, 8));
    // Insufficient LDS (32 KiB Apple) must not engage 48 KiB WMMA grouped MoE.
    dev.profile.max_shared_mem_bytes = 32 * 1024;
    assert!(!moe::should_use_wmma_grouped_moe(&dev, 256, 64, 8));
}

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
        let qg = crate::core::quantize_uprog24(&mk_w(d_ff, h, 3 + e), d_ff, h).unwrap();
        let qu = crate::core::quantize_uprog24(&mk_w(d_ff, h, 17 + e), d_ff, h).unwrap();
        let qd = crate::core::quantize_uprog24(&mk_w(h, d_ff, 31 + e), h, d_ff).unwrap();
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

        let exp_g_raw = crate::core::cpu_matvec_f32(&g_deq, &x, rows, cols, 1);
        let exp_u_raw = crate::core::cpu_matvec_f32(&u_deq, &x, rows, cols, 1);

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

            let act_qs = dev.empty_u32((rows / 4).next_multiple_of(4));
            let act_scales = dev.empty_f32(rows / 32);
            gemv::gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1(
                &dev,
                &gg_qs,
                &gg_sm,
                &gu_qs,
                &gu_sm,
                &x_qs,
                &x_scales,
                &act_qs,
                &act_scales,
                rows,
                cols,
            );
            let qs_host = dev.read_u32(&act_qs).unwrap();
            let sc_host = dev.read_f32(&act_scales).unwrap();
            let mut deq_act = vec![0.0f32; rows];
            for blk in 0..(rows / 32) {
                let d = sc_host[blk];
                for w in 0..8 {
                    let packed = qs_host[blk * 8 + w];
                    for bi in 0..4 {
                        let v_i8 = ((packed >> (bi * 8)) & 0xFF) as u8 as i8;
                        deq_act[blk * 32 + w * 4 + bi] = (v_i8 as f32) * d;
                    }
                }
            }
            let diff_chained = max_abs_diff(&deq_act, &exp_geglu);
            assert!(
                diff_chained < 1.5e-1,
                "q4k q8_1 gate_up_geglu_q8_1 diff={diff_chained}"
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
            crate::core::dequantize_repacked_q6_k_row(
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
        let exp = crate::core::cpu_matvec_f32(&w_deq, &x, rows, cols, 1);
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

        let gp24 = crate::core::quantize_uprog24(&wg, d_ff, h).unwrap();
        let up24 = crate::core::quantize_uprog24(&wu, d_ff, h).unwrap();
        let dp24 = crate::core::quantize_uprog24(&wd, h, d_ff).unwrap();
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
            crate::core::dequantize_uprog24_row(&gp24, r, &mut dg[r * h..(r + 1) * h], false)
                .unwrap();
            crate::core::dequantize_uprog24_row(&up24, r, &mut du[r * h..(r + 1) * h], false)
                .unwrap();
        }
        for r in 0..h {
            crate::core::dequantize_uprog24_row(&dp24, r, &mut dd[r * d_ff..(r + 1) * d_ff], false)
                .unwrap();
        }
        g_p24_deq.push(dg);
        u_p24_deq.push(du);
        d_p24_deq.push(dd);

        let q_rows = |src: &[f32], rows: usize, cols: usize| -> (Vec<u8>, Vec<f32>) {
            let rb = crate::core::DType::Q8_0.row_bytes(cols).unwrap();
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
                crate::core::dequantize_row(
                    crate::core::DType::Q8_0,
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

    let rep_g = crate::core::repack_q8_0_multi_into(
        &[(&g_q8_raw, n_exp * d_ff)],
        h,
        false,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let rep_u = crate::core::repack_q8_0_multi_into(
        &[(&u_q8_raw, n_exp * d_ff)],
        h,
        false,
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let rep_d = crate::core::repack_q8_0_multi_into(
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

        let gp = crate::core::quantize_uprog24(&wg, wd_ff, wh).unwrap();
        let up = crate::core::quantize_uprog24(&wu, wd_ff, wh).unwrap();
        let dp = crate::core::quantize_uprog24(&wd, wh, wd_ff).unwrap();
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
            crate::core::dequantize_uprog24_row(&gp, r, &mut dgp[r * wh..(r + 1) * wh], false)
                .unwrap();
            crate::core::dequantize_uprog24_row(&up, r, &mut dup[r * wh..(r + 1) * wh], false)
                .unwrap();
        }
        for r in 0..wh {
            crate::core::dequantize_uprog24_row(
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
