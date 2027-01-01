use super::common::*;
use crate::kernels::*;
use dubu_core::core::{DType, dequantize_row, quantize_q4_k_row, repack_q4_k, repack_q6_k};

mod situ;
mod tiled_fleet;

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

        let qg = dubu_core::core::quantize_uprog24(&wg, m_dff, m_h).unwrap();
        let qu = dubu_core::core::quantize_uprog24(&wu, m_dff, m_h).unwrap();
        let qd = dubu_core::core::quantize_uprog24(&wd, m_h, m_dff).unwrap();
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
            dubu_core::core::dequantize_uprog24_row(
                &qg,
                r,
                &mut d_g[r * m_h..(r + 1) * m_h],
                false,
            )
            .unwrap();
            dubu_core::core::dequantize_uprog24_row(
                &qu,
                r,
                &mut d_u[r * m_h..(r + 1) * m_h],
                false,
            )
            .unwrap();
            dubu_core::core::dequantize_uprog24_row(
                &qg,
                r,
                &mut dr_g[r * m_h..(r + 1) * m_h],
                true,
            )
            .unwrap();
            dubu_core::core::dequantize_uprog24_row(
                &qu,
                r,
                &mut dr_u[r * m_h..(r + 1) * m_h],
                true,
            )
            .unwrap();
        }
        for r in 0..m_h {
            dubu_core::core::dequantize_uprog24_row(
                &qd,
                r,
                &mut d_d[r * m_dff..(r + 1) * m_dff],
                false,
            )
            .unwrap();
            dubu_core::core::dequantize_uprog24_row(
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
            let qg = dubu_core::core::quantize_uprog24(&wg, dff256, h256).unwrap();
            let qu = dubu_core::core::quantize_uprog24(&wu, dff256, h256).unwrap();
            let qd = dubu_core::core::quantize_uprog24(&wd, h256, dff256).unwrap();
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
                dubu_core::core::dequantize_uprog24_row(
                    &qg,
                    r,
                    &mut dg[r * h256..(r + 1) * h256],
                    false,
                )
                .unwrap();
                dubu_core::core::dequantize_uprog24_row(
                    &qu,
                    r,
                    &mut du[r * h256..(r + 1) * h256],
                    false,
                )
                .unwrap();
            }
            for r in 0..h256 {
                dubu_core::core::dequantize_uprog24_row(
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
