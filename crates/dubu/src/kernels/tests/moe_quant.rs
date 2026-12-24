use super::common::*;
use crate::kernels::*;

#[test]
fn moe_u3_sliced_u2_i8_and_spec_budget_parity() {
    // 1. MoE-Spec expert budget pruning verification.
    let top_idx = [0u32, 1, 2, 3, 4, 5, 0, 6]; // 4 tokens x K=2 = 7 unique experts
    let top_w = [0.7f32, 0.3, 0.6, 0.4, 0.8, 0.2, 0.9, 0.1];
    let (p_idx, p_w, unique_cnt) = moe::prune_moe_batch_to_expert_budget(
        &top_idx,
        &top_w,
        4,
        2,
        moe::MoESpecBudgetConfig {
            expert_budget: 4,
            renormalize_weights: true,
        },
    );
    assert!(unique_cnt <= 4);
    assert_eq!(p_idx.len(), 8);
    assert_eq!(p_w.len(), 8);

    // 2. GPU parity for moe_forward_u3_sliced and moe_forward_u2_i8.
    let dev = test_device();
    let (batch, n_exp, h, d_ff, k_used) = (2usize, 3usize, 64usize, 64usize, 2usize);
    let x: Vec<f32> = (0..batch * h)
        .map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.03)
        .collect();
    let mut x_rot = x.clone();
    crate::core::fwht_blocks32(&mut x_rot).unwrap();
    let e_idx = [0u32, 2, 1, 0];
    let e_w = [0.65f32, 0.35, 0.55, 0.45];

    let mut g_u3_b2 = Vec::new();
    let mut g_u3_b1 = Vec::new();
    let mut g_u3_sc = Vec::new();
    let mut u_u3_b2 = Vec::new();
    let mut u_u3_b1 = Vec::new();
    let mut u_u3_sc = Vec::new();
    let mut d_u3_b2 = Vec::new();
    let mut d_u3_b1 = Vec::new();
    let mut d_u3_sc = Vec::new();

    let mut g_u2_b2 = Vec::new();
    let mut g_u2_sc = Vec::new();
    let mut u_u2_b2 = Vec::new();
    let mut u_u2_sc = Vec::new();
    let mut d_u2_b2 = Vec::new();
    let mut d_u2_sc = Vec::new();

    let mut gw_deq_u3 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut uw_deq_u3 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut dw_deq_u3 = vec![vec![0.0f32; h * d_ff]; n_exp];
    let mut gw_deq_u2 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut uw_deq_u2 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut dw_deq_u2 = vec![vec![0.0f32; h * d_ff]; n_exp];

    for e in 0..n_exp {
        let gw: Vec<f32> = (0..d_ff * h)
            .map(|i| (((i + e * 13) * 19 % 61) as f32 - 30.0) * 0.02)
            .collect();
        let uw: Vec<f32> = (0..d_ff * h)
            .map(|i| (((i + e * 7) * 23 % 53) as f32 - 26.0) * 0.02)
            .collect();
        let dw: Vec<f32> = (0..h * d_ff)
            .map(|i| (((i + e * 11) * 17 % 47) as f32 - 23.0) * 0.02)
            .collect();

        let qg3 = crate::core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
        let qu3 = crate::core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
        let qd3 = crate::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
        g_u3_b2.extend_from_slice(&qg3.plane_b2);
        g_u3_b1.extend_from_slice(&qg3.plane_b1);
        g_u3_sc.extend_from_slice(&qg3.scales);
        u_u3_b2.extend_from_slice(&qu3.plane_b2);
        u_u3_b1.extend_from_slice(&qu3.plane_b1);
        u_u3_sc.extend_from_slice(&qu3.scales);
        d_u3_b2.extend_from_slice(&qd3.plane_b2);
        d_u3_b1.extend_from_slice(&qd3.plane_b1);
        d_u3_sc.extend_from_slice(&qd3.scales);

        let qg2 = crate::core::quantize_u2_i8(&gw, d_ff, h).unwrap();
        let qu2 = crate::core::quantize_u2_i8(&uw, d_ff, h).unwrap();
        let qd2 = crate::core::quantize_u2_i8(&dw, h, d_ff).unwrap();
        g_u2_b2.extend_from_slice(&qg2.plane_b2);
        g_u2_sc.extend_from_slice(&qg2.scales);
        u_u2_b2.extend_from_slice(&qu2.plane_b2);
        u_u2_sc.extend_from_slice(&qu2.scales);
        d_u2_b2.extend_from_slice(&qd2.plane_b2);
        d_u2_sc.extend_from_slice(&qd2.scales);

        for r in 0..d_ff {
            crate::core::dequantize_u3_sliced_row(
                &qg3,
                r,
                &mut gw_deq_u3[e][r * h..(r + 1) * h],
                false,
            )
            .unwrap();
            crate::core::dequantize_u3_sliced_row(
                &qu3,
                r,
                &mut uw_deq_u3[e][r * h..(r + 1) * h],
                false,
            )
            .unwrap();
            crate::core::dequantize_u2_i8_row(&qg2, r, &mut gw_deq_u2[e][r * h..(r + 1) * h])
                .unwrap();
            crate::core::dequantize_u2_i8_row(&qu2, r, &mut uw_deq_u2[e][r * h..(r + 1) * h])
                .unwrap();
        }
        for r in 0..h {
            crate::core::dequantize_u3_sliced_row(
                &qd3,
                r,
                &mut dw_deq_u3[e][r * d_ff..(r + 1) * d_ff],
                false,
            )
            .unwrap();
            crate::core::dequantize_u2_i8_row(&qd2, r, &mut dw_deq_u2[e][r * d_ff..(r + 1) * d_ff])
                .unwrap();
        }
    }

    let cpu_moe = |gw: &[Vec<f32>], uw: &[Vec<f32>], dw: &[Vec<f32>]| -> Vec<f32> {
        let mut out = vec![0.0f32; batch * h];
        for t in 0..batch {
            for s in 0..k_used {
                let e = e_idx[t * k_used + s] as usize;
                let wt = e_w[t * k_used + s];
                let mut act = vec![0.0f32; d_ff];
                for r in 0..d_ff {
                    let gv: f32 = gw[e][r * h..(r + 1) * h]
                        .iter()
                        .zip(&x[t * h..(t + 1) * h])
                        .map(|(a, b)| a * b)
                        .sum();
                    let uv: f32 = uw[e][r * h..(r + 1) * h]
                        .iter()
                        .zip(&x[t * h..(t + 1) * h])
                        .map(|(a, b)| a * b)
                        .sum();
                    act[r] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                for r in 0..h {
                    let dv: f32 = dw[e][r * d_ff..(r + 1) * d_ff]
                        .iter()
                        .zip(&act)
                        .map(|(a, b)| a * b)
                        .sum();
                    out[t * h + r] += wt * dv;
                }
            }
        }
        out
    };

    let g_xr = dev.create_f32(&x_rot);
    let g_idx = dev.create_u32(&e_idx);
    let g_w = dev.create_f32(&e_w);
    let g_act = dev.empty_f32(batch * k_used * d_ff);
    let g_act_r = dev.empty_f32(batch * k_used * d_ff);
    let g_out = dev.empty_f32(batch * h);

    moe::moe_forward_u3_sliced(
        &dev,
        &dev.create_u32(&g_u3_b2),
        &dev.create_u32(&g_u3_b1),
        &dev.create_u32(&g_u3_sc),
        &dev.create_u32(&u_u3_b2),
        &dev.create_u32(&u_u3_b1),
        &dev.create_u32(&u_u3_sc),
        &dev.create_u32(&d_u3_b2),
        &dev.create_u32(&d_u3_b1),
        &dev.create_u32(&d_u3_sc),
        &g_xr,
        &g_idx,
        &g_w,
        &g_act,
        &g_act_r,
        None,
        &g_out,
        batch,
        h,
        d_ff,
        k_used,
        false,
        1.702,
        7.0,
    );
    let cpu_u3 = cpu_moe(&gw_deq_u3, &uw_deq_u3, &dw_deq_u3);
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u3) < 2e-2);

    moe::moe_forward_u2_i8(
        &dev,
        &dev.create_u32(&g_u2_b2),
        &dev.create_u32(&g_u2_sc),
        &dev.create_u32(&u_u2_b2),
        &dev.create_u32(&u_u2_sc),
        &dev.create_u32(&d_u2_b2),
        &dev.create_u32(&d_u2_sc),
        &g_xr,
        &g_idx,
        &g_w,
        &g_act,
        &g_act_r,
        None,
        &g_out,
        batch,
        h,
        d_ff,
        k_used,
        false,
        1.702,
        7.0,
    );
    let cpu_u2 = cpu_moe(&gw_deq_u2, &uw_deq_u2, &dw_deq_u2);
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2) < 2e-2);

    if dev.supports_native_dp4a && dev.supports_f16 && dev.plane_size_min >= 16 {
        let g_x_orig = dev.create_f32(&x);
        let g_xqs = dev.empty_u32((batch * h / 4).next_multiple_of(4));
        let g_xsc = dev.empty_f32(batch * h / 32);
        let g_xsm = dev.empty_u32(batch * h / 32);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &g_x_orig, &g_xqs, &g_xsc, &g_xsm, batch * h);
        let g_aqs = dev.empty_u32((batch * k_used * d_ff / 4).next_multiple_of(4));
        let g_asc = dev.empty_f32(batch * k_used * d_ff / 32);
        let g_asm = dev.empty_u32(batch * k_used * d_ff / 32);
        moe::moe_forward_u3_sliced_q8_1_blocksum(
            &dev,
            &dev.create_u32(&g_u3_b2),
            &dev.create_u32(&g_u3_b1),
            &dev.create_u32(&g_u3_sc),
            &dev.create_u32(&u_u3_b2),
            &dev.create_u32(&u_u3_b1),
            &dev.create_u32(&u_u3_sc),
            &dev.create_u32(&d_u3_b2),
            &dev.create_u32(&d_u3_b1),
            &dev.create_u32(&d_u3_sc),
            &g_xqs,
            &g_xsc,
            &g_xsm,
            &g_idx,
            &g_w,
            &g_aqs,
            &g_asc,
            &g_asm,
            None,
            None,
            &g_out,
            batch,
            h,
            d_ff,
            k_used,
            1.702,
            7.0,
            0,
        );
        assert!(
            max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u3) < 0.2,
            "moe_forward_u3_sliced_q8_1_blocksum parity"
        );

        moe::moe_forward_u2_i8_q8_1_blocksum(
            &dev,
            &dev.create_u32(&g_u2_b2),
            &dev.create_u32(&g_u2_sc),
            &dev.create_u32(&u_u2_b2),
            &dev.create_u32(&u_u2_sc),
            &dev.create_u32(&d_u2_b2),
            &dev.create_u32(&d_u2_sc),
            &g_xqs,
            &g_xsc,
            &g_xsm,
            &g_idx,
            &g_w,
            &g_aqs,
            &g_asc,
            &g_asm,
            None,
            None,
            &g_out,
            batch,
            h,
            d_ff,
            k_used,
            1.702,
            7.0,
            0,
        );
        assert!(
            max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2) < 0.2,
            "moe_forward_u2_i8_q8_1_blocksum parity"
        );
    }
}

#[test]
fn uma_uprog24_hc_collapse_fwht_and_moe_down_flattened_parity() {
    let dev = test_device();
    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
    };
    if dev.plane_size_min < 32 {
        return;
    }

    let hc = 4usize;
    let h = 128usize;
    let hc_lr = 256usize;
    let eps = 1e-6f32;
    let streams: Vec<f32> = (0..hc * h)
        .map(|i| (((i * 23 + 5) % 43) as f32 - 21.0) * 0.04)
        .collect();
    let norm_w: Vec<f32> = (0..hc * h).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
    let g_streams = dev.create_f32(&streams);
    let g_nw = dev.create_f32(&norm_w);
    let g_xn = dev.empty_f32(hc * h);
    let g_qs = dev.empty_u32((hc * h / 4).next_multiple_of(4));
    let g_sc = dev.empty_f32(hc * h / 32);
    let g_sm = dev.empty_u32(hc * h / 32);
    hyperconn::grouped_rms_norm_fwht_q8_1_blocksum(
        &dev,
        &g_streams,
        &g_nw,
        Some(&g_xn),
        &g_qs,
        &g_sc,
        &g_sm,
        1,
        hc,
        h,
        eps,
    );
    let gpu_xn = dev.read_f32(&g_xn).unwrap();
    let mut cpu_xn = vec![0.0f32; hc * h];
    for s in 0..hc {
        let mut ss = 0.0f32;
        for d in 0..h {
            let v = streams[s * h + d];
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / h as f32 + eps).sqrt();
        for d in 0..h {
            cpu_xn[s * h + d] = streams[s * h + d] * inv * norm_w[s * h + d];
        }
    }
    assert!(
        max_abs_diff(&gpu_xn, &cpu_xn) < 1e-4,
        "grouped_rms_norm_fwht diff={}",
        max_abs_diff(&gpu_xn, &cpu_xn)
    );

    let g_lo_inj = dev.create_f32(
        &(0..hc_lr + hc)
            .map(|i| (((i * 13 + 2) % 31) as f32 - 15.0) * 0.08)
            .collect::<Vec<_>>(),
    );
    let g_inj = dev.empty_f32(hc);
    let g_alt_qs = dev.empty_u32((hc_lr / 4).next_multiple_of(4));
    let g_alt_sc = dev.empty_f32(hc_lr / 32);
    let g_alt_sm = dev.empty_u32(hc_lr / 32);
    hyperconn::qwen4_hc_silu_scale_fwht_q8_1_blocksum(
        &dev, &g_lo_inj, &g_inj, &g_alt_qs, &g_alt_sc, &g_alt_sm, 1, hc_lr, hc, hc,
    );

    if !(dev.supports_native_dp4a && dev.supports_f16) {
        return;
    }

    // Verify gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1 vs gemv_uprog24_full_q8_1_blocksum_dp4a
    let up_rows = hc * h;
    let w_up: Vec<f32> = (0..up_rows * hc_lr)
        .map(|i| (((i * 17 + 9) % 47) as f32 - 23.0) * 0.025)
        .collect();
    let q_up = crate::core::quantize_uprog24(&w_up, up_rows, hc_lr).unwrap();
    let mut w_up_deq = vec![0.0f32; up_rows * hc_lr];
    for r in 0..up_rows {
        crate::core::dequantize_uprog24_row(
            &q_up,
            r,
            &mut w_up_deq[r * hc_lr..(r + 1) * hc_lr],
            false,
        )
        .unwrap();
    }
    let g_phi = dev.create_u32(bytemuck::cast_slice(&q_up.plane_hi));
    let g_plo = dev.create_u32(bytemuck::cast_slice(&q_up.plane_lo));
    let g_psc = dev.create_u32(bytemuck::cast_slice(&q_up.scales));

    let lo_inj_host = dev.read_f32(&g_lo_inj).unwrap();
    let inv_hc = 1.0f32 / hc as f32;
    let mut lo_silu = vec![0.0f32; hc_lr];
    for i in 0..hc_lr {
        let v = lo_inj_host[i] * inv_hc;
        lo_silu[i] = v / (1.0 + (-v).exp());
    }
    let mut cpu_cur = vec![0.0f32; h];
    for d in 0..h {
        let mut acc = 0.0f32;
        for s in 0..hc {
            let row = s * h + d;
            let g: f32 = (0..hc_lr)
                .map(|k| w_up_deq[row * hc_lr + k] * lo_silu[k])
                .sum();
            let sig = 1.0 / (1.0 + (-g).exp());
            acc += cpu_xn[s * h + d] * sig;
        }
        cpu_cur[d] = acc * inv_hc;
    }

    let g_cur = dev.empty_f32(h);
    let g_plain_qs = dev.empty_u32((h / 4).next_multiple_of(4));
    let g_plain_sc = dev.empty_f32(h / 32);
    let g_fwht_qs = dev.empty_u32((h / 4).next_multiple_of(4));
    let g_fwht_sc = dev.empty_f32(h / 32);
    let g_fwht_sm = dev.empty_u32(h / 32);
    quant::gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1(
        &dev,
        &g_phi,
        &g_plo,
        &g_psc,
        &g_alt_qs,
        &g_alt_sc,
        &g_alt_sm,
        &g_xn,
        Some(&g_cur),
        Some((&g_plain_qs, &g_plain_sc)),
        Some((&g_fwht_qs, &g_fwht_sc, Some(&g_fwht_sm))),
        hc,
        h,
        hc_lr,
    );
    let gpu_cur = dev.read_f32(&g_cur).unwrap();
    assert!(
        cos_sim(&gpu_cur, &cpu_cur) > 0.999 && max_abs_diff(&gpu_cur, &cpu_cur) < 0.05,
        "gemv_uprog24_q8_1_hc_up_collapse mismatch: cos={} mad={}",
        cos_sim(&gpu_cur, &cpu_cur),
        max_abs_diff(&gpu_cur, &cpu_cur)
    );

    // Verify emitted FWHT Q8_1 matches downstream DP4A GEMV on H cols.
    let g_probe_out = dev.empty_f32(h);
    let q_probe = crate::core::quantize_uprog24(
        &(0..h * h)
            .map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.03)
            .collect::<Vec<_>>(),
        h,
        h,
    )
    .unwrap();
    let g_p_hi = dev.create_u32(bytemuck::cast_slice(&q_probe.plane_hi));
    let g_p_lo = dev.create_u32(bytemuck::cast_slice(&q_probe.plane_lo));
    let g_p_sc = dev.create_u32(bytemuck::cast_slice(&q_probe.scales));
    quant::gemv_uprog24_full_q8_1_blocksum_dp4a(
        &dev,
        &g_p_hi,
        &g_p_lo,
        &g_p_sc,
        &g_fwht_qs,
        &g_fwht_sc,
        &g_fwht_sm,
        &g_probe_out,
        h,
        h,
    );
    let gpu_probe = dev.read_f32(&g_probe_out).unwrap();
    let mut w_probe_deq = vec![0.0f32; h * h];
    for r in 0..h {
        crate::core::dequantize_uprog24_row(
            &q_probe,
            r,
            &mut w_probe_deq[r * h..(r + 1) * h],
            false,
        )
        .unwrap();
    }
    let cpu_probe = crate::core::cpu_matvec_f32(&w_probe_deq, &gpu_cur, h, h, 1);
    assert!(
        cos_sim(&gpu_probe, &cpu_probe) > 0.999,
        "hc_up emitted fwht q8_1 downstream dp4a cos={}",
        cos_sim(&gpu_probe, &cpu_probe)
    );

    // Verify flattened `ku * bpr` moe_down_weighted_uprog24_blocksum_dp4a_rp_kernel (d_ff=256 < 32*32)
    let n_exp = 6usize;
    let k_used = 4usize;
    let d_ff = 256usize;
    let m_h = 128usize;
    let mut g_b = Vec::new();
    let mut g_lo_b = Vec::new();
    let mut g_sc_b = Vec::new();
    let mut u_b = Vec::new();
    let mut u_lo_b = Vec::new();
    let mut u_sc_b = Vec::new();
    let mut d_b = Vec::new();
    let mut d_lo_b = Vec::new();
    let mut d_sc_b = Vec::new();
    let mut gw = Vec::new();
    let mut uw = Vec::new();
    let mut dw = Vec::new();
    for e in 0..n_exp {
        let mg: Vec<f32> = (0..d_ff * m_h)
            .map(|i| (((i + e * 7) % 31) as f32 - 15.0) * 0.03)
            .collect();
        let mu: Vec<f32> = (0..d_ff * m_h)
            .map(|i| (((i + e * 13) % 37) as f32 - 18.0) * 0.025)
            .collect();
        let md: Vec<f32> = (0..m_h * d_ff)
            .map(|i| (((i + e * 19) % 29) as f32 - 14.0) * 0.03)
            .collect();
        let qmg = crate::core::quantize_uprog24(&mg, d_ff, m_h).unwrap();
        let qmu = crate::core::quantize_uprog24(&mu, d_ff, m_h).unwrap();
        let qmd = crate::core::quantize_uprog24(&md, m_h, d_ff).unwrap();
        g_b.extend_from_slice(bytemuck::cast_slice(&qmg.plane_hi));
        g_lo_b.extend_from_slice(bytemuck::cast_slice(&qmg.plane_lo));
        g_sc_b.extend_from_slice(bytemuck::cast_slice(&qmg.scales));
        u_b.extend_from_slice(bytemuck::cast_slice(&qmu.plane_hi));
        u_lo_b.extend_from_slice(bytemuck::cast_slice(&qmu.plane_lo));
        u_sc_b.extend_from_slice(bytemuck::cast_slice(&qmu.scales));
        d_b.extend_from_slice(bytemuck::cast_slice(&qmd.plane_hi));
        d_lo_b.extend_from_slice(bytemuck::cast_slice(&qmd.plane_lo));
        d_sc_b.extend_from_slice(bytemuck::cast_slice(&qmd.scales));
        let mut g_deq = vec![0.0f32; d_ff * m_h];
        let mut u_deq = vec![0.0f32; d_ff * m_h];
        let mut d_deq = vec![0.0f32; m_h * d_ff];
        for r in 0..d_ff {
            crate::core::dequantize_uprog24_row(&qmg, r, &mut g_deq[r * m_h..(r + 1) * m_h], false)
                .unwrap();
            crate::core::dequantize_uprog24_row(&qmu, r, &mut u_deq[r * m_h..(r + 1) * m_h], false)
                .unwrap();
        }
        for r in 0..m_h {
            crate::core::dequantize_uprog24_row(
                &qmd,
                r,
                &mut d_deq[r * d_ff..(r + 1) * d_ff],
                false,
            )
            .unwrap();
        }
        gw.push(g_deq);
        uw.push(u_deq);
        dw.push(d_deq);
    }
    let mx: Vec<f32> = (0..m_h).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
    let top_idx = [1u32, 3, 5, 0];
    let top_w = [0.4f32, 0.3, 0.2, 0.1];
    let mut cpu_moe = vec![0.0f32; m_h];
    for s in 0..k_used {
        let e = top_idx[s] as usize;
        let wt = top_w[s];
        let mut act = vec![0.0f32; d_ff];
        for r in 0..d_ff {
            let gv: f32 = gw[e][r * m_h..(r + 1) * m_h]
                .iter()
                .zip(&mx)
                .map(|(a, b)| a * b)
                .sum();
            let uv: f32 = uw[e][r * m_h..(r + 1) * m_h]
                .iter()
                .zip(&mx)
                .map(|(a, b)| a * b)
                .sum();
            act[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        for r in 0..m_h {
            let dv: f32 = dw[e][r * d_ff..(r + 1) * d_ff]
                .iter()
                .zip(&act)
                .map(|(a, b)| a * b)
                .sum();
            cpu_moe[r] += wt * dv;
        }
    }
    let gm_x = dev.create_f32(&mx);
    let gm_qs = dev.empty_u32((m_h / 4).next_multiple_of(4));
    let gm_sc = dev.empty_f32(m_h / 32);
    let gm_sm = dev.empty_u32(m_h / 32);
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &gm_x, &gm_qs, &gm_sc, &gm_sm, m_h);
    let gm_aqs = dev.empty_u32((k_used * d_ff / 4).next_multiple_of(4));
    let gm_asc = dev.empty_f32(k_used * d_ff / 32);
    let gm_asm = dev.empty_u32(k_used * d_ff / 32);
    let gm_out = dev.empty_f32(m_h);
    moe::moe_forward_uprog24_q8_1_blocksum(
        &dev,
        &dev.create_u32(&g_b),
        &dev.create_u32(&g_lo_b),
        &dev.create_u32(&g_sc_b),
        &dev.create_u32(&u_b),
        &dev.create_u32(&u_lo_b),
        &dev.create_u32(&u_sc_b),
        &dev.create_u32(&d_b),
        &dev.create_u32(&d_lo_b),
        &dev.create_u32(&d_sc_b),
        &gm_qs,
        &gm_sc,
        &gm_sm,
        &dev.create_u32(&top_idx),
        &dev.create_f32(&top_w),
        &gm_aqs,
        &gm_asc,
        &gm_asm,
        None,
        None,
        &gm_out,
        1,
        m_h,
        d_ff,
        k_used,
        0.0,
        0.0,
        0,
    );
    let gpu_moe = dev.read_f32(&gm_out).unwrap();
    assert!(
        cos_sim(&gpu_moe, &cpu_moe) > 0.999 && max_abs_diff(&gpu_moe, &cpu_moe) < 0.08,
        "flattened moe_down uprog24 mismatch: cos={} mad={}",
        cos_sim(&gpu_moe, &cpu_moe),
        max_abs_diff(&gpu_moe, &cpu_moe)
    );
}

#[test]
fn uma_wmma_k64_and_rq_grouped_moe_wmma_parity() {
    let dev = test_device();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        return;
    }

    // 1. UMA WMMA 64x64x64 (wgs_64 >= 64) and 32x32x64 (wgs_64 < 64) parity across formats.
    for &(batch, rows, cols) in &[(64usize, 512usize, 256usize), (37usize, 192usize, 128usize)] {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17 + 3) % 59) as f32 - 29.0) * 0.015)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 23 + 7) % 43) as f32 - 21.0) * 0.02)
            .collect();
        let mut x_rot = x.clone();
        crate::core::fwht_blocks32(&mut x_rot).unwrap();
        let g_x = dev.create_f32(&x_rot);
        let g_out = dev.empty_f32(batch * rows);
        let cpu_ref = |w_deq: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; batch * rows];
            for t in 0..batch {
                for r in 0..rows {
                    let s: f32 = x[t * cols..(t + 1) * cols]
                        .iter()
                        .zip(&w_deq[r * cols..(r + 1) * cols])
                        .map(|(a, b)| a * b)
                        .sum();
                    out[t * rows + r] = s;
                }
            }
            out
        };

        // U2_I8
        let q2 = crate::core::quantize_u2_i8(&w, rows, cols).unwrap();
        let mut w2 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            crate::core::dequantize_u2_i8_row(&q2, r, &mut w2[r * cols..(r + 1) * cols]).unwrap();
        }
        let g_b2 = dev.create_u32(&q2.plane_b2);
        let g_sc = dev.create_u32(&q2.scales);
        quant::gemm_u2_i8(&dev, &g_b2, &g_sc, &g_x, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let diff = max_abs_diff(&got, &cpu_ref(&w2));
        assert!(
            diff < 2e-2,
            "u2_i8 wmma ({batch}x{rows}x{cols}) diff={diff}"
        );

        // U3_SLICED
        let q3 = crate::core::quantize_u3_sliced(&w, rows, cols).unwrap();
        let mut w3 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            crate::core::dequantize_u3_sliced_row(&q3, r, &mut w3[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let g_b2 = dev.create_u32(&q3.plane_b2);
        let g_b1 = dev.create_u32(&q3.plane_b1);
        let g_sc = dev.create_u32(&q3.scales);
        quant::gemm_u3_sliced(&dev, &g_b2, &g_b1, &g_sc, &g_x, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let diff = max_abs_diff(&got, &cpu_ref(&w3));
        assert!(
            diff < 2e-2,
            "u3_sliced wmma ({batch}x{rows}x{cols}) diff={diff}"
        );

        // U_PROG45
        let q45 = crate::core::quantize_uprog45(&w, rows, cols).unwrap();
        let mut w45 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            crate::core::dequantize_uprog45_row(&q45, r, &mut w45[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let g_b4 = dev.create_u32(&q45.plane_b4);
        let g_b1 = dev.create_u32(&q45.plane_b1);
        let g_sc = dev.create_u32(&q45.scales);
        quant::gemm_uprog45(&dev, &g_b4, &g_b1, &g_sc, &g_x, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let diff = max_abs_diff(&got, &cpu_ref(&w45));
        assert!(
            diff < 2e-2,
            "uprog45 wmma ({batch}x{rows}x{cols}) diff={diff}"
        );

        // U_PROG46
        let q46 = crate::core::quantize_uprog46(&w, rows, cols).unwrap();
        let mut w46 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            crate::core::dequantize_uprog46_row(&q46, r, &mut w46[r * cols..(r + 1) * cols], 6)
                .unwrap();
        }
        let g_b4 = dev.create_u32(&q46.plane_b4);
        let g_b2 = dev.create_u32(&q46.plane_b2);
        let g_sc = dev.create_u32(&q46.scales);
        quant::gemm_uprog46(&dev, &g_b4, &g_b2, &g_sc, &g_x, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let diff = max_abs_diff(&got, &cpu_ref(&w46));
        assert!(
            diff < 2e-2,
            "uprog46 wmma ({batch}x{rows}x{cols}) diff={diff}"
        );

        // U8_H
        let q8 = crate::core::quantize_u8_h(&w, rows, cols).unwrap();
        let mut w8 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            crate::core::dequantize_u8_h_row(&q8, r, &mut w8[r * cols..(r + 1) * cols]).unwrap();
        }
        let g_qs = dev.create_u32(&q8.qs);
        let g_sc = dev.create_u32(&q8.scales);
        quant::gemm_u8_h(&dev, &g_qs, &g_sc, &g_x, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let diff = max_abs_diff(&got, &cpu_ref(&w8));
        assert!(diff < 2e-2, "u8_h wmma ({batch}x{rows}x{cols}) diff={diff}");
    }

    // 2. Grouped tile-16 WMMA MoE parity for U3_SLICED & U2_I8 (gated act=0 & ungated act=4).
    let (batch, n_exp, h, d_ff, k_used) = (32usize, 4usize, 128usize, 128usize, 2usize);
    let x: Vec<f32> = (0..batch * h)
        .map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.025)
        .collect();
    let mut x_rot = x.clone();
    crate::core::fwht_blocks32(&mut x_rot).unwrap();
    let mut e_idx = Vec::with_capacity(batch * k_used);
    let mut e_w = Vec::with_capacity(batch * k_used);
    for t in 0..batch {
        let e0 = (t % n_exp) as u32;
        let e1 = ((t + 1) % n_exp) as u32;
        e_idx.push(e0);
        e_idx.push(e1);
        e_w.push(0.6);
        e_w.push(0.4);
    }
    let (mut g3_b2, mut g3_b1, mut g3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut u3_b2, mut u3_b1, mut u3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut d3_b2, mut d3_b1, mut d3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut g2_b2, mut g2_sc) = (Vec::new(), Vec::new());
    let (mut u2_b2, mut u2_sc) = (Vec::new(), Vec::new());
    let (mut d2_b2, mut d2_sc) = (Vec::new(), Vec::new());
    let mut gw3 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut uw3 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut dw3 = vec![vec![0.0f32; h * d_ff]; n_exp];
    let mut gw2 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut uw2 = vec![vec![0.0f32; d_ff * h]; n_exp];
    let mut dw2 = vec![vec![0.0f32; h * d_ff]; n_exp];
    for e in 0..n_exp {
        let gw: Vec<f32> = (0..d_ff * h)
            .map(|i| (((i + e * 13) * 19 % 61) as f32 - 30.0) * 0.015)
            .collect();
        let uw: Vec<f32> = (0..d_ff * h)
            .map(|i| (((i + e * 7) * 23 % 53) as f32 - 26.0) * 0.015)
            .collect();
        let dw: Vec<f32> = (0..h * d_ff)
            .map(|i| (((i + e * 11) * 17 % 47) as f32 - 23.0) * 0.015)
            .collect();
        let qg3 = crate::core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
        let qu3 = crate::core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
        let qd3 = crate::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
        g3_b2.extend_from_slice(&qg3.plane_b2);
        g3_b1.extend_from_slice(&qg3.plane_b1);
        g3_sc.extend_from_slice(&qg3.scales);
        u3_b2.extend_from_slice(&qu3.plane_b2);
        u3_b1.extend_from_slice(&qu3.plane_b1);
        u3_sc.extend_from_slice(&qu3.scales);
        d3_b2.extend_from_slice(&qd3.plane_b2);
        d3_b1.extend_from_slice(&qd3.plane_b1);
        d3_sc.extend_from_slice(&qd3.scales);
        let qg2 = crate::core::quantize_u2_i8(&gw, d_ff, h).unwrap();
        let qu2 = crate::core::quantize_u2_i8(&uw, d_ff, h).unwrap();
        let qd2 = crate::core::quantize_u2_i8(&dw, h, d_ff).unwrap();
        g2_b2.extend_from_slice(&qg2.plane_b2);
        g2_sc.extend_from_slice(&qg2.scales);
        u2_b2.extend_from_slice(&qu2.plane_b2);
        u2_sc.extend_from_slice(&qu2.scales);
        d2_b2.extend_from_slice(&qd2.plane_b2);
        d2_sc.extend_from_slice(&qd2.scales);
        for r in 0..d_ff {
            crate::core::dequantize_u3_sliced_row(&qg3, r, &mut gw3[e][r * h..(r + 1) * h], false)
                .unwrap();
            crate::core::dequantize_u3_sliced_row(&qu3, r, &mut uw3[e][r * h..(r + 1) * h], false)
                .unwrap();
            crate::core::dequantize_u2_i8_row(&qg2, r, &mut gw2[e][r * h..(r + 1) * h]).unwrap();
            crate::core::dequantize_u2_i8_row(&qu2, r, &mut uw2[e][r * h..(r + 1) * h]).unwrap();
        }
        for r in 0..h {
            crate::core::dequantize_u3_sliced_row(
                &qd3,
                r,
                &mut dw3[e][r * d_ff..(r + 1) * d_ff],
                false,
            )
            .unwrap();
            crate::core::dequantize_u2_i8_row(&qd2, r, &mut dw2[e][r * d_ff..(r + 1) * d_ff])
                .unwrap();
        }
    }
    let cpu_moe = |gw: &[Vec<f32>], uw: &[Vec<f32>], dw: &[Vec<f32>], ungated: bool, limit: f32| {
        let mut out = vec![0.0f32; batch * h];
        for t in 0..batch {
            for s in 0..k_used {
                let e = e_idx[t * k_used + s] as usize;
                let wt = e_w[t * k_used + s];
                let mut act = vec![0.0f32; d_ff];
                for r in 0..d_ff {
                    let uv: f32 = uw[e][r * h..(r + 1) * h]
                        .iter()
                        .zip(&x[t * h..(t + 1) * h])
                        .map(|(a, b)| a * b)
                        .sum();
                    if ungated {
                        act[r] = if uv > 0.0 {
                            let c = limit * (uv / limit).tanh();
                            c * c
                        } else {
                            0.0
                        };
                    } else {
                        let gv: f32 = gw[e][r * h..(r + 1) * h]
                            .iter()
                            .zip(&x[t * h..(t + 1) * h])
                            .map(|(a, b)| a * b)
                            .sum();
                        act[r] = (gv / (1.0 + (-gv).exp())) * uv;
                    }
                }
                for r in 0..h {
                    let dv: f32 = dw[e][r * d_ff..(r + 1) * d_ff]
                        .iter()
                        .zip(&act)
                        .map(|(a, b)| a * b)
                        .sum();
                    out[t * h + r] += wt * dv;
                }
            }
        }
        out
    };

    let g_x = dev.create_f32(&x_rot);
    let g_ti = dev.create_u32(&e_idx);
    let g_tw = dev.create_f32(&e_w);
    let g_act = dev.empty_f32(batch * k_used * d_ff);
    let g_slot = dev.empty_f32(batch * k_used * h);
    let g_out = dev.empty_f32(batch * h);
    let g_tm = dev.empty_u32(600 * 34);
    let g_tc = dev.empty_u32(1);

    let (dg3_b2, dg3_b1, dg3_sc) = (
        dev.create_u32(&g3_b2),
        dev.create_u32(&g3_b1),
        dev.create_u32(&g3_sc),
    );
    let (du3_b2, du3_b1, du3_sc) = (
        dev.create_u32(&u3_b2),
        dev.create_u32(&u3_b1),
        dev.create_u32(&u3_sc),
    );
    let (dd3_b2, dd3_b1, dd3_sc) = (
        dev.create_u32(&d3_b2),
        dev.create_u32(&d3_b1),
        dev.create_u32(&d3_sc),
    );
    assert!(moe::moe_forward_u3_sliced_grouped_wmma(
        &dev,
        &dg3_b2,
        &dg3_b1,
        &dg3_sc,
        &du3_b2,
        &du3_b1,
        &du3_sc,
        &dd3_b2,
        &dd3_b1,
        &dd3_sc,
        &g_x,
        &g_ti,
        &g_tw,
        &g_act,
        None,
        Some(&g_slot),
        Some((&g_tm, &g_tc)),
        &g_out,
        batch,
        h,
        d_ff,
        k_used,
        1.0,
        0.0,
        0,
    ));
    let got = dev.read_f32(&g_out).unwrap();
    let d3g = max_abs_diff(&got, &cpu_moe(&gw3, &uw3, &dw3, false, 0.0));
    assert!(d3g < 2e-2, "u3_sliced grouped wmma gated diff={d3g}");

    assert!(moe::moe_forward_u3_sliced_grouped_wmma(
        &dev,
        &du3_b2,
        &du3_b1,
        &du3_sc,
        &du3_b2,
        &du3_b1,
        &du3_sc,
        &dd3_b2,
        &dd3_b1,
        &dd3_sc,
        &g_x,
        &g_ti,
        &g_tw,
        &g_act,
        None,
        Some(&g_slot),
        Some((&g_tm, &g_tc)),
        &g_out,
        batch,
        h,
        d_ff,
        k_used,
        0.0,
        10.0,
        4,
    ));
    let got = dev.read_f32(&g_out).unwrap();
    let d3u = max_abs_diff(&got, &cpu_moe(&gw3, &uw3, &dw3, true, 10.0));
    assert!(d3u < 2e-2, "u3_sliced grouped wmma ungated diff={d3u}");

    let (dg2_b2, dg2_sc) = (dev.create_u32(&g2_b2), dev.create_u32(&g2_sc));
    let (du2_b2, du2_sc) = (dev.create_u32(&u2_b2), dev.create_u32(&u2_sc));
    let (dd2_b2, dd2_sc) = (dev.create_u32(&d2_b2), dev.create_u32(&d2_sc));
    assert!(moe::moe_forward_u2_i8_grouped_wmma(
        &dev,
        &dg2_b2,
        &dg2_sc,
        &du2_b2,
        &du2_sc,
        &dd2_b2,
        &dd2_sc,
        &g_x,
        &g_ti,
        &g_tw,
        &g_act,
        None,
        Some(&g_slot),
        Some((&g_tm, &g_tc)),
        &g_out,
        batch,
        h,
        d_ff,
        k_used,
        1.0,
        0.0,
        0,
    ));
    let got = dev.read_f32(&g_out).unwrap();
    let d2g = max_abs_diff(&got, &cpu_moe(&gw2, &uw2, &dw2, false, 0.0));
    assert!(d2g < 2e-2, "u2_i8 grouped wmma gated diff={d2g}");

    assert!(moe::moe_forward_u2_i8_grouped_wmma(
        &dev,
        &du2_b2,
        &du2_sc,
        &du2_b2,
        &du2_sc,
        &dd2_b2,
        &dd2_sc,
        &g_x,
        &g_ti,
        &g_tw,
        &g_act,
        None,
        Some(&g_slot),
        Some((&g_tm, &g_tc)),
        &g_out,
        batch,
        h,
        d_ff,
        k_used,
        0.0,
        10.0,
        4,
    ));
    let got = dev.read_f32(&g_out).unwrap();
    let d2u = max_abs_diff(&got, &cpu_moe(&gw2, &uw2, &dw2, true, 10.0));
    assert!(d2u < 2e-2, "u2_i8 grouped wmma ungated diff={d2u}");
}

#[test]
fn moe_down_rq_and_pair_two_blocksum_parity() {
    let dev = test_device();
    if !dev.supports_native_dp4a || !dev.supports_f16 || !dev.has_fixed_plane_dim(32) {
        return;
    }
    let h = 128usize;
    let n_exp = 4usize;
    let k_used = 4usize;
    let batch = 1usize;
    let e_idx = [1u32, 3, 0, 2];
    let e_w = [0.40f32, 0.25, 0.20, 0.15];
    let g_idx = dev.create_u32(&e_idx);
    let g_w = dev.create_f32(&e_w);

    for &d_ff in &[512usize, 1024usize, 1536usize] {
        let x: Vec<f32> = (0..h)
            .map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let g_x = dev.create_f32(&x);
        let g_xqs = dev.empty_u32((h / 4).next_multiple_of(4));
        let g_xsc = dev.empty_f32(h / 32);
        let g_xsm = dev.empty_u32(h / 32);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &g_x, &g_xqs, &g_xsc, &g_xsm, h);
        let mut x_rot = x.clone();
        crate::core::fwht_blocks32(&mut x_rot).unwrap();
        let g_x_rot = dev.create_f32(&x_rot);

        let g_aqs = dev.empty_u32((k_used * d_ff / 4).next_multiple_of(4));
        let g_asc = dev.empty_f32(k_used * d_ff / 32);
        let g_asm = dev.empty_u32(k_used * d_ff / 32);
        let g_out_q8 = dev.empty_f32(h);
        let g_out_f32 = dev.empty_f32(h);
        let g_act_f32 = dev.empty_f32(k_used * d_ff);
        let g_act_rot = dev.empty_f32(k_used * d_ff);

        // Build U3Sliced experts.
        let (mut gu3_b2, mut gu3_b1, mut gu3_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut uu3_b2, mut uu3_b1, mut uu3_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut du3_b2, mut du3_b1, mut du3_sc) = (Vec::new(), Vec::new(), Vec::new());
        // Build UProg24 experts.
        let (mut g24_hi, mut g24_lo, mut g24_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut u24_hi, mut u24_lo, mut u24_sc) = (Vec::new(), Vec::new(), Vec::new());
        let (mut d24_hi, mut d24_lo, mut d24_sc) = (Vec::new(), Vec::new(), Vec::new());

        for e in 0..n_exp {
            let gw: Vec<f32> = (0..d_ff * h)
                .map(|i| (((i + e * 13) * 19 % 61) as f32 - 30.0) * 0.015)
                .collect();
            let uw: Vec<f32> = (0..d_ff * h)
                .map(|i| (((i + e * 7) * 23 % 53) as f32 - 26.0) * 0.015)
                .collect();
            let dw: Vec<f32> = (0..h * d_ff)
                .map(|i| (((i + e * 11) * 17 % 47) as f32 - 23.0) * 0.015)
                .collect();
            let qg3 = crate::core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
            let qu3 = crate::core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
            let qd3 = crate::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
            gu3_b2.extend_from_slice(&qg3.plane_b2);
            gu3_b1.extend_from_slice(&qg3.plane_b1);
            gu3_sc.extend_from_slice(&qg3.scales);
            uu3_b2.extend_from_slice(&qu3.plane_b2);
            uu3_b1.extend_from_slice(&qu3.plane_b1);
            uu3_sc.extend_from_slice(&qu3.scales);
            du3_b2.extend_from_slice(&qd3.plane_b2);
            du3_b1.extend_from_slice(&qd3.plane_b1);
            du3_sc.extend_from_slice(&qd3.scales);

            let qg24 = crate::core::quantize_uprog24(&gw, d_ff, h).unwrap();
            let qu24 = crate::core::quantize_uprog24(&uw, d_ff, h).unwrap();
            let qd24 = crate::core::quantize_uprog24(&dw, h, d_ff).unwrap();
            g24_hi.extend_from_slice(&qg24.plane_hi);
            g24_lo.extend_from_slice(&qg24.plane_lo);
            g24_sc.extend_from_slice(&qg24.scales);
            u24_hi.extend_from_slice(&qu24.plane_hi);
            u24_lo.extend_from_slice(&qu24.plane_lo);
            u24_sc.extend_from_slice(&qu24.scales);
            d24_hi.extend_from_slice(&qd24.plane_hi);
            d24_lo.extend_from_slice(&qd24.plane_lo);
            d24_sc.extend_from_slice(&qd24.scales);
        }

        let (dg3_b2, dg3_b1, dg3_sc) = (
            dev.create_u32(&gu3_b2),
            dev.create_u32(&gu3_b1),
            dev.create_u32(&gu3_sc),
        );
        let (du3_gb2, du3_gb1, du3_gsc) = (
            dev.create_u32(&uu3_b2),
            dev.create_u32(&uu3_b1),
            dev.create_u32(&uu3_sc),
        );
        let (dd3_b2, dd3_b1, dd3_sc) = (
            dev.create_u32(&du3_b2),
            dev.create_u32(&du3_b1),
            dev.create_u32(&du3_sc),
        );
        let (dg24_hi, dg24_lo, dg24_sc) = (
            dev.create_u32(&g24_hi),
            dev.create_u32(&g24_lo),
            dev.create_u32(&g24_sc),
        );
        let (du24_hi, du24_lo, du24_sc) = (
            dev.create_u32(&u24_hi),
            dev.create_u32(&u24_lo),
            dev.create_u32(&u24_sc),
        );
        let (dd24_hi, dd24_lo, dd24_sc) = (
            dev.create_u32(&d24_hi),
            dev.create_u32(&d24_lo),
            dev.create_u32(&d24_sc),
        );

        for &act_type in &[0u32, 4u32] {
            let limit = if act_type == 4 { 7.0 } else { 0.0 };
            let alpha = 0.0f32;
            moe::moe_forward_u3_sliced_q8_1_blocksum(
                &dev, &dg3_b2, &dg3_b1, &dg3_sc, &du3_gb2, &du3_gb1, &du3_gsc, &dd3_b2, &dd3_b1,
                &dd3_sc, &g_xqs, &g_xsc, &g_xsm, &g_idx, &g_w, &g_aqs, &g_asc, &g_asm, None, None,
                &g_out_q8, batch, h, d_ff, k_used, alpha, limit, act_type,
            );
            moe::moe_stage1_u3_sliced_act(
                &dev,
                &dg3_b2,
                &dg3_b1,
                &dg3_sc,
                &du3_gb2,
                &du3_gb1,
                &du3_gsc,
                &g_x_rot,
                &g_idx,
                &g_act_f32,
                Some(&g_act_rot),
                batch,
                h,
                d_ff,
                k_used,
                alpha,
                limit,
                act_type,
            );
            moe::moe_stage2_u3_sliced(
                &dev, &dd3_b2, &dd3_b1, &dd3_sc, &g_act_rot, &g_idx, &g_w, None, &g_out_f32, batch,
                h, d_ff, k_used,
            );
            let diff3 = max_abs_diff(
                &dev.read_f32(&g_out_q8).unwrap(),
                &dev.read_f32(&g_out_f32).unwrap(),
            );
            assert!(
                diff3 < 2e-2,
                "u3_sliced rq blocksum parity d_ff={d_ff} act={act_type}: diff={diff3}"
            );

            moe::moe_forward_uprog24_q8_1_blocksum(
                &dev, &dg24_hi, &dg24_lo, &dg24_sc, &du24_hi, &du24_lo, &du24_sc, &dd24_hi,
                &dd24_lo, &dd24_sc, &g_xqs, &g_xsc, &g_xsm, &g_idx, &g_w, &g_aqs, &g_asc, &g_asm,
                None, None, &g_out_q8, batch, h, d_ff, k_used, alpha, limit, act_type,
            );
            moe::moe_stage1_uprog24_act(
                &dev,
                &dg24_hi,
                &dg24_lo,
                &dg24_sc,
                &du24_hi,
                &du24_lo,
                &du24_sc,
                &g_x_rot,
                &g_idx,
                None,
                &g_act_f32,
                Some(&g_act_rot),
                batch,
                h,
                d_ff,
                k_used,
                alpha,
                limit,
                act_type,
                false,
            );
            moe::moe_stage2_uprog24(
                &dev, &dd24_hi, &dd24_lo, &dd24_sc, &g_act_rot, &g_idx, &g_w, None, &g_out_f32,
                batch, h, d_ff, k_used,
            );
            let diff24 = max_abs_diff(
                &dev.read_f32(&g_out_q8).unwrap(),
                &dev.read_f32(&g_out_f32).unwrap(),
            );
            assert!(
                diff24 < 2e-2,
                "uprog24 blocksum parity d_ff={d_ff} act={act_type}: diff={diff24}"
            );
        }
    }
}

#[test]
fn moe_stage2_splitk_parity() {
    let dev = test_device();
    let (h, d_ff, n_exp, k_used) = (128usize, 64usize, 8usize, 8usize);
    let e_idx = [0u32, 3, 5, 7, 1, 2, 4, 6];
    let e_w = [0.20f32, 0.15, 0.12, 0.13, 0.10, 0.10, 0.09, 0.11];
    let act: Vec<f32> = (0..k_used * d_ff)
        .map(|i| (((i * 31 + 7) % 53) as f32 - 26.0) * 0.02)
        .collect();
    let sh_out: Vec<f32> = (0..h)
        .map(|i| (((i * 17 + 3) % 37) as f32 - 18.0) * 0.03)
        .collect();
    let sh_gate_val = 0.7f32;
    let sh_sig = 1.0f32 / (1.0f32 + (-sh_gate_val).exp());

    let (mut du3_b2, mut du3_b1, mut du3_sc) = (Vec::new(), Vec::new(), Vec::new());
    let (mut du2_b2, mut du2_sc) = (Vec::new(), Vec::new());
    for e in 0..n_exp {
        let dw: Vec<f32> = (0..h * d_ff)
            .map(|i| (((i + e * 11) * 17 % 47) as f32 - 23.0) * 0.02)
            .collect();
        let q3 = crate::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
        du3_b2.extend_from_slice(&q3.plane_b2);
        du3_b1.extend_from_slice(&q3.plane_b1);
        du3_sc.extend_from_slice(&q3.scales);
        let q2 = crate::core::quantize_u2_i8(&dw, h, d_ff).unwrap();
        du2_b2.extend_from_slice(&q2.plane_b2);
        du2_sc.extend_from_slice(&q2.scales);
    }

    let (g_u3_b2, g_u3_b1, g_u3_sc) = (
        dev.create_u32(&du3_b2),
        dev.create_u32(&du3_b1),
        dev.create_u32(&du3_sc),
    );
    let (g_u2_b2, g_u2_sc) = (dev.create_u32(&du2_b2), dev.create_u32(&du2_sc));
    let g_act = dev.create_f32(&act);
    let g_idx = dev.create_u32(&e_idx);
    let g_w = dev.create_f32(&e_w);
    let g_sh = dev.create_f32(&sh_out);
    let g_sg = dev.create_f32(&[sh_gate_val]);
    let g_partial = dev.empty_f32(4 * h);
    let g_ref = dev.empty_f32(h);
    let g_out = dev.empty_f32(h);

    moe::moe_stage2_u3_sliced(
        &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_act, &g_idx, &g_w, None, &g_ref, 1, h, d_ff, k_used,
    );
    let ref_u3 = dev.read_f32(&g_ref).unwrap();
    for &kc in &[2usize, 4usize] {
        moe::moe_stage2_u3_sliced_splitk(
            &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_act, &g_idx, &g_w, None, None, &g_partial,
            &g_out, 1, h, d_ff, k_used, kc,
        );
        let d = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_u3);
        assert!(d < 1e-4, "u3 splitk kc={kc} diff={d}");

        moe::moe_stage2_u3_sliced_splitk(
            &dev,
            &g_u3_b2,
            &g_u3_b1,
            &g_u3_sc,
            &g_act,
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
            kc,
        );
        let exp_sh: Vec<f32> = ref_u3
            .iter()
            .zip(&sh_out)
            .map(|(a, s)| a + s * sh_sig)
            .collect();
        let d_sh = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &exp_sh);
        assert!(d_sh < 1e-4, "u3 splitk+shared kc={kc} diff={d_sh}");
    }

    moe::moe_stage2_u2_i8(
        &dev, &g_u2_b2, &g_u2_sc, &g_act, &g_idx, &g_w, None, &g_ref, 1, h, d_ff, k_used,
    );
    let ref_u2 = dev.read_f32(&g_ref).unwrap();
    for &kc in &[2usize, 4usize] {
        moe::moe_stage2_u2_i8_splitk(
            &dev, &g_u2_b2, &g_u2_sc, &g_act, &g_idx, &g_w, None, None, &g_partial, &g_out, 1, h,
            d_ff, k_used, kc,
        );
        let d = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_u2);
        assert!(d < 1e-4, "u2 splitk kc={kc} diff={d}");
    }
}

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
            let q3 = crate::core::quantize_u3_sliced(&uw, d_ff, in_dim).unwrap();
            u3_b2.extend_from_slice(&q3.plane_b2);
            u3_b1.extend_from_slice(&q3.plane_b1);
            u3_sc.extend_from_slice(&q3.scales);
            let q24 = crate::core::quantize_uprog24(&dw, in_dim, d_ff).unwrap();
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
            let qg = crate::core::quantize_uprog24(&gw, d_ff, h).unwrap();
            let qu = crate::core::quantize_uprog24(&uw, d_ff, h).unwrap();
            let qd = crate::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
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
        let qg3 = crate::core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
        let qu3 = crate::core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
        let qd3 = crate::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
        g3_b2.extend_from_slice(&qg3.plane_b2);
        g3_b1.extend_from_slice(&qg3.plane_b1);
        g3_sc.extend_from_slice(&qg3.scales);
        u3_b2.extend_from_slice(&qu3.plane_b2);
        u3_b1.extend_from_slice(&qu3.plane_b1);
        u3_sc.extend_from_slice(&qu3.scales);
        d3_b2.extend_from_slice(&qd3.plane_b2);
        d3_b1.extend_from_slice(&qd3.plane_b1);
        d3_sc.extend_from_slice(&qd3.scales);

        let qg2 = crate::core::quantize_u2_i8(&gw, d_ff, h).unwrap();
        let qu2 = crate::core::quantize_u2_i8(&uw, d_ff, h).unwrap();
        let qd2 = crate::core::quantize_u2_i8(&dw, h, d_ff).unwrap();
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
    crate::core::fwht_blocks32(&mut x_rot).unwrap();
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
            let gq = crate::core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
            let uq = crate::core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
            let dq = crate::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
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

#[test]
fn ggml_raw_q8_1_dp4a_parity() {
    let dev = test_device();
    if !dev.supports_native_dp4a {
        return;
    }
    let (batch, n_exp, h, d_ff, k_used) = (1usize, 3usize, 256usize, 64usize, 2usize);
    let x: Vec<f32> = (0..batch * h)
        .map(|i| (((i * 37 + 11) % 53) as f32 - 26.0) * 0.04)
        .collect();
    let e_idx = [2u32, 0u32];
    let e_w = [0.6f32, 0.4f32];

    let g_x = dev.create_f32(&x);
    let g_xqs = dev.empty_u32((batch * h / 4).max(4));
    let g_xsc = dev.empty_f32((batch * h / 32).max(1));
    let g_xsm = dev.empty_u32((batch * h / 32).max(1));
    let g_idx = dev.create_u32(&e_idx);
    let g_w = dev.create_f32(&e_w);
    let g_act_ref = dev.empty_f32(batch * k_used * d_ff);
    let g_act_dp4a = dev.empty_f32(batch * k_used * d_ff);
    let g_aqs = dev.empty_u32((batch * k_used * d_ff / 4).max(4));
    let g_asc = dev.empty_f32((batch * k_used * d_ff / 32).max(1));
    let g_asm = dev.empty_u32((batch * k_used * d_ff / 32).max(1));
    let g_slot = dev.empty_f32(batch * k_used * h);
    let g_out_ref = dev.empty_f32(batch * h);
    let g_out_dp4a = dev.empty_f32(batch * h);

    moe::quantize_f32_to_q8_1_sums(&dev, &g_x, &g_xqs, &g_xsc, &g_xsm, batch * h);

    let encode_row = |dt: crate::core::DType, row: &[f32]| -> Vec<u8> {
        match dt {
            crate::core::DType::Q4_K => crate::core::quantize_q4_k_row(row).unwrap(),
            crate::core::DType::Q6_K => crate::core::quantize_q6_k_row(row).unwrap(),
            crate::core::DType::Q5_0 => crate::core::quantize_q5_0_row(row).unwrap(),
            crate::core::DType::Q8_0 => crate::core::quantize_q8_0_row(row).unwrap(),
            crate::core::DType::Q5_1 => {
                // Q5_1: 24 bytes per 32 elems: f16 d, f16 m, u32 qh, 16B qs (lo=0..15, hi=16..31)
                let mut b = Vec::with_capacity((row.len() / 32) * 24);
                for blk in row.as_chunks::<32>().0 {
                    let min_v = blk.iter().copied().fold(f32::INFINITY, f32::min);
                    let max_v = blk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let d = (max_v - min_v) / 31.0f32;
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    b.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    b.extend_from_slice(&half::f16::from_f32(min_v).to_le_bytes());
                    let mut qh = 0u32;
                    let mut qs = [0u8; 16];
                    for l in 0..16 {
                        let q0 = ((blk[l] - min_v) * inv).round().clamp(0.0, 31.0) as u32;
                        let q1 = ((blk[l + 16] - min_v) * inv).round().clamp(0.0, 31.0) as u32;
                        qh |= ((q0 >> 4) & 1) << l;
                        qh |= ((q1 >> 4) & 1) << (l + 16);
                        qs[l] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)) as u8;
                    }
                    b.extend_from_slice(&qh.to_le_bytes());
                    b.extend_from_slice(&qs);
                }
                b
            }
            crate::core::DType::MXFP4 => {
                // MXFP4: 17 bytes per 32 elems: u8 e8m0, 16B packed E2M1 (lo=0..15, hi=16..31)
                const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                let enc = |v: f32, inv: f32| -> u8 {
                    let s = if v < 0.0 { 8u8 } else { 0u8 };
                    let a = v.abs() * inv;
                    let mut best = 0u8;
                    let mut bd = f32::INFINITY;
                    for (i, &lv) in LUT.iter().enumerate() {
                        let diff = (a - lv).abs();
                        if diff < bd {
                            bd = diff;
                            best = i as u8;
                        }
                    }
                    s | best
                };
                let mut b = Vec::with_capacity((row.len() / 32) * 17);
                for blk in row.as_chunks::<32>().0 {
                    let amax = blk.iter().copied().fold(0.0f32, |m, v| m.max(v.abs()));
                    let exp = if amax > 0.0 {
                        ((amax.log2().floor() as i32) - 2 + 127).clamp(1, 254) as u8
                    } else {
                        127u8
                    };
                    let scale = f32::from_bits((exp as u32) << 23);
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    b.push(exp);
                    for l in 0..16 {
                        let lo = enc(blk[l], inv);
                        let hi = enc(blk[l + 16], inv);
                        b.push(lo | (hi << 4));
                    }
                }
                b
            }
            _ => unreachable!(),
        }
    };
    let pack_gu = |dt: crate::core::DType, seed: usize| -> Vec<u8> {
        let mut out = Vec::new();
        for e in 0..n_exp {
            let w: Vec<f32> = (0..d_ff * h)
                .map(|i| (((i * 17 + e * 29 + seed) % 67) as f32 - 33.0) * 0.025)
                .collect();
            for r in 0..d_ff {
                out.extend_from_slice(&encode_row(dt, &w[r * h..(r + 1) * h]));
            }
        }
        out
    };
    let pack_dn = |dt: crate::core::DType| -> Vec<u8> {
        let mut out = Vec::new();
        for e in 0..n_exp {
            let w: Vec<f32> = (0..h * d_ff)
                .map(|i| (((i * 23 + e * 13 + 7) % 59) as f32 - 29.0) * 0.025)
                .collect();
            for r in 0..h {
                out.extend_from_slice(&encode_row(dt, &w[r * d_ff..(r + 1) * d_ff]));
            }
        }
        out
    };

    for &(dt, dn_dt, act_mode, limit) in &[
        (
            crate::core::DType::Q4_K,
            crate::core::DType::Q8_0,
            0u32,
            0.0f32,
        ),
        (
            crate::core::DType::Q6_K,
            crate::core::DType::Q5_0,
            0u32,
            0.0f32,
        ),
        (
            crate::core::DType::Q5_0,
            crate::core::DType::Q5_1,
            0u32,
            0.0f32,
        ),
        (
            crate::core::DType::MXFP4,
            crate::core::DType::Q8_0,
            1u32,
            10.0f32,
        ),
    ] {
        // Skip formats whose block size exceeds d_ff=64 for Stage 2
        if !d_ff.is_multiple_of(dn_dt.block_size()) {
            continue;
        }
        let g_buf = dev.create_u32_from_bytes(&pack_gu(dt, 3));
        let u_buf = dev.create_u32_from_bytes(&pack_gu(dt, 19));
        let d_buf = dev.create_u32_from_bytes(&pack_dn(dn_dt));
        if act_mode == 1 {
            moe::moe_stage1_ggml_raw_ungated_relu_sqr(
                &dev, &u_buf, dt, &g_x, &g_idx, &g_act_ref, batch, h, d_ff, k_used, limit,
            );
        } else {
            moe::moe_stage1_ggml_raw(
                &dev, &g_buf, dt, &u_buf, dt, &g_x, &g_idx, &g_act_ref, batch, h, d_ff, k_used,
            );
        }
        moe::moe_stage1_ggml_raw_dp4a(
            &dev,
            &g_buf,
            dt,
            &u_buf,
            dt,
            &g_xqs,
            &g_xsc,
            &g_xsm,
            &g_idx,
            &g_act_dp4a,
            batch,
            h,
            d_ff,
            k_used,
            limit,
            act_mode,
        );
        let a_ref = dev.read_f32(&g_act_ref).unwrap();
        let a_got = dev.read_f32(&g_act_dp4a).unwrap();
        let dot: f64 = a_ref
            .iter()
            .zip(a_got.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let na: f64 = a_ref
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = a_got
            .iter()
            .map(|&b| (b as f64) * (b as f64))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (na * nb).max(1e-12);
        assert!(
            cos > 0.999,
            "ggml_raw_dp4a s1 {dt:?} mode={act_mode} cos={cos}"
        );

        moe::moe_stage2_ggml_raw(
            &dev, &d_buf, dn_dt, &g_act_ref, &g_idx, &g_w, &g_out_ref, batch, h, d_ff, k_used,
        );
        moe::quantize_f32_to_q8_1_sums(
            &dev,
            &g_act_dp4a,
            &g_aqs,
            &g_asc,
            &g_asm,
            batch * k_used * d_ff,
        );
        moe::moe_stage2_ggml_raw_dp4a(
            &dev,
            &d_buf,
            dn_dt,
            &g_aqs,
            &g_asc,
            &g_asm,
            &g_idx,
            &g_w,
            &g_slot,
            &g_out_dp4a,
            batch,
            h,
            d_ff,
            k_used,
        );
        let o_ref = dev.read_f32(&g_out_ref).unwrap();
        let o_got = dev.read_f32(&g_out_dp4a).unwrap();
        let odot: f64 = o_ref
            .iter()
            .zip(o_got.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let ona: f64 = o_ref
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let onb: f64 = o_got
            .iter()
            .map(|&b| (b as f64) * (b as f64))
            .sum::<f64>()
            .sqrt();
        let ocos = odot / (ona * onb).max(1e-12);
        assert!(
            ocos > 0.999,
            "ggml_raw_dp4a s2 {dn_dt:?} mode={act_mode} cos={ocos}"
        );
    }
}

#[test]
fn ggml_raw_grouped_wmma_parity() {
    let dev = test_device();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        eprintln!(
            "skipping ggml_raw_grouped_wmma_parity: cmma_f16={} plane={}..{}",
            dev.supports_cmma_f16_f32, dev.plane_size_min, dev.profile.plane_dim
        );
        return;
    }
    let (batch, n_exp, h, d_ff, k_used) = (16usize, 4usize, 256usize, 128usize, 2usize);
    let x: Vec<f32> = (0..batch * h)
        .map(|i| (((i * 31 + 11) % 53) as f32 - 26.0) * 0.025)
        .collect();
    let e_idx: Vec<u32> = (0..batch * k_used).map(|i| (i % n_exp) as u32).collect();
    let e_w: Vec<f32> = (0..batch * k_used)
        .map(|i| if i % 2 == 0 { 0.6 } else { 0.4 })
        .collect();
    let g_x = dev.create_f32(&x);
    let g_idx = dev.create_u32(&e_idx);
    let g_w = dev.create_f32(&e_w);
    let g_act_ref = dev.empty_f32(batch * k_used * d_ff);
    let g_out_ref = dev.empty_f32(batch * h);
    let g_out_wmma = dev.empty_f32(batch * h);
    let g_slot = dev.empty_f32(batch * k_used * h);

    let pack_q8 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::new();
        for e in 0..n_exp {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 19 + e * 17 + seed) % 61) as f32 - 30.0) * 0.02)
                .collect();
            for r in 0..rows {
                let q = crate::core::quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap();
                out.extend_from_slice(&q);
            }
        }
        out
    };
    let g_buf = dev.create_u32_from_bytes(&pack_q8(d_ff, h, 3));
    let u_buf = dev.create_u32_from_bytes(&pack_q8(d_ff, h, 17));
    let d_buf = dev.create_u32_from_bytes(&pack_q8(h, d_ff, 29));
    let dt = crate::core::DType::Q8_0;
    moe::moe_stage1_ggml_raw(
        &dev, &g_buf, dt, &u_buf, dt, &g_x, &g_idx, &g_act_ref, batch, h, d_ff, k_used,
    );
    moe::moe_stage2_ggml_raw(
        &dev, &d_buf, dt, &g_act_ref, &g_idx, &g_w, &g_out_ref, batch, h, d_ff, k_used,
    );
    let ok = moe::moe_forward_ggml_raw_grouped_wmma(
        &dev,
        &g_buf,
        dt,
        &u_buf,
        dt,
        &d_buf,
        dt,
        &g_x,
        &g_idx,
        &g_w,
        &g_act_ref,
        Some(&g_slot),
        None,
        &g_out_wmma,
        batch,
        n_exp,
        h,
        d_ff,
        k_used,
        0.0,
        0.0,
        0,
    );
    assert!(ok, "expected grouped WMMA path to run");
    let o_ref = dev.read_f32(&g_out_ref).unwrap();
    let o_got = dev.read_f32(&g_out_wmma).unwrap();
    let dot: f64 = o_ref
        .iter()
        .zip(o_got.iter())
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let na: f64 = o_ref
        .iter()
        .map(|&a| (a as f64) * (a as f64))
        .sum::<f64>()
        .sqrt();
    let nb: f64 = o_got
        .iter()
        .map(|&b| (b as f64) * (b as f64))
        .sum::<f64>()
        .sqrt();
    let cos = dot / (na * nb).max(1e-12);
    assert!(cos > 0.999, "ggml_raw_grouped_wmma Q8_0 cos={cos}");
}
