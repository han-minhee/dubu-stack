use super::super::common::*;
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
    dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();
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

        let qg3 = dubu_core::core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
        let qu3 = dubu_core::core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
        let qd3 = dubu_core::core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
        g_u3_b2.extend_from_slice(&qg3.plane_b2);
        g_u3_b1.extend_from_slice(&qg3.plane_b1);
        g_u3_sc.extend_from_slice(&qg3.scales);
        u_u3_b2.extend_from_slice(&qu3.plane_b2);
        u_u3_b1.extend_from_slice(&qu3.plane_b1);
        u_u3_sc.extend_from_slice(&qu3.scales);
        d_u3_b2.extend_from_slice(&qd3.plane_b2);
        d_u3_b1.extend_from_slice(&qd3.plane_b1);
        d_u3_sc.extend_from_slice(&qd3.scales);

        let qg2 = dubu_core::core::quantize_u2_i8(&gw, d_ff, h).unwrap();
        let qu2 = dubu_core::core::quantize_u2_i8(&uw, d_ff, h).unwrap();
        let qd2 = dubu_core::core::quantize_u2_i8(&dw, h, d_ff).unwrap();
        g_u2_b2.extend_from_slice(&qg2.plane_b2);
        g_u2_sc.extend_from_slice(&qg2.scales);
        u_u2_b2.extend_from_slice(&qu2.plane_b2);
        u_u2_sc.extend_from_slice(&qu2.scales);
        d_u2_b2.extend_from_slice(&qd2.plane_b2);
        d_u2_sc.extend_from_slice(&qd2.scales);

        for r in 0..d_ff {
            dubu_core::core::dequantize_u3_sliced_row(
                &qg3,
                r,
                &mut gw_deq_u3[e][r * h..(r + 1) * h],
                false,
            )
            .unwrap();
            dubu_core::core::dequantize_u3_sliced_row(
                &qu3,
                r,
                &mut uw_deq_u3[e][r * h..(r + 1) * h],
                false,
            )
            .unwrap();
            dubu_core::core::dequantize_u2_i8_row(&qg2, r, &mut gw_deq_u2[e][r * h..(r + 1) * h])
                .unwrap();
            dubu_core::core::dequantize_u2_i8_row(&qu2, r, &mut uw_deq_u2[e][r * h..(r + 1) * h])
                .unwrap();
        }
        for r in 0..h {
            dubu_core::core::dequantize_u3_sliced_row(
                &qd3,
                r,
                &mut dw_deq_u3[e][r * d_ff..(r + 1) * d_ff],
                false,
            )
            .unwrap();
            dubu_core::core::dequantize_u2_i8_row(
                &qd2,
                r,
                &mut dw_deq_u2[e][r * d_ff..(r + 1) * d_ff],
            )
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
    let q_up = dubu_core::core::quantize_uprog24(&w_up, up_rows, hc_lr).unwrap();
    let mut w_up_deq = vec![0.0f32; up_rows * hc_lr];
    for r in 0..up_rows {
        dubu_core::core::dequantize_uprog24_row(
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
    let q_probe = dubu_core::core::quantize_uprog24(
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
        dubu_core::core::dequantize_uprog24_row(
            &q_probe,
            r,
            &mut w_probe_deq[r * h..(r + 1) * h],
            false,
        )
        .unwrap();
    }
    let cpu_probe = dubu_core::core::cpu_matvec_f32(&w_probe_deq, &gpu_cur, h, h, 1);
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
        let qmg = dubu_core::core::quantize_uprog24(&mg, d_ff, m_h).unwrap();
        let qmu = dubu_core::core::quantize_uprog24(&mu, d_ff, m_h).unwrap();
        let qmd = dubu_core::core::quantize_uprog24(&md, m_h, d_ff).unwrap();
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
            dubu_core::core::dequantize_uprog24_row(
                &qmg,
                r,
                &mut g_deq[r * m_h..(r + 1) * m_h],
                false,
            )
            .unwrap();
            dubu_core::core::dequantize_uprog24_row(
                &qmu,
                r,
                &mut u_deq[r * m_h..(r + 1) * m_h],
                false,
            )
            .unwrap();
        }
        for r in 0..m_h {
            dubu_core::core::dequantize_uprog24_row(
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
