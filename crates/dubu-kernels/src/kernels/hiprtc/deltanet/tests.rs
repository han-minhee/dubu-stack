use super::*;
use crate::kernels::backend::BackendPreference;
use crate::kernels::{deltanet as dn_ref, hyperconn as hc_ref};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn dequant_q8_1(qs: &[u32], scales: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(scales.len() * 32);
    for (b, &d) in scales.iter().enumerate() {
        for w in 0..8 {
            let word = qs[b * 8 + w];
            for k in 0..4 {
                let q = ((word >> (k * 8)) & 0xFF) as i8;
                out.push((q as f32) * d);
            }
        }
    }
    out
}

#[test]
fn hiprtc_deltanet_and_hc_b1_kernels_match_cubecl() {
    let Ok(dev) = Device::init(BackendPreference::Hip) else {
        return;
    };
    if !can_use_hiprtc_in_graph(&dev) {
        return;
    }

    // 1. deltanet_conv1d_split_l2norm_b1_w32 vs CubeCL
    let (nkh, nvh, dk, dv, ksize) = (4usize, 8usize, 128usize, 128usize, 4usize);
    let conv_ch = 2 * nkh * dk + nvh * dv;
    let x_stride = conv_ch + nvh * dv + 2 * nvh;
    let eps = 1e-6f32;
    let x_host = det_vec(x_stride, 0x101, 0.8);
    let cs_init = det_vec((ksize - 1) * conv_ch, 0x102, 0.5);
    let cw_host = det_vec(conv_ch * ksize, 0x103, 0.5);

    let x_g = dev.create_f32(&x_host);
    let cw_g = dev.create_f32(&cw_host);
    let cs_ref = dev.create_f32(&cs_init);
    let cs_hip = dev.create_f32(&cs_init);
    let (q_ref, k_ref, v_ref) = (
        dev.empty_f32(nkh * dk),
        dev.empty_f32(nkh * dk),
        dev.empty_f32(nvh * dv),
    );
    let (q_hip, k_hip, v_hip) = (
        dev.empty_f32(nkh * dk),
        dev.empty_f32(nkh * dk),
        dev.empty_f32(nvh * dv),
    );
    dn_ref::deltanet_conv1d_split_l2norm(
        &dev, &x_g, &cs_ref, &cw_g, &q_ref, &k_ref, &v_ref, 1, x_stride, nkh, nvh, dk, dv, ksize,
        eps,
    );
    assert!(try_deltanet_conv1d_split_l2norm_b1_w32(
        &dev, &x_g, &cs_hip, &cw_g, &q_hip, &k_hip, &v_hip, conv_ch, nkh, nvh, dk, dv, ksize, eps,
    ));
    for (name, a, b) in [
        ("conv_state", &cs_ref, &cs_hip),
        ("q", &q_ref, &q_hip),
        ("k", &k_ref, &k_hip),
        ("v", &v_ref, &v_hip),
    ] {
        let va = dev.read_f32(a).unwrap();
        let vb = dev.read_f32(b).unwrap();
        let md = va
            .iter()
            .zip(&vb)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(md < 1e-5, "conv1d_split_l2norm {name} max diff {md}");
    }

    // 2. deltanet_step_128_norm_q8_1_b1_w32 (both FWHT+sums and plain Q8_1) vs CubeCL
    let st_init = det_vec(nvh * dk * dv, 0x201, 0.2);
    let dt_g = dev.create_f32(&det_vec(nvh, 0x202, 0.3));
    let sa_g = dev.create_f32(
        &det_vec(nvh, 0x203, 0.2)
            .into_iter()
            .map(|v| -v.abs() - 0.1)
            .collect::<Vec<_>>(),
    );
    let nw_g = dev.create_f32(
        &det_vec(dv, 0x204, 0.2)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
    );
    let q_scale = 1.0 / (dk as f32).sqrt();
    let ba_off = conv_ch + nvh * dv;
    let z_off = conv_ch;
    let n_blks = (nvh * dv) / 32;

    for apply_fwht in [false, true] {
        let st_ref = dev.create_f32(&st_init);
        let st_hip = dev.create_f32(&st_init);
        let (qs_ref, sc_ref, sm_ref) = (
            dev.empty_u32(n_blks * 8),
            dev.empty_f32(n_blks),
            dev.empty_u32(n_blks),
        );
        let (qs_hip, sc_hip, sm_hip) = (
            dev.empty_u32(n_blks * 8),
            dev.empty_f32(n_blks),
            dev.empty_u32(n_blks),
        );
        if apply_fwht {
            dn_ref::gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_blocksum_strided_b1(
                &dev, &q_ref, &k_ref, &v_ref, &x_g, &dt_g, &sa_g, &st_ref, &nw_g, &x_g, &qs_ref,
                &sc_ref, &sm_ref, nkh, nvh, dk, dv, q_scale, ba_off, z_off, eps,
            );
            assert!(try_deltanet_step_128_norm_q8_1_b1_w32(
                &dev,
                &q_hip,
                &k_hip,
                &v_hip,
                &x_g,
                &dt_g,
                &sa_g,
                &st_hip,
                &nw_g,
                &x_g,
                None,
                &qs_hip,
                &sc_hip,
                Some(&sm_hip),
                nkh,
                nvh,
                dv,
                q_scale,
                ba_off,
                z_off,
                eps,
                true,
                true,
            ));
        } else {
            dn_ref::gated_delta_rule_step_fused_gates_gated_rms_q8_1_strided_b1(
                &dev, &q_ref, &k_ref, &v_ref, &x_g, &dt_g, &sa_g, &st_ref, &nw_g, &x_g, &qs_ref,
                &sc_ref, nkh, nvh, dk, dv, q_scale, ba_off, z_off, eps,
            );
            assert!(try_deltanet_step_128_norm_q8_1_b1_w32(
                &dev, &q_hip, &k_hip, &v_hip, &x_g, &dt_g, &sa_g, &st_hip, &nw_g, &x_g, None,
                &qs_hip, &sc_hip, None, nkh, nvh, dv, q_scale, ba_off, z_off, eps, false, true,
            ));
        }
        let st_md = dev
            .read_f32(&st_ref)
            .unwrap()
            .iter()
            .zip(dev.read_f32(&st_hip).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            st_md < 1e-5,
            "deltanet_step fwht={apply_fwht} state diff {st_md}"
        );
        let dq_ref = dequant_q8_1(
            &dev.read_u32(&qs_ref).unwrap(),
            &dev.read_f32(&sc_ref).unwrap(),
        );
        let dq_hip = dequant_q8_1(
            &dev.read_u32(&qs_hip).unwrap(),
            &dev.read_f32(&sc_hip).unwrap(),
        );
        let dq_md = dq_ref
            .iter()
            .zip(&dq_hip)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            dq_md < 5e-3,
            "deltanet_step fwht={apply_fwht} q8_1 diff {dq_md}"
        );
    }

    // 3. HC inject + grouped RMSNorm + FWHT Q8_1 blocksum vs CubeCL
    let (hc, h, hc_lr) = (4usize, 2048usize, 256usize);
    let st_hc = det_vec(hc * h, 0x301, 0.7);
    let bo_g = dev.create_f32(&det_vec(h, 0x302, 0.5));
    let inj_g = dev.create_f32(&det_vec(hc, 0x303, 0.4));
    let w_hc = dev.create_f32(
        &det_vec(hc * h, 0x304, 0.2)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
    );
    let (s_ref, s_hip) = (dev.create_f32(&st_hc), dev.create_f32(&st_hc));
    let (xn_ref, xn_hip) = (dev.empty_f32(hc * h), dev.empty_f32(hc * h));
    let hc_blks = (hc * h) / 32;
    let (qs_r, sc_r, sm_r) = (
        dev.empty_u32(hc_blks * 8),
        dev.empty_f32(hc_blks),
        dev.empty_u32(hc_blks),
    );
    let (qs_h, sc_h, sm_h) = (
        dev.empty_u32(hc_blks * 8),
        dev.empty_f32(hc_blks),
        dev.empty_u32(hc_blks),
    );
    hc_ref::qwen4_hc_inject_and_grouped_rms_norm_fwht_q8_1_blocksum(
        &dev,
        &s_ref,
        &bo_g,
        &inj_g,
        &w_hc,
        Some(&xn_ref),
        &qs_r,
        &sc_r,
        &sm_r,
        1,
        hc,
        h,
        eps,
    );
    assert!(try_qwen4_hc_inject_grouped_rms_norm_b1_w32(
        &dev,
        &s_hip,
        Some(&bo_g),
        Some(&inj_g),
        &w_hc,
        Some(&xn_hip),
        Some(&qs_h),
        Some(&sc_h),
        Some(&sm_h),
        hc,
        h,
        eps,
        true,
    ));
    let xn_md = dev
        .read_f32(&xn_ref)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&xn_hip).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(xn_md < 1e-5, "hc_inject_norm xn diff {xn_md}");
    let dq_r = dequant_q8_1(&dev.read_u32(&qs_r).unwrap(), &dev.read_f32(&sc_r).unwrap());
    let dq_h = dequant_q8_1(&dev.read_u32(&qs_h).unwrap(), &dev.read_f32(&sc_h).unwrap());
    let dq_md = dq_r
        .iter()
        .zip(&dq_h)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(dq_md < 5e-3, "hc_inject_norm q8_1 diff {dq_md}");

    // 4. HC silu_scale_fwht_q8_1_blocksum vs CubeCL
    let lo_in = dev.create_f32(&det_vec(hc_lr + hc, 0x401, 0.8));
    let (io_r, io_h) = (dev.empty_f32(hc), dev.empty_f32(hc));
    let lr_blks = hc_lr / 32;
    let (lqs_r, lsc_r, lsm_r) = (
        dev.empty_u32(lr_blks * 8),
        dev.empty_f32(lr_blks),
        dev.empty_u32(lr_blks),
    );
    let (lqs_h, lsc_h, lsm_h) = (
        dev.empty_u32(lr_blks * 8),
        dev.empty_f32(lr_blks),
        dev.empty_u32(lr_blks),
    );
    hc_ref::qwen4_hc_silu_scale_fwht_q8_1_blocksum(
        &dev, &lo_in, &io_r, &lqs_r, &lsc_r, &lsm_r, 1, hc_lr, hc, hc,
    );
    assert!(try_qwen4_hc_silu_scale_q8_1_b1_w32(
        &dev,
        &lo_in,
        None,
        &io_h,
        Some(&lqs_h),
        Some(&lsc_h),
        Some(&lsm_h),
        hc_lr,
        hc,
        hc,
        true,
    ));
    let io_md = dev
        .read_f32(&io_r)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&io_h).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(io_md < 1e-6, "hc_silu_scale inj diff {io_md}");
    let ldq_r = dequant_q8_1(
        &dev.read_u32(&lqs_r).unwrap(),
        &dev.read_f32(&lsc_r).unwrap(),
    );
    let ldq_h = dequant_q8_1(
        &dev.read_u32(&lqs_h).unwrap(),
        &dev.read_f32(&lsc_h).unwrap(),
    );
    let ldq_md = ldq_r
        .iter()
        .zip(&ldq_h)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(ldq_md < 5e-3, "hc_silu_scale q8_1 diff {ldq_md}");

    // 5. PLE gated_norm_conv_in + ssm_conv1d + add2_grouped_rms_norm vs CubeCL
    let pk_g = dev.create_f32(&det_vec(hc * h, 0x501, 0.6));
    let pv_g = dev.create_f32(&det_vec(h, 0x502, 0.6));
    let nk_g = dev.create_f32(
        &det_vec(hc * h, 0x503, 0.2)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
    );
    let nq_g = dev.create_f32(
        &det_vec(hc * h, 0x504, 0.2)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
    );
    let nc_g = dev.create_f32(
        &det_vec(hc * h, 0x505, 0.2)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
    );
    let (hg_r, pc_r) = (dev.empty_f32(hc * h), dev.empty_f32(hc * h));
    let (hg_h, pc_h) = (dev.empty_f32(hc * h), dev.empty_f32(hc * h));
    hc_ref::qwen4_ple_gated_norm_conv_in(
        &dev, &pk_g, &s_ref, &pv_g, &nk_g, &nq_g, &nc_g, &hg_r, &pc_r, 1, hc, h, eps,
    );
    assert!(try_qwen4_ple_gated_norm_conv_in_b1_w32(
        &dev, &pk_g, &s_ref, &pv_g, &nk_g, &nq_g, &nc_g, &hg_h, &pc_h, hc, h, eps,
    ));
    let pc_md = dev
        .read_f32(&pc_r)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&pc_h).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(pc_md < 1e-5, "ple_gated_norm_conv_in diff {pc_md}");

    let (ple_ks, ple_dil) = (3usize, 2usize);
    let ple_cs = det_vec((ple_ks - 1) * ple_dil * hc * h, 0x506, 0.4);
    let ple_cw = dev.create_f32(&det_vec(hc * h * ple_ks, 0x507, 0.4));
    let (pcs_r, pcs_h) = (dev.create_f32(&ple_cs), dev.create_f32(&ple_cs));
    let (pco_r, pco_h) = (dev.empty_f32(hc * h), dev.empty_f32(hc * h));
    dn_ref::ssm_conv1d(
        &dev,
        &pc_r,
        &pcs_r,
        &ple_cw,
        &pco_r,
        1,
        hc * h,
        ple_ks,
        ple_dil,
        true,
    );
    assert!(try_ssm_conv1d_b1_w32(
        &dev,
        &pc_h,
        &pcs_h,
        &ple_cw,
        &pco_h,
        hc * h,
        ple_ks,
        ple_dil,
        true,
    ));
    let pco_md = dev
        .read_f32(&pco_r)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&pco_h).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(pco_md < 1e-5, "ssm_conv1d_b1 diff {pco_md}");

    let (sa2_r, sa2_h) = (dev.create_f32(&st_hc), dev.create_f32(&st_hc));
    let (xa2_r, xa2_h) = (dev.empty_f32(hc * h), dev.empty_f32(hc * h));
    hc_ref::qwen4_hc_add2_and_grouped_rms_norm_fwht_q8_1_blocksum(
        &dev,
        &sa2_r,
        &hg_r,
        &pco_r,
        &w_hc,
        Some(&xa2_r),
        &qs_r,
        &sc_r,
        &sm_r,
        1,
        hc,
        h,
        eps,
    );
    assert!(try_qwen4_hc_add2_grouped_rms_norm_b1_w32(
        &dev,
        &sa2_h,
        &hg_h,
        &pco_h,
        &w_hc,
        Some(&xa2_h),
        Some(&qs_h),
        Some(&sc_h),
        Some(&sm_h),
        hc,
        h,
        eps,
        true,
    ));
    let xa2_md = dev
        .read_f32(&xa2_r)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&xa2_h).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(xa2_md < 1e-5, "hc_add2_norm diff {xa2_md}");

    // 6. HC collapse_gated_q8_1 vs CubeCL
    let gate_g = dev.create_f32(&det_vec(hc * h, 0x601, 0.7));
    let (co_r, co_h) = (dev.empty_f32(h), dev.empty_f32(h));
    let h_blks = h / 32;
    let (cqs_r, csc_r) = (dev.empty_u32(h_blks * 8), dev.empty_f32(h_blks));
    let (cqs_h, csc_h) = (dev.empty_u32(h_blks * 8), dev.empty_f32(h_blks));
    hc_ref::qwen4_hc_collapse_gated_q8_1(
        &dev,
        &xn_ref,
        &gate_g,
        Some(&co_r),
        Some(&cqs_r),
        Some(&csc_r),
        1,
        hc,
        h,
        true,
    );
    assert!(try_qwen4_hc_collapse_gated_q8_1_b1_w32(
        &dev,
        &xn_hip,
        &gate_g,
        Some(&co_h),
        Some(&cqs_h),
        Some(&csc_h),
        hc,
        h,
        true,
    ));
    let co_md = dev
        .read_f32(&co_r)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&co_h).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(co_md < 1e-5, "hc_collapse_gated diff {co_md}");

    // 7. gemv_f32_b1_w32 (+ fused extra row) vs CPU f64 reference
    let (r_rows, r_cols) = (256usize, 256usize);
    let rw_h = det_vec(r_rows * r_cols, 0x701, 0.4);
    let rx_h = det_vec(r_cols, 0x702, 0.7);
    let ew_h = det_vec(r_cols, 0x703, 0.5);
    let rw_g = dev.create_f32(&rw_h);
    let rx_g = dev.create_f32(&rx_h);
    let ew_g = dev.create_f32(&ew_h);
    let ro_g = dev.empty_f32(r_rows);
    let eo_g = dev.empty_f32(1);
    assert!(try_gemv_f32_b1_w32(
        &dev,
        &rw_g,
        &rx_g,
        &ro_g,
        Some((&ew_g, &eo_g)),
        r_rows,
        r_cols,
    ));
    let ro_got = dev.read_f32(&ro_g).unwrap();
    let eo_got = dev.read_f32(&eo_g).unwrap()[0];
    let mut r_md = 0.0f32;
    for r in 0..r_rows {
        let exp: f64 = (0..r_cols)
            .map(|c| f64::from(rw_h[r * r_cols + c]) * f64::from(rx_h[c]))
            .sum();
        r_md = r_md.max((ro_got[r] - exp as f32).abs());
    }
    assert!(r_md < 1e-4, "gemv_f32_b1_w32 diff {r_md}");
    let eo_exp: f64 = (0..r_cols)
        .map(|c| f64::from(ew_h[c]) * f64::from(rx_h[c]))
        .sum();
    assert!(
        (eo_got - eo_exp as f32).abs() < 1e-4,
        "gemv_f32 extra diff {}",
        (eo_got - eo_exp as f32).abs()
    );

    // 8. moe_topk_softmax_b1_w32 vs CubeCL moe_topk_softmax_with_skip
    let (n_exp, k_used) = (256usize, 8usize);
    let lg_g = dev.create_f32(&det_vec(n_exp, 0x801, 2.5));
    let (ti_r, tw_r) = (dev.empty_u32(k_used), dev.empty_f32(k_used));
    let (ti_h, tw_h) = (dev.empty_u32(k_used), dev.empty_f32(k_used));
    crate::kernels::moe::moe_topk_softmax_with_skip(
        &dev, &lg_g, &ti_r, &tw_r, 1, n_exp, k_used, true, 1.0, 0.0,
    );
    assert!(try_moe_topk_softmax_b1_w32(
        &dev, &lg_g, &ti_h, &tw_h, None, n_exp, k_used, true, 1.0, 0.0,
    ));
    assert_eq!(
        dev.read_u32(&ti_r).unwrap(),
        dev.read_u32(&ti_h).unwrap(),
        "moe_topk_softmax top_idx mismatch"
    );
    let tw_md = dev
        .read_f32(&tw_r)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&tw_h).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(tw_md < 1e-5, "moe_topk_softmax top_w diff {tw_md}");

    // 9. gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32 & hc_down_inject_silu_fwht_q8_1_b1_w32 vs CubeCL
    let (sh_r, sh_c) = (64usize, 256usize);
    let gw = det_vec(sh_r * sh_c, 0x901, 0.4);
    let uw = det_vec(sh_r * sh_c, 0x902, 0.4);
    let gp = dubu_core::core::quantize_uprog45(&gw, sh_r, sh_c).unwrap();
    let up = dubu_core::core::quantize_uprog45(&uw, sh_r, sh_c).unwrap();
    let (gb4_g, gb1_g, gsc_g) = (
        dev.create_u32(&gp.plane_b4),
        dev.create_u32(&gp.plane_b1),
        dev.create_u32(&gp.scales),
    );
    let (ub4_g, ub1_g, usc_g) = (
        dev.create_u32(&up.plane_b4),
        dev.create_u32(&up.plane_b1),
        dev.create_u32(&up.scales),
    );
    let x_in = dev.create_f32(&det_vec(sh_c, 0x903, 0.8));
    let x_blks = sh_c / 32;
    let (xqs, xsc, xsm) = (
        dev.empty_u32(x_blks * 8),
        dev.empty_f32(x_blks),
        dev.empty_u32(x_blks),
    );
    crate::kernels::quant::fwht_rows_block32_q8_1_blocksum(&dev, &x_in, &xqs, &xsc, &xsm, sh_c);
    let out_blks = sh_r / 32;
    let (oqs_r, osc_r, osm_r) = (
        dev.empty_u32(out_blks * 8),
        dev.empty_f32(out_blks),
        dev.empty_u32(out_blks),
    );
    let (oqs_h, osc_h, osm_h) = (
        dev.empty_u32(out_blks * 8),
        dev.empty_f32(out_blks),
        dev.empty_u32(out_blks),
    );
    crate::kernels::quant::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
        &dev, &gb4_g, &gb1_g, &gsc_g, &ub4_g, &ub1_g, &usc_g, &xqs, &xsc, &xsm, &oqs_r, &osc_r,
        &osm_r, sh_r, sh_c, 5,
    );
    assert!(try_gemv_uprog45_gate_up_swiglu_fwht_q8_1_b1_w32(
        &dev, &gb4_g, &gb1_g, &gsc_g, &ub4_g, &ub1_g, &usc_g, &xqs, &xsc, &xsm, &oqs_h, &osc_h,
        &osm_h, sh_r, sh_c,
    ));
    let d_r = dequant_q8_1(
        &dev.read_u32(&oqs_r).unwrap(),
        &dev.read_f32(&osc_r).unwrap(),
    );
    let d_h = dequant_q8_1(
        &dev.read_u32(&oqs_h).unwrap(),
        &dev.read_f32(&osc_h).unwrap(),
    );
    let sh_md = d_r
        .iter()
        .zip(&d_h)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(sh_md < 2e-2, "uprog45_swiglu_fwht diff {sh_md}");

    // 10. gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32 vs 2-step HIPRTC/CubeCL
    let (di_lr, di_hc, di_cols) = (64usize, 4usize, 256usize);
    let diw = det_vec((di_lr + di_hc) * di_cols, 0xa01, 0.4);
    let dp = dubu_core::core::quantize_uprog45(&diw, di_lr + di_hc, di_cols).unwrap();
    let (db4_g, db1_g, dsc_g) = (
        dev.create_u32(&dp.plane_b4),
        dev.create_u32(&dp.plane_b1),
        dev.create_u32(&dp.scales),
    );
    let tmp_lo_inj = dev.empty_f32(di_lr + di_hc);
    assert!(try_gemv_uprog45_sdot4(
        &dev,
        &db4_g,
        &db1_g,
        &dsc_g,
        &xqs,
        &xsc,
        &xsm,
        &tmp_lo_inj,
        di_lr + di_hc,
        di_cols,
        false,
    ));
    let (inj_r, inj_h) = (dev.empty_f32(di_hc), dev.empty_f32(di_hc));
    let di_blks = di_lr / 32;
    let (lqs_r, lsc_r, lsm_r) = (
        dev.empty_u32(di_blks * 8),
        dev.empty_f32(di_blks),
        dev.empty_u32(di_blks),
    );
    let (lqs_h, lsc_h, lsm_h) = (
        dev.empty_u32(di_blks * 8),
        dev.empty_f32(di_blks),
        dev.empty_u32(di_blks),
    );
    hc_ref::qwen4_hc_silu_scale_fwht_q8_1_blocksum(
        &dev,
        &tmp_lo_inj,
        &inj_r,
        &lqs_r,
        &lsc_r,
        &lsm_r,
        1,
        di_lr,
        di_hc,
        di_hc,
    );
    assert!(try_gemv_uprog45_hc_down_inject_silu_fwht_q8_1_b1_w32(
        &dev, &db4_g, &db1_g, &dsc_g, &xqs, &xsc, &xsm, &inj_h, &lqs_h, &lsc_h, &lsm_h, di_lr,
        di_hc, di_cols,
    ));
    let inj_md = dev
        .read_f32(&inj_r)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&inj_h).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(inj_md < 1e-5, "hc_down_inject inj diff {inj_md}");
    let dl_r = dequant_q8_1(
        &dev.read_u32(&lqs_r).unwrap(),
        &dev.read_f32(&lsc_r).unwrap(),
    );
    let dl_h = dequant_q8_1(
        &dev.read_u32(&lqs_h).unwrap(),
        &dev.read_f32(&lsc_h).unwrap(),
    );
    let dl_md = dl_r
        .iter()
        .zip(&dl_h)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(dl_md < 2e-2, "hc_down_inject lo diff {dl_md}");

    // 11. gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32 vs 2-step HIPRTC/CubeCL
    let dp24 = dubu_core::core::quantize_uprog24(&diw, di_lr + di_hc, di_cols).unwrap();
    let (dhi_g, dlo_g, d24sc_g) = (
        dev.create_u32(&dp24.plane_hi),
        dev.create_u32(&dp24.plane_lo),
        dev.create_u32(&dp24.scales),
    );
    assert!(try_gemv_uprog24_sdot4(
        &dev,
        &dhi_g,
        &dlo_g,
        &d24sc_g,
        &xqs,
        &xsc,
        &xsm,
        &tmp_lo_inj,
        di_lr + di_hc,
        di_cols,
        0,
        0,
    ));
    hc_ref::qwen4_hc_silu_scale_fwht_q8_1_blocksum(
        &dev,
        &tmp_lo_inj,
        &inj_r,
        &lqs_r,
        &lsc_r,
        &lsm_r,
        1,
        di_lr,
        di_hc,
        di_hc,
    );
    assert!(try_gemv_uprog24_hc_down_inject_silu_fwht_q8_1_b1_w32(
        &dev, &dhi_g, &dlo_g, &d24sc_g, &xqs, &xsc, &xsm, &inj_h, &lqs_h, &lsc_h, &lsm_h, di_lr,
        di_hc, di_cols,
    ));
    let inj24_md = dev
        .read_f32(&inj_r)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&inj_h).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        inj24_md < 1e-5,
        "hc_down_inject_uprog24 inj diff {inj24_md}"
    );
    let dl24_r = dequant_q8_1(
        &dev.read_u32(&lqs_r).unwrap(),
        &dev.read_f32(&lsc_r).unwrap(),
    );
    let dl24_h = dequant_q8_1(
        &dev.read_u32(&lqs_h).unwrap(),
        &dev.read_f32(&lsc_h).unwrap(),
    );
    let dl24_md = dl24_r
        .iter()
        .zip(&dl24_h)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(dl24_md < 2e-2, "hc_down_inject_uprog24 lo diff {dl24_md}");
}

#[test]
fn hiprtc_batched_deltanet_and_conv1d_slots_parity_up_to_b64() {
    let Ok(dev) = Device::init(BackendPreference::Hip) else {
        assert!(
            std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() != Ok("1"),
            "DUBU_REQUIRE_GPU_TESTS=1 requires a live HIP device"
        );
        return;
    };
    if !can_use_hiprtc_in_graph(&dev) {
        return;
    }
    eprintln!(
        "[hiprtc-batched-deltanet] device={} backend={} plane_dim={}",
        dev.profile.name, dev.profile.backend_name, dev.profile.plane_dim
    );

    let make_vec = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
                u * scale
            })
            .collect()
    };

    // 1. Batched dilated PLE ssm_conv1d_batched_w32 (B=13 and B=64, k=4, dil=2, 2 steps).
    for &(batch, ch, x_stride, ksize, dil) in &[
        (13usize, 320usize, 352usize, 4usize, 2usize),
        (64, 512, 512, 4, 1),
    ] {
        let hist = (ksize - 1) * dil;
        let w_host = make_vec(ch * ksize, 0x101 + batch as u64, 0.25);
        let w_gpu = dev.create_f32(&w_host);
        let ref_states: Vec<GpuBuffer> = (0..batch)
            .map(|b| dev.create_f32(&make_vec(hist * ch, 0x200 + b as u64, 0.4)))
            .collect();
        let hip_states: Vec<GpuBuffer> = (0..batch)
            .map(|b| dev.create_f32(&make_vec(hist * ch, 0x200 + b as u64, 0.4)))
            .collect();
        let out_ref = dev.empty_f32(batch * ch);
        let out_hip = dev.empty_f32(batch * ch);

        for step in 0..2u64 {
            let x_gpu = dev.create_f32(&make_vec(
                batch * x_stride,
                0x300 + step * 97 + batch as u64,
                0.5,
            ));
            for (b, st) in ref_states.iter().enumerate() {
                crate::kernels::deltanet::ssm_conv1d_slot(
                    &dev, &x_gpu, st, &w_gpu, &out_ref, b, x_stride, ch, ksize, dil, true,
                );
            }
            let hip_refs: Vec<&GpuBuffer> = hip_states.iter().collect();
            let before = dev.launch_count();
            assert!(try_ssm_conv1d_batched_w32(
                &dev, &x_gpu, &hip_refs, &w_gpu, &out_hip, x_stride, ch, ksize, dil, true,
            ));
            assert_eq!(
                dev.launch_count() - before,
                1,
                "expected 1 launch for B={batch}"
            );

            let max_out = dev
                .read_f32(&out_ref)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&out_hip).unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_out < 1e-5,
                "ssm_conv1d_batched_w32 B={batch} step={step} out diff {max_out}"
            );
        }
        let mut max_st = 0.0f32;
        for b in [0, batch / 2, batch - 1] {
            let d = dev
                .read_f32(&ref_states[b])
                .unwrap()
                .iter()
                .zip(dev.read_f32(&hip_states[b]).unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            max_st = max_st.max(d);
        }
        assert!(
            max_st < 1e-5,
            "ssm_conv1d_batched_w32 B={batch} state diff {max_st}"
        );
    }

    // 2. Batched deltanet_conv1d_split_l2norm_batched_w32 (B=13 and B=64, dk=128, dv=128, k=4).
    for &(batch, nkh, nvh, dk, dv) in &[
        (13usize, 4usize, 8usize, 128usize, 128usize),
        (64, 4, 8, 128, 64),
    ] {
        let conv_ch = 2 * nkh * dk + nvh * dv;
        let x_stride = conv_ch + 64;
        let ksize = 4usize;
        let hist = ksize - 1;
        let eps = 1e-6f32;
        let w_gpu = dev.create_f32(&make_vec(conv_ch * ksize, 0x401 + batch as u64, 0.25));
        let ref_states: Vec<GpuBuffer> = (0..batch)
            .map(|b| dev.create_f32(&make_vec(hist * conv_ch, 0x500 + b as u64, 0.4)))
            .collect();
        let hip_states: Vec<GpuBuffer> = (0..batch)
            .map(|b| dev.create_f32(&make_vec(hist * conv_ch, 0x500 + b as u64, 0.4)))
            .collect();
        let q_ref = dev.empty_f32(batch * nkh * dk);
        let k_ref = dev.empty_f32(batch * nkh * dk);
        let v_ref = dev.empty_f32(batch * nvh * dv);
        let q_hip = dev.empty_f32(batch * nkh * dk);
        let k_hip = dev.empty_f32(batch * nkh * dk);
        let v_hip = dev.empty_f32(batch * nvh * dv);

        for step in 0..2u64 {
            let x_gpu = dev.create_f32(&make_vec(
                batch * x_stride,
                0x600 + step * 53 + batch as u64,
                0.5,
            ));
            for (b, st) in ref_states.iter().enumerate() {
                crate::kernels::deltanet::deltanet_conv1d_split_l2norm_slot(
                    &dev, &x_gpu, st, &w_gpu, &q_ref, &k_ref, &v_ref, b, x_stride, nkh, nvh, dk,
                    dv, ksize, eps,
                );
            }
            let hip_refs: Vec<&GpuBuffer> = hip_states.iter().collect();
            let before = dev.launch_count();
            assert!(try_deltanet_conv1d_split_l2norm_batched_w32(
                &dev, &x_gpu, &hip_refs, &w_gpu, &q_hip, &k_hip, &v_hip, x_stride, nkh, nvh, dk,
                dv, ksize, eps,
            ));
            assert_eq!(
                dev.launch_count() - before,
                1,
                "expected 1 launch for B={batch}"
            );

            for (name, r, h) in [
                ("q", &q_ref, &q_hip),
                ("k", &k_ref, &k_hip),
                ("v", &v_ref, &v_hip),
            ] {
                let md = dev
                    .read_f32(r)
                    .unwrap()
                    .iter()
                    .zip(dev.read_f32(h).unwrap())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    md < 1e-4,
                    "deltanet_conv1d_split_l2norm_batched_w32 B={batch} step={step} {name} diff {md}"
                );
            }
        }
        for b in [0, batch / 2, batch - 1] {
            let md = dev
                .read_f32(&ref_states[b])
                .unwrap()
                .iter()
                .zip(dev.read_f32(&hip_states[b]).unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                md < 1e-5,
                "deltanet_conv1d_split_l2norm_batched_w32 B={batch} slot {b} state diff {md}"
            );
        }
    }

    // 3. Batched deltanet_step_128_fused_gates_batched_w32 (B=13 dv=72 odd-cols-per-wave & B=64 dv=128).
    for &(batch, nkh, nvh, dv) in &[(13usize, 4usize, 8usize, 72usize), (64, 4, 8, 128)] {
        let dk = 128usize;
        let ba_off = 16usize;
        let ba_str = ba_off + 2 * nvh + 8;
        let q_scale = 1.0f32 / (dk as f32).sqrt();
        let dt_gpu = dev.create_f32(&make_vec(nvh, 0x701, 0.3));
        let ssm_a_gpu = dev.create_f32(&vec![-0.4f32; nvh]);
        let ref_states: Vec<GpuBuffer> = (0..batch)
            .map(|b| dev.create_f32(&make_vec(nvh * dk * dv, 0x800 + b as u64, 0.1)))
            .collect();
        let hip_states: Vec<GpuBuffer> = (0..batch)
            .map(|b| dev.create_f32(&make_vec(nvh * dk * dv, 0x800 + b as u64, 0.1)))
            .collect();
        let out_ref = dev.empty_f32(batch * nvh * dv);
        let out_hip = dev.empty_f32(batch * nvh * dv);

        for step in 0..2u64 {
            let q_gpu = dev.create_f32(&make_vec(
                batch * nkh * dk,
                0x900 + step * 31 + batch as u64,
                0.25,
            ));
            let k_gpu = dev.create_f32(&make_vec(
                batch * nkh * dk,
                0xA00 + step * 37 + batch as u64,
                0.25,
            ));
            let v_gpu = dev.create_f32(&make_vec(
                batch * nvh * dv,
                0xB00 + step * 41 + batch as u64,
                0.25,
            ));
            let ba_gpu = dev.create_f32(&make_vec(
                batch * ba_str,
                0xC00 + step * 43 + batch as u64,
                0.5,
            ));

            for (b, st) in ref_states.iter().enumerate() {
                crate::kernels::deltanet::gated_delta_rule_step_fused_gates_slot(
                    &dev, &q_gpu, &k_gpu, &v_gpu, &ba_gpu, &dt_gpu, &ssm_a_gpu, st, &out_ref, b,
                    nkh, nvh, dk, dv, q_scale, ba_off, ba_str,
                );
            }
            let hip_refs: Vec<&GpuBuffer> = hip_states.iter().collect();
            let before = dev.launch_count();
            assert!(try_deltanet_step_128_fused_gates_batched_w32(
                &dev, &q_gpu, &k_gpu, &v_gpu, &ba_gpu, &dt_gpu, &ssm_a_gpu, &hip_refs, &out_hip,
                nkh, nvh, dk, dv, q_scale, ba_off, ba_str,
            ));
            assert_eq!(
                dev.launch_count() - before,
                1,
                "expected 1 launch for B={batch}"
            );

            let max_out = dev
                .read_f32(&out_ref)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&out_hip).unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_out < 1e-4,
                "deltanet_step_128_fused_gates_batched_w32 B={batch} dv={dv} step={step} out diff {max_out}"
            );
        }
        for b in [0, batch / 2, batch - 1] {
            let md = dev
                .read_f32(&ref_states[b])
                .unwrap()
                .iter()
                .zip(dev.read_f32(&hip_states[b]).unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                md < 1e-4,
                "deltanet_step_128_fused_gates_batched_w32 B={batch} dv={dv} slot {b} state diff {md}"
            );
        }
    }
    eprintln!("[hiprtc-batched-deltanet] PASS all 3 batched kernels B=13,64 (<1e-4)");
}
