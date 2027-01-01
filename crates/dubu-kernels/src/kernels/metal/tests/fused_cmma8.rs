use crate::kernels::backend::{BackendPreference, Device};
use crate::kernels::{metal, quant};

#[test]
fn gpu_metal_fused_gate_up_act_and_rq_cmma8_64x64_parity() {
    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    fn ref_act(g: f32, u: f32, act: metal::MetalMlpAct) -> f32 {
        match act {
            metal::MetalMlpAct::SwiGlu => (g / (1.0f32 + (-g).exp())) * u,
            metal::MetalMlpAct::GeGlu => {
                let inner = 0.797_884_6_f32 * g * (1.0f32 + 0.044715f32 * g * g);
                0.5f32 * g * (1.0f32 + inner.tanh()) * u
            }
        }
    }

    // 1. Fused single-launch gate + up + SwiGLU / GeGLU parity across DQ3X, DQ4, DQ5, DQ6.
    let rows = 130usize;
    let cols = 256usize;
    let wg: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let b = ((i as f32) * 0.017).sin() * 0.35;
            if i % 47 == 5 { b * 7.0 } else { b }
        })
        .collect();
    let wu: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let b = ((i as f32) * 0.023).cos() * 0.35;
            if i % 59 == 11 { b * 6.5 } else { b }
        })
        .collect();
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i as f32) * 0.031).sin() * 0.5)
        .collect();
    let gx = dev.create_f32(&x);
    let gx_rot = dev.empty_f32(cols);
    quant::fwht_rows_block32(&dev, &gx, &gx_rot, cols);

    let g4 = dubu_core::core::quantize_uprog24(&wg, rows, cols).unwrap();
    let u4 = dubu_core::core::quantize_uprog24(&wu, rows, cols).unwrap();
    let g4_hi = dev.create_u32(&g4.plane_hi);
    let g4_lo = dev.create_u32(&g4.plane_lo);
    let g4_sc = dev.create_u32(&g4.scales);
    let u4_hi = dev.create_u32(&u4.plane_hi);
    let u4_lo = dev.create_u32(&u4.plane_lo);
    let u4_sc = dev.create_u32(&u4.scales);

    let g3x = dubu_core::core::quantize_uspq3_ldlq(&wg, rows, cols).unwrap();
    let u3x = dubu_core::core::quantize_uspq3_ldlq(&wu, rows, cols).unwrap();
    let g3x_b2 = dev.create_u32(&g3x.dense.plane_b2);
    let g3x_b1 = dev.create_u32(&g3x.dense.plane_b1);
    let g3x_sc = dev.create_u32(&g3x.dense.scales);
    let g3x_ol = dev.create_u32(&g3x.outliers);
    let u3x_b2 = dev.create_u32(&u3x.dense.plane_b2);
    let u3x_b1 = dev.create_u32(&u3x.dense.plane_b1);
    let u3x_sc = dev.create_u32(&u3x.dense.scales);
    let u3x_ol = dev.create_u32(&u3x.outliers);

    let g5 = dubu_core::core::quantize_uprog45(&wg, rows, cols).unwrap();
    let u5 = dubu_core::core::quantize_uprog45(&wu, rows, cols).unwrap();
    let g5_b4 = dev.create_u32(&g5.plane_b4);
    let g5_b1 = dev.create_u32(&g5.plane_b1);
    let g5_sc = dev.create_u32(&g5.scales);
    let u5_b4 = dev.create_u32(&u5.plane_b4);
    let u5_b1 = dev.create_u32(&u5.plane_b1);
    let u5_sc = dev.create_u32(&u5.scales);

    let g6 = dubu_core::core::quantize_uprog46(&wg, rows, cols).unwrap();
    let u6 = dubu_core::core::quantize_uprog46(&wu, rows, cols).unwrap();
    let g6_b4 = dev.create_u32(&g6.plane_b4);
    let g6_b2 = dev.create_u32(&g6.plane_b2);
    let g6_sc = dev.create_u32(&g6.scales);
    let u6_b4 = dev.create_u32(&u6.plane_b4);
    let u6_b2 = dev.create_u32(&u6.plane_b2);
    let u6_sc = dev.create_u32(&u6.scales);

    let gout_g = dev.empty_f32(rows);
    let gout_u = dev.empty_f32(rows);
    let gout_f = dev.empty_f32(rows);

    for &act in &[metal::MetalMlpAct::SwiGlu, metal::MetalMlpAct::GeGlu] {
        // DQ4 fused vs unfused
        quant::gemv_uprog24_full(&dev, &g4_hi, &g4_lo, &g4_sc, &gx_rot, &gout_g, rows, cols);
        quant::gemv_uprog24_full(&dev, &u4_hi, &u4_lo, &u4_sc, &gx_rot, &gout_u, rows, cols);
        assert!(metal::try_gemv_uprog24_gate_up_act_metal(
            &dev, &g4_hi, &g4_lo, &g4_sc, &u4_hi, &u4_lo, &u4_sc, &gx_rot, &gout_f, rows, cols,
            act,
        ));
        let rg = dev.read_f32(&gout_g).unwrap();
        let ru = dev.read_f32(&gout_u).unwrap();
        let got = dev.read_f32(&gout_f).unwrap();
        let diff = (0..rows)
            .map(|r| (got[r] - ref_act(rg[r], ru[r], act)).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-4, "metal DQ4 fused gate+up {act:?} diff={diff}");

        // DQ3X fused vs unfused
        quant::gemv_uspq3_ldlq(
            &dev, &g3x_b2, &g3x_b1, &g3x_sc, &g3x_ol, &gx_rot, &gout_g, rows, cols,
        );
        quant::gemv_uspq3_ldlq(
            &dev, &u3x_b2, &u3x_b1, &u3x_sc, &u3x_ol, &gx_rot, &gout_u, rows, cols,
        );
        assert!(metal::try_gemv_uspq3_gate_up_act_metal(
            &dev, &g3x_b2, &g3x_b1, &g3x_sc, &g3x_ol, &u3x_b2, &u3x_b1, &u3x_sc, &u3x_ol, &gx_rot,
            &gout_f, rows, cols, act,
        ));
        let rg = dev.read_f32(&gout_g).unwrap();
        let ru = dev.read_f32(&gout_u).unwrap();
        let got = dev.read_f32(&gout_f).unwrap();
        let diff = (0..rows)
            .map(|r| (got[r] - ref_act(rg[r], ru[r], act)).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-4, "metal DQ3X fused gate+up {act:?} diff={diff}");

        // DQ5 fused vs unfused
        quant::gemv_uprog45(
            &dev, &g5_b4, &g5_b1, &g5_sc, &gx_rot, &gout_g, rows, cols, false,
        );
        quant::gemv_uprog45(
            &dev, &u5_b4, &u5_b1, &u5_sc, &gx_rot, &gout_u, rows, cols, false,
        );
        assert!(metal::try_gemv_uprog45_gate_up_act_metal(
            &dev, &g5_b4, &g5_b1, &g5_sc, &u5_b4, &u5_b1, &u5_sc, &gx_rot, &gout_f, rows, cols,
            act,
        ));
        let rg = dev.read_f32(&gout_g).unwrap();
        let ru = dev.read_f32(&gout_u).unwrap();
        let got = dev.read_f32(&gout_f).unwrap();
        let diff = (0..rows)
            .map(|r| (got[r] - ref_act(rg[r], ru[r], act)).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-4, "metal DQ5 fused gate+up {act:?} diff={diff}");

        // DQ6 fused vs unfused
        quant::gemv_uprog46(
            &dev, &g6_b4, &g6_b2, &g6_sc, &gx_rot, &gout_g, rows, cols, 6,
        );
        quant::gemv_uprog46(
            &dev, &u6_b4, &u6_b2, &u6_sc, &gx_rot, &gout_u, rows, cols, 6,
        );
        assert!(metal::try_gemv_uprog46_gate_up_act_metal(
            &dev, &g6_b4, &g6_b2, &g6_sc, &u6_b4, &u6_b2, &u6_sc, &gx_rot, &gout_f, rows, cols,
            act,
        ));
        let rg = dev.read_f32(&gout_g).unwrap();
        let ru = dev.read_f32(&gout_u).unwrap();
        let got = dev.read_f32(&gout_f).unwrap();
        let diff = (0..rows)
            .map(|r| (got[r] - ref_act(rg[r], ru[r], act)).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 5e-4, "metal DQ6 fused gate+up {act:?} diff={diff}");
    }

    // 2. Row-Quad cmma8 64x64x64 BK=64 parity vs standard 64x16/64x32 dispatch for DQ3, DQ5, DQ6.
    if dev.supports_cmma8_f16_f32 {
        let batch = 96usize;
        let xb: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.013).sin() * 0.45)
            .collect();
        let gxb = dev.create_f32(&xb);
        let gxb_rot = dev.empty_f32(batch * cols);
        quant::fwht_rows_block32(&dev, &gxb, &gxb_rot, batch * cols);
        let out_64 = dev.empty_f32(batch * rows);
        let out_ref = dev.empty_f32(16 * rows);

        // DQ3 (fmt_id = 1)
        metal::launch_rq_cmma8_64x64_bk64(
            &dev, &g3x_b2, &g3x_b1, &g3x_sc, &gxb_rot, &out_64, batch, rows, cols, 1,
        );
        quant::gemm_u3_sliced(
            &dev, &g3x_b2, &g3x_b1, &g3x_sc, &gxb_rot, &out_ref, 16, rows, cols,
        );
        let got = dev.read_f32(&out_64).unwrap();
        let exp = dev.read_f32(&out_ref).unwrap();
        let diff3 = got[..16 * rows]
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff3 < 5e-3, "metal rq cmma8 64x64 DQ3 diff={diff3}");

        // DQ5 (fmt_id = 3)
        metal::launch_rq_cmma8_64x64_bk64(
            &dev, &g5_b4, &g5_b1, &g5_sc, &gxb_rot, &out_64, batch, rows, cols, 3,
        );
        quant::gemm_uprog45(
            &dev, &g5_b4, &g5_b1, &g5_sc, &gxb_rot, &out_ref, 16, rows, cols,
        );
        let got = dev.read_f32(&out_64).unwrap();
        let exp = dev.read_f32(&out_ref).unwrap();
        let diff5 = got[..16 * rows]
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff5 < 5e-3, "metal rq cmma8 64x64 DQ5 diff={diff5}");

        // DQ6 (fmt_id = 4)
        metal::launch_rq_cmma8_64x64_bk64(
            &dev, &g6_b4, &g6_b2, &g6_sc, &gxb_rot, &out_64, batch, rows, cols, 4,
        );
        quant::gemm_uprog46(
            &dev, &g6_b4, &g6_b2, &g6_sc, &gxb_rot, &out_ref, 16, rows, cols,
        );
        let got = dev.read_f32(&out_64).unwrap();
        let exp = dev.read_f32(&out_ref).unwrap();
        let diff6 = got[..16 * rows]
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff6 < 5e-3, "metal rq cmma8 64x64 DQ6 diff={diff6}");
    }
}

#[test]
fn gpu_metal_iter3_fused_norm_fwht_rope_argmax_q4k_parity() {
    use crate::kernels::{activation, norm, rope, sampling};
    use std::sync::atomic::Ordering;

    let require_gpu = std::env::var("DUBU_REQUIRE_GPU_TESTS")
        .ok()
        .as_deref()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        assert!(
            !require_gpu,
            "DUBU_REQUIRE_GPU_TESTS=1 but Device::init failed"
        );
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        assert!(
            !require_gpu,
            "DUBU_REQUIRE_GPU_TESTS=1 expected metal-native Wave32, got {} (plane_dim={})",
            dev.profile.backend_name, dev.profile.plane_dim
        );
        return;
    }
    println!(
        "[metal-iter3-parity] device={} backend={} plane_dim={}",
        dev.profile.name, dev.profile.backend_name, dev.profile.plane_dim
    );

    // 1. metal_fused_add_rms_norm_fwht_vec4 (do_add = true and false) vs legacy scalar shuffle.
    for &(rows, cols) in &[(1usize, 256usize), (4, 2048), (2, 5376), (1, 8192)] {
        let res_init: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 31 + 7) % 199) as f32 - 99.0) * 0.015)
            .collect();
        let delta: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17 + 13) % 151) as f32 - 75.0) * 0.012)
            .collect();
        let weight: Vec<f32> = (0..cols)
            .map(|i| 0.7 + (((i * 23 + 3) % 97) as f32) * 0.008)
            .collect();
        let eps = 1e-6f32;

        for do_add in [true, false] {
            let g_res_ref = dev.create_f32(&res_init);
            let g_res_new = dev.create_f32(&res_init);
            let g_delta = dev.create_f32(&delta);
            let g_w = dev.create_f32(&weight);
            let g_norm_ref = dev.empty_f32(rows * cols);
            let g_fwht_ref = dev.empty_f32(rows * cols);
            let g_norm_new = dev.empty_f32(rows * cols);
            let g_fwht_new = dev.empty_f32(rows * cols);

            metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(true, Ordering::Relaxed);
            if do_add {
                norm::fused_add_rms_norm_fwht(
                    &dev,
                    &g_res_ref,
                    &g_delta,
                    &g_w,
                    &g_norm_ref,
                    &g_fwht_ref,
                    rows,
                    cols,
                    eps,
                );
            } else {
                norm::rms_norm_fwht(
                    &dev,
                    &g_res_ref,
                    &g_w,
                    &g_norm_ref,
                    &g_fwht_ref,
                    rows,
                    cols,
                    eps,
                );
            }
            metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(false, Ordering::Relaxed);
            assert!(metal::metal_fused_add_rms_norm_fwht_vec4(
                &dev,
                &g_res_new,
                &g_delta,
                &g_w,
                &g_norm_new,
                &g_fwht_new,
                rows,
                cols,
                eps,
                do_add,
            ));

            let r_diff = dev
                .read_f32(&g_res_new)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&g_res_ref).unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let n_diff = dev
                .read_f32(&g_norm_new)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&g_norm_ref).unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let f_diff = dev
                .read_f32(&g_fwht_new)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&g_fwht_ref).unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                r_diff < 1e-5 && n_diff < 1e-4 && f_diff < 2e-4,
                "metal_fused_add_rms_norm_fwht_vec4 do_add={do_add} rows={rows} cols={cols} r={r_diff} n={n_diff} f={f_diff}"
            );
        }
    }

    // 2. metal_rms_norm_rope_inplace (0 B shmem Wave32) across hd=64/128/256/512, neox/interleaved,
    //    full/partial rot_dim, forward/inverse, custom_freqs, and batched positions.
    for &(hd, rot_dim, neox, inverse, use_custom, batched) in &[
        (64usize, 64usize, true, false, false, false),
        (128, 128, true, false, false, false),
        (128, 64, true, true, true, false),
        (256, 256, true, false, false, true),
        (256, 128, false, false, false, false),
        (512, 512, true, false, true, true),
    ] {
        let batch = 3usize;
        let nh = 8usize;
        let buf_init: Vec<f32> = (0..batch * nh * hd)
            .map(|i| (((i * 29 + 11) % 193) as f32 - 96.0) * 0.017)
            .collect();
        let norm_w: Vec<f32> = (0..hd)
            .map(|i| 0.8 + (((i * 19 + 5) % 83) as f32) * 0.006)
            .collect();
        let custom_f: Vec<f32> = (0..rot_dim / 2)
            .map(|i| {
                if i % 11 == 0 {
                    1.0e25
                } else {
                    1.0 + (i as f32) * 0.05
                }
            })
            .collect();
        let positions = vec![7u32, 41u32, 513u32];

        let g_ref = dev.create_f32(&buf_init);
        let g_new = dev.create_f32(&buf_init);
        let g_nw = dev.create_f32(&norm_w);
        let g_cf = dev.create_f32(&custom_f);
        let g_pos = dev.create_u32(&positions);
        let rcfg = rope::RopeConfig {
            rot_dim,
            rope_offset: 0,
            theta: 1_000_000.0,
            neox,
            inverse,
            custom_freqs: if use_custom { Some(&g_cf) } else { None },
            v_rms_norm: false,
            tie_k_v: false,
            write_kv: false,
        };

        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(true, Ordering::Relaxed);
        if batched {
            rope::rms_norm_rope_inplace_batched(
                &dev, &g_ref, &g_nw, &g_pos, batch, nh, hd, 1e-6, rcfg,
            );
        } else {
            rope::rms_norm_rope_inplace(&dev, &g_ref, &g_nw, 19, batch, nh, hd, 1e-6, rcfg);
        }
        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(false, Ordering::Relaxed);
        assert!(metal::metal_rms_norm_rope_inplace(
            &dev,
            &g_new,
            &g_nw,
            if batched { Some(&g_pos) } else { None },
            19,
            batch,
            nh,
            hd,
            1e-6,
            rcfg,
        ));

        let diff = dev
            .read_f32(&g_new)
            .unwrap()
            .iter()
            .zip(dev.read_f32(&g_ref).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-4,
            "metal_rms_norm_rope_inplace hd={hd} rot={rot_dim} neox={neox} inv={inverse} custom={use_custom} batched={batched} diff={diff}"
        );
    }

    // 3. metal_argmax_f32_vec4 vs exact CPU argmax across vocab=4096, 151936, 262144.
    for &(batch, len, pair) in &[
        (1usize, 4096usize, false),
        (1, 151936, false),
        (2, 262144, true),
    ] {
        let mut logits = vec![-5.0f32; batch * len];
        let mut expected_idx = Vec::with_capacity(batch);
        for b in 0..batch {
            let peak = (b * 7919 + len / 3 + 17) % len;
            for j in 0..len {
                logits[b * len + j] = (((j * 13 + b * 7) % 101) as f32 - 50.0) * 0.05;
            }
            logits[b * len + peak] = 17.25 + (b as f32);
            expected_idx.push(peak as u32);
        }
        let g_logits = dev.create_f32(&logits);
        let g_s1v = dev.empty_f32(batch * 256);
        let g_s1i = dev.empty_u32(batch * 256);
        let g_out = dev.empty_u32(if pair { batch * 2 } else { batch });

        assert!(metal::metal_argmax_f32_vec4(
            &dev, &g_logits, &g_s1v, &g_s1i, &g_out, batch, len, pair,
        ));
        let got = dev.read_u32(&g_out).unwrap();
        for b in 0..batch {
            if pair {
                let got_val = f32::from_bits(got[b * 2]);
                let got_idx = got[b * 2 + 1];
                assert_eq!(
                    got_idx, expected_idx[b],
                    "metal_argmax pair idx b={b} len={len}"
                );
                assert!(
                    (got_val - (17.25 + b as f32)).abs() < 1e-6,
                    "metal_argmax pair val b={b} got={got_val}"
                );
            } else {
                assert_eq!(got[b], expected_idx[b], "metal_argmax idx b={b} len={len}");
            }
        }
        // Also verify sampling::argmax_f32_batch_with_scratch dispatches cleanly.
        if !pair {
            let g_out2 = dev.empty_u32(batch);
            sampling::argmax_f32_batch_with_scratch(
                &dev, &g_logits, &g_s1v, &g_s1i, &g_out2, batch, len,
            );
            assert_eq!(dev.read_u32(&g_out2).unwrap(), expected_idx);
        }
    }

    // 4. try_gemv_q4k_gate_up_act_metal (both compact 148 B and legacy 160 B, SwiGlu & GeGlu).
    {
        let rows = 64usize;
        let cols = 512usize;
        let blocks = rows * (cols / 256);
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.015)
            .collect();
        let g_qs_h: Vec<u32> = (0..blocks * 32)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA55A_3C3C)
            .collect();
        let u_qs_h: Vec<u32> = (0..blocks * 32)
            .map(|i| (i as u32).wrapping_mul(0x85EB_CA6B) ^ 0x5AA5_C3C3)
            .collect();
        let g_x = dev.create_f32(&x);
        let g_qs = dev.create_u32(&g_qs_h);
        let u_qs = dev.create_u32(&u_qs_h);
        let out_g = dev.empty_f32(rows);
        let out_u = dev.empty_f32(rows);
        let out_ref = dev.empty_f32(rows);
        let out_fused = dev.empty_f32(rows);

        for (compact, act) in [
            (true, metal::MetalMlpAct::SwiGlu),
            (false, metal::MetalMlpAct::GeGlu),
        ] {
            let sm_words = if compact { blocks * 5 } else { blocks * 8 };
            let sm_g_h: Vec<u32> = if compact {
                (0..sm_words)
                    .map(|i| {
                        if i % 5 == 0 {
                            0x3000_3200u32 // small normal f16 d/dmin
                        } else {
                            0x1524_0912u32
                        }
                    })
                    .collect()
            } else {
                vec![0x2C00_3000u32; sm_words]
            };
            let sm_u_h: Vec<u32> = if compact {
                (0..sm_words)
                    .map(|i| {
                        if i % 5 == 0 {
                            0x3100_3300u32
                        } else {
                            0x2114_130Au32
                        }
                    })
                    .collect()
            } else {
                vec![0x2D00_3100u32; sm_words]
            };
            let g_sm = dev.create_u32(&sm_g_h);
            let u_sm = dev.create_u32(&sm_u_h);

            assert!(metal::try_gemv_q4k_metal_rowpair(
                &dev, &g_qs, &g_sm, &g_x, &out_g, rows, cols, compact,
            ));
            assert!(metal::try_gemv_q4k_metal_rowpair(
                &dev, &u_qs, &u_sm, &g_x, &out_u, rows, cols, compact,
            ));
            match act {
                metal::MetalMlpAct::SwiGlu => {
                    activation::fused_swiglu(&dev, &out_g, &out_u, &out_ref, rows);
                }
                metal::MetalMlpAct::GeGlu => {
                    activation::fused_geglu(&dev, &out_g, &out_u, &out_ref, rows);
                }
            }
            assert!(metal::try_gemv_q4k_gate_up_act_metal(
                &dev, &g_qs, &g_sm, &u_qs, &u_sm, &g_x, &out_fused, rows, cols, compact, act,
            ));
            let diff = dev
                .read_f32(&out_fused)
                .unwrap()
                .iter()
                .zip(dev.read_f32(&out_ref).unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 1e-3,
                "try_gemv_q4k_gate_up_act_metal compact={compact} act={act:?} diff={diff}"
            );
        }
    }

    // 5. Verify BOTH rpp=2 and rpp=4 branchless-outlier DQ3X fused MLP match unfused reference.
    {
        let rows = 64usize;
        let cols = 512usize;
        let rq = rows / 4;
        let bpr = cols / 32;
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 17 + 3) % 89) as f32 - 44.0) * 0.015)
            .collect();
        let gx = dev.create_f32(&x);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let gol = dev.create_u32(
            &(0..rows * 16)
                .map(|i| 0x3E80_0000u32 | ((i * 29) % cols) as u32)
                .collect::<Vec<_>>(),
        );
        let ub2 = dev.create_u32(&vec![0x5555_AAAAu32; rq * bpr * 8]);
        let ub1 = dev.create_u32(&vec![0xCCCC_3333u32; rq * bpr * 4]);
        let usc = dev.create_u32(&vec![0x9898_9898u32; rq * bpr]);
        let uol = dev.create_u32(
            &(0..rows * 16)
                .map(|i| 0xBE00_0000u32 | ((i * 37 + 5) % cols) as u32)
                .collect::<Vec<_>>(),
        );
        let out_g = dev.empty_f32(rows);
        let out_u = dev.empty_f32(rows);
        let out_ref = dev.empty_f32(rows);
        let out_fused = dev.empty_f32(rows);
        quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &gol, &gx, &out_g, rows, cols);
        quant::gemv_uspq3_ldlq(&dev, &ub2, &ub1, &usc, &uol, &gx, &out_u, rows, cols);
        activation::fused_geglu(&dev, &out_g, &out_u, &out_ref, rows);
        let exp = dev.read_f32(&out_ref).unwrap();

        for rpp in [2u32, 4u32] {
            metal::gemv::TEST_DQ3X_FUSED_RPP.store(rpp, Ordering::Relaxed);
            assert!(metal::try_gemv_uspq3_gate_up_act_metal(
                &dev,
                &gb2,
                &gb1,
                &gsc,
                &gol,
                &ub2,
                &ub1,
                &usc,
                &uol,
                &gx,
                &out_fused,
                rows,
                cols,
                metal::MetalMlpAct::GeGlu,
            ));
            metal::gemv::TEST_DQ3X_FUSED_RPP.store(0, Ordering::Relaxed);
            let diff = dev
                .read_f32(&out_fused)
                .unwrap()
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-3, "DQ3X fused MLP rpp={rpp} diff={diff}");
        }
    }
}
