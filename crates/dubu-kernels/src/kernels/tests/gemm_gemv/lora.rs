use super::super::common::*;
use crate::kernels::*;

#[test]
fn gpu_lora_all_kernels_parity() {
    let dev = test_device();
    let pack_lora_words = |data: &[f32], dt: lora::LoraGpuDtype| -> (GpuBuffer, Vec<f32>) {
        match dt {
            lora::LoraGpuDtype::F32 => (dev.create_f32(data), data.to_vec()),
            lora::LoraGpuDtype::F16 => {
                let mut words = vec![0u32; data.len().div_ceil(2)];
                let mut rounded = vec![0.0f32; data.len()];
                for (i, &v) in data.iter().enumerate() {
                    let h = half::f16::from_f32(v);
                    rounded[i] = h.to_f32();
                    let b = h.to_bits() as u32;
                    if (i & 1) == 0 {
                        words[i / 2] |= b;
                    } else {
                        words[i / 2] |= b << 16;
                    }
                }
                (dev.create_u32(&words), rounded)
            }
            lora::LoraGpuDtype::Bf16 => {
                let mut words = vec![0u32; data.len().div_ceil(2)];
                let mut rounded = vec![0.0f32; data.len()];
                for (i, &v) in data.iter().enumerate() {
                    let h = half::bf16::from_f32(v);
                    rounded[i] = h.to_f32();
                    let b = h.to_bits() as u32;
                    if (i & 1) == 0 {
                        words[i / 2] |= b;
                    } else {
                        words[i / 2] |= b << 16;
                    }
                }
                (dev.create_u32(&words), rounded)
            }
        }
    };

    // 1. Naive vs ScaleFolded vs FusedWave32 across F32 / F16 / Bf16 and odd rank
    for &(dt, tol) in &[
        (lora::LoraGpuDtype::F32, 1e-4f32),
        (lora::LoraGpuDtype::F16, 2e-2f32),
        (lora::LoraGpuDtype::Bf16, 5e-2f32),
    ] {
        let in_dim = 256usize;
        let out_dim = 300usize;
        let r = 15usize;
        let scale = 1.5f32;
        let a_h: Vec<f32> = (0..r * in_dim)
            .map(|i| (((i * 17 + 3) % 79) as f32 - 39.0) * 0.015)
            .collect();
        let b_h: Vec<f32> = (0..out_dim * r)
            .map(|i| (((i * 29 + 5) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let (ga, a_r) = pack_lora_words(&a_h, dt);
        let (gb, b_r) = pack_lora_words(&b_h, dt);
        let b_scaled: Vec<f32> = b_h.iter().map(|v| v * scale).collect();
        let (gb_sc, _) = pack_lora_words(&b_scaled, dt);

        for &batch in &[1usize, 4usize] {
            let x_h: Vec<f32> = (0..batch * in_dim)
                .map(|i| ((i as f32) * 0.031).sin() * 0.6)
                .collect();
            let y_init: Vec<f32> = (0..batch * out_dim)
                .map(|i| ((i as f32) * 0.013).cos() * 0.5)
                .collect();
            let mut ref_y = y_init.clone();
            let h_cpu = dubu_core::core::cpu_matvec_f32(&a_r, &x_h, r, in_dim, batch);
            let d_cpu = dubu_core::core::cpu_matvec_f32(&b_r, &h_cpu, out_dim, r, batch);
            for i in 0..ref_y.len() {
                ref_y[i] += d_cpu[i] * scale;
            }

            let gx = dev.create_f32(&x_h);
            let gh = dev.empty_f32(batch * r);

            // Naive
            let gy_naive = dev.create_f32(&y_init);
            lora::lora_shrink(&dev, &ga, dt, &gx, &gh, batch, r, in_dim);
            lora::lora_expand_add(&dev, &gb, dt, &gh, &gy_naive, batch, out_dim, r, scale);
            assert!(
                max_abs_diff(&dev.read_f32(&gy_naive).unwrap(), &ref_y) < tol,
                "lora naive dt={dt:?} batch={batch}"
            );

            // ScaleFolded
            let gy_sf = dev.create_f32(&y_init);
            lora::lora_shrink(&dev, &ga, dt, &gx, &gh, batch, r, in_dim);
            lora::lora_expand_add(&dev, &gb_sc, dt, &gh, &gy_sf, batch, out_dim, r, 1.0);
            assert!(
                max_abs_diff(&dev.read_f32(&gy_sf).unwrap(), &ref_y) < tol,
                "lora scale_folded dt={dt:?} batch={batch}"
            );

            // FusedWave32
            let gy_fused = dev.create_f32(&y_init);
            lora::lora_fused_apply(
                &dev, &ga, dt, &gb, dt, &gx, &gh, &gy_fused, batch, in_dim, out_dim, r, scale,
            );
            assert!(
                max_abs_diff(&dev.read_f32(&gy_fused).unwrap(), &ref_y) < tol,
                "lora fused dt={dt:?} batch={batch}"
            );
        }
    }

    // 2. Packed 3-target (QKV style) + Heterogeneous BGMV + Top-k MoE LoRA
    let dt = lora::LoraGpuDtype::F16;
    let in_dim = 128usize;
    let batch = 4usize;
    let r0 = 8usize;
    let r1 = 16usize;
    let r2 = 8usize;
    let o0 = 192usize;
    let o1 = 128usize;
    let o2 = 256usize;
    let a0: Vec<f32> = (0..r0 * in_dim)
        .map(|i| (i as f32 * 0.011).sin() * 0.2)
        .collect();
    let a1: Vec<f32> = (0..r1 * in_dim)
        .map(|i| (i as f32 * 0.017).cos() * 0.2)
        .collect();
    let a2: Vec<f32> = (0..r2 * in_dim)
        .map(|i| (i as f32 * 0.023).sin() * 0.2)
        .collect();
    let mut a_packed = a0.clone();
    a_packed.extend_from_slice(&a1);
    a_packed.extend_from_slice(&a2);
    let b0: Vec<f32> = (0..o0 * r0)
        .map(|i| (i as f32 * 0.013).cos() * 0.2)
        .collect();
    let b1: Vec<f32> = (0..o1 * r1)
        .map(|i| (i as f32 * 0.019).sin() * 0.2)
        .collect();
    let b2: Vec<f32> = (0..o2 * r2)
        .map(|i| (i as f32 * 0.029).cos() * 0.2)
        .collect();
    let x: Vec<f32> = (0..batch * in_dim)
        .map(|i| (i as f32 * 0.031).sin() * 0.5)
        .collect();

    let (g_ap, ap_r) = pack_lora_words(&a_packed, dt);
    let (g_b0, b0_r) = pack_lora_words(&b0, dt);
    let (g_b1, b1_r) = pack_lora_words(&b1, dt);
    let (g_b2, b2_r) = pack_lora_words(&b2, dt);
    let gx = dev.create_f32(&x);
    let gh_p = dev.empty_f32(batch * (r0 + r1 + r2));
    let gy0 = dev.zeros_f32(batch * o0);
    let gy1 = dev.zeros_f32(batch * o1);
    let gy2 = dev.zeros_f32(batch * o2);
    lora::lora_shrink(&dev, &g_ap, dt, &gx, &gh_p, batch, r0 + r1 + r2, in_dim);
    lora::lora_packed_expand_3(
        &dev, &g_b0, &g_b1, &g_b2, dt, &gh_p, &gy0, &gy1, &gy2, batch, o0, o1, o2, r0, r1, r2,
        1.25, 0.75, 0.5,
    );
    let a0_r = &ap_r[0..r0 * in_dim];
    let a1_r = &ap_r[r0 * in_dim..(r0 + r1) * in_dim];
    let a2_r = &ap_r[(r0 + r1) * in_dim..];
    let ref_y0: Vec<f32> = dubu_core::core::cpu_matvec_f32(
        &b0_r,
        &dubu_core::core::cpu_matvec_f32(a0_r, &x, r0, in_dim, batch),
        o0,
        r0,
        batch,
    )
    .into_iter()
    .map(|v| v * 1.25)
    .collect();
    let ref_y1: Vec<f32> = dubu_core::core::cpu_matvec_f32(
        &b1_r,
        &dubu_core::core::cpu_matvec_f32(a1_r, &x, r1, in_dim, batch),
        o1,
        r1,
        batch,
    )
    .into_iter()
    .map(|v| v * 0.75)
    .collect();
    let ref_y2: Vec<f32> = dubu_core::core::cpu_matvec_f32(
        &b2_r,
        &dubu_core::core::cpu_matvec_f32(a2_r, &x, r2, in_dim, batch),
        o2,
        r2,
        batch,
    )
    .into_iter()
    .map(|v| v * 0.5)
    .collect();
    assert!(max_abs_diff(&dev.read_f32(&gy0).unwrap(), &ref_y0) < 2e-2);
    assert!(max_abs_diff(&dev.read_f32(&gy1).unwrap(), &ref_y1) < 2e-2);
    assert!(max_abs_diff(&dev.read_f32(&gy2).unwrap(), &ref_y2) < 2e-2);

    // 3. Heterogeneous Punica BGMV across 4 slots (adapter0, base-only, adapter1, adapter0)
    let b0_bgm: Vec<f32> = (0..o1 * r0)
        .map(|i| (i as f32 * 0.015).cos() * 0.2)
        .collect();
    let (g_b0_bgm, b0_bgm_r) = pack_lora_words(&b0_bgm, dt);
    let _ = g_b0_bgm;
    let mut pool_a_raw = a0.clone();
    pool_a_raw.extend_from_slice(&a1);
    let mut pool_b_raw = b0_bgm.clone();
    pool_b_raw.extend_from_slice(&b1);
    let (g_pool_a, _) = pack_lora_words(&pool_a_raw, dt);
    let (g_pool_b, _) = pack_lora_words(&pool_b_raw, dt);
    let g_a_off = dev.create_u32(&[0, 0, (r0 * in_dim) as u32, 0]);
    let g_b_off = dev.create_u32(&[0, 0, (o1 * r0) as u32, 0]);
    let g_sr = dev.create_u32(&[r0 as u32, 0, r1 as u32, r0 as u32]);
    let g_sc = dev.create_f32(&[1.0, 0.0, 2.0, 0.5]);
    let gy_bgm = dev.zeros_f32(batch * o1);
    lora::lora_bgmv_batch(
        &dev, &g_pool_a, dt, &g_pool_b, dt, &gx, &gy_bgm, &g_a_off, &g_b_off, &g_sr, &g_sc, batch,
        in_dim, o1,
    );
    let got_bgm = dev.read_f32(&gy_bgm).unwrap();
    let r_s0 = dubu_core::core::cpu_matvec_f32(
        &b0_bgm_r,
        &dubu_core::core::cpu_matvec_f32(a0_r, &x[..in_dim], r0, in_dim, 1),
        o1,
        r0,
        1,
    );
    let r_s2: Vec<f32> = dubu_core::core::cpu_matvec_f32(
        &b1_r,
        &dubu_core::core::cpu_matvec_f32(a1_r, &x[2 * in_dim..3 * in_dim], r1, in_dim, 1),
        o1,
        r1,
        1,
    )
    .into_iter()
    .map(|v| v * 2.0)
    .collect();
    let r_s3: Vec<f32> = dubu_core::core::cpu_matvec_f32(
        &b0_bgm_r,
        &dubu_core::core::cpu_matvec_f32(a0_r, &x[3 * in_dim..4 * in_dim], r0, in_dim, 1),
        o1,
        r0,
        1,
    )
    .into_iter()
    .map(|v| v * 0.5)
    .collect();
    assert!(max_abs_diff(&got_bgm[..o1], &r_s0) < 2e-2);
    assert!(max_abs_diff(&got_bgm[o1..2 * o1], &vec![0.0; o1]) < 1e-6);
    assert!(max_abs_diff(&got_bgm[2 * o1..3 * o1], &r_s2) < 2e-2);
    assert!(max_abs_diff(&got_bgm[3 * o1..4 * o1], &r_s3) < 2e-2);

    // 4. MoE routed top-k fused LoRA (sum_weighted_out = true)
    let n_exp = 4usize;
    let k_used = 2usize;
    let r_m = 8usize;
    let moe_in = 64usize;
    let moe_out = 128usize;
    let a3d: Vec<f32> = (0..n_exp * r_m * moe_in)
        .map(|i| ((i as f32) * 0.017).sin() * 0.2)
        .collect();
    let b3d: Vec<f32> = (0..n_exp * moe_out * r_m)
        .map(|i| ((i as f32) * 0.023).cos() * 0.2)
        .collect();
    let (ga3, a3_r) = pack_lora_words(&a3d, dt);
    let (gb3, b3_r) = pack_lora_words(&b3d, dt);
    let x_m: Vec<f32> = (0..2 * moe_in)
        .map(|i| ((i as f32) * 0.04).sin() * 0.5)
        .collect();
    let t_idx = vec![1u32, 3, 0, 2];
    let t_w = vec![0.7f32, 0.3, 0.8, 0.2];
    let gx_m = dev.create_f32(&x_m);
    let gt_idx = dev.create_u32(&t_idx);
    let gt_w = dev.create_f32(&t_w);
    let gy_m = dev.zeros_f32(2 * moe_out);
    lora::lora_moe_topk_fused(
        &dev, &ga3, dt, &gb3, dt, &gx_m, &gt_idx, &gt_w, &gy_m, 2, moe_in, moe_out, r_m, k_used,
        1.5, false, true,
    );
    let got_m = dev.read_f32(&gy_m).unwrap();
    let mut ref_m = vec![0.0f32; 2 * moe_out];
    for t in 0..2usize {
        for s in 0..k_used {
            let ex = t_idx[t * k_used + s] as usize;
            let w = t_w[t * k_used + s] * 1.5;
            let h_c = dubu_core::core::cpu_matvec_f32(
                &a3_r[ex * r_m * moe_in..(ex + 1) * r_m * moe_in],
                &x_m[t * moe_in..(t + 1) * moe_in],
                r_m,
                moe_in,
                1,
            );
            let y_c = dubu_core::core::cpu_matvec_f32(
                &b3_r[ex * moe_out * r_m..(ex + 1) * moe_out * r_m],
                &h_c,
                moe_out,
                r_m,
                1,
            );
            for c in 0..moe_out {
                ref_m[t * moe_out + c] += y_c[c] * w;
            }
        }
    }
    assert!(max_abs_diff(&got_m, &ref_m) < 2e-2);

    // 5. Qwen4-35B dimension parity: Naive vs FusedWave32 vs BGMV
    for &(in_d, out_d, y_str) in &[
        (2048usize, 2048usize, 2048usize),
        (2048usize, 12288usize, 12352usize),
    ] {
        let r_q = 16usize;
        let a_q: Vec<f32> = (0..r_q * in_d)
            .map(|i| (((i * 13 + 7) % 101) as f32 - 50.0) * 0.004)
            .collect();
        let b_q: Vec<f32> = (0..out_d * r_q)
            .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.004)
            .collect();
        let x_q: Vec<f32> = (0..in_d)
            .map(|i| ((i as f32) * 0.017).sin() * 0.8)
            .collect();
        let y_base: Vec<f32> = (0..y_str)
            .map(|i| ((i as f32) * 0.023).cos() * 0.3)
            .collect();
        let (ga_q, _) = pack_lora_words(&a_q, lora::LoraGpuDtype::F16);
        let (gb_q, _) = pack_lora_words(&b_q, lora::LoraGpuDtype::F16);
        let gx_q = dev.create_f32(&x_q);
        let gh_q = dev.empty_f32(r_q);

        let gy_naive = dev.create_f32(&y_base);
        lora::lora_shrink(
            &dev,
            &ga_q,
            lora::LoraGpuDtype::F16,
            &gx_q,
            &gh_q,
            1,
            r_q,
            in_d,
        );
        lora::lora_expand_add_strided(
            &dev,
            &gb_q,
            lora::LoraGpuDtype::F16,
            &gh_q,
            &gy_naive,
            1,
            out_d,
            y_str,
            r_q,
            0,
            r_q,
            2.0,
        );
        let ref_naive = dev.read_f32(&gy_naive).unwrap();

        let gy_fused = dev.create_f32(&y_base);
        lora::lora_fused_apply_y_strided(
            &dev,
            &ga_q,
            lora::LoraGpuDtype::F16,
            &gb_q,
            lora::LoraGpuDtype::F16,
            &gx_q,
            &gh_q,
            &gy_fused,
            1,
            in_d,
            out_d,
            y_str,
            r_q,
            2.0,
        );
        let diff_fused = max_abs_diff(&dev.read_f32(&gy_fused).unwrap(), &ref_naive);
        assert!(
            diff_fused < 1e-4,
            "qwen4 dims naive vs fused in={in_d} out={out_d}: diff={diff_fused}"
        );

        let gy_bgm = dev.create_f32(&y_base);
        let g0 = dev.create_u32(&[0u32]);
        let gr_q = dev.create_u32(&[r_q as u32]);
        let gs_q = dev.create_f32(&[2.0f32]);
        lora::lora_bgmv_batch_y_strided(
            &dev,
            &ga_q,
            lora::LoraGpuDtype::F16,
            &gb_q,
            lora::LoraGpuDtype::F16,
            &gx_q,
            &gy_bgm,
            &g0,
            &g0,
            &gr_q,
            &gs_q,
            1,
            in_d,
            out_d,
            y_str,
        );
        let diff_bgm = max_abs_diff(&dev.read_f32(&gy_bgm).unwrap(), &ref_naive);
        assert!(
            diff_bgm < 1e-4,
            "qwen4 dims naive vs bgmv in={in_d} out={out_d}: diff={diff_bgm}"
        );
    }
}
