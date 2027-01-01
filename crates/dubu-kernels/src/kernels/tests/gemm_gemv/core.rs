use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{
    DType, dequantize_row, f32_to_f16_bits, quantize_q4_0_row, quantize_q4_k_row,
    quantize_q8_0_row, repack_q4_0, repack_q4_k, repack_q8_0,
};

#[test]
fn gpu_rms_norm_and_fused_add() {
    let dev = test_device();
    let rows = 3;
    let cols = 512;
    let eps = 1e-5f32;
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();
    let delta: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.023).cos() * 0.5)
        .collect();
    let w: Vec<f32> = (0..cols)
        .map(|i| 0.8 + 0.4 * ((i as f32) * 0.01).sin())
        .collect();

    let gx = dev.create_f32(&x);
    let gw = dev.create_f32(&w);
    let gout = dev.empty_f32(rows * cols);
    norm::rms_norm(&dev, &gx, &gw, &gout, rows, cols, eps);
    let gpu_out = dev.read_f32(&gout).unwrap();

    for r in 0..rows {
        let slice = &x[r * cols..(r + 1) * cols];
        let ss: f32 = slice.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let inv = 1.0 / (ss + eps).sqrt();
        let expected: Vec<f32> = slice
            .iter()
            .zip(w.iter())
            .map(|(v, wt)| v * inv * wt)
            .collect();
        let err = max_abs_diff(&gpu_out[r * cols..(r + 1) * cols], &expected);
        assert!(err < 1e-4, "rms_norm err={err}");
    }

    let gres = dev.create_f32(&x);
    let gdelta = dev.create_f32(&delta);
    let gnormed = dev.empty_f32(rows * cols);
    norm::fused_add_rms_norm(&dev, &gres, &gdelta, &gw, &gnormed, rows, cols, eps);
    let gpu_res = dev.read_f32(&gres).unwrap();
    let gpu_normed = dev.read_f32(&gnormed).unwrap();
    for r in 0..rows {
        let sum_row: Vec<f32> = x[r * cols..(r + 1) * cols]
            .iter()
            .zip(delta[r * cols..(r + 1) * cols].iter())
            .map(|(a, b)| a + b)
            .collect();
        let ss: f32 = sum_row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let inv = 1.0 / (ss + eps).sqrt();
        let expected: Vec<f32> = sum_row
            .iter()
            .zip(w.iter())
            .map(|(v, wt)| v * inv * wt)
            .collect();
        assert!(max_abs_diff(&gpu_res[r * cols..(r + 1) * cols], &sum_row) < 1e-5);
        assert!(max_abs_diff(&gpu_normed[r * cols..(r + 1) * cols], &expected) < 1e-4);
    }
}

#[test]
fn gpu_fused_swiglu_and_softmax() {
    let dev = test_device();
    let n = 512;
    let gate: Vec<f32> = (0..n).map(|i| ((i as f32) - 256.0) * 0.02).collect();
    let up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).cos()).collect();
    let g_gate = dev.create_f32(&gate);
    let g_up = dev.create_f32(&up);
    let g_out = dev.empty_f32(n);
    activation::fused_swiglu(&dev, &g_gate, &g_up, &g_out, n);
    let gpu_out = dev.read_f32(&g_out).unwrap();
    let cpu_out: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    assert!(max_abs_diff(&gpu_out, &cpu_out) < 1e-4);

    // Pack -> unpack BF16 pairs roundtrip
    let bf16_buf = dev.empty_u32(n / 2);
    let rt_buf = dev.empty_f32(n);
    quant::pack_f32_to_bf16_u32(&dev, &g_gate, &bf16_buf, n);
    quant::unpack_bf16_u32_to_f32(&dev, &bf16_buf, &rt_buf, n);
    let gpu_rt = dev.read_f32(&rt_buf).unwrap();
    assert!(max_abs_diff(&gpu_rt, &gate) < 5e-2);

    let g_sm = dev.empty_f32(n);
    activation::softmax_rows(&dev, &g_gate, &g_sm, 2, 256);
    let gpu_sm = dev.read_f32(&g_sm).unwrap();
    for r in 0..2 {
        let row = &gate[r * 256..(r + 1) * 256];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let expected: Vec<f32> = exps.iter().map(|e| e / sum).collect();
        assert!(max_abs_diff(&gpu_sm[r * 256..(r + 1) * 256], &expected) < 1e-5);
    }
}

#[test]
fn gpu_gemv_all_dtypes_and_ksplit() {
    let dev = test_device();
    let rows = 32;
    let cols = 512;
    let batch = 3;
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.011).sin() * 0.7)
        .collect();
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| ((i as f32) * 0.031).cos() * 0.5)
        .collect();

    let gx = dev.create_f32(&x);
    let gout = dev.empty_f32(batch * rows);

    // 1. F32 GEMV
    let gw_f32 = dev.create_f32(&w_f32);
    gemv::gemv_f32(&dev, &gw_f32, &gx, &gout, rows, cols, batch);
    let gpu_f32 = dev.read_f32(&gout).unwrap();
    let mut cpu_f32 = vec![0.0f32; batch * rows];
    for b in 0..batch {
        for r in 0..rows {
            cpu_f32[b * rows + r] = w_f32[r * cols..(r + 1) * cols]
                .iter()
                .zip(x[b * cols..(b + 1) * cols].iter())
                .map(|(a, c)| a * c)
                .sum();
        }
    }
    assert!(max_abs_diff(&gpu_f32, &cpu_f32) < 1e-3, "f32 gemv mismatch");

    // 2. F16 packed GEMV
    let w_f16_u32: Vec<u32> = w_f32
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| (f32_to_f16_bits(c[0]) as u32) | ((f32_to_f16_bits(c[1]) as u32) << 16))
        .collect();
    let gw_f16 = dev.create_u32(&w_f16_u32);
    gemv::gemv_f16_packed(&dev, &gw_f16, &gx, &gout, rows, cols, batch);
    let gpu_f16 = dev.read_f32(&gout).unwrap();
    assert!(max_abs_diff(&gpu_f16, &cpu_f32) < 5e-2, "f16 gemv mismatch");

    // 3. Q4_K Direct vs Q4_K SoA (ksplit=1 and ksplit=2)
    let mut raw_q4k = Vec::new();
    for r in 0..rows {
        raw_q4k.extend_from_slice(&quantize_q4_k_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
    }
    let mut deq_q4k = vec![0.0f32; rows * cols];
    let rb = DType::Q4_K.row_bytes(cols).unwrap();
    for r in 0..rows {
        dequantize_row(
            DType::Q4_K,
            &raw_q4k[r * rb..(r + 1) * rb],
            &mut deq_q4k[r * cols..(r + 1) * cols],
        )
        .unwrap();
    }
    let mut cpu_q4k = vec![0.0f32; batch * rows];
    for b in 0..batch {
        for r in 0..rows {
            cpu_q4k[b * rows + r] = deq_q4k[r * cols..(r + 1) * cols]
                .iter()
                .zip(x[b * cols..(b + 1) * cols].iter())
                .map(|(a, c)| a * c)
                .sum();
        }
    }

    let g_raw_q4k = dev.create_u32_from_bytes(&raw_q4k);
    gemv::gemv_q4k_direct(&dev, &g_raw_q4k, &gx, &gout, rows, cols, batch);
    let gpu_direct = dev.read_f32(&gout).unwrap();
    assert!(
        max_abs_diff(&gpu_direct, &cpu_q4k) < 5e-2,
        "q4k direct mismatch: {}",
        max_abs_diff(&gpu_direct, &cpu_q4k)
    );

    let rep_q4k = repack_q4_k(&raw_q4k, rows, cols).unwrap();
    let g_qs = dev.create_u32(&rep_q4k.qs);
    let g_sm = dev.create_u32(&rep_q4k.scales_mins);
    gemv::gemv_q4k_soa(&dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, batch, 1);
    let gpu_soa1 = dev.read_f32(&gout).unwrap();
    assert!(
        max_abs_diff(&gpu_soa1, &cpu_q4k) < 5e-2,
        "q4k soa ksplit=1 mismatch"
    );
    gemv::gemv_q4k_soa_row_pair(&dev, &g_qs, &g_sm, &gx, &gout, rows, cols, batch);
    let gpu_rp = dev.read_f32(&gout).unwrap();
    assert!(
        max_abs_diff(&gpu_rp, &cpu_q4k) < 5e-2,
        "q4k soa row-pair mismatch: {}",
        max_abs_diff(&gpu_rp, &cpu_q4k)
    );

    let partial = dev.empty_f32(batch * rows * 2);
    gemv::gemv_q4k_soa(
        &dev,
        &g_qs,
        &g_sm,
        &gx,
        &gout,
        Some(&partial),
        rows,
        cols,
        batch,
        2,
    );
    let gpu_soa2 = dev.read_f32(&gout).unwrap();
    assert!(
        max_abs_diff(&gpu_soa2, &cpu_q4k) < 5e-2,
        "q4k soa ksplit=2 mismatch"
    );

    // 4. Q8_0 SoA and Q4_0 SoA GEMV
    let mut raw_q8 = Vec::new();
    let mut raw_q4_0 = Vec::new();
    for r in 0..rows {
        raw_q8.extend_from_slice(&quantize_q8_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
        raw_q4_0.extend_from_slice(&quantize_q4_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
    }
    let rep8 = repack_q8_0(&raw_q8, rows, cols).unwrap();
    let g8_q = dev.create_u32(&rep8.qs);
    let g8_s = dev.create_u32(&rep8.scales);
    gemv::gemv_q8_0_soa(
        &dev,
        &g8_q,
        &g8_s,
        &gx,
        &gout,
        rows,
        cols,
        rep8.scales_per_row_u32,
        batch,
    );
    let gpu_q8 = dev.read_f32(&gout).unwrap();
    assert!(
        max_abs_diff(&gpu_q8, &cpu_f32) < 0.25,
        "q8_0 soa gemv mismatch"
    );

    let rep4 = repack_q4_0(&raw_q4_0, rows, cols).unwrap();
    let g4_q = dev.create_u32(&rep4.qs);
    let g4_s = dev.create_u32(&rep4.scales);
    gemv::gemv_q4_0_soa(
        &dev,
        &g4_q,
        &g4_s,
        &gx,
        &gout,
        rows,
        cols,
        rep4.scales_per_row_u32,
        batch,
    );
    let gpu_q4_0 = dev.read_f32(&gout).unwrap();
    assert!(
        max_abs_diff(&gpu_q4_0, &cpu_f32) < 1.0,
        "q4_0 soa gemv mismatch"
    );
}

#[test]
fn gpu_gemm_prefill_matches_cpu() {
    let dev = test_device();
    let batch = 20;
    let rows = 36;
    let cols = 256;
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.013).sin() * 0.4)
        .collect();
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| ((i as f32) * 0.019).cos() * 0.6)
        .collect();
    let mut raw_q4k = Vec::new();
    for r in 0..rows {
        raw_q4k.extend_from_slice(&quantize_q4_k_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
    }
    let mut deq = vec![0.0f32; rows * cols];
    let rb = DType::Q4_K.row_bytes(cols).unwrap();
    for r in 0..rows {
        dequantize_row(
            DType::Q4_K,
            &raw_q4k[r * rb..(r + 1) * rb],
            &mut deq[r * cols..(r + 1) * cols],
        )
        .unwrap();
    }
    let mut cpu_out = vec![0.0f32; batch * rows];
    for b in 0..batch {
        for r in 0..rows {
            cpu_out[b * rows + r] = deq[r * cols..(r + 1) * cols]
                .iter()
                .zip(x[b * cols..(b + 1) * cols].iter())
                .map(|(a, c)| a * c)
                .sum();
        }
    }

    let rep = repack_q4_k(&raw_q4k, rows, cols).unwrap();
    let g_qs = dev.create_u32(&rep.qs);
    let g_sm = dev.create_u32(&rep.scales_mins);
    let gx = dev.create_f32(&x);
    let gout = dev.empty_f32(batch * rows);
    gemm::gemm_q4k_soa(&dev, &g_qs, &g_sm, &gx, &gout, batch, rows, cols);
    let gpu_out = dev.read_f32(&gout).unwrap();
    assert!(max_abs_diff(&gpu_out, &cpu_out) < 5e-2);

    // Non-multiple-of-32 Q4_0 and Q8_0 SoA 32x32x32 prefill GEMM parity check
    let b2 = 35usize;
    let r2 = 67usize;
    let c2 = 128usize;
    let w2: Vec<f32> = (0..r2 * c2)
        .map(|i| ((i as f32) * 0.017).sin() * 0.5)
        .collect();
    let x2: Vec<f32> = (0..b2 * c2)
        .map(|i| ((i as f32) * 0.023).cos() * 0.7)
        .collect();
    let gx2 = dev.create_f32(&x2);

    let mut raw_q4 = Vec::new();
    let mut raw_q8 = Vec::new();
    for r in 0..r2 {
        let row = &w2[r * c2..(r + 1) * c2];
        raw_q4.extend_from_slice(&quantize_q4_0_row(row).unwrap());
        raw_q8.extend_from_slice(&quantize_q8_0_row(row).unwrap());
    }

    let mut deq4 = vec![0.0f32; r2 * c2];
    let rb4 = DType::Q4_0.row_bytes(c2).unwrap();
    for r in 0..r2 {
        dequantize_row(
            DType::Q4_0,
            &raw_q4[r * rb4..(r + 1) * rb4],
            &mut deq4[r * c2..(r + 1) * c2],
        )
        .unwrap();
    }
    let mut cpu4 = vec![0.0f32; b2 * r2];
    for b in 0..b2 {
        for r in 0..r2 {
            cpu4[b * r2 + r] = deq4[r * c2..(r + 1) * c2]
                .iter()
                .zip(x2[b * c2..(b + 1) * c2].iter())
                .map(|(a, c)| a * c)
                .sum();
        }
    }
    let rep4 = repack_q4_0(&raw_q4, r2, c2).unwrap();
    let gqs4 = dev.create_u32(&rep4.qs);
    let gsc4 = dev.create_u32(&rep4.scales);
    let go4 = dev.empty_f32(b2 * r2);
    gemm::gemm_q4_0_soa(
        &dev,
        &gqs4,
        &gsc4,
        &gx2,
        &go4,
        b2,
        r2,
        c2,
        rep4.scales_per_row_u32,
    );
    let go4_diff = max_abs_diff(&dev.read_f32(&go4).unwrap(), &cpu4);
    assert!(go4_diff < 1e-1, "gemm_q4_0_soa max_abs_diff={go4_diff}");

    let mut deq8 = vec![0.0f32; r2 * c2];
    let rb8 = DType::Q8_0.row_bytes(c2).unwrap();
    for r in 0..r2 {
        dequantize_row(
            DType::Q8_0,
            &raw_q8[r * rb8..(r + 1) * rb8],
            &mut deq8[r * c2..(r + 1) * c2],
        )
        .unwrap();
    }
    let mut cpu8 = vec![0.0f32; b2 * r2];
    for b in 0..b2 {
        for r in 0..r2 {
            cpu8[b * r2 + r] = deq8[r * c2..(r + 1) * c2]
                .iter()
                .zip(x2[b * c2..(b + 1) * c2].iter())
                .map(|(a, c)| a * c)
                .sum();
        }
    }
    let rep8 = repack_q8_0(&raw_q8, r2, c2).unwrap();
    let gqs8 = dev.create_u32(&rep8.qs);
    let gsc8 = dev.create_u32(&rep8.scales);
    let go8 = dev.empty_f32(b2 * r2);
    gemm::gemm_q8_0_soa(
        &dev,
        &gqs8,
        &gsc8,
        &gx2,
        &go8,
        b2,
        r2,
        c2,
        rep8.scales_per_row_u32,
    );
    assert!(max_abs_diff(&dev.read_f32(&go8).unwrap(), &cpu8) < 5e-2);

    // Odd >64 boundary test for 64x64x32 F16Packed, Q4_0, and Q8_0 prefill GEMM
    let b3 = 67usize;
    let r3 = 131usize;
    let c3 = 128usize;
    let w3: Vec<f32> = (0..r3 * c3)
        .map(|i| ((i as f32) * 0.011).cos() * 0.4)
        .collect();
    let x3: Vec<f32> = (0..b3 * c3)
        .map(|i| ((i as f32) * 0.019).sin() * 0.6)
        .collect();
    let gx3 = dev.create_f32(&x3);
    let mut packed_f16 = Vec::with_capacity(r3 * (c3 / 2));
    let mut w3_f16 = vec![0.0f32; r3 * c3];
    for i in 0..(r3 * c3 / 2) {
        let b0 = f32_to_f16_bits(w3[i * 2]);
        let b1 = f32_to_f16_bits(w3[i * 2 + 1]);
        packed_f16.push((b0 as u32) | ((b1 as u32) << 16));
        w3_f16[i * 2] = half::f16::from_bits(b0).to_f32();
        w3_f16[i * 2 + 1] = half::f16::from_bits(b1).to_f32();
    }
    let mut cpu_f16 = vec![0.0f32; b3 * r3];
    for b in 0..b3 {
        for r in 0..r3 {
            cpu_f16[b * r3 + r] = w3_f16[r * c3..(r + 1) * c3]
                .iter()
                .zip(x3[b * c3..(b + 1) * c3].iter())
                .map(|(a, c)| a * c)
                .sum();
        }
    }
    let gf16 = dev.create_u32(&packed_f16);
    let go_f16 = dev.empty_f32(b3 * r3);
    gemm::gemm_f16_packed(&dev, &gf16, &gx3, &go_f16, b3, r3, c3);
    let f16_diff = max_abs_diff(&dev.read_f32(&go_f16).unwrap(), &cpu_f16);
    assert!(f16_diff < 1e-1, "gemm_f16_packed max_abs_diff={f16_diff}");

    // Exercise WMMA 64x128x64 tile sizes + non-multiple tail rows/batches.
    for &(bt, rt, ct) in &[(16usize, 128usize, 64usize), (20usize, 140usize, 128usize)] {
        let wt: Vec<f32> = (0..rt * ct)
            .map(|i| ((i as f32) * 0.013).sin() * 0.3)
            .collect();
        let xt: Vec<f32> = (0..bt * ct)
            .map(|i| ((i as f32) * 0.017).cos() * 0.5)
            .collect();
        let mut packed_wt = Vec::with_capacity(rt * (ct / 2));
        let mut wt_f16 = vec![0.0f32; rt * ct];
        for i in 0..(rt * ct / 2) {
            let h0 = f32_to_f16_bits(wt[i * 2]);
            let h1 = f32_to_f16_bits(wt[i * 2 + 1]);
            packed_wt.push((h0 as u32) | ((h1 as u32) << 16));
            wt_f16[i * 2] = half::f16::from_bits(h0).to_f32();
            wt_f16[i * 2 + 1] = half::f16::from_bits(h1).to_f32();
        }
        let mut cpu_wt = vec![0.0f32; bt * rt];
        for b in 0..bt {
            for r in 0..rt {
                cpu_wt[b * rt + r] = wt_f16[r * ct..(r + 1) * ct]
                    .iter()
                    .zip(xt[b * ct..(b + 1) * ct].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        let gwt = dev.create_u32(&packed_wt);
        let gxt = dev.create_f32(&xt);
        let got = dev.empty_f32(bt * rt);
        gemm::gemm_f16_packed(&dev, &gwt, &gxt, &got, bt, rt, ct);
        let td = max_abs_diff(&dev.read_f32(&got).unwrap(), &cpu_wt);
        assert!(
            td < 2e-1,
            "gemm_f16_packed ({bt},{rt},{ct}) max_abs_diff={td}"
        );
    }

    // gemm_bf16_packed parity (both tiled %32==0 path and fallback cols=48 path)
    for &(bb, rr, cc) in &[(20usize, 64usize, 64usize), (20usize, 64usize, 48usize)] {
        let wb: Vec<f32> = (0..rr * cc)
            .map(|i| ((i as f32) * 0.017).sin() * 0.35)
            .collect();
        let xb: Vec<f32> = (0..bb * cc)
            .map(|i| ((i as f32) * 0.023).cos() * 0.5)
            .collect();
        let mut packed_bf16 = Vec::with_capacity(rr * (cc / 2));
        let mut wb_q = vec![0.0f32; rr * cc];
        for i in 0..(rr * cc / 2) {
            let h0 = half::bf16::from_f32(wb[i * 2]);
            let h1 = half::bf16::from_f32(wb[i * 2 + 1]);
            packed_bf16.push((h0.to_bits() as u32) | ((h1.to_bits() as u32) << 16));
            wb_q[i * 2] = h0.to_f32();
            wb_q[i * 2 + 1] = h1.to_f32();
        }
        let cpu_bf = dubu_core::core::cpu_matvec_f32(&wb_q, &xb, rr, cc, bb);
        let gwb = dev.create_u32(&packed_bf16);
        let gxb = dev.create_f32(&xb);
        let gob = dev.empty_f32(bb * rr);
        gemm::gemm_bf16_packed(&dev, &gwb, &gxb, &gob, bb, rr, cc);
        let bf_diff = max_abs_diff(&dev.read_f32(&gob).unwrap(), &cpu_bf);
        assert!(
            bf_diff < 1e-1,
            "gemm_bf16_packed b={bb} r={rr} c={cc} diff={bf_diff}"
        );
    }
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_q8_prefill_handles_partial_batches() {
    let dev = crate::kernels::Device::init(BackendPreference::Cpu).unwrap();
    let (rows, cols, batch) = (67, 128, 2 * gemv::MAX_GEMV_BATCH + 1);
    let mut raw = Vec::new();
    let mut expected = vec![0.0; rows * batch];
    for r in 0..rows {
        let row: Vec<f32> = (0..cols).map(|c| (r + c) as f32).collect();
        let bytes = quantize_q8_0_row(&row).unwrap();
        let mut decoded = vec![0.0; cols];
        dequantize_row(DType::Q8_0, &bytes, &mut decoded).unwrap();
        for b in 0..batch {
            expected[b * rows + r] = decoded[b];
        }
        raw.extend_from_slice(&bytes);
    }
    let packed = repack_q8_0(&raw, rows, cols).unwrap();
    let mut input = vec![0.0; batch * cols];
    for b in 0..batch {
        input[b * cols + b] = 1.0;
    }
    let out = dev.empty_f32(batch * rows);
    gemm::gemm_q8_0_soa(
        &dev,
        &dev.create_u32(&packed.qs),
        &dev.create_u32(&packed.scales),
        &dev.create_f32(&input),
        &out,
        batch,
        rows,
        cols,
        packed.scales_per_row_u32,
    );
    assert!(max_abs_diff(&dev.read_f32(&out).unwrap(), &expected) < 1e-4);
}

#[test]
fn gpu_single_lane_argmax_strides_over_all_cubes_and_ties() {
    let mut dev = test_device();
    dev.max_units_per_cube = 1;
    dev.profile.plane_dim = 1;
    let len = 4099;
    let mut logits = vec![-1.0; 2 * len];
    logits[4098] = 3.0;
    logits[len + 31] = 5.0;
    logits[len + 4095] = 5.0;
    let input = dev.create_f32(&logits);
    let values = dev.empty_f32(2 * sampling::ARGMAX_MAX_STAGE1_CUBES);
    let indices = dev.empty_u32(2 * sampling::ARGMAX_MAX_STAGE1_CUBES);
    let result = dev.empty_u32(2);
    sampling::argmax_f32_batch_with_scratch(&dev, &input, &values, &indices, &result, 2, len);
    assert_eq!(dev.read_u32(&result).unwrap(), [4098, 31]);
}

#[test]
fn gpu_embedding_and_argmax() {
    let dev = test_device();
    let vocab = 128usize;
    let hidden = 256usize;
    let mut table = Vec::with_capacity(vocab * hidden);
    for i in 0..vocab * hidden {
        table.push(((i as f32) * 0.021).sin());
    }
    let g_table = dev.create_f32(&table);
    let g_toks = dev.create_u32(&[5, 42]);
    let g_out = dev.empty_f32(2 * hidden);
    embedding::embedding_f32(&dev, &g_table, &g_toks, &g_out, 2, hidden);
    let gpu_emb = dev.read_f32(&g_out).unwrap();
    assert!(max_abs_diff(&gpu_emb[..hidden], &table[5 * hidden..6 * hidden]) < 1e-6);
    assert!(max_abs_diff(&gpu_emb[hidden..], &table[42 * hidden..43 * hidden]) < 1e-6);

    let mut logits = vec![-1.0f32; 1024];
    logits[777] = 9.5;
    let g_logits = dev.create_f32(&logits);
    let g_idx = dev.empty_u32(1);
    sampling::argmax_f32(&dev, &g_logits, &g_idx, logits.len());
    let idx = dev.read_u32(&g_idx).unwrap();
    assert_eq!(idx[0], 777);

    // Two-stage parallel batched argmax over large vocab rows
    let v_len = 65_537usize;
    let batch_n = 3usize;
    let mut b_logits = vec![-5.0f32; batch_n * v_len];
    let expected_ids = [12_345u32, 65_536u32, 3u32];
    for (r, &eid) in expected_ids.iter().enumerate() {
        b_logits[r * v_len + (eid as usize)] = 12.5;
    }
    let g_blogits = dev.create_f32(&b_logits);
    let s1_v = dev.empty_f32(batch_n * sampling::ARGMAX_MAX_STAGE1_CUBES);
    let s1_i = dev.empty_u32(batch_n * sampling::ARGMAX_MAX_STAGE1_CUBES);
    let g_bout = dev.empty_u32(batch_n);
    sampling::argmax_f32_batch_with_scratch(
        &dev, &g_blogits, &s1_v, &s1_i, &g_bout, batch_n, v_len,
    );
    assert_eq!(dev.read_u32(&g_bout).unwrap(), expected_ids);

    // GPU Gumbel-max sampling should concentrate heavily on dominant logit
    let mut sharp = vec![-30.0f32; v_len];
    sharp[42_000] = 20.0;
    let g_sharp = dev.create_f32(&sharp);
    let g_out1 = dev.empty_u32(1);
    sampling::sample_gumbel_argmax_f32(&dev, &g_sharp, &s1_v, &s1_i, &g_out1, v_len, 0.8, 12345);
    assert_eq!(dev.read_u32(&g_out1).unwrap()[0], 42_000);

    // Atomic-free candidate filter extracts exact subset >= max_logit - window
    let mut sparse = vec![-40.0f32; v_len];
    sparse[17] = 10.0;
    sparse[32_001] = 8.0;
    sparse[65_500] = 5.0;
    let g_sparse = dev.create_f32(&sparse);
    let max_pair = dev.empty_u32(2);
    let wg_c = dev.empty_u32(64);
    let wg_o = dev.empty_u32(64);
    let c_tot = dev.empty_u32(1);
    let c_ids = dev.empty_u32(128);
    let c_vals = dev.empty_f32(128);
    let cnt = sampling::filter_top_candidates_f32(
        &dev, &g_sparse, &s1_v, &s1_i, &max_pair, &wg_c, &wg_o, &c_tot, &c_ids, &c_vals, v_len, 6.0,
    )
    .unwrap()
    .expect("should fit in 128 cands");
    assert_eq!(cnt, 3);
    let got_ids = dev.read_u32(&c_ids).unwrap();
    let mut sorted_ids = got_ids[..cnt].to_vec();
    sorted_ids.sort_unstable();
    assert_eq!(sorted_ids, vec![17, 32_001, 65_500]);
}

#[test]
fn gpu_gemm_f32_vec4_and_deltanet_4col_parity() {
    let dev = test_device();

    for &(batch, rows, cols) in &[(64usize, 256usize, 2048usize), (17usize, 33usize, 64usize)] {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.011).sin() * 0.25)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.017).cos() * 0.35)
            .collect();
        let mut cpu_out = vec![0.0f32; batch * rows];
        for t in 0..batch {
            for r in 0..rows {
                cpu_out[t * rows + r] = w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x[t * cols..(t + 1) * cols].iter())
                    .map(|(a, b)| a * b)
                    .sum();
            }
        }
        let gw = dev.create_f32(&w);
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);
        gemm::gemm_f32(&dev, &gw, &gx, &gout, batch, rows, cols);
        let gpu_out = dev.read_f32(&gout).unwrap();
        let diff = max_abs_diff(&gpu_out, &cpu_out);
        assert!(diff < 1e-3, "gemm_f32 ({batch},{rows},{cols}) diff={diff}");
    }

    if dev.profile.plane_dim == 64 {
        for &batch in &[24usize, 48usize, 53usize] {
            let nkh = 2usize;
            let nvh = 4usize;
            let dk = 128usize;
            let dv = 32usize;
            let q_scale = 1.0f32 / (dk as f32).sqrt();
            let q: Vec<f32> = (0..batch * nkh * dk)
                .map(|i| ((i as f32) * 0.013).sin() * 0.2)
                .collect();
            let k: Vec<f32> = (0..batch * nkh * dk)
                .map(|i| ((i as f32) * 0.019).cos() * 0.2)
                .collect();
            let v: Vec<f32> = (0..batch * nvh * dv)
                .map(|i| ((i as f32) * 0.023).sin() * 0.4)
                .collect();
            let ba: Vec<f32> = (0..batch * 2 * nvh)
                .map(|i| ((i as f32) * 0.07).cos() * 0.5)
                .collect();
            let dt: Vec<f32> = (0..nvh).map(|i| (i as f32) * 0.1 - 0.2).collect();
            let ssm_a: Vec<f32> = (0..nvh).map(|i| -0.05 - (i as f32) * 0.02).collect();

            let g_q = dev.create_f32(&q);
            let g_k = dev.create_f32(&k);
            let g_v = dev.create_f32(&v);
            let g_ba = dev.create_f32(&ba);
            let g_dt = dev.create_f32(&dt);
            let g_sa = dev.create_f32(&ssm_a);
            let g_b_tmp = dev.empty_f32(batch * nvh);
            let g_g_tmp = dev.empty_f32(batch * nvh);
            let s_ref = dev.zeros_f32(nvh * dk * dv);
            let o_ref = dev.empty_f32(batch * nvh * dv);
            deltanet::gated_delta_rule_step_fused_gates(
                &dev, &g_q, &g_k, &g_v, &g_ba, &g_dt, &g_sa, &s_ref, &o_ref, batch, nkh, nvh, dk,
                dv, q_scale,
            );

            let s_new = dev.zeros_f32(nvh * dk * dv);
            let o_new = dev.empty_f32(batch * nvh * dv);
            deltanet::gated_delta_rule_prefill_4col(
                &dev, &g_q, &g_k, &g_v, &g_ba, &g_dt, &g_sa, &g_b_tmp, &g_g_tmp, &s_new, &o_new,
                batch, nkh, nvh, dk, dv, q_scale,
            );
            let r_out = dev.read_f32(&o_ref).unwrap();
            let n_out = dev.read_f32(&o_new).unwrap();
            let r_st = dev.read_f32(&s_ref).unwrap();
            let n_st = dev.read_f32(&s_new).unwrap();
            assert!(
                max_abs_diff(&n_out, &r_out) < 1e-4,
                "deltanet chunk/4col batch={batch} out diff={}",
                max_abs_diff(&n_out, &r_out)
            );
            assert!(
                max_abs_diff(&n_st, &r_st) < 1e-4,
                "deltanet chunk/4col batch={batch} state diff={}",
                max_abs_diff(&n_st, &r_st)
            );
        }
    }
}

#[test]
fn embedding_q8_0_soa_sharded_parity() {
    let dev = test_device();
    let hidden = 64usize;
    let local_vocab = 16usize;
    let vocab_offset = 10usize;
    let nb = hidden / 32;
    let mut raw_q8 = Vec::with_capacity(local_vocab * nb * 34);
    for row in 0..local_vocab {
        for b in 0..nb {
            let d = 0.02 + ((row * nb + b) % 7) as f32 * 0.005;
            raw_q8.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for i in 0..32usize {
                let q = (((row * 13 + b * 17 + i * 7) % 127) as i8) - 63;
                raw_q8.push(q as u8);
            }
        }
    }
    let rep = dubu_core::core::repack_q8_0(&raw_q8, local_vocab, hidden).unwrap();
    let mut cpu_rows = vec![0.0f32; local_vocab * hidden];
    let rb = DType::Q8_0.row_bytes(hidden).unwrap();
    for r in 0..local_vocab {
        dubu_core::core::dequantize_q8_0_row(
            &raw_q8[r * rb..(r + 1) * rb],
            &mut cpu_rows[r * hidden..(r + 1) * hidden],
        )
        .unwrap();
    }
    let g_qs = dev.create_u32(&rep.qs);
    let g_sc = dev.create_u32(&rep.scales);

    // batch=1 in-shard and out-of-shard
    let g_out1 = dev.empty_f32(hidden);
    embedding::embedding_q8_0_soa_sharded_single(
        &dev,
        &g_qs,
        &g_sc,
        (vocab_offset + 5) as u32,
        &g_out1,
        hidden,
        hidden / 4,
        nb / 2,
        vocab_offset,
        local_vocab,
    );
    let v1 = dev.read_f32(&g_out1).unwrap();
    assert!(max_abs_diff(&v1, &cpu_rows[5 * hidden..6 * hidden]) < 1e-4);

    embedding::embedding_q8_0_soa_sharded_single(
        &dev,
        &g_qs,
        &g_sc,
        2,
        &g_out1,
        hidden,
        hidden / 4,
        nb / 2,
        vocab_offset,
        local_vocab,
    );
    let v1_oob = dev.read_f32(&g_out1).unwrap();
    assert!(max_abs_diff(&v1_oob, &vec![0.0f32; hidden]) < 1e-6);

    // batch=3 mixing out-of-shard + in-shard
    let ids = [
        3u32,
        (vocab_offset + 12) as u32,
        (vocab_offset + local_vocab) as u32,
    ];
    let g_ids = dev.create_u32(&ids);
    let g_out3 = dev.empty_f32(3 * hidden);
    embedding::embedding_q8_0_soa_sharded(
        &dev,
        &g_qs,
        &g_sc,
        &g_ids,
        &g_out3,
        3,
        hidden,
        hidden / 4,
        nb / 2,
        vocab_offset,
        local_vocab,
    );
    let v3 = dev.read_f32(&g_out3).unwrap();
    assert!(max_abs_diff(&v3[..hidden], &vec![0.0f32; hidden]) < 1e-6);
    assert!(max_abs_diff(&v3[hidden..2 * hidden], &cpu_rows[12 * hidden..13 * hidden]) < 1e-4);
    assert!(max_abs_diff(&v3[2 * hidden..3 * hidden], &vec![0.0f32; hidden]) < 1e-6);
}
