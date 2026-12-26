use super::common::*;
use crate::core::{
    DType, dequantize_row, f32_to_f16_bits, quantize_q4_0_row, quantize_q4_k_row,
    quantize_q8_0_row, repack_q4_0, repack_q4_k, repack_q8_0,
};
use crate::kernels::*;
use cubecl::prelude::*;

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
        let cpu_bf = crate::core::cpu_matvec_f32(&wb_q, &xb, rr, cc, bb);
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
    let rep = crate::core::repack_q8_0(&raw_q8, local_vocab, hidden).unwrap();
    let mut cpu_rows = vec![0.0f32; local_vocab * hidden];
    let rb = DType::Q8_0.row_bytes(hidden).unwrap();
    for r in 0..local_vocab {
        crate::core::dequantize_q8_0_row(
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
            let h_cpu = crate::core::cpu_matvec_f32(&a_r, &x_h, r, in_dim, batch);
            let d_cpu = crate::core::cpu_matvec_f32(&b_r, &h_cpu, out_dim, r, batch);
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
    let ref_y0: Vec<f32> = crate::core::cpu_matvec_f32(
        &b0_r,
        &crate::core::cpu_matvec_f32(a0_r, &x, r0, in_dim, batch),
        o0,
        r0,
        batch,
    )
    .into_iter()
    .map(|v| v * 1.25)
    .collect();
    let ref_y1: Vec<f32> = crate::core::cpu_matvec_f32(
        &b1_r,
        &crate::core::cpu_matvec_f32(a1_r, &x, r1, in_dim, batch),
        o1,
        r1,
        batch,
    )
    .into_iter()
    .map(|v| v * 0.75)
    .collect();
    let ref_y2: Vec<f32> = crate::core::cpu_matvec_f32(
        &b2_r,
        &crate::core::cpu_matvec_f32(a2_r, &x, r2, in_dim, batch),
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
    let r_s0 = crate::core::cpu_matvec_f32(
        &b0_bgm_r,
        &crate::core::cpu_matvec_f32(a0_r, &x[..in_dim], r0, in_dim, 1),
        o1,
        r0,
        1,
    );
    let r_s2: Vec<f32> = crate::core::cpu_matvec_f32(
        &b1_r,
        &crate::core::cpu_matvec_f32(a1_r, &x[2 * in_dim..3 * in_dim], r1, in_dim, 1),
        o1,
        r1,
        1,
    )
    .into_iter()
    .map(|v| v * 2.0)
    .collect();
    let r_s3: Vec<f32> = crate::core::cpu_matvec_f32(
        &b0_bgm_r,
        &crate::core::cpu_matvec_f32(a0_r, &x[3 * in_dim..4 * in_dim], r0, in_dim, 1),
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
            let h_c = crate::core::cpu_matvec_f32(
                &a3_r[ex * r_m * moe_in..(ex + 1) * r_m * moe_in],
                &x_m[t * moe_in..(t + 1) * moe_in],
                r_m,
                moe_in,
                1,
            );
            let y_c = crate::core::cpu_matvec_f32(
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

#[test]
fn gpu_roofline_b5_8_gemv_and_uprog24_parity() {
    let dev = test_device();
    let rows = 128usize;
    let cols = 256usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) * 0.012)
        .collect();

    // 1. Q8_0 x Q8_1 B=5, 8 (gemv_q8_0_q8_1_b5_8_kernel)
    if dev.supports_f16 {
        let mut raw = Vec::new();
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let rb = quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap();
            dequantize_row(DType::Q8_0, &rb, &mut w_deq[r * cols..(r + 1) * cols]).unwrap();
            raw.extend_from_slice(&rb);
        }
        let rep = crate::core::repack_q8_0_bytes(&raw, rows, cols, true).unwrap();
        let g_qs = dev.create_u32_from_vec_u8(rep.qs);
        let g_sc = dev.create_u32_from_vec_u8(rep.scales);
        for &batch in &[5usize, 8] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.029).sin() * 0.5)
                .collect();
            let gx = dev.create_f32(&x);
            let gx_qs = dev.empty_u32((batch * cols / 4).max(4));
            let gx_sc = dev.empty_f32((batch * cols / 32).max(1));
            let gout = dev.empty_f32(batch * rows);
            gemv::quantize_f32_to_q8_1(&dev, &gx, &gx_qs, &gx_sc, batch, cols);
            gemv::gemv_q8_0_q8_1_small_batch(
                &dev,
                &g_qs,
                &g_sc,
                &gx_qs,
                &gx_sc,
                &gout,
                rows,
                cols,
                rep.qs_row_stride_u32 as usize,
                rep.scales_per_row_u32 as usize,
                batch,
            );
            let got = dev.read_f32(&gout).unwrap();
            let exp = crate::core::cpu_matvec_f32(&w_deq, &x, rows, cols, batch);
            let diff = max_abs_diff(&got, &exp);
            assert!(diff < 0.08, "Q8_0xQ8_1 B={batch} diff={diff}");
        }
    }

    // 2. U_PROG24 B=5, 8
    {
        let up = crate::core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut rec = vec![0.0f32; rows * cols];
        for r in 0..rows {
            crate::core::dequantize_uprog24_row(&up, r, &mut rec[r * cols..(r + 1) * cols], false)
                .unwrap();
        }
        let g_hi = dev.create_u32(&up.plane_hi);
        let g_lo = dev.create_u32(&up.plane_lo);
        let g_sc = dev.create_u32(&up.scales);
        for &batch in &[5usize, 8] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.037).cos() * 0.6)
                .collect();
            let mut x_rot = x.clone();
            crate::core::fwht_blocks32(&mut x_rot).unwrap();
            let gx = dev.create_f32(&x_rot);
            let gout = dev.empty_f32(batch * rows);
            quant::gemv_uprog24_batched_b2_8(
                &dev, &g_hi, &g_lo, &g_sc, &gx, &gout, rows, cols, batch,
            );
            let got = dev.read_f32(&gout).unwrap();
            let exp = crate::core::cpu_matvec_f32(&rec, &x, rows, cols, batch);
            let diff = max_abs_diff(&got, &exp);
            assert!(diff < 1e-2, "uprog24 B={batch} diff={diff}");
        }
    }
}

#[cube(launch_unchecked)]
fn cmma8_smoke_kernel(a: &[f32], b: &[f32], out: &mut [f32]) {
    use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};

    let tid = UNIT_POS_X as usize;
    let mut sh_a = Shared::<[half::f16]>::new_slice(64usize);
    let mut sh_b = Shared::<[half::f16]>::new_slice(64usize);
    let mut sh_c = Shared::<[f32]>::new_slice(64usize);

    let mut i = tid;
    while i < 64usize {
        sh_a[i] = half::f16::cast_from(a[i]);
        sh_b[i] = half::f16::cast_from(b[i]);
        i += CUBE_DIM_X as usize;
    }
    sync_cube();

    let c_mat = cmma::Matrix::<f32>::from_value(
        MatrixIdent::Accumulator,
        8usize,
        8usize,
        8usize,
        MatrixLayout::Undefined,
        0.0f32,
    );
    let mut a_mat = unsafe {
        cmma::Matrix::<half::f16>::uninitialized(
            MatrixIdent::A,
            8usize,
            8usize,
            8usize,
            MatrixLayout::RowMajor,
        )
    };
    let mut b_mat = unsafe {
        cmma::Matrix::<half::f16>::uninitialized(
            MatrixIdent::B,
            8usize,
            8usize,
            8usize,
            MatrixLayout::ColMajor,
        )
    };
    cmma::load(&mut a_mat, sh_a.slice(0usize, 64usize), 8u32);
    cmma::load(&mut b_mat, sh_b.slice(0usize, 64usize), 8u32);
    cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
    cmma::store(
        sh_c.slice_mut(0usize, 64usize),
        &c_mat,
        8u32,
        MatrixLayout::RowMajor,
    );
    sync_cube();

    let mut j = tid;
    while j < 64usize {
        out[j] = sh_c[j];
        j += CUBE_DIM_X as usize;
    }
}

#[test]
fn gpu_metal_cmma8_f16_f32_smoke() {
    let dev = test_device();
    if !dev.supports_cmma8_f16_f32 || dev.profile.plane_dim != 32 {
        return;
    }
    // RowMajor A[8,8] * ColMajor B[8,8] (= B_weights[N=8, K=8]^T)
    let a: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
    let b: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();
    let ga = dev.create_f32(&a);
    let gb = dev.create_f32(&b);
    let gout = dev.empty_f32(64);
    unsafe {
        cmma8_smoke_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(32),
            ga.as_arg(),
            gb.as_arg(),
            gout.as_arg(),
        );
    }
    dev.record_launch();
    let got = dev.read_f32(&gout).unwrap();
    let exp = crate::core::cpu_matvec_f32(&b, &a, 8, 8, 8);
    let diff = max_abs_diff(&got, &exp);
    assert!(diff < 1e-2, "cmma8 smoke diff={diff}");
}

#[test]
fn uma_gemv_and_dp4a_all_formats_parity() {
    let dev = test_device();
    let (rows, cols) = (16usize, 128usize);
    let mut w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 43 + 7) % 101) as f32 - 50.0) * 0.018)
        .collect();
    // Inject an outlier per row to exercise U_SPQ3_LDLQ sparse BF16 rescue.
    for r in 0..rows {
        w[r * cols + (r * 7) % cols] = if r % 2 == 0 { 2.75 } else { -2.75 };
    }
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 17 + 3) % 47) as f32 - 23.0) * 0.025)
        .collect();
    let mut x_rot = x.clone();
    crate::core::fwht_blocks32(&mut x_rot).unwrap();
    let g_xr = dev.create_f32(&x_rot);
    let g_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
    let g_xsc = dev.empty_f32(cols / 32);
    let g_xsm = dev.empty_u32(cols / 32);
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &dev.create_f32(&x), &g_qs, &g_xsc, &g_xsm, cols);

    let matvec_cpu = |deq_row: &mut dyn FnMut(usize, &mut [f32])| -> Vec<f32> {
        let mut out = vec![0.0f32; rows];
        let mut buf = vec![0.0f32; cols];
        for (r, out_slot) in out.iter_mut().enumerate().take(rows) {
            deq_row(r, &mut buf);
            *out_slot = buf.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        }
        out
    };

    // U2_I8
    let u2 = crate::core::quantize_u2_i8(&w, rows, cols).unwrap();
    let g_u2_b2 = dev.create_u32(&u2.plane_b2);
    let g_u2_sc = dev.create_u32(&u2.scales);
    let g_out = dev.empty_f32(rows);
    quant::gemv_u2_i8(&dev, &g_u2_b2, &g_u2_sc, &g_xr, &g_out, rows, cols);
    let cpu_u2 = matvec_cpu(&mut |r, dst| crate::core::dequantize_u2_i8_row(&u2, r, dst).unwrap());
    let gpu_u2 = dev.read_f32(&g_out).unwrap();
    assert!(max_abs_diff(&gpu_u2, &cpu_u2) < 2e-2);
    quant::gemv_u2_i8_q8_1_dp4a(
        &dev, &g_u2_b2, &g_u2_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols, false,
    );
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2) < 0.12);

    // U2_I8_64
    let u2_64 = crate::core::quantize_u2_i8_64(&w, rows, cols).unwrap();
    let g_u2_64_b2 = dev.create_u32(&u2_64.plane_b2);
    let g_u2_64_sc = dev.create_u32(&u2_64.scales);
    quant::gemv_u2_i8_64(&dev, &g_u2_64_b2, &g_u2_64_sc, &g_xr, &g_out, rows, cols);
    let cpu_u2_64 =
        matvec_cpu(&mut |r, dst| crate::core::dequantize_u2_i8_64_row(&u2_64, r, dst).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2_64) < 2e-2);
    quant::gemv_u2_i8_q8_1_dp4a(
        &dev,
        &g_u2_64_b2,
        &g_u2_64_sc,
        &g_qs,
        &g_xsc,
        &g_xsm,
        &g_out,
        rows,
        cols,
        true,
    );
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2_64) < 0.12);

    // U3_SLICED (2b prefix + 3b full)
    let u3 = crate::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    let g_u3_b2 = dev.create_u32(&u3.plane_b2);
    let g_u3_b1 = dev.create_u32(&u3.plane_b1);
    let g_u3_sc = dev.create_u32(&u3.scales);
    for prefix_2b in [true, false] {
        quant::gemv_u3_sliced(
            &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_xr, &g_out, rows, cols, prefix_2b,
        );
        let cpu_u3 = matvec_cpu(&mut |r, dst| {
            crate::core::dequantize_u3_sliced_row(&u3, r, dst, prefix_2b).unwrap()
        });
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u3) < 2e-2);
        quant::gemv_u3_sliced_q8_1_dp4a(
            &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols,
            prefix_2b,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u3) < 0.15);
    }

    // U_SPQ3_LDLQ
    let spq = crate::core::quantize_uspq3_ldlq(&w, rows, cols).unwrap();
    let g_spq_b2 = dev.create_u32(&spq.dense.plane_b2);
    let g_spq_b1 = dev.create_u32(&spq.dense.plane_b1);
    let g_spq_sc = dev.create_u32(&spq.dense.scales);
    let g_spq_out = dev.create_u32(&spq.outliers);
    quant::gemv_uspq3_ldlq(
        &dev, &g_spq_b2, &g_spq_b1, &g_spq_sc, &g_spq_out, &g_xr, &g_out, rows, cols,
    );
    let cpu_spq =
        matvec_cpu(&mut |r, dst| crate::core::dequantize_uspq3_ldlq_row(&spq, r, dst).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_spq) < 2e-2);
    quant::gemv_uspq3_ldlq_q8_1_dp4a(
        &dev, &g_spq_b2, &g_spq_b1, &g_spq_sc, &g_spq_out, &g_qs, &g_xsc, &g_xsm, &g_out, rows,
        cols,
    );
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_spq) < 0.18);

    // U_RES24 (draft + full)
    let r24 = crate::core::quantize_ures24(&w, rows, cols).unwrap();
    let g_r24_pb = dev.create_u32(&r24.plane_base);
    let g_r24_sb = dev.create_u32(&r24.scales_base);
    let g_r24_pr = dev.create_u32(&r24.plane_res);
    let g_r24_sr = dev.create_u32(&r24.scales_res);
    quant::gemv_ures24_draft(&dev, &g_r24_pb, &g_r24_sb, &g_xr, &g_out, rows, cols);
    let cpu_r24_d =
        matvec_cpu(&mut |r, dst| crate::core::dequantize_ures24_row(&r24, r, dst, true).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_r24_d) < 2e-2);
    quant::gemv_ures24(
        &dev, &g_r24_pb, &g_r24_sb, &g_r24_pr, &g_r24_sr, &g_xr, &g_out, rows, cols,
    );
    let cpu_r24_f =
        matvec_cpu(&mut |r, dst| crate::core::dequantize_ures24_row(&r24, r, dst, false).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_r24_f) < 2e-2);
    quant::gemv_ures24_q8_1_dp4a(
        &dev, &g_r24_pb, &g_r24_sb, &g_r24_pr, &g_r24_sr, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols,
    );
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_r24_f) < 0.25);

    // U_PROG45 (4b + 5b)
    let p45 = crate::core::quantize_uprog45(&w, rows, cols).unwrap();
    let g_45_b4 = dev.create_u32(&p45.plane_b4);
    let g_45_b1 = dev.create_u32(&p45.plane_b1);
    let g_45_sc = dev.create_u32(&p45.scales);
    for p4 in [true, false] {
        quant::gemv_uprog45(
            &dev, &g_45_b4, &g_45_b1, &g_45_sc, &g_xr, &g_out, rows, cols, p4,
        );
        let cpu_45 = matvec_cpu(&mut |r, dst| {
            crate::core::dequantize_uprog45_row(&p45, r, dst, p4).unwrap()
        });
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_45) < 2e-2);
        quant::gemv_uprog45_q8_1_dp4a(
            &dev, &g_45_b4, &g_45_b1, &g_45_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols, p4,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_45) < 0.25);
    }

    // U_PROG46 (4b / 5b / 6b)
    let p46 = crate::core::quantize_uprog46(&w, rows, cols).unwrap();
    let g_46_b4 = dev.create_u32(&p46.plane_b4);
    let g_46_b2 = dev.create_u32(&p46.plane_b2);
    let g_46_sc = dev.create_u32(&p46.scales);
    for pb in [4u8, 5, 6] {
        quant::gemv_uprog46(
            &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_xr, &g_out, rows, cols, pb,
        );
        let cpu_46 = matvec_cpu(&mut |r, dst| {
            crate::core::dequantize_uprog46_row(&p46, r, dst, pb).unwrap()
        });
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_46) < 2e-2);
        quant::gemv_uprog46_q8_1_dp4a(
            &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols, pb,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_46) < 0.25);
    }

    // U8_H
    let u8h = crate::core::quantize_u8_h(&w, rows, cols).unwrap();
    let g_u8_qs = dev.create_u32(&u8h.qs);
    let g_u8_sc = dev.create_u32(&u8h.scales);
    quant::gemv_u8_h(&dev, &g_u8_qs, &g_u8_sc, &g_xr, &g_out, rows, cols);
    let cpu_u8 = matvec_cpu(&mut |r, dst| crate::core::dequantize_u8_h_row(&u8h, r, dst).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u8) < 2e-2);
    quant::gemv_u8_h_q8_1_dp4a(&dev, &g_u8_qs, &g_u8_sc, &g_qs, &g_xsc, &g_out, rows, cols);
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u8) < 0.25);
}

#[test]
fn uma_prefill_gemm_all_formats_parity() {
    let dev = test_device();
    let (batch, rows, cols) = (32usize, 32usize, 128usize);
    let mut w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 31 + 11) % 83) as f32 - 41.0) * 0.02)
        .collect();
    for r in 0..rows {
        w[r * cols + (r * 3) % cols] = if r % 2 == 0 { 2.5 } else { -2.5 };
    }
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| (((i * 23 + 9) % 59) as f32 - 29.0) * 0.022)
        .collect();
    let mut x_rot = x.clone();
    crate::core::fwht_blocks32(&mut x_rot).unwrap();
    let g_xr = dev.create_f32(&x_rot);
    let g_out = dev.empty_f32(batch * rows);

    let matmul_cpu = |deq_row: &mut dyn FnMut(usize, &mut [f32])| -> Vec<f32> {
        let mut w_full = vec![0.0f32; rows * cols];
        for r in 0..rows {
            deq_row(r, &mut w_full[r * cols..(r + 1) * cols]);
        }
        let mut out = vec![0.0f32; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                out[b * rows + r] = w_full[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x[b * cols..(b + 1) * cols].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        out
    };

    let u2 = crate::core::quantize_u2_i8(&w, rows, cols).unwrap();
    quant::gemm_u2_i8(
        &dev,
        &dev.create_u32(&u2.plane_b2),
        &dev.create_u32(&u2.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_u2 = matmul_cpu(&mut |r, d| crate::core::dequantize_u2_i8_row(&u2, r, d).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u2) < 5e-2);

    let u2_64 = crate::core::quantize_u2_i8_64(&w, rows, cols).unwrap();
    quant::gemm_u2_i8_64(
        &dev,
        &dev.create_u32(&u2_64.plane_b2),
        &dev.create_u32(&u2_64.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_u2_64 =
        matmul_cpu(&mut |r, d| crate::core::dequantize_u2_i8_64_row(&u2_64, r, d).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u2_64) < 5e-2);

    let u3 = crate::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    quant::gemm_u3_sliced(
        &dev,
        &dev.create_u32(&u3.plane_b2),
        &dev.create_u32(&u3.plane_b1),
        &dev.create_u32(&u3.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_u3 =
        matmul_cpu(&mut |r, d| crate::core::dequantize_u3_sliced_row(&u3, r, d, false).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u3) < 5e-2);

    let spq = crate::core::quantize_uspq3_ldlq(&w, rows, cols).unwrap();
    quant::gemm_uspq3_ldlq(
        &dev,
        &dev.create_u32(&spq.dense.plane_b2),
        &dev.create_u32(&spq.dense.plane_b1),
        &dev.create_u32(&spq.dense.scales),
        &dev.create_u32(&spq.outliers),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_spq = matmul_cpu(&mut |r, d| crate::core::dequantize_uspq3_ldlq_row(&spq, r, d).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_spq) < 5e-2);

    let r24 = crate::core::quantize_ures24(&w, rows, cols).unwrap();
    quant::gemm_ures24(
        &dev,
        &dev.create_u32(&r24.plane_base),
        &dev.create_u32(&r24.scales_base),
        &dev.create_u32(&r24.plane_res),
        &dev.create_u32(&r24.scales_res),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_r24 =
        matmul_cpu(&mut |r, d| crate::core::dequantize_ures24_row(&r24, r, d, false).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_r24) < 5e-2);

    let p45 = crate::core::quantize_uprog45(&w, rows, cols).unwrap();
    quant::gemm_uprog45(
        &dev,
        &dev.create_u32(&p45.plane_b4),
        &dev.create_u32(&p45.plane_b1),
        &dev.create_u32(&p45.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_p45 =
        matmul_cpu(&mut |r, d| crate::core::dequantize_uprog45_row(&p45, r, d, false).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_p45) < 5e-2);

    let p46 = crate::core::quantize_uprog46(&w, rows, cols).unwrap();
    quant::gemm_uprog46(
        &dev,
        &dev.create_u32(&p46.plane_b4),
        &dev.create_u32(&p46.plane_b2),
        &dev.create_u32(&p46.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_p46 = matmul_cpu(&mut |r, d| crate::core::dequantize_uprog46_row(&p46, r, d, 6).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_p46) < 5e-2);

    let u8h = crate::core::quantize_u8_h(&w, rows, cols).unwrap();
    quant::gemm_u8_h(
        &dev,
        &dev.create_u32(&u8h.qs),
        &dev.create_u32(&u8h.scales),
        &g_xr,
        &g_out,
        batch,
        rows,
        cols,
    );
    let c_u8h = matmul_cpu(&mut |r, d| crate::core::dequantize_u8_h_row(&u8h, r, d).unwrap());
    assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u8h) < 5e-2);
}

#[test]
fn gemv_uprog24_uprog45_multiwave_small_rows_parity() {
    let dev = test_device();
    for &(rows, cols) in &[
        (24usize, 2048usize),
        (260usize, 2048usize),
        (72usize, 3072usize),
    ] {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37 + 13) % 89) as f32 - 44.0) * 0.015)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 29 + 7) % 67) as f32 - 33.0) * 0.025)
            .collect();
        let gx = dev.create_f32(&x);
        let g_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
        let g_sc = dev.empty_f32(cols / 32);
        let g_sm = dev.empty_u32(cols / 32);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &gx, &g_qs, &g_sc, &g_sm, cols);

        let g_mw = dev.empty_f32(rows);
        let g_rp = dev.empty_f32(rows);

        let q24 = crate::core::quantize_uprog24(&w, rows, cols).unwrap();
        let g24_hi = dev.create_u32(&q24.plane_hi);
        let g24_lo = dev.create_u32(&q24.plane_lo);
        let g24_sc = dev.create_u32(&q24.scales);
        quant::gemv_uprog24_full_q8_1_blocksum_dp4a(
            &dev, &g24_hi, &g24_lo, &g24_sc, &g_qs, &g_sc, &g_sm, &g_mw, rows, cols,
        );
        quant::gemv_uprog24_full_q8_1_blocksum_dp4a_rp_only(
            &dev, &g24_hi, &g24_lo, &g24_sc, &g_qs, &g_sc, &g_sm, &g_rp, rows, cols,
        );
        let d24 = max_abs_diff(&dev.read_f32(&g_mw).unwrap(), &dev.read_f32(&g_rp).unwrap());
        assert!(d24 < 1e-4, "uprog24 mw vs rp ({rows}x{cols}) diff={d24}");

        let q45 = crate::core::quantize_uprog45(&w, rows, cols).unwrap();
        let g45_b4 = dev.create_u32(&q45.plane_b4);
        let g45_b1 = dev.create_u32(&q45.plane_b1);
        let g45_sc = dev.create_u32(&q45.scales);
        quant::gemv_uprog45_q8_1_dp4a(
            &dev, &g45_b4, &g45_b1, &g45_sc, &g_qs, &g_sc, &g_sm, &g_mw, rows, cols, false,
        );
        quant::gemv_uprog45_q8_1_dp4a_rp_only(
            &dev, &g45_b4, &g45_b1, &g45_sc, &g_qs, &g_sc, &g_sm, &g_rp, rows, cols, false,
        );
        let d45 = max_abs_diff(&dev.read_f32(&g_mw).unwrap(), &dev.read_f32(&g_rp).unwrap());
        assert!(d45 < 1e-4, "uprog45 mw vs rp ({rows}x{cols}) diff={d45}");
    }
}

#[test]
fn gemv_uprog24_offset_parity() {
    let dev = test_device();
    let (n_groups, g_in, g_rank) = (4usize, 128usize, 64usize);
    let total_in = n_groups * g_in;
    let total_out = n_groups * g_rank;
    let x: Vec<f32> = (0..total_in)
        .map(|i| (((i * 23 + 9) % 71) as f32 - 35.0) * 0.03)
        .collect();
    let gx = dev.create_f32(&x);
    let g_qs = dev.empty_u32((total_in / 4).next_multiple_of(4));
    let g_sc = dev.empty_f32(total_in / 32);
    let g_sm = dev.empty_u32(total_in / 32);
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &gx, &g_qs, &g_sc, &g_sm, total_in);

    let g_out_off = dev.empty_f32(total_out);
    let mut ref_all = Vec::with_capacity(total_out);
    for g in 0..n_groups {
        let w: Vec<f32> = (0..g_rank * g_in)
            .map(|i| (((i + g * 19) * 31 % 67) as f32 - 33.0) * 0.02)
            .collect();
        let q = crate::core::quantize_uprog24(&w, g_rank, g_in).unwrap();
        let ghi = dev.create_u32(&q.plane_hi);
        let glo = dev.create_u32(&q.plane_lo);
        let gsc = dev.create_u32(&q.scales);

        quant::gemv_uprog24_full_q8_1_blocksum_dp4a_offset(
            &dev,
            &ghi,
            &glo,
            &gsc,
            &g_qs,
            &g_sc,
            &g_sm,
            &g_out_off,
            g_rank,
            g_in,
            g * (g_in / 32),
            g * g_rank,
        );

        let gx_sl = dev.create_f32(&x[g * g_in..(g + 1) * g_in]);
        let qs_sl = dev.empty_u32((g_in / 4).next_multiple_of(4));
        let sc_sl = dev.empty_f32(g_in / 32);
        let sm_sl = dev.empty_u32(g_in / 32);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &gx_sl, &qs_sl, &sc_sl, &sm_sl, g_in);
        let g_out_sl = dev.empty_f32(g_rank);
        quant::gemv_uprog24_full_q8_1_blocksum_dp4a_rp_only(
            &dev, &ghi, &glo, &gsc, &qs_sl, &sc_sl, &sm_sl, &g_out_sl, g_rank, g_in,
        );
        ref_all.extend_from_slice(&dev.read_f32(&g_out_sl).unwrap());
    }
    let got = dev.read_f32(&g_out_off).unwrap();
    let d = max_abs_diff(&got, &ref_all);
    assert!(d < 1e-5, "gemv_uprog24_offset_parity diff={d}");
}

#[test]
fn gemv_f32_splitk_384x5120_parity() {
    let dev = test_device();
    if !dev.has_fixed_plane_dim(32) {
        return;
    }
    let (rows, cols) = (384usize, 5120usize);
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 31 + 7) % 113) as f32 - 56.0) * 0.015)
        .collect();
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 17 + 13) % 97) as f32 - 48.0) * 0.008)
        .collect();
    let gx = dev.create_f32(&x);
    let gw = dev.create_f32(&w);
    let gout = dev.empty_f32(rows);
    gemv::gemv_f32_splitk(&dev, &gw, &gx, &gout, rows, cols);
    let got = dev.read_f32(&gout).unwrap();
    let mut exp = vec![0.0f32; rows];
    for r in 0..rows {
        let mut s = 0.0f32;
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            s += row[c] * x[c];
        }
        exp[r] = s;
    }
    let d = max_abs_diff(&got, &exp);
    assert!(d < 1e-4, "gemv_f32_splitk_384x5120_parity diff={d}");
}

#[test]
fn gpu_graph_capture_and_replay_inplace_refresh() {
    let dev = test_device();
    if !dev.supports_graph_capture() {
        return;
    }
    let n = 512usize;
    let eps = 1e-5f32;
    let scale = 2.0f32;
    let wt: Vec<f32> = (0..n).map(|i| 0.5 + (i % 17) as f32 * 0.05).collect();
    let x0: Vec<f32> = (0..n)
        .map(|i| (((i * 23 + 5) % 71) as f32 - 35.0) * 0.05)
        .collect();
    let g_x = dev.create_f32(&x0);
    let g_w = dev.create_f32(&wt);
    let g_y = dev.empty_f32(n);

    fn plan_and_record(
        dev: &Device,
        label: &str,
        mut work: impl FnMut(),
        existing: Option<&mut GpuGraph>,
    ) -> Option<GpuGraph> {
        dev.graph_prepare()
            .unwrap_or_else(|e| panic!("graph_prepare {label}: {e}"));
        for iter in 0..4 {
            if iter > 0 {
                dev.graph_start_run()
                    .unwrap_or_else(|e| panic!("graph_start_run {label}: {e}"));
            }
            work();
            if dev
                .graph_end_run()
                .unwrap_or_else(|e| panic!("graph_end_run {label}: {e}"))
            {
                break;
            }
        }
        dev.start_capture()
            .unwrap_or_else(|e| panic!("start_capture {label}: {e}"));
        work();
        if let Some(prev) = existing {
            dev.stop_capture_into(prev)
                .unwrap_or_else(|e| panic!("stop_capture_into {label}: {e}"));
            None
        } else {
            Some(
                dev.stop_capture()
                    .unwrap_or_else(|e| panic!("stop_capture {label}: {e}")),
            )
        }
    }

    // 1. Pure pipeline: rms_norm + scale_inplace
    let graph = plan_and_record(
        &dev,
        "pure",
        || {
            norm::rms_norm(&dev, &g_x, &g_w, &g_y, 1, n, eps);
            activation::scale_inplace(&dev, &g_y, n, scale);
        },
        None,
    )
    .expect("pure graph");

    for seed in [1usize, 7, 19] {
        let xv: Vec<f32> = (0..n)
            .map(|i| (((i * 29 + seed * 11) % 83) as f32 - 41.0) * 0.04)
            .collect();
        dev.write_f32_inplace(&g_x, &xv);
        unsafe { graph.replay().expect("replay pure") };
        let got = dev.read_f32(&g_y).unwrap();
        let ms: f32 = xv.iter().map(|v| v * v).sum::<f32>() / (n as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        let exp: Vec<f32> = xv
            .iter()
            .zip(wt.iter())
            .map(|(&a, &b)| a * inv * b * scale)
            .collect();
        let d = max_abs_diff(&got, &exp);
        assert!(d < 1e-5, "graph pure replay seed={seed} diff={d}");
    }

    // 2. Stateful in-place mutation: CubeCL 0.12 planning + recording execute zero GPU work.
    let init_state = vec![1.0f32; n];
    let g_state = dev.create_f32(&init_state);
    let sgraph = plan_and_record(
        &dev,
        "stateful",
        || activation::scale_inplace(&dev, &g_state, n, 2.0),
        None,
    )
    .expect("stateful graph");
    let after_cap = dev.read_f32(&g_state).unwrap();
    assert!(
        max_abs_diff(&after_cap, &vec![1.0f32; n]) < 1e-6,
        "planning/capture mutated state: got[0]={}",
        after_cap[0]
    );
    unsafe { sgraph.replay().expect("replay stateful 1") };
    let after_r1 = dev.read_f32(&g_state).unwrap();
    assert!(
        max_abs_diff(&after_r1, &vec![2.0f32; n]) < 1e-6,
        "replay 1 mismatch: got[0]={}",
        after_r1[0]
    );
    unsafe { sgraph.replay().expect("replay stateful 2") };
    let after_r2 = dev.read_f32(&g_state).unwrap();
    assert!(
        max_abs_diff(&after_r2, &vec![4.0f32; n]) < 1e-6,
        "replay 2 mismatch: got[0]={}",
        after_r2[0]
    );

    // 3. In-place graph executable update (hipGraphExecUpdate on HIP, replace elsewhere).
    let mut ugraph = sgraph;
    plan_and_record(
        &dev,
        "update",
        || activation::scale_inplace(&dev, &g_state, n, 3.0),
        Some(&mut ugraph),
    );
    let after_upd_cap = dev.read_f32(&g_state).unwrap();
    assert!(
        max_abs_diff(&after_upd_cap, &vec![4.0f32; n]) < 1e-5,
        "update planning/capture mutated state: got[0]={}",
        after_upd_cap[0]
    );
    unsafe { ugraph.replay().expect("replay updated") };
    let after_upd_r1 = dev.read_f32(&g_state).unwrap();
    assert!(
        max_abs_diff(&after_upd_r1, &vec![12.0f32; n]) < 1e-4,
        "updated replay mismatch: got[0]={}",
        after_upd_r1[0]
    );
}

#[test]
fn q5k_q6k_dp4a_and_q5k_wmma_parity() {
    let dev = test_device();
    let (rows, cols) = (128usize, 256usize);
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 23 + 7) % 61) as f32 - 30.0) * 0.03)
        .collect();
    let g_x = dev.create_f32(&x);
    let g_xqs = dev.empty_u32((cols / 4).next_multiple_of(4));
    let g_xsc = dev.empty_f32(cols / 32);

    // Synthetic Q5KSoA: n_sub = cols / 32 = 8 sub-blocks/row.
    let n_sub5 = cols / 32;
    let mut q5_qs = vec![0u32; rows * n_sub5 * 4];
    let mut q5_qh = vec![0u32; rows * n_sub5];
    let mut q5_sm = vec![0u32; rows * n_sub5];
    for r in 0..rows {
        for s in 0..n_sub5 {
            let idx = r * n_sub5 + s;
            let d = half::f16::from_f32(0.01 + ((r + s) % 7) as f32 * 0.004).to_bits() as u32;
            let m = half::f16::from_f32(0.05 + ((r * 3 + s) % 5) as f32 * 0.01).to_bits() as u32;
            q5_sm[idx] = d | (m << 16);
            q5_qh[idx] = ((r * 131 + s * 17) as u32).wrapping_mul(0x0101_0101);
            for wi in 0..4 {
                q5_qs[idx * 4 + wi] = ((r * 29 + s * 7 + wi * 3) as u32).wrapping_mul(0x1357_2468);
            }
        }
    }
    let g_q5_qs = dev.create_u32(&q5_qs);
    let g_q5_qh = dev.create_u32(&q5_qh);
    let g_q5_sm = dev.create_u32(&q5_sm);

    // Synthetic Q6KSoA: n_sub = cols / 16 = 16 sub-blocks/row.
    let n_sub6 = cols / 16;
    let mut q6_ql = vec![0u32; rows * n_sub6 * 2];
    let mut q6_qh = vec![0u32; rows * n_sub6];
    let mut q6_sc = vec![0u32; rows * (n_sub6 / 2)];
    for r in 0..rows {
        for b in 0..(n_sub6 / 2) {
            let d0 = half::f16::from_f32(0.008 + ((r + b) % 9) as f32 * 0.003).to_bits() as u32;
            let d1 = half::f16::from_f32(0.007 + ((r * 2 + b) % 7) as f32 * 0.004).to_bits() as u32;
            q6_sc[r * (n_sub6 / 2) + b] = d0 | (d1 << 16);
        }
        for s in 0..n_sub6 {
            let idx = r * n_sub6 + s;
            q6_qh[idx] = ((r * 97 + s * 31) as u32).wrapping_mul(0x1234_5678);
            q6_ql[idx * 2] = ((r * 19 + s * 11) as u32).wrapping_mul(0x2468_1357);
            q6_ql[idx * 2 + 1] = ((r * 23 + s * 13) as u32).wrapping_mul(0x1357_9BDF);
        }
    }
    let g_q6_ql = dev.create_u32(&q6_ql);
    let g_q6_qh = dev.create_u32(&q6_qh);
    let g_q6_sc = dev.create_u32(&q6_sc);

    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb).max(1e-12)
    };

    if dev.supports_native_dp4a && dev.supports_f16 {
        gemv::quantize_f32_to_q8_1(&dev, &g_x, &g_xqs, &g_xsc, 1, cols);
        let g_ref5 = dev.empty_f32(rows);
        let g_dp5 = dev.empty_f32(rows);
        gemv::gemv_q5k_soa(
            &dev, &g_q5_qs, &g_q5_qh, &g_q5_sm, &g_x, &g_ref5, rows, cols, 1,
        );
        gemv::gemv_q5k_soa_q8_1_b1(
            &dev, &g_q5_qs, &g_q5_qh, &g_q5_sm, &g_xqs, &g_xsc, &g_dp5, rows, cols,
        );
        let c5 = cosine(
            &dev.read_f32(&g_ref5).unwrap(),
            &dev.read_f32(&g_dp5).unwrap(),
        );
        assert!(c5 > 0.999, "gemv_q5k_soa_q8_1_b1 cos={c5}");

        let g_ref6 = dev.empty_f32(rows);
        let g_dp6 = dev.empty_f32(rows);
        gemv::gemv_q6k_soa(
            &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &g_x, &g_ref6, rows, cols, 1,
        );
        gemv::gemv_q6k_soa_q8_1_b1(
            &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &g_xqs, &g_xsc, &g_dp6, rows, cols,
        );
        let c6 = cosine(
            &dev.read_f32(&g_ref6).unwrap(),
            &dev.read_f32(&g_dp6).unwrap(),
        );
        assert!(c6 > 0.999, "gemv_q6k_soa_q8_1_b1 cos={c6}");
    }

    if dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && dev.profile.max_shared_mem_bytes >= 48 * 1024
    {
        let batch = 32usize;
        let xb: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 17 + 3) % 53) as f32 - 26.0) * 0.025)
            .collect();
        let g_xb = dev.create_f32(&xb);
        let g_out_wmma = dev.empty_f32(batch * rows);
        let g_out_ref = dev.empty_f32(batch * rows);
        gemm::gemm_q5k_soa(
            &dev,
            &g_q5_qs,
            &g_q5_qh,
            &g_q5_sm,
            &g_xb,
            &g_out_wmma,
            batch,
            rows,
            cols,
        );
        for t in 0..batch {
            let xt = dev.create_f32(&xb[t * cols..(t + 1) * cols]);
            let ot = dev.empty_f32(rows);
            gemv::gemv_q5k_soa(&dev, &g_q5_qs, &g_q5_qh, &g_q5_sm, &xt, &ot, rows, cols, 1);
            let vals = dev.read_f32(&ot).unwrap();
            let mut full = dev.read_f32(&g_out_ref).unwrap();
            full[t * rows..(t + 1) * rows].copy_from_slice(&vals);
            dev.write_bytes(&g_out_ref, bytemuck::cast_slice(&full));
        }
        let cw = cosine(
            &dev.read_f32(&g_out_ref).unwrap(),
            &dev.read_f32(&g_out_wmma).unwrap(),
        );
        assert!(cw > 0.999, "gemm_q5k_wmma cos={cw}");
    } else {
        eprintln!(
            "skipping q5k wmma check: cmma_f16={} plane={} smem={}",
            dev.supports_cmma_f16_f32, dev.profile.plane_dim, dev.profile.max_shared_mem_bytes
        );
    }
}

fn cpu_dequant_q4k_direct_row(raw: &[u8], row: usize, cols: usize) -> Vec<f32> {
    let blocks = cols / 256;
    let mut out = vec![0.0f32; cols];
    for sb in 0..blocks {
        let base = (row * blocks + sb) * 144;
        let d = half::f16::from_le_bytes([raw[base], raw[base + 1]]).to_f32();
        let dmin = half::f16::from_le_bytes([raw[base + 2], raw[base + 3]]).to_f32();
        let sc_b = &raw[base + 4..base + 16];
        let qs = &raw[base + 16..base + 144];
        let get_sc_m = |j: usize| -> (f32, f32) {
            let (sc, mn) = if j < 4 {
                (sc_b[j] & 63, sc_b[j + 4] & 63)
            } else {
                (
                    (sc_b[j + 4] & 0xF) | ((sc_b[j - 4] >> 6) << 4),
                    (sc_b[j + 4] >> 4) | ((sc_b[j] >> 6) << 4),
                )
            };
            (d * sc as f32, dmin * mn as f32)
        };
        for chunk in 0..4 {
            let (d0, m0) = get_sc_m(chunk * 2);
            let (d1, m1) = get_sc_m(chunk * 2 + 1);
            for l in 0..32 {
                let b = qs[chunk * 32 + l];
                out[sb * 256 + chunk * 64 + l] = d0 * (b & 0xF) as f32 - m0;
                out[sb * 256 + chunk * 64 + 32 + l] = d1 * (b >> 4) as f32 - m1;
            }
        }
    }
    out
}

fn make_synth_q4k_raw(rows: usize, cols: usize, seed: u32) -> (Vec<u8>, Vec<u32>) {
    let blocks = cols / 256;
    let mut raw = vec![0u8; rows * blocks * 144];
    for r in 0..rows {
        for sb in 0..blocks {
            let base = (r * blocks + sb) * 144;
            let d = half::f16::from_f32(0.01 + ((r + sb + seed as usize) % 7) as f32 * 0.004);
            let dm = half::f16::from_f32(0.02 + ((r * 3 + sb + seed as usize) % 5) as f32 * 0.008);
            raw[base..base + 2].copy_from_slice(&d.to_le_bytes());
            raw[base + 2..base + 4].copy_from_slice(&dm.to_le_bytes());
            for i in 0..12 {
                raw[base + 4 + i] = ((r * 31 + sb * 17 + i * 13 + seed as usize) & 0xFF) as u8;
            }
            for i in 0..128 {
                raw[base + 16 + i] = ((r * 19 + sb * 29 + i * 7 + seed as usize) & 0xFF) as u8;
            }
        }
    }
    let words: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    (raw, words)
}

#[test]
fn q4k_direct_dp4a_wmma_and_q6k_wmma128_parity() {
    let dev = test_device();
    let (rows, cols) = (256usize, 512usize);
    let (raw_g, words_g) = make_synth_q4k_raw(rows, cols, 1);
    let (raw_u, words_u) = make_synth_q4k_raw(rows, cols, 5);
    let g_raw_g = dev.create_u32(&words_g);
    let g_raw_u = dev.create_u32(&words_u);

    let x1: Vec<f32> = (0..cols)
        .map(|i| (((i * 23 + 7) % 61) as f32 - 30.0) * 0.03)
        .collect();
    let g_x1 = dev.create_f32(&x1);
    let mut ref_b1 = vec![0.0f32; rows];
    for (r, out_v) in ref_b1.iter_mut().enumerate() {
        let wr = cpu_dequant_q4k_direct_row(&raw_g, r, cols);
        *out_v = wr.iter().zip(&x1).map(|(a, b)| a * b).sum();
    }

    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
        dot / (na * nb).max(1e-12)
    };

    if dev.supports_native_dp4a && dev.supports_f16 {
        let g_xqs = dev.empty_u32((cols / 4).next_multiple_of(4));
        let g_xsc = dev.empty_f32(cols / 32);
        let g_out = dev.empty_f32(rows);
        gemv::quantize_f32_to_q8_1(&dev, &g_x1, &g_xqs, &g_xsc, 1, cols);
        gemv::gemv_q4k_direct_q8_1_b1(&dev, &g_raw_g, &g_xqs, &g_xsc, &g_out, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let c = cosine(&ref_b1, &got);
        assert!(c > 0.999, "gemv_q4k_direct_q8_1_b1 cos={c}");
    }

    if dev.supports_cmma_f16_f32 && dev.profile.plane_dim == 32 && dev.plane_size_min >= 32 {
        let batch = 128usize;
        let xb: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 17 + 3) % 53) as f32 - 26.0) * 0.025)
            .collect();
        let g_xb = dev.create_f32(&xb);
        let g_out = dev.empty_f32(batch * rows);
        gemm::gemm_q4k_direct(&dev, &g_raw_g, &g_xb, &g_out, batch, rows, cols);
        let got = dev.read_f32(&g_out).unwrap();
        let mut ref_g = vec![0.0f32; batch * rows];
        let mut ref_u = vec![0.0f32; batch * rows];
        for r in 0..rows {
            let wg = cpu_dequant_q4k_direct_row(&raw_g, r, cols);
            let wu = cpu_dequant_q4k_direct_row(&raw_u, r, cols);
            for t in 0..batch {
                let xt = &xb[t * cols..(t + 1) * cols];
                ref_g[t * rows + r] = wg.iter().zip(xt).map(|(a, b)| a * b).sum();
                ref_u[t * rows + r] = wu.iter().zip(xt).map(|(a, b)| a * b).sum();
            }
        }
        let cg = cosine(&ref_g, &got);
        assert!(cg > 0.999, "gemm_q4k_direct 128x128 cos={cg}");

        let g_out_s = dev.empty_f32(batch * 128);
        assert!(gemm::gemm_q4k_direct_gate_up_swiglu_wmma(
            &dev, &g_raw_g, &g_raw_u, &g_xb, &g_out_s, batch, 128, cols,
        ));
        let got_s = dev.read_f32(&g_out_s).unwrap();
        let mut ref_s = vec![0.0f32; batch * 128];
        for t in 0..batch {
            for r in 0..128 {
                let g = ref_g[t * rows + r];
                let u = ref_u[t * rows + r];
                ref_s[t * 128 + r] = (g / (1.0 + (-g).exp())) * u;
            }
        }
        let cs = cosine(&ref_s, &got_s);
        assert!(cs > 0.999, "gemm_q4k_direct_gate_up_swiglu cos={cs}");

        // Q6_K 128x128 WMMA parity vs Q6_K GEMV
        let n_sub6 = cols / 16;
        let mut q6_ql = vec![0u32; rows * n_sub6 * 2];
        let mut q6_qh = vec![0u32; rows * n_sub6];
        let mut q6_sc = vec![0u32; rows * (n_sub6 / 2)];
        for r in 0..rows {
            for b in 0..(n_sub6 / 2) {
                let d0 = half::f16::from_f32(0.008 + ((r + b) % 9) as f32 * 0.003).to_bits() as u32;
                let d1 =
                    half::f16::from_f32(0.007 + ((r * 2 + b) % 7) as f32 * 0.004).to_bits() as u32;
                q6_sc[r * (n_sub6 / 2) + b] = d0 | (d1 << 16);
            }
            for s in 0..n_sub6 {
                let idx = r * n_sub6 + s;
                q6_qh[idx] = ((r * 97 + s * 31) as u32).wrapping_mul(0x1234_5678);
                q6_ql[idx * 2] = ((r * 19 + s * 11) as u32).wrapping_mul(0x2468_1357);
                q6_ql[idx * 2 + 1] = ((r * 23 + s * 13) as u32).wrapping_mul(0x1357_9BDF);
            }
        }
        let g_q6_ql = dev.create_u32(&q6_ql);
        let g_q6_qh = dev.create_u32(&q6_qh);
        let g_q6_sc = dev.create_u32(&q6_sc);
        let g_out_q6 = dev.empty_f32(batch * rows);
        gemm::gemm_q6k_soa(
            &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &g_xb, &g_out_q6, batch, rows, cols,
        );
        let got_q6 = dev.read_f32(&g_out_q6).unwrap();
        let g_ref0 = dev.empty_f32(rows);
        let g_x0 = dev.create_f32(&xb[..cols]);
        gemv::gemv_q6k_soa(
            &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &g_x0, &g_ref0, rows, cols, 1,
        );
        let c6 = cosine(&dev.read_f32(&g_ref0).unwrap(), &got_q6[..rows]);
        assert!(c6 > 0.999, "gemm_q6k_wmma_128x128 row0 cos={c6}");

        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            assert!(
                crate::kernels::hiprtc::try_gemm_q4k_direct(
                    &dev, &g_raw_g, &g_xb, &g_out, batch, rows, cols,
                ),
                "hiprtc try_gemm_q4k_direct should run at (128,256,512)"
            );
            let ch4 = cosine(&ref_g, &dev.read_f32(&g_out).unwrap());
            assert!(ch4 > 0.999, "hiprtc gemm_q4k_direct cos={ch4}");

            assert!(
                crate::kernels::hiprtc::try_gemm_q6k_soa(
                    &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &g_xb, &g_out_q6, batch, rows, cols,
                ),
                "hiprtc try_gemm_q6k_soa should run at (128,256,512)"
            );
            let ch6 = cosine(
                &dev.read_f32(&g_ref0).unwrap(),
                &dev.read_f32(&g_out_q6).unwrap()[..rows],
            );
            assert!(ch6 > 0.999, "hiprtc gemm_q6k_soa row0 cos={ch6}");
        }

        let g_out_q6_s = dev.empty_f32(batch * 128);
        assert!(gemm::gemm_q6k_gate_up_swiglu_wmma(
            &dev,
            &g_q6_ql,
            &g_q6_qh,
            &g_q6_sc,
            &g_q6_ql,
            &g_q6_qh,
            &g_q6_sc,
            &g_xb,
            &g_out_q6_s,
            batch,
            128,
            cols,
        ));
        let got_q6_s = dev.read_f32(&g_out_q6_s).unwrap();
        let ref_q6_0 = dev.read_f32(&g_ref0).unwrap();
        let ref_q6_s0: Vec<f32> = ref_q6_0[..128]
            .iter()
            .map(|&v| (v / (1.0 + (-v).exp())) * v)
            .collect();
        let c6s = cosine(&ref_q6_s0, &got_q6_s[..128]);
        assert!(c6s > 0.999, "gemm_q6k_gate_up_swiglu row0 cos={c6s}");
    } else {
        eprintln!(
            "skipping q4k_direct/q6k wmma128 check: cmma_f16={} plane={}",
            dev.supports_cmma_f16_f32, dev.profile.plane_dim
        );
    }
}

#[test]
fn q6k_direct_q4k_sums_and_rms_norm_sums_parity() {
    let cosine = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
    };
    let dev = test_device();
    let rows = 128usize;
    let cols = 512usize;
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).sin()).collect();
    let w_norm: Vec<f32> = (0..cols)
        .map(|i| 0.7 + 0.5 * ((i as f32) * 0.017).cos())
        .collect();
    let gx = dev.create_f32(&x);
    let gw = dev.create_f32(&w_norm);
    let g_nf32 = dev.empty_f32(cols);
    let g_qs = dev.empty_u32(cols / 4);
    let g_sc = dev.empty_f32(cols / 32);
    let g_sums = dev.empty_u32(cols / 32);
    let g_nf32_ref = dev.empty_f32(cols);
    let g_qs_ref = dev.empty_u32(cols / 4);
    let g_sc_ref = dev.empty_f32(cols / 32);
    let g_sums_ref = dev.empty_u32(cols / 32);
    let eps = 1e-5f32;
    norm::rms_norm(&dev, &gx, &gw, &g_nf32_ref, 1, cols, eps);
    moe::quantize_f32_to_q8_1_sums(&dev, &g_nf32_ref, &g_qs_ref, &g_sc_ref, &g_sums_ref, cols);
    norm::rms_norm_to_q8_1_sums(
        &dev,
        &gx,
        &gw,
        Some(&g_nf32),
        &g_qs,
        &g_sc,
        &g_sums,
        1,
        cols,
        eps,
    );
    let nf_got = dev.read_f32(&g_nf32).unwrap();
    let nf_ref = dev.read_f32(&g_nf32_ref).unwrap();
    assert!(
        max_abs_diff(&nf_got, &nf_ref) < 1e-4,
        "rms_norm_to_q8_1_sums f32 err={}",
        max_abs_diff(&nf_got, &nf_ref)
    );
    let sc_got = dev.read_f32(&g_sc).unwrap();
    let sc_ref = dev.read_f32(&g_sc_ref).unwrap();
    assert!(
        max_abs_diff(&sc_got, &sc_ref) < 1e-5,
        "rms_norm_to_q8_1_sums scale err={}",
        max_abs_diff(&sc_got, &sc_ref)
    );
    let sums_got: Vec<i32> = dev
        .read_u32(&g_sums)
        .unwrap()
        .into_iter()
        .map(|v| v as i32)
        .collect();
    let sums_ref: Vec<i32> = dev
        .read_u32(&g_sums_ref)
        .unwrap()
        .into_iter()
        .map(|v| v as i32)
        .collect();
    for b in 0..(cols / 32) {
        assert!(
            (sums_got[b] - sums_ref[b]).abs() <= 1,
            "rms_norm_to_q8_1_sums blk={b} got={} ref={}",
            sums_got[b],
            sums_ref[b]
        );
    }

    // Fused multi-CTA gated_mul_q8_1_sums parity (sigmoid_mul and swiglu)
    let check_gated_q8_1_sums = |label: &str, r: usize, c: usize, is_swiglu: bool| {
        let n = r * c;
        let nb = n / 32;
        let a_host: Vec<f32> = (0..n)
            .map(|i| 1.7 * ((i as f32) * 0.0193 + 0.17).sin())
            .collect();
        let b_host: Vec<f32> = (0..n)
            .map(|i| 1.3 * ((i as f32) * 0.0131 + 0.41).cos())
            .collect();
        let ga = dev.create_f32(&a_host);
        let gb = dev.create_f32(&b_host);
        let gq = dev.empty_u32(n / 4);
        let gs = dev.empty_f32(nb);
        let gsum = dev.empty_u32(nb);
        if is_swiglu {
            activation::fused_swiglu_q8_1_sums(&dev, &ga, &gb, &gq, &gs, &gsum, r, c);
        } else {
            activation::sigmoid_mul_q8_1_sums(&dev, &ga, &gb, &gq, &gs, &gsum, r, c);
        }
        let got_q = dev.read_u32(&gq).unwrap();
        let got_s = dev.read_f32(&gs).unwrap();
        let got_sum: Vec<i32> = dev
            .read_u32(&gsum)
            .unwrap()
            .into_iter()
            .map(|v| i32::from_ne_bytes(v.to_ne_bytes()))
            .collect();
        let mut max_s_err = 0.0f32;
        for blk in 0..nb {
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for (j, slot) in vals.iter_mut().enumerate() {
                let idx = blk * 32 + j;
                let v = if is_swiglu {
                    let g = a_host[idx];
                    (g / (1.0f32 + (-g).exp())) * b_host[idx]
                } else {
                    let g = b_host[idx];
                    a_host[idx] * (1.0f32 / (1.0f32 + (-g).exp()))
                };
                *slot = v;
                amax = amax.max(v.abs());
            }
            let d_ref = amax / 127.0f32;
            let inv_d_ref = if amax > 0.0f32 {
                127.0f32 / amax
            } else {
                0.0f32
            };
            max_s_err = max_s_err.max((got_s[blk] - d_ref).abs());
            let mut actual_byte_sum = 0i32;
            let mut ref_sum = 0i32;
            for w in 0..8 {
                let packed = got_q[blk * 8 + w].to_le_bytes();
                for lane in 0..4 {
                    let q_got = packed[lane] as i8 as i32;
                    let q_ref = (vals[w * 4 + lane] * inv_d_ref)
                        .round()
                        .clamp(-127.0, 127.0) as i32;
                    actual_byte_sum += q_got;
                    ref_sum += q_ref;
                    assert!(
                        (q_got - q_ref).abs() <= 1,
                        "{label} blk={blk} idx={} q_got={q_got} q_ref={q_ref}",
                        w * 4 + lane
                    );
                }
            }
            assert_eq!(
                got_sum[blk], actual_byte_sum,
                "{label} blk={blk} sum mismatch vs quantized bytes"
            );
            assert!(
                (got_sum[blk] - ref_sum).abs() <= 2,
                "{label} blk={blk} sum={} ref_sum={ref_sum}",
                got_sum[blk]
            );
        }
        assert!(max_s_err <= 1e-4, "{label} scale max_err={max_s_err}");
    };
    check_gated_q8_1_sums("sigmoid_mul_q8_1_sums_2x5120", 2, 5120, false);
    check_gated_q8_1_sums("fused_swiglu_q8_1_sums_1x20480", 1, 20480, true);
    check_gated_q8_1_sums("fused_swiglu_q8_1_sums_2x512", 2, 512, true);

    // Q6KDirect (210 B/sb) raw matrix vs CPU reference
    let n_sb = cols / 256;
    let row_bytes = n_sb * 210;
    let mut raw_q6 = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        for sb in 0..n_sb {
            let off = r * row_bytes + sb * 210;
            for i in 0..128 {
                raw_q6[off + i] = ((r * 37 + sb * 13 + i * 7) & 0xFF) as u8;
            }
            for i in 0..64 {
                raw_q6[off + 128 + i] = ((r * 19 + sb * 29 + i * 11) & 0xFF) as u8;
            }
            for i in 0..16 {
                let s = ((r * 3 + sb * 5 + i * 7) % 31) as i8 - 15;
                raw_q6[off + 192 + i] = s as u8;
            }
            let d = half::f16::from_f32(0.008 + ((r + sb) % 7) as f32 * 0.002).to_le_bytes();
            raw_q6[off + 208] = d[0];
            raw_q6[off + 209] = d[1];
        }
    }
    let mut deq_q6 = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequantize_row(
            DType::Q6_K,
            &raw_q6[r * row_bytes..(r + 1) * row_bytes],
            &mut deq_q6[r * cols..(r + 1) * cols],
        )
        .unwrap();
    }
    let ref_q6: Vec<f32> = (0..rows)
        .map(|r| {
            deq_q6[r * cols..(r + 1) * cols]
                .iter()
                .zip(x.iter())
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect();
    let g_raw_q6 = dev.create_u32_from_bytes(&raw_q6);
    let g_out = dev.empty_f32(rows);
    gemv::gemv_q6k_direct(&dev, &g_raw_q6, &gx, &g_out, rows, cols, 1);
    let got_q6_s = dev.read_f32(&g_out).unwrap();
    let cs = cosine(&ref_q6, &got_q6_s);
    assert!(cs > 0.9999, "gemv_q6k_direct scalar cos={cs}");

    if dev.supports_native_dp4a && dev.supports_f16 {
        let g_xqs = dev.empty_u32(cols / 4);
        let g_xsc = dev.empty_f32(cols / 32);
        let g_xsm = dev.empty_u32(cols / 32);
        moe::quantize_f32_to_q8_1_sums(&dev, &gx, &g_xqs, &g_xsc, &g_xsm, cols);
        gemv::gemv_q6k_direct_q8_1_b1(&dev, &g_raw_q6, &g_xqs, &g_xsc, &g_out, rows, cols);
        let got_q6_d = dev.read_f32(&g_out).unwrap();
        let cd = cosine(&ref_q6, &got_q6_d);
        assert!(cd > 0.999, "gemv_q6k_direct_q8_1_b1 cos={cd}");

        // Q4KDirect pre-summed parity vs non-summed Q4KDirect
        let mut raw_q4 = Vec::with_capacity(rows * (cols / 256) * 144);
        for r in 0..rows {
            let row_w: Vec<f32> = (0..cols)
                .map(|c| ((r * 13 + c * 7) as f32 * 0.01).sin() * 0.5)
                .collect();
            raw_q4.extend_from_slice(&quantize_q4_k_row(&row_w).unwrap());
        }
        let g_raw_q4 = dev.create_u32_from_bytes(&raw_q4);
        let g_out_a = dev.empty_f32(rows);
        let g_out_b = dev.empty_f32(rows);
        gemv::gemv_q4k_direct_q8_1_b1(&dev, &g_raw_q4, &g_xqs, &g_xsc, &g_out_a, rows, cols);
        gemv::gemv_q4k_direct_q8_1_sums_b1(
            &dev, &g_raw_q4, &g_xqs, &g_xsc, &g_xsm, &g_out_b, rows, cols,
        );
        let va = dev.read_f32(&g_out_a).unwrap();
        let vb = dev.read_f32(&g_out_b).unwrap();
        assert!(
            max_abs_diff(&va, &vb) < 1e-3,
            "q4k_direct_q8_1_sums mismatch: {}",
            max_abs_diff(&va, &vb)
        );

        // Odd-row (rows=257, cols=512) 2-row/plane tail + half==0 sum parity checks.
        let odd_rows = 257usize;
        let mut raw_q4_odd = Vec::with_capacity(odd_rows * (cols / 256) * 144);
        for r in 0..odd_rows {
            let row_w: Vec<f32> = (0..cols)
                .map(|c| ((r * 17 + c * 11) as f32 * 0.013).sin() * 0.5)
                .collect();
            raw_q4_odd.extend_from_slice(&quantize_q4_k_row(&row_w).unwrap());
        }
        let g_raw_q4_odd = dev.create_u32_from_bytes(&raw_q4_odd);
        let g_out_q4_odd_a = dev.empty_f32(odd_rows);
        let g_out_q4_odd_b = dev.empty_f32(odd_rows);
        gemv::gemv_q4k_direct_q8_1_b1(
            &dev,
            &g_raw_q4_odd,
            &g_xqs,
            &g_xsc,
            &g_out_q4_odd_a,
            odd_rows,
            cols,
        );
        gemv::gemv_q4k_direct_q8_1_sums_b1(
            &dev,
            &g_raw_q4_odd,
            &g_xqs,
            &g_xsc,
            &g_xsm,
            &g_out_q4_odd_b,
            odd_rows,
            cols,
        );
        let v4a = dev.read_f32(&g_out_q4_odd_a).unwrap();
        let v4b = dev.read_f32(&g_out_q4_odd_b).unwrap();
        assert!(
            max_abs_diff(&v4a, &v4b) < 1e-3,
            "q4k_direct_q8_1_sums odd_rows=257 max_err={}",
            max_abs_diff(&v4a, &v4b)
        );
        assert!(
            cosine(&v4a, &v4b) > 0.999,
            "q4k_direct_q8_1_sums odd_rows=257 cos={}",
            cosine(&v4a, &v4b)
        );

        let n_sub6_odd = cols / 16;
        let mut q6_ql_odd = vec![0u32; odd_rows * n_sub6_odd * 2];
        let mut q6_qh_odd = vec![0u32; odd_rows * n_sub6_odd];
        let mut q6_sc_odd = vec![0u32; odd_rows * (n_sub6_odd / 2)];
        for r in 0..odd_rows {
            for b in 0..(n_sub6_odd / 2) {
                let d0 = half::f16::from_f32(0.008 + ((r + b) % 9) as f32 * 0.003).to_bits() as u32;
                let d1 =
                    half::f16::from_f32(0.007 + ((r * 2 + b) % 7) as f32 * 0.004).to_bits() as u32;
                q6_sc_odd[r * (n_sub6_odd / 2) + b] = d0 | (d1 << 16);
            }
            for s in 0..n_sub6_odd {
                let idx = r * n_sub6_odd + s;
                q6_qh_odd[idx] = ((r * 97 + s * 31) as u32).wrapping_mul(0x1234_5678);
                q6_ql_odd[idx * 2] = ((r * 19 + s * 11) as u32).wrapping_mul(0x2468_1357);
                q6_ql_odd[idx * 2 + 1] = ((r * 23 + s * 13) as u32).wrapping_mul(0x1357_9BDF);
            }
        }
        let g_q6_ql_odd = dev.create_u32(&q6_ql_odd);
        let g_q6_qh_odd = dev.create_u32(&q6_qh_odd);
        let g_q6_sc_odd = dev.create_u32(&q6_sc_odd);
        let g_out_q6_odd_ref = dev.empty_f32(odd_rows);
        let g_out_q6_odd_got = dev.empty_f32(odd_rows);
        gemv::gemv_q6k_soa(
            &dev,
            &g_q6_ql_odd,
            &g_q6_qh_odd,
            &g_q6_sc_odd,
            &gx,
            &g_out_q6_odd_ref,
            odd_rows,
            cols,
            1,
        );
        gemv::gemv_q6k_soa_q8_1_b1(
            &dev,
            &g_q6_ql_odd,
            &g_q6_qh_odd,
            &g_q6_sc_odd,
            &g_xqs,
            &g_xsc,
            &g_out_q6_odd_got,
            odd_rows,
            cols,
        );
        let v6_ref = dev.read_f32(&g_out_q6_odd_ref).unwrap();
        let v6_got = dev.read_f32(&g_out_q6_odd_got).unwrap();
        assert!(
            cosine(&v6_ref, &v6_got) > 0.999,
            "q6k_soa_q8_1_b1 odd_rows=257 cos={}",
            cosine(&v6_ref, &v6_got)
        );
    }

    if dev.supports_cmma_f16_f32 && dev.profile.plane_dim == 32 {
        let batch = 128usize;
        let xb: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.013).cos() * 0.4)
            .collect();
        let g_xb = dev.create_f32(&xb);
        let g_out_m = dev.empty_f32(batch * rows);
        gemm::gemm_q6k_direct(&dev, &g_raw_q6, &g_xb, &g_out_m, batch, rows, cols);
        let got_m = dev.read_f32(&g_out_m).unwrap();
        let mut ref_row0 = vec![0.0f32; rows];
        for r in 0..rows {
            ref_row0[r] = deq_q6[r * cols..(r + 1) * cols]
                .iter()
                .zip(xb[..cols].iter())
                .map(|(a, b)| a * b)
                .sum();
        }
        let cm = cosine(&ref_row0, &got_m[..rows]);
        assert!(cm > 0.999, "gemm_q6k_direct row0 cos={cm}");

        let g_out_sw = dev.empty_f32(batch * 128);
        assert!(gemm::gemm_q6k_direct_gate_up_swiglu_wmma(
            &dev, &g_raw_q6, &g_raw_q6, &g_xb, &g_out_sw, batch, 128, cols,
        ));
        let got_sw = dev.read_f32(&g_out_sw).unwrap();
        let ref_sw0: Vec<f32> = ref_row0[..128]
            .iter()
            .map(|&v| (v / (1.0 + (-v).exp())) * v)
            .collect();
        let csw = cosine(&ref_sw0, &got_sw[..128]);
        assert!(csw > 0.999, "gemm_q6k_direct_gate_up_swiglu row0 cos={csw}");
    }
}

#[test]
fn dq4_prefill_wmma_stride_parity() {
    let dev = test_device();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 {
        return;
    }
    eprintln!("DQ4 WMMA parity on {}", dev.profile.backend_name);

    // Exercise the 32x32, 64x64, 64x128 and 128x128 dispatches respectively.
    // Multiple K tiles exercise both shared matrices.
    for (batch, rows) in [(32, 128), (128, 2048), (128, 2560), (192, 1536)] {
        let cols = 128;
        let w: Vec<_> = (0..rows * cols)
            .map(|i| ((i * 37 % 251) as f32 - 125.0) / 512.0)
            .collect();
        let x: Vec<_> = (0..batch * cols)
            .map(|i| ((i * 13 % 101) as f32 - 50.0) / 128.0)
            .collect();
        let packed = crate::core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut weights = vec![0.0; rows * cols];
        for (row, dst) in weights.chunks_exact_mut(cols).enumerate() {
            crate::core::dequantize_uprog24_row(&packed, row, dst, false).unwrap();
        }
        let expected = crate::core::cpu_matvec_f32(&weights, &x, rows, cols, batch);
        let rotated = dev.empty_f32(x.len());
        quant::fwht_rows_block32(&dev, &dev.create_f32(&x), &rotated, x.len());
        let output = dev.empty_f32(batch * rows);
        quant::gemm_uprog24_full(
            &dev,
            &dev.create_u32(&packed.plane_hi),
            &dev.create_u32(&packed.plane_lo),
            &dev.create_u32(&packed.scales),
            &rotated,
            &output,
            batch,
            rows,
            cols,
        );
        let got = dev.read_f32(&output).unwrap();
        assert!(got.iter().all(|v| v.is_finite()));
        let error = max_abs_diff(&got, &expected);
        assert!(error < 0.02, "batch={batch} rows={rows} max error={error}");
    }
}

#[test]
fn uprog45_46_batched_blocksum_matches_batch1_tokens() {
    let dev = test_device();
    let (rows, cols) = (72usize, 1024usize);
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 37 + 13) % 89) as f32 - 44.0) * 0.015)
        .collect();
    let q45 = crate::core::quantize_uprog45(&w, rows, cols).unwrap();
    let g45_b4 = dev.create_u32(&q45.plane_b4);
    let g45_b1 = dev.create_u32(&q45.plane_b1);
    let g45_sc = dev.create_u32(&q45.scales);
    let q46 = crate::core::quantize_uprog46(&w, rows, cols).unwrap();
    let g46_b4 = dev.create_u32(&q46.plane_b4);
    let g46_b2 = dev.create_u32(&q46.plane_b2);
    let g46_sc = dev.create_u32(&q46.scales);

    for batch in [2usize, 5, 9] {
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 29 + 7) % 67) as f32 - 33.0) * 0.025)
            .collect();
        let gx = dev.create_f32(&x);
        let total_in = batch * cols;
        let g_qs = dev.empty_u32((total_in / 4).next_multiple_of(4));
        let g_sc = dev.empty_f32(total_in / 32);
        let g_sm = dev.empty_u32(total_in / 32);
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &gx, &g_qs, &g_sc, &g_sm, total_in);

        // References: each token quantized + projected by the batch-1 kernels.
        let mut ref46 = Vec::with_capacity(batch * rows);
        let mut ref45 = Vec::with_capacity(batch * rows);
        for t in 0..batch {
            let gx_t = dev.create_f32(&x[t * cols..(t + 1) * cols]);
            let qs_t = dev.empty_u32((cols / 4).next_multiple_of(4));
            let sc_t = dev.empty_f32(cols / 32);
            let sm_t = dev.empty_u32(cols / 32);
            quant::fwht_rows_block32_q8_1_blocksum(&dev, &gx_t, &qs_t, &sc_t, &sm_t, cols);
            let g_out = dev.empty_f32(rows);
            quant::gemv_uprog46_q8_1_dp4a(
                &dev, &g46_b4, &g46_b2, &g46_sc, &qs_t, &sc_t, &sm_t, &g_out, rows, cols, 6,
            );
            ref46.extend_from_slice(&dev.read_f32(&g_out).unwrap());
            quant::gemv_uprog45_q8_1_dp4a(
                &dev, &g45_b4, &g45_b1, &g45_sc, &qs_t, &sc_t, &sm_t, &g_out, rows, cols, false,
            );
            ref45.extend_from_slice(&dev.read_f32(&g_out).unwrap());
        }

        let g46_out = dev.empty_f32(batch * rows);
        assert!(quant::gemv_uprog46_q8_1_blocksum_batched(
            &dev, &g46_b4, &g46_b2, &g46_sc, &g_qs, &g_sc, &g_sm, &g46_out, rows, cols, batch,
        ));
        let d46 = max_abs_diff(&dev.read_f32(&g46_out).unwrap(), &ref46);
        assert!(d46 < 1e-5, "uprog46 batch={batch} diff={d46}");

        let g45_out = dev.empty_f32(batch * rows);
        assert!(quant::gemv_uprog45_q8_1_blocksum_batched(
            &dev, &g45_b4, &g45_b1, &g45_sc, &g_qs, &g_sc, &g_sm, &g45_out, rows, cols, batch,
            false,
        ));
        let d45 = max_abs_diff(&dev.read_f32(&g45_out).unwrap(), &ref45);
        assert!(d45 < 1e-5, "uprog45 batch={batch} diff={d45}");
    }
}
