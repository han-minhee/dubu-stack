use super::super::common::*;
use crate::kernels::*;

#[test]
fn swar_uprog24_and_fwht_blocksum_fused_norm_parity() {
    let dev = test_device();
    let (rows, cols) = (16usize, 128usize);
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.021)
        .collect();
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 29 + 5) % 61) as f32 - 30.0) * 0.03)
        .collect();
    let mut x_rot = x.clone();
    dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();

    // 1. SWAR zero-mul U_PROG24 GEMV & dp4a parity
    let q = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
    let g_hi = dev.create_u32(&q.plane_hi);
    let g_lo = dev.create_u32(&q.plane_lo);
    let g_sc = dev.create_u32(&q.scales);
    let g_xr = dev.create_f32(&x_rot);
    let g_out_d = dev.empty_f32(rows);
    let g_out_f = dev.empty_f32(rows);
    quant::gemv_uprog24_draft(&dev, &g_hi, &g_sc, &g_xr, &g_out_d, rows, cols);
    quant::gemv_uprog24_full(&dev, &g_hi, &g_lo, &g_sc, &g_xr, &g_out_f, rows, cols);
    let gpu_d = dev.read_f32(&g_out_d).unwrap();
    let gpu_f = dev.read_f32(&g_out_f).unwrap();

    let mut cpu_d = vec![0.0f32; rows];
    let mut cpu_f = vec![0.0f32; rows];
    let mut row_buf = vec![0.0f32; cols];
    for r in 0..rows {
        dubu_core::core::dequantize_uprog24_row(&q, r, &mut row_buf, true).unwrap();
        cpu_d[r] = row_buf.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        dubu_core::core::dequantize_uprog24_row(&q, r, &mut row_buf, false).unwrap();
        cpu_f[r] = row_buf.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    }
    assert!(
        max_abs_diff(&gpu_d, &cpu_d) < 2e-2,
        "uprog24 draft diff={}",
        max_abs_diff(&gpu_d, &cpu_d)
    );
    assert!(
        max_abs_diff(&gpu_f, &cpu_f) < 2e-2,
        "uprog24 full diff={}",
        max_abs_diff(&gpu_f, &cpu_f)
    );

    let g_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
    let g_xsc = dev.empty_f32(cols / 32);
    let g_xsm = dev.empty_u32(cols / 32);
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &dev.create_f32(&x), &g_qs, &g_xsc, &g_xsm, cols);
    let gpu_qs = dev.read_u32(&g_qs).unwrap();
    let gpu_xsc = dev.read_f32(&g_xsc).unwrap();
    let gpu_xsm = dev.read_u32(&g_xsm).unwrap();

    // Check block_sum invariant directly against unpacked q8 words.
    for blk in 0..(cols / 32) {
        let mut sum = 0i32;
        for w_idx in 0..8 {
            let word = gpu_qs[blk * 8 + w_idx];
            for b in 0..4 {
                sum += ((word >> (b * 8)) & 0xFF) as u8 as i8 as i32;
            }
        }
        assert_eq!(gpu_xsm[blk] as i32, sum, "block_sum mismatch blk={blk}");
        assert!(gpu_xsc[blk] >= 0.0);
    }

    let g_out_q8 = dev.empty_f32(rows);
    quant::gemv_uprog24_full_q8_1_dp4a(
        &dev, &g_hi, &g_lo, &g_sc, &g_qs, &g_xsc, &g_out_q8, rows, cols,
    );
    let gpu_q8 = dev.read_f32(&g_out_q8).unwrap();
    assert!(
        max_abs_diff(&gpu_q8, &cpu_f) < 0.08,
        "uprog24 dp4a diff={}",
        max_abs_diff(&gpu_q8, &cpu_f)
    );
    quant::gemv_uprog24_full_q8_1_blocksum_dp4a(
        &dev, &g_hi, &g_lo, &g_sc, &g_qs, &g_xsc, &g_xsm, &g_out_q8, rows, cols,
    );
    let gpu_q8_bs = dev.read_f32(&g_out_q8).unwrap();
    assert!(
        max_abs_diff(&gpu_q8_bs, &cpu_f) < 0.08,
        "uprog24 blocksum dp4a diff={}",
        max_abs_diff(&gpu_q8_bs, &cpu_f)
    );

    // 2. fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum
    let n_rows = 2usize;
    let res_in: Vec<f32> = (0..n_rows * cols)
        .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.04)
        .collect();
    let delta: Vec<f32> = (0..n_rows * cols)
        .map(|i| (((i * 11 + 7) % 37) as f32 - 18.0) * 0.02)
        .collect();
    let peer_f32: Vec<f32> = (0..n_rows * cols)
        .map(|i| half::bf16::from_f32((((i * 7 + 1) % 23) as f32 - 11.0) * 0.02).to_f32())
        .collect();
    let peer_u32: Vec<u32> = (0..(n_rows * cols) / 2)
        .map(|i| {
            let b0 = half::bf16::from_f32(peer_f32[i * 2]).to_bits() as u32;
            let b1 = half::bf16::from_f32(peer_f32[i * 2 + 1]).to_bits() as u32;
            b0 | (b1 << 16)
        })
        .collect();
    let nw: Vec<f32> = (0..cols).map(|i| 0.75 + (i % 5) as f32 * 0.1).collect();
    let eps = 1e-6f32;
    let g_res = dev.create_f32(&res_in);
    let g_del = dev.create_f32(&delta);
    let g_peer = dev.create_u32(&peer_u32);
    let g_nw = dev.create_f32(&nw);
    let g_normed = dev.empty_f32(n_rows * cols);
    let g_nqs = dev.empty_u32((n_rows * cols / 4).next_multiple_of(4));
    let g_nsc = dev.empty_f32(n_rows * cols / 32);
    let g_nsm = dev.empty_u32(n_rows * cols / 32);
    norm::fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum(
        &dev,
        &g_res,
        Some(&g_del),
        Some(&g_peer),
        &g_nw,
        &g_normed,
        &g_nqs,
        &g_nsc,
        &g_nsm,
        n_rows,
        cols,
        eps,
    );
    let got_normed = dev.read_f32(&g_normed).unwrap();
    let got_nqs = dev.read_u32(&g_nqs).unwrap();
    let got_nsc = dev.read_f32(&g_nsc).unwrap();
    let got_nsm = dev.read_u32(&g_nsm).unwrap();

    let mut cpu_normed = vec![0.0f32; n_rows * cols];
    for r in 0..n_rows {
        let mut updated = vec![0.0f32; cols];
        for c in 0..cols {
            updated[c] = res_in[r * cols + c] + delta[r * cols + c] + peer_f32[r * cols + c];
        }
        let ms: f32 = updated.iter().map(|v| v * v).sum::<f32>() / (cols as f32);
        let inv = 1.0f32 / (ms + eps).sqrt();
        for c in 0..cols {
            cpu_normed[r * cols + c] = updated[c] * inv * nw[c];
        }
    }
    assert!(max_abs_diff(&got_normed, &cpu_normed) < 1e-4);
    let mut cpu_rot = cpu_normed.clone();
    dubu_core::core::fwht_blocks32(&mut cpu_rot).unwrap();
    for blk in 0..(n_rows * cols / 32) {
        let mut sum = 0i32;
        let mut deq = [0.0f32; 32];
        for w_idx in 0..8 {
            let word = got_nqs[blk * 8 + w_idx];
            for b in 0..4 {
                let qv = ((word >> (b * 8)) & 0xFF) as u8 as i8;
                sum += qv as i32;
                deq[w_idx * 4 + b] = (qv as f32) * got_nsc[blk];
            }
        }
        assert_eq!(got_nsm[blk] as i32, sum);
        assert!(max_abs_diff(&deq, &cpu_rot[blk * 32..(blk + 1) * 32]) < 0.03);
    }

    // 3. Single-node rms_norm_fwht_q8_1_blocksum & fused_add_rms_norm_fwht_q8_1_blocksum
    let g_sn = dev.empty_f32(n_rows * cols);
    let g_sqs = dev.empty_u32((n_rows * cols / 4).next_multiple_of(4));
    let g_ssc = dev.empty_f32(n_rows * cols / 32);
    let g_ssm = dev.empty_u32(n_rows * cols / 32);
    let mut x_single = res_in.clone();
    for i in 0..x_single.len() {
        x_single[i] += delta[i] + peer_f32[i];
    }
    let g_xs = dev.create_f32(&x_single);
    norm::rms_norm_fwht_q8_1_blocksum(
        &dev, &g_xs, &g_nw, &g_sn, &g_sqs, &g_ssc, &g_ssm, n_rows, cols, eps,
    );
    assert!(max_abs_diff(&dev.read_f32(&g_sn).unwrap(), &cpu_normed) < 1e-4);
    assert_eq!(dev.read_u32(&g_ssm).unwrap(), got_nsm);
}

#[test]
fn uma_and_uprog24_batch_sweep_parity() {
    let dev = test_device();
    let (rows, cols) = (64usize, 128usize);
    let mut w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 37 + 13) % 89) as f32 - 44.0) * 0.018)
        .collect();
    for r in 0..rows {
        w[r * cols + (r * 5) % cols] = if r % 2 == 0 { 1.8 } else { -1.8 };
    }
    let u24 = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
    let p46 = dubu_core::core::quantize_uprog46(&w, rows, cols).unwrap();
    let u3 = dubu_core::core::quantize_u3_sliced(&w, rows, cols).unwrap();
    let u8h = dubu_core::core::quantize_u8_h(&w, rows, cols).unwrap();

    let g_24_hi = dev.create_u32(&u24.plane_hi);
    let g_24_lo = dev.create_u32(&u24.plane_lo);
    let g_24_sc = dev.create_u32(&u24.scales);
    let g_46_b4 = dev.create_u32(&p46.plane_b4);
    let g_46_b2 = dev.create_u32(&p46.plane_b2);
    let g_46_sc = dev.create_u32(&p46.scales);
    let g_u3_b2 = dev.create_u32(&u3.plane_b2);
    let g_u3_b1 = dev.create_u32(&u3.plane_b1);
    let g_u3_sc = dev.create_u32(&u3.scales);
    let g_u8_qs = dev.create_u32(&u8h.qs);
    let g_u8_sc = dev.create_u32(&u8h.scales);

    let deq = |f: &mut dyn FnMut(usize, &mut [f32])| -> Vec<f32> {
        let mut full = vec![0.0f32; rows * cols];
        for r in 0..rows {
            f(r, &mut full[r * cols..(r + 1) * cols]);
        }
        full
    };
    let w24 = deq(&mut |r, d| dubu_core::core::dequantize_uprog24_row(&u24, r, d, false).unwrap());
    let w46 = deq(&mut |r, d| dubu_core::core::dequantize_uprog46_row(&p46, r, d, 6).unwrap());
    let wu3 = deq(&mut |r, d| dubu_core::core::dequantize_u3_sliced_row(&u3, r, d, false).unwrap());
    let wu8 = deq(&mut |r, d| dubu_core::core::dequantize_u8_h_row(&u8h, r, d).unwrap());

    for batch in [1usize, 16, 32, 64] {
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 19 + 7) % 61) as f32 - 30.0) * 0.021)
            .collect();
        let mut x_rot = x.clone();
        dubu_core::core::fwht_blocks32(&mut x_rot).unwrap();
        let g_xr = dev.create_f32(&x_rot);
        let g_out = dev.empty_f32(batch * rows);
        let ref_mm = |wf: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; batch * rows];
            for b in 0..batch {
                for r in 0..rows {
                    out[b * rows + r] = wf[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x[b * cols..(b + 1) * cols].iter())
                        .map(|(a, c)| a * c)
                        .sum();
                }
            }
            out
        };

        quant::gemm_uprog24_full(
            &dev, &g_24_hi, &g_24_lo, &g_24_sc, &g_xr, &g_out, batch, rows, cols,
        );
        let d24 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&w24));
        assert!(d24 < 6e-2, "uprog24 batch={batch} diff={d24}");

        if batch == 1 {
            quant::gemv_uprog46(
                &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_xr, &g_out, rows, cols, 6,
            );
        } else {
            quant::gemm_uprog46(
                &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_xr, &g_out, batch, rows, cols,
            );
        }
        let d46 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&w46));
        assert!(d46 < 6e-2, "uprog46 batch={batch} diff={d46}");

        if batch == 1 {
            quant::gemv_u3_sliced(
                &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_xr, &g_out, rows, cols, false,
            );
        } else {
            quant::gemm_u3_sliced(
                &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_xr, &g_out, batch, rows, cols,
            );
        }
        let du3 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&wu3));
        assert!(du3 < 6e-2, "u3_sliced batch={batch} diff={du3}");

        if batch == 1 {
            quant::gemv_u8_h(&dev, &g_u8_qs, &g_u8_sc, &g_xr, &g_out, rows, cols);
        } else {
            quant::gemm_u8_h(&dev, &g_u8_qs, &g_u8_sc, &g_xr, &g_out, batch, rows, cols);
        }
        let du8 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&wu8));
        assert!(du8 < 6e-2, "u8_h batch={batch} diff={du8}");
    }
}
