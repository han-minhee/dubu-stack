use super::super::common::*;
use crate::kernels::*;
#[cfg(feature = "cpu")]
use dubu_core::core::DType;
use dubu_core::core::quantize_q4_k_row;

#[test]
fn q4k_sums_and_rms_norm_sums_parity() {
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

    if dev.supports_native_dp4a && dev.supports_f16 {
        let g_xqs = dev.empty_u32(cols / 4);
        let g_xsc = dev.empty_f32(cols / 32);
        let g_xsm = dev.empty_u32(cols / 32);
        moe::quantize_f32_to_q8_1_sums(&dev, &gx, &g_xqs, &g_xsc, &g_xsm, cols);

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
        let packed = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut weights = vec![0.0; rows * cols];
        for (row, dst) in weights.chunks_exact_mut(cols).enumerate() {
            dubu_core::core::dequantize_uprog24_row(&packed, row, dst, false).unwrap();
        }
        let expected = dubu_core::core::cpu_matvec_f32(&weights, &x, rows, cols, batch);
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
    let q45 = dubu_core::core::quantize_uprog45(&w, rows, cols).unwrap();
    let g45_b4 = dev.create_u32(&q45.plane_b4);
    let g45_b1 = dev.create_u32(&q45.plane_b1);
    let g45_sc = dev.create_u32(&q45.scales);
    let q46 = dubu_core::core::quantize_uprog46(&w, rows, cols).unwrap();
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

/// Compare the same projections with DUBU_CPU_Q8 and DUBU_CPU_DENSE set to 0 or 1.
#[cfg(feature = "cpu")]
#[test]
#[ignore = "provide a small generated .dubu shard via DUBU_CPU_TEST_SHARD"]
fn cpu_shard_projections() {
    use dubu_core::core::ShardFile;
    use dubu_models::models::weights::load_shard_matrix;
    use std::time::Instant;

    let path = std::env::var_os("DUBU_CPU_TEST_SHARD").unwrap();
    let shard = ShardFile::open(std::path::Path::new(&path)).unwrap();
    let dev = Device::init(BackendPreference::Cpu).unwrap();
    let mut matrices = 0;
    let mut totals = [0.; 2];
    for e in &shard.header.tensors {
        let &[rows, cols] = e.shape.as_slice() else {
            continue;
        };
        if rows < 8
            || cols == 0
            || !cols.is_multiple_of(32)
            || !matches!(e.dtype, DType::Q8_0 | DType::F32)
        {
            continue;
        }
        let weights = load_shard_matrix(&dev, &shard, &e.name, &mut 0).unwrap();
        let decoded = if e.dtype == DType::F32 {
            shard
                .plane_bytes(e, "data")
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect::<Vec<_>>()
        } else {
            let q = shard.plane_bytes(e, "qs").unwrap();
            let scales = shard.plane_bytes(e, "scales").unwrap().as_chunks::<2>().0;
            let stride = cols.div_ceil(64) * 2;
            (0..rows * cols)
                .map(|i| {
                    let d = scales[(i / cols) * stride + (i % cols) / 32];
                    f32::from(q[i] as i8) * half::f16::from_le_bytes(d).to_f32()
                })
                .collect()
        };
        matrices += 1;
        for (total, batch) in totals.iter_mut().zip([1, 5]) {
            let x: Vec<_> = (0..batch * cols)
                .map(|i| (i as f32 * 0.217).sin())
                .collect();
            let input = dev.create_f32(&x);
            let y = dev.empty_f32(batch * rows);
            let tmp = dev.empty_f32(batch * rows.max(cols));
            let mut samples = [0.; 5];
            weights.linear(&dev, &input, &y, &tmp, batch);
            let got = dev.read_f32(&y).unwrap();
            for (i, &v) in got.iter().enumerate() {
                let xr = &x[i / rows * cols..][..cols];
                let wr = &decoded[i % rows * cols..][..cols];
                let expected: f32 = xr.iter().zip(wr).map(|(a, b)| a * b).sum();
                assert!(
                    (v - expected).abs() < 2e-4 * (1. + expected.abs()),
                    "{} [{i}]: {v} vs {expected}",
                    e.name
                );
            }
            for time in &mut samples {
                let start = Instant::now();
                weights.linear(&dev, &input, &y, &tmp, batch);
                dev.sync().unwrap();
                *time = start.elapsed().as_secs_f64() * 1e3;
            }
            samples.sort_by(f64::total_cmp);
            *total += samples[2];
        }
    }
    assert!(matrices > 0);
    println!(
        "{} rank {}: {matrices} matrices, sum of median projection times: batch 1 {:.3} ms, batch 5 {:.3} ms",
        shard.header.arch, shard.header.rank, totals[0], totals[1]
    );
}
