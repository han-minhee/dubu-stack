use super::super::common::*;
use crate::kernels::*;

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
