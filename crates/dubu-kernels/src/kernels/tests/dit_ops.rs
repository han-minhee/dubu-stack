use super::common::*;
use crate::kernels::{conv, gemm, norm, rope};

#[test]
fn gpu_gemm_bf16_wmma_parity() {
    let dev = test_device();
    for (batch, rows, cols) in [
        (70usize, 130usize, 128usize),
        (132usize, 130usize, 192usize),
    ] {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.35)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.5)
            .collect();

        let mut w_bf16_u32 = Vec::with_capacity(rows * cols / 2);
        let mut w_deq = Vec::with_capacity(rows * cols);
        for pair in w.as_chunks::<2>().0 {
            let b0 = half::bf16::from_f32(pair[0]);
            let b1 = half::bf16::from_f32(pair[1]);
            w_deq.push(b0.to_f32());
            w_deq.push(b1.to_f32());
            w_bf16_u32.push((b0.to_bits() as u32) | ((b1.to_bits() as u32) << 16));
        }

        let cpu = dubu_core::core::cpu_matvec_f32(&w_deq, &x, rows, cols, batch);
        let gw = dev.create_u32(&w_bf16_u32);
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);
        gemm::gemm_bf16_packed(&dev, &gw, &gx, &gout, batch, rows, cols);
        let gpu = dev.read_f32(&gout).unwrap();
        let err = max_abs_diff(&gpu, &cpu);
        let tol = if dev.supports_cmma_f16_f32 {
            5e-2
        } else {
            1e-2
        };
        assert!(
            err < tol,
            "gemm_bf16_packed ({batch},{rows},{cols}) parity err={err} >= tol={tol}"
        );
    }
}

#[test]
fn gpu_gemm_f16_and_q8_128x128_parity() {
    let dev = test_device();
    let (batch, rows, cols) = (132usize, 130usize, 192usize);
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.013).sin() * 0.35)
        .collect();
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| ((i as f32) * 0.019).cos() * 0.5)
        .collect();
    let gx = dev.create_f32(&x);
    let gout = dev.empty_f32(batch * rows);

    let mut w_f16_u32 = Vec::with_capacity(rows * cols / 2);
    let mut w_f16_deq = Vec::with_capacity(rows * cols);
    for pair in w.as_chunks::<2>().0 {
        let h0 = half::f16::from_f32(pair[0]);
        let h1 = half::f16::from_f32(pair[1]);
        w_f16_deq.push(h0.to_f32());
        w_f16_deq.push(h1.to_f32());
        w_f16_u32.push((h0.to_bits() as u32) | ((h1.to_bits() as u32) << 16));
    }
    let cpu_f16 = dubu_core::core::cpu_matvec_f32(&w_f16_deq, &x, rows, cols, batch);
    gemm::gemm_f16_packed(
        &dev,
        &dev.create_u32(&w_f16_u32),
        &gx,
        &gout,
        batch,
        rows,
        cols,
    );
    let gpu_f16 = dev.read_f32(&gout).unwrap();
    let err_f16 = max_abs_diff(&gpu_f16, &cpu_f16);
    assert!(err_f16 < 5e-2, "f16 128x128 err={err_f16}");

    let mut raw_q8 = Vec::new();
    let mut w_q8_deq = vec![0.0f32; rows * cols];
    let rb = dubu_core::core::DType::Q8_0.row_bytes(cols).unwrap();
    for r in 0..rows {
        let q = dubu_core::core::quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap();
        dubu_core::core::dequantize_row(
            dubu_core::core::DType::Q8_0,
            &q,
            &mut w_q8_deq[r * cols..(r + 1) * cols],
        )
        .unwrap();
        assert_eq!(q.len(), rb);
        raw_q8.extend_from_slice(&q);
    }
    let rep = dubu_core::core::repack_q8_0(&raw_q8, rows, cols).unwrap();
    let cpu_q8 = dubu_core::core::cpu_matvec_f32(&w_q8_deq, &x, rows, cols, batch);
    gemm::gemm_q8_0_soa(
        &dev,
        &dev.create_u32(&rep.qs),
        &dev.create_u32(&rep.scales),
        &gx,
        &gout,
        batch,
        rows,
        cols,
        rep.scales_per_row_u32,
    );
    let gpu_q8 = dev.read_f32(&gout).unwrap();
    let err_q8 = max_abs_diff(&gpu_q8, &cpu_q8);
    assert!(err_q8 < 5e-2, "q8_0 128x128 err={err_q8}");
}

#[test]
fn gpu_layer_norm_adaln_and_gated_residual_parity() {
    let dev = test_device();
    let rows = 8usize;
    let cols = 192usize;
    let eps = 1e-6f32;
    let x: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.019).sin() * 0.8)
        .collect();
    let y: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.013).cos() * 0.6)
        .collect();

    for broadcast in [true, false] {
        let mod_len = if broadcast { cols } else { rows * cols };
        let scale: Vec<f32> = (0..mod_len)
            .map(|i| ((i as f32) * 0.029).sin() * 0.3)
            .collect();
        let shift: Vec<f32> = (0..mod_len)
            .map(|i| ((i as f32) * 0.037).cos() * 0.2)
            .collect();
        let gate: Vec<f32> = (0..mod_len)
            .map(|i| ((i as f32) * 0.041).sin() * 0.5)
            .collect();

        let gx = dev.create_f32(&x);
        let gs = dev.create_f32(&scale);
        let gsh = dev.create_f32(&shift);
        let gout = dev.empty_f32(rows * cols);
        norm::layer_norm_adaln_modulate(&dev, &gx, &gs, &gsh, &gout, rows, cols, eps, broadcast);
        let gpu = dev.read_f32(&gout).unwrap();

        let mut expected = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let mean = row.iter().sum::<f32>() / cols as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
            let inv = 1.0 / (var + eps).sqrt();
            let mo = if broadcast { 0 } else { r * cols };
            for c in 0..cols {
                expected[r * cols + c] =
                    (row[c] - mean) * inv * (1.0 + scale[mo + c]) + shift[mo + c];
            }
        }
        let err = max_abs_diff(&gpu, &expected);
        assert!(err < 1e-4, "adaln broadcast={broadcast} err={err}");

        let gres = dev.create_f32(&x);
        let gg = dev.create_f32(&gate);
        let gy = dev.create_f32(&y);
        norm::residual_gated_add(&dev, &gres, &gg, &gy, rows, cols, broadcast);
        let gpu_res = dev.read_f32(&gres).unwrap();
        let mut exp_res = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let mo = if broadcast { 0 } else { r * cols };
            for c in 0..cols {
                exp_res[r * cols + c] = x[r * cols + c] + gate[mo + c] * y[r * cols + c];
            }
        }
        let rerr = max_abs_diff(&gpu_res, &exp_res);
        assert!(
            rerr < 1e-5,
            "residual_gated_add broadcast={broadcast} err={rerr}"
        );
    }
}

#[test]
fn gpu_nd_rope_and_qk_norm_parity() {
    let dev = test_device();
    let seq = 17usize;
    let nh = 4usize;
    let hd = 128usize;
    let half_hd = hd / 2;
    let eps = 1e-6f32;

    let buf: Vec<f32> = (0..seq * nh * hd)
        .map(|i| ((i as f32) * 0.017).sin() * 0.7)
        .collect();
    let cos_tbl: Vec<f32> = (0..seq * half_hd)
        .map(|i| ((i as f32) * 0.05).cos())
        .collect();
    let sin_tbl: Vec<f32> = (0..seq * half_hd)
        .map(|i| ((i as f32) * 0.05).sin())
        .collect();

    for neox in [false, true] {
        let gbuf = dev.create_f32(&buf);
        let gcos = dev.create_f32(&cos_tbl);
        let gsin = dev.create_f32(&sin_tbl);
        rope::rope_apply_cos_sin_inplace(&dev, &gbuf, &gcos, &gsin, seq, nh, hd, neox);
        let gpu = dev.read_f32(&gbuf).unwrap();

        let mut exp = buf.clone();
        for b in 0..seq {
            for h in 0..nh {
                let base = (b * nh + h) * hd;
                for p in 0..half_hd {
                    let c = cos_tbl[b * half_hd + p];
                    let s = sin_tbl[b * half_hd + p];
                    let (i0, i1) = if neox {
                        (p, p + half_hd)
                    } else {
                        (2 * p, 2 * p + 1)
                    };
                    let v0 = buf[base + i0];
                    let v1 = buf[base + i1];
                    exp[base + i0] = v0 * c - v1 * s;
                    exp[base + i1] = v1 * c + v0 * s;
                }
            }
        }
        assert!(max_abs_diff(&gpu, &exp) < 1e-5, "nd_rope neox={neox}");

        for per_chan in [false, true] {
            let w_len = if per_chan { nh * hd } else { hd };
            let nw: Vec<f32> = (0..w_len)
                .map(|i| 0.7 + 0.5 * ((i as f32) * 0.03).sin())
                .collect();
            let gbuf2 = dev.create_f32(&buf);
            let gnw = dev.create_f32(&nw);
            rope::qk_rms_norm_rope_cos_sin(
                &dev, &gbuf2, &gnw, &gcos, &gsin, seq, nh, hd, eps, neox, per_chan,
            );
            let gpu2 = dev.read_f32(&gbuf2).unwrap();

            let mut exp2 = vec![0.0f32; seq * nh * hd];
            for b in 0..seq {
                for h in 0..nh {
                    let base = (b * nh + h) * hd;
                    let wb = if per_chan { h * hd } else { 0 };
                    let ss = buf[base..base + hd].iter().map(|v| v * v).sum::<f32>() / hd as f32;
                    let inv = 1.0 / (ss + eps).sqrt();
                    let normed: Vec<f32> =
                        (0..hd).map(|d| buf[base + d] * inv * nw[wb + d]).collect();
                    for p in 0..half_hd {
                        let c = cos_tbl[b * half_hd + p];
                        let s = sin_tbl[b * half_hd + p];
                        let (i0, i1) = if neox {
                            (p, p + half_hd)
                        } else {
                            (2 * p, 2 * p + 1)
                        };
                        exp2[base + i0] = normed[i0] * c - normed[i1] * s;
                        exp2[base + i1] = normed[i1] * c + normed[i0] * s;
                    }
                }
            }
            assert!(
                max_abs_diff(&gpu2, &exp2) < 1e-5,
                "qk_rms_norm_rope neox={neox} per_chan={per_chan}"
            );
        }
    }
}

#[test]
fn gpu_conv2d_helpers_parity() {
    let dev = test_device();
    let (c, h, w, groups) = (8usize, 6usize, 5usize, 2usize);
    let x: Vec<f32> = (0..c * h * w)
        .map(|i| ((i as f32) * 0.07).sin() * 1.2)
        .collect();
    let gamma: Vec<f32> = (0..c).map(|i| 0.8 + 0.1 * i as f32).collect();
    let beta: Vec<f32> = (0..c).map(|i| -0.2 + 0.05 * i as f32).collect();
    let eps = 1e-5f32;

    let gx = dev.create_f32(&x);
    let gg = dev.create_f32(&gamma);
    let gb = dev.create_f32(&beta);
    let gout = dev.empty_f32(c * h * w);
    conv::group_norm_silu_2d(&dev, &gx, &gg, &gb, &gout, c, h, w, groups, eps, true);
    let gpu_gn = dev.read_f32(&gout).unwrap();

    let cpg = c / groups;
    let hw = h * w;
    let mut exp_gn = vec![0.0f32; c * hw];
    for g in 0..groups {
        let base = g * cpg * hw;
        let n = cpg * hw;
        let mean = x[base..base + n].iter().sum::<f32>() / n as f32;
        let var = x[base..base + n]
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f32>()
            / n as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..n {
            let ch = g * cpg + i / hw;
            let y = (x[base + i] - mean) * inv * gamma[ch] + beta[ch];
            exp_gn[base + i] = y / (1.0 + (-y).exp());
        }
    }
    assert!(max_abs_diff(&gpu_gn, &exp_gn) < 1e-4, "group_norm_silu_2d");

    let gup = dev.empty_f32(c * h * 2 * w * 2);
    conv::upsample_nearest_2x(&dev, &gx, &gup, c, h, w);
    let gpu_up = dev.read_f32(&gup).unwrap();
    let mut exp_up = vec![0.0f32; c * h * 2 * w * 2];
    for ch in 0..c {
        for oy in 0..(h * 2) {
            for ox in 0..(w * 2) {
                exp_up[(ch * h * 2 + oy) * (w * 2) + ox] = x[(ch * h + oy / 2) * w + ox / 2];
            }
        }
    }
    assert!(max_abs_diff(&gpu_up, &exp_up) < 1e-6, "upsample_nearest_2x");

    let (kh, kw, ph, pw) = (3usize, 3usize, 1usize, 1usize);
    let gcols = dev.empty_f32(h * w * c * kh * kw);
    conv::im2col_2d_nchw(&dev, &gx, &gcols, c, h, w, kh, kw, ph, pw);
    let gpu_cols = dev.read_f32(&gcols).unwrap();
    let k_dim = c * kh * kw;
    let mut exp_cols = vec![0.0f32; h * w * k_dim];
    for oy in 0..h {
        for ox in 0..w {
            for ch in 0..c {
                for ky in 0..kh {
                    for kx in 0..kw {
                        let iy = oy + ky;
                        let ix = ox + kx;
                        let val = if iy >= ph && iy < h + ph && ix >= pw && ix < w + pw {
                            x[(ch * h + (iy - ph)) * w + (ix - pw)]
                        } else {
                            0.0
                        };
                        exp_cols[(oy * w + ox) * k_dim + (ch * kh + ky) * kw + kx] = val;
                    }
                }
            }
        }
    }
    assert!(max_abs_diff(&gpu_cols, &exp_cols) < 1e-6, "im2col_2d_nchw");
}
