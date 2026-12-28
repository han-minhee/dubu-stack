use super::*;
use crate::kernels::backend::BackendPreference;

#[test]
fn hiprtc_submission_failure_allows_full_output_rewrite() {
    let dev = Device::init(BackendPreference::Hip).unwrap();
    let x = dev.create_f32(&[1.0; 512]);
    let weight = dev.create_f32(&[2.0; 512]);
    let out = dev.empty_f32(512);
    // Reject the submission before launching a kernel, then exercise the
    // same full-output fallback used when HIPRTC declines a dispatch.
    let ok = unsafe {
        enqueue(
            &dev,
            std::array::from_ref(&x.handle),
            &out,
            1024,
            |_, _, _, _| Err(hiprtc_err("injected HIPRTC launch failure")),
        )
    };
    assert!(!ok);
    assert!(dev.client.check([&out.handle]).is_err());
    crate::kernels::norm::rms_norm(&dev, &x, &weight, &out, 1, 512, 1e-5);
    assert!(
        dev.read_f32(&out)
            .unwrap()
            .iter()
            .all(|v| (v - 2.0).abs() < 1e-4)
    );
}

#[test]
fn hiprtc_packed_gemm_orders_cubecl_work() {
    let dev = Device::init(BackendPreference::Hip).unwrap();
    if !can_use_hiprtc(&dev) {
        return;
    }
    // Submit both conversions before reading either output. Each stream
    // owns its inputs and consumes a different scratch representation.
    let pending = [(false, 0x3c003c00, 1.0), (true, 0x3f803f80, 3.0)].map(|(bf16, one, value)| {
        let stream = cubecl::stream::StreamId::allocate();
        let out = stream.executes(|| {
            let x = dev.create_f32(&[value; 128 * 64]);
            let w = dev.create_u32(&[one; 128 * 64 / 2]);
            let out = dev.empty_f32(128 * 128);
            crate::kernels::activation::scale_inplace(&dev, &x, x.len, 2.0);
            let gemm = if bf16 {
                try_gemm_bf16_packed
            } else {
                try_gemm_f16_packed
            };
            assert!(gemm(&dev, &w, &x, &out, 128, 128, 64));
            crate::kernels::activation::scale_inplace(&dev, &out, out.len, 0.5);
            out
        });
        (stream, out, value * 64.0)
    });
    for (stream, out, expected) in pending {
        let values = stream.executes(|| dev.read_f32(&out).unwrap());
        assert!(values.iter().all(|&v| v == expected));
    }
}

fn test_ue5m3(b: u8) -> f32 {
    if b == 0 {
        0.0
    } else {
        f32::from_bits((((b as u32 >> 3) + 110) << 23) | ((b as u32 & 7) << 20))
    }
}

fn test_lcg(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn test_fwht32(v: &mut [f32; 32]) {
    let mut h = 1;
    while h < 32 {
        let mut i = 0;
        while i < 32 {
            for j in 0..h {
                let a = v[i + j];
                let b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let s = 1.0f32 / (32.0f32).sqrt();
    for x in v.iter_mut() {
        *x *= s;
    }
}

fn test_quant_q8_1_blk32(v: &[f32; 32]) -> ([u32; 8], f32, i32) {
    let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let d = amax / 127.0;
    let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let mut qs = [0u32; 8];
    let mut qsum = 0i32;
    for (i, &x) in v.iter().enumerate() {
        let q = (x * inv_d).round_ties_even().clamp(-127.0, 127.0) as i32;
        qsum += q;
        qs[i / 4] |= ((q as u8) as u32) << ((i % 4) * 8);
    }
    (qs, d, qsum)
}

fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    let mut max_err = 0.0f32;
    let mut max_idx = 0usize;
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}] is non-finite ({g})");
        let err = (g - e).abs();
        if err > max_err {
            max_err = err;
            max_idx = i;
        }
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err} > {tol} at idx={max_idx} (got={}, exp={})",
        got[max_idx],
        exp[max_idx]
    );
}

fn rq_dequant_elem(
    fmt_id: u32,
    pa: &[u32],
    pb: &[u32],
    sa: &[u32],
    sb: &[u32],
    row: usize,
    col: usize,
    bpr: usize,
) -> f32 {
    let rq = row / 4;
    let r = row & 3;
    let blk = col / 32;
    let k = col & 31;
    let base = rq * bpr + blk;
    let sc_bpr = if fmt_id == 6 { bpr / 2 } else { bpr };
    let sc_idx = if fmt_id == 6 { blk / 2 } else { blk };
    let s = test_ue5m3((sa[rq * sc_bpr + sc_idx] >> (r * 8)) as u8);
    match fmt_id {
        0 | 6 => {
            let w = pa[(base * 2 + k / 16) * 4 + r];
            let q = (w >> ((k % 16) * 2)) & 3;
            (q as f32 - 1.5) * s
        }
        1 => {
            let w2 = pa[(base * 2 + k / 16) * 4 + r];
            let m1 = pb[base * 4 + r];
            let q = (((w2 >> ((k % 16) * 2)) & 3) << 1) | ((m1 >> k) & 1);
            (q as f32 - 3.5) * s
        }
        2 => {
            let sr = test_ue5m3((sb[base] >> (r * 8)) as u8);
            let wb = pa[(base * 2 + k / 16) * 4 + r];
            let wr = pb[(base * 2 + k / 16) * 4 + r];
            let qb = (wb >> ((k % 16) * 2)) & 3;
            let qr = (wr >> ((k % 16) * 2)) & 3;
            (qb as f32 - 1.5) * s + (qr as f32 - 1.5) * sr
        }
        3 => {
            let w4 = pa[(base * 4 + k / 8) * 4 + r];
            let m1 = pb[base * 4 + r];
            let q = (((w4 >> ((k % 8) * 4)) & 15) << 1) | ((m1 >> k) & 1);
            (q as f32 - 15.5) * s
        }
        4 => {
            let w4 = pa[(base * 4 + k / 8) * 4 + r];
            let b2 = pb[(base * 2 + k / 16) * 4 + r];
            let q = (((w4 >> ((k % 8) * 4)) & 15) << 2) | ((b2 >> ((k % 16) * 2)) & 3);
            (q as f32 - 31.5) * s
        }
        5 => {
            let w = pa[(base * 8 + k / 4) * 4 + r];
            let q = ((w >> ((k % 4) * 8)) as i8) as f32;
            q * s
        }
        _ => unreachable!(),
    }
}

#[test]
fn hiprtc_sdot4_gemv_and_moe_parity() {
    let dev = Device::init(BackendPreference::Hip).unwrap();
    if !can_use_hiprtc(&dev) {
        return;
    }
    let mut rng = 0x1234_5678_9abc_def0u64;
    let rows = 130usize;
    let r_pad = rows.div_ceil(4) * 4;
    let rq_cnt = r_pad / 4;
    let cols = 256usize;
    let bpr = cols / 32;

    // Deterministic Q8_1 activations
    let mut x_qs = vec![0u32; bpr * 8];
    let mut x_scales = vec![0.0f32; bpr];
    let mut x_sums = vec![0i32; bpr];
    let mut x_i8 = vec![0i32; cols];
    for b in 0..bpr {
        let mut s = 0i32;
        for k in 0..32 {
            let q = ((test_lcg(&mut rng) % 127) as i32) - 63;
            x_i8[b * 32 + k] = q;
            s += q;
            x_qs[b * 8 + k / 4] |= ((q as u8) as u32) << ((k % 4) * 8);
        }
        x_sums[b] = s;
        x_scales[b] = 0.01 + ((test_lcg(&mut rng) % 100) as f32) * 0.0005;
    }
    let g_xqs = dev.create_u32(&x_qs);
    let g_xsc = dev.create_f32(&x_scales);
    let g_xsum = dev.create_u32(bytemuck::cast_slice(&x_sums));
    let g_out = dev.empty_f32(rows);

    // Random Row-Quad planes + scales
    let n_sc = rq_cnt * bpr;
    let scales: Vec<u32> = (0..n_sc)
        .map(|_| {
            let b0 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
            let b1 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
            let b2 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
            let b3 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
            u32::from_le_bytes([b0, b1, b2, b3])
        })
        .collect();
    let pa8: Vec<u32> = (0..rq_cnt * bpr * 8 * 4)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let pb2: Vec<u32> = (0..rq_cnt * bpr * 2 * 4)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let g_sc = dev.create_u32(&scales);
    let g_pa8 = dev.create_u32(&pa8);
    let g_pb2 = dev.create_u32(&pb2);

    // 1. U2I8 (group64=false/true) & U3Sliced (prefix_2bit=false/true)
    for (has_b1, group64, prefix_2bit, label) in [
        (false, false, false, "u2_i8"),
        (false, true, false, "u2_i8_64"),
        (true, false, false, "u3_sliced"),
        (true, false, true, "u3_sliced_p2"),
    ] {
        assert!(try_gemv_u3_u2_sdot4(
            &dev,
            &g_pa8,
            &g_pb2,
            &g_sc,
            &g_xqs,
            &g_xsc,
            &g_xsum,
            &g_out,
            rows,
            cols,
            has_b1,
            group64,
            prefix_2bit
        ));
        let got = dev.read_f32(&g_out).unwrap();
        let mut exp = vec![0.0f32; rows];
        for r in 0..rows {
            let rq = r / 4;
            let ri = r & 3;
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let base = rq * bpr + b;
                let mut dot = 0i32;
                for k in 0..32 {
                    let w2 = pa8[(base * 2 + k / 16) * 4 + ri];
                    let q2 = (w2 >> ((k % 16) * 2)) & 3;
                    let q = if has_b1 && !prefix_2bit {
                        let m = pb2[base * 4 + ri];
                        ((q2 << 1) | ((m >> k) & 1)) as i32
                    } else {
                        q2 as i32
                    };
                    dot += q * x_i8[b * 32 + k];
                }
                let sc_bpr = if group64 { bpr / 2 } else { bpr };
                let sc_idx = if group64 { b / 2 } else { b };
                let s = test_ue5m3((scales[rq * sc_bpr + sc_idx] >> (ri * 8)) as u8);
                let xd = x_scales[b];
                let bias = if prefix_2bit {
                    3.0
                } else if has_b1 {
                    3.5
                } else {
                    1.5
                };
                let mul = if prefix_2bit { 2.0 } else { 1.0 };
                acc += s * xd * (mul * dot as f32 - bias * x_sums[b] as f32);
            }
            exp[r] = acc;
        }
        assert_close(label, &got, &exp, 1e-3);
    }

    // 2. UProg24
    let hi_w: Vec<u32> = (0..r_pad * bpr * 2).map(|_| test_lcg(&mut rng)).collect();
    let lo_w: Vec<u32> = (0..r_pad * bpr * 2).map(|_| test_lcg(&mut rng)).collect();
    let g_hi = dev.create_u32(&hi_w);
    let g_lo = dev.create_u32(&lo_w);
    assert!(try_gemv_uprog24_sdot4(
        &dev, &g_hi, &g_lo, &g_sc, &g_xqs, &g_xsc, &g_xsum, &g_out, rows, cols, 0, 0
    ));
    let got_u24 = dev.read_f32(&g_out).unwrap();
    let mut exp_u24 = vec![0.0f32; rows];
    for r in 0..rows {
        let rq = r / 4;
        let ri = r & 3;
        let mut acc = 0.0f32;
        for b in 0..bpr {
            let mut dot = 0i32;
            for k in 0..32 {
                let h = hi_w[(r * bpr + b) * 2 + k / 16];
                let l = lo_w[(r * bpr + b) * 2 + k / 16];
                let q = (((h >> ((k % 16) * 2)) & 3) << 2) | ((l >> ((k % 16) * 2)) & 3);
                dot += (q as i32) * x_i8[b * 32 + k];
            }
            let s = test_ue5m3((scales[rq * bpr + b] >> (ri * 8)) as u8);
            acc += s * x_scales[b] * (dot as f32 - 7.5 * x_sums[b] as f32);
        }
        exp_u24[r] = acc;
    }
    assert_close("uprog24", &got_u24, &exp_u24, 1e-3);

    // 3. UProg45 (prefix_4bit = false/true)
    for p4 in [false, true] {
        assert!(try_gemv_uprog45_sdot4(
            &dev, &g_pa8, &g_pb2, &g_sc, &g_xqs, &g_xsc, &g_xsum, &g_out, rows, cols, p4
        ));
        let got = dev.read_f32(&g_out).unwrap();
        let mut exp = vec![0.0f32; rows];
        for r in 0..rows {
            let rq = r / 4;
            let ri = r & 3;
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let base = rq * bpr + b;
                let mut dot = 0i32;
                for k in 0..32 {
                    let w4 = pa8[(base * 4 + k / 8) * 4 + ri];
                    let b4 = (w4 >> ((k % 8) * 4)) & 15;
                    let q = if p4 {
                        b4 as i32
                    } else {
                        let m = pb2[base * 4 + ri];
                        ((b4 << 1) | ((m >> k) & 1)) as i32
                    };
                    dot += q * x_i8[b * 32 + k];
                }
                let s = test_ue5m3((scales[base] >> (ri * 8)) as u8);
                let xd = x_scales[b];
                acc += if p4 {
                    s * xd * (2.0 * dot as f32 - 15.0 * x_sums[b] as f32)
                } else {
                    s * xd * (dot as f32 - 15.5 * x_sums[b] as f32)
                };
            }
            exp[r] = acc;
        }
        assert_close(if p4 { "uprog45_p4" } else { "uprog45" }, &got, &exp, 1e-3);
    }

    // 4. UProg46 (prefix_bits = 4, 5, 6)
    for pb in [4u8, 5u8, 6u8] {
        assert!(try_gemv_uprog46_sdot4(
            &dev, &g_pa8, &g_pb2, &g_sc, &g_xqs, &g_xsc, &g_xsum, &g_out, rows, cols, pb
        ));
        let got = dev.read_f32(&g_out).unwrap();
        let mut exp = vec![0.0f32; rows];
        for r in 0..rows {
            let rq = r / 4;
            let ri = r & 3;
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let base = rq * bpr + b;
                let mut dot = 0i32;
                for k in 0..32 {
                    let w4 = pa8[(base * 4 + k / 8) * 4 + ri];
                    let b4 = (w4 >> ((k % 8) * 4)) & 15;
                    let b2w = pb2[(base * 2 + k / 16) * 4 + ri];
                    let b2 = (b2w >> ((k % 16) * 2)) & 3;
                    let q = match pb {
                        4 => b4 as i32,
                        5 => ((b4 << 1) | ((b2 >> 1) & 1)) as i32,
                        _ => ((b4 << 2) | b2) as i32,
                    };
                    dot += q * x_i8[b * 32 + k];
                }
                let s = test_ue5m3((scales[base] >> (ri * 8)) as u8);
                let xd = x_scales[b];
                acc += match pb {
                    4 => s * xd * (4.0 * dot as f32 - 30.0 * x_sums[b] as f32),
                    5 => s * xd * (2.0 * dot as f32 - 31.0 * x_sums[b] as f32),
                    _ => s * xd * (dot as f32 - 31.5 * x_sums[b] as f32),
                };
            }
            exp[r] = acc;
        }
        assert_close(&format!("uprog46_p{pb}"), &got, &exp, 1e-3);
    }

    // 5. U8_H
    assert!(try_gemv_u8_h_sdot4(
        &dev, &g_pa8, &g_sc, &g_xqs, &g_xsc, &g_out, rows, cols
    ));
    let got_u8 = dev.read_f32(&g_out).unwrap();
    let mut exp_u8 = vec![0.0f32; rows];
    for r in 0..rows {
        let rq = r / 4;
        let ri = r & 3;
        let mut acc = 0.0f32;
        for b in 0..bpr {
            let base = rq * bpr + b;
            let mut dot = 0i32;
            for k in 0..32 {
                let w = pa8[(base * 8 + k / 4) * 4 + ri];
                let q = ((w >> ((k % 4) * 8)) as i8) as i32;
                dot += q * x_i8[b * 32 + k];
            }
            let s = test_ue5m3((scales[base] >> (ri * 8)) as u8);
            acc += s * x_scales[b] * (dot as f32);
        }
        exp_u8[r] = acc;
    }
    assert_close("u8_h", &got_u8, &exp_u8, 1e-3);

    // 5b. Multi-wave U3Sliced (rows <= 64, bpr >= 64 -> gemv_u3_u2_sdot4_mw_w32)
    {
        let mw_rows = 24usize;
        let mw_cols = 2048usize;
        let mw_bpr = mw_cols / 32;
        let mw_rqc = mw_rows / 4;
        let mut mw_xi = vec![0i32; mw_cols];
        let mut mw_xqs = vec![0u32; mw_bpr * 8];
        let mut mw_xsc = vec![0.0f32; mw_bpr];
        let mut mw_xsum = vec![0i32; mw_bpr];
        for b in 0..mw_bpr {
            let mut s = 0i32;
            for k in 0..32 {
                let v = ((test_lcg(&mut rng) % 255) as i32) - 127;
                mw_xi[b * 32 + k] = v;
                s += v;
            }
            for w in 0..8 {
                let mut pk = 0u32;
                for i in 0..4 {
                    pk |= ((mw_xi[b * 32 + w * 4 + i] as i8) as u8 as u32) << (i * 8);
                }
                mw_xqs[b * 8 + w] = pk;
            }
            mw_xsum[b] = s;
            mw_xsc[b] = 0.01 + ((test_lcg(&mut rng) % 100) as f32) * 0.0005;
        }
        let mw_sc: Vec<u32> = (0..mw_rqc * mw_bpr)
            .map(|_| {
                let b0 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                let b1 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                let b2 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                let b3 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                u32::from_le_bytes([b0, b1, b2, b3])
            })
            .collect();
        let mw_b2: Vec<u32> = (0..mw_rqc * mw_bpr * 8)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let mw_b1: Vec<u32> = (0..mw_rqc * mw_bpr * 4)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let g_mw_b2 = dev.create_u32(&mw_b2);
        let g_mw_b1 = dev.create_u32(&mw_b1);
        let g_mw_sc = dev.create_u32(&mw_sc);
        let g_mw_xqs = dev.create_u32(&mw_xqs);
        let g_mw_xsc = dev.create_f32(&mw_xsc);
        let g_mw_xsum = dev.create_u32(bytemuck::cast_slice(&mw_xsum));
        let g_mw_out = dev.empty_f32(mw_rows);
        assert!(try_gemv_u3_u2_sdot4(
            &dev, &g_mw_b2, &g_mw_b1, &g_mw_sc, &g_mw_xqs, &g_mw_xsc, &g_mw_xsum, &g_mw_out,
            mw_rows, mw_cols, true, false, false
        ));
        let got_mw = dev.read_f32(&g_mw_out).unwrap();
        let mut exp_mw = vec![0.0f32; mw_rows];
        for r in 0..mw_rows {
            let rq = r / 4;
            let ri = r & 3;
            let mut acc = 0.0f32;
            for b in 0..mw_bpr {
                let base = rq * mw_bpr + b;
                let mut dot = 0i32;
                for k in 0..32 {
                    let w2 = mw_b2[(base * 2 + k / 16) * 4 + ri];
                    let q2 = (w2 >> ((k % 16) * 2)) & 3;
                    let m = mw_b1[base * 4 + ri];
                    let q = ((q2 << 1) | ((m >> k) & 1)) as i32;
                    dot += q * mw_xi[b * 32 + k];
                }
                let s = test_ue5m3((mw_sc[base] >> (ri * 8)) as u8);
                acc += s * mw_xsc[b] * (dot as f32 - 3.5 * mw_xsum[b] as f32);
            }
            exp_mw[r] = acc;
        }
        assert_close("u3_sliced_mw", &got_mw, &exp_mw, 1e-3);
    }

    // 6. MoE Stage-1 + Stage-2 parity (U3Sliced & U2I8 & UProg24)
    let h = 128usize;
    let d_ff = 64usize;
    let k_used = 2usize;
    let n_exp = 4usize;
    let hbpr = h / 32;
    let dbpr = d_ff / 32;
    let top_idx = vec![1u32, 3u32];
    let top_w = vec![0.6f32, 0.4f32];
    let g_tidx = dev.create_u32(&top_idx);
    let g_tw = dev.create_f32(&top_w);
    let gu_sc_stride = (d_ff / 4) * hbpr;
    let dn_sc_stride = (h / 4) * dbpr;

    let mk_sc = |n: usize, r: &mut u64| -> Vec<u32> {
        (0..n)
            .map(|_| {
                u32::from_le_bytes([
                    0x58 + (test_lcg(r) % 20) as u8,
                    0x58 + (test_lcg(r) % 20) as u8,
                    0x58 + (test_lcg(r) % 20) as u8,
                    0x58 + (test_lcg(r) % 20) as u8,
                ])
            })
            .collect()
    };
    let gu_b2: Vec<u32> = (0..n_exp * gu_sc_stride * 8)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let gu_u_b2: Vec<u32> = (0..n_exp * gu_sc_stride * 8)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let gu_b1: Vec<u32> = (0..n_exp * gu_sc_stride * 4)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let gu_u_b1: Vec<u32> = (0..n_exp * gu_sc_stride * 4)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let gu_gsc = mk_sc(n_exp * gu_sc_stride, &mut rng);
    let gu_usc = mk_sc(n_exp * gu_sc_stride, &mut rng);
    let dn_b2: Vec<u32> = (0..n_exp * dn_sc_stride * 8)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let dn_b1: Vec<u32> = (0..n_exp * dn_sc_stride * 4)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let dn_sc = mk_sc(n_exp * dn_sc_stride, &mut rng);

    let g_gu_b2 = dev.create_u32(&gu_b2);
    let g_gu_ub2 = dev.create_u32(&gu_u_b2);
    let g_gu_b1 = dev.create_u32(&gu_b1);
    let g_gu_ub1 = dev.create_u32(&gu_u_b1);
    let g_gu_gsc = dev.create_u32(&gu_gsc);
    let g_gu_usc = dev.create_u32(&gu_usc);
    let g_dn_b2 = dev.create_u32(&dn_b2);
    let g_dn_b1 = dev.create_u32(&dn_b1);
    let g_dn_sc = dev.create_u32(&dn_sc);
    let g_act_qs = dev.empty_u32(k_used * dbpr * 8);
    let g_act_sc = dev.empty_f32(k_used * dbpr);
    let g_act_sum = dev.empty_u32(k_used * dbpr);
    let g_moe_out = dev.empty_f32(h);

    for has_b1 in [false, true] {
        assert!(try_moe_stage1_u3_u2_sdot4(
            &dev,
            &g_gu_b2,
            &g_gu_b1,
            &g_gu_gsc,
            &g_gu_ub2,
            &g_gu_ub1,
            &g_gu_usc,
            &g_xqs,
            &g_xsc,
            &g_xsum,
            &g_tidx,
            &g_act_qs,
            &g_act_sc,
            &g_act_sum,
            1,
            h,
            d_ff,
            k_used,
            gu_sc_stride * 2,
            gu_sc_stride,
            gu_sc_stride,
            1.0,
            0.0,
            has_b1,
            0
        ));
        assert!(try_moe_stage2_u3_u2_sdot4(
            &dev,
            &g_dn_b2,
            &g_dn_b1,
            &g_dn_sc,
            &g_act_qs,
            &g_act_sc,
            &g_act_sum,
            &g_tidx,
            &g_tw,
            &g_moe_out,
            &g_tw,
            &g_moe_out,
            1,
            h,
            d_ff,
            k_used,
            dn_sc_stride * 2,
            if has_b1 { dn_sc_stride } else { 0 },
            dn_sc_stride,
            has_b1,
            false,
            false
        ));
        let got = dev.read_f32(&g_moe_out).unwrap();
        let mut exp = vec![0.0f32; h];
        let bias = if has_b1 { 3.5f32 } else { 1.5f32 };
        let fmt = if has_b1 { 1u32 } else { 0u32 };
        for slot in 0..k_used {
            let e = top_idx[slot] as usize;
            let mut act_f = vec![0.0f32; d_ff];
            for r in 0..d_ff {
                let rq = r / 4;
                let ri = r & 3;
                let (mut gv, mut uv) = (0.0f32, 0.0f32);
                for b in 0..hbpr {
                    let base = rq * hbpr + b;
                    let (mut gd, mut ud) = (0i32, 0i32);
                    for k in 0..32 {
                        let go = e * gu_sc_stride * 8 + (base * 2 + k / 16) * 4 + ri;
                        let gb2 = (gu_b2[go] >> ((k % 16) * 2)) & 3;
                        let ub2 = (gu_u_b2[go] >> ((k % 16) * 2)) & 3;
                        let (gq, uq) = if has_b1 {
                            let bo = e * gu_sc_stride * 4 + base * 4 + ri;
                            (
                                ((gb2 << 1) | ((gu_b1[bo] >> k) & 1)) as i32,
                                ((ub2 << 1) | ((gu_u_b1[bo] >> k) & 1)) as i32,
                            )
                        } else {
                            (gb2 as i32, ub2 as i32)
                        };
                        gd += gq * x_i8[b * 32 + k];
                        ud += uq * x_i8[b * 32 + k];
                    }
                    let gs = test_ue5m3((gu_gsc[e * gu_sc_stride + base] >> (ri * 8)) as u8);
                    let us = test_ue5m3((gu_usc[e * gu_sc_stride + base] >> (ri * 8)) as u8);
                    gv += gs * x_scales[b] * (gd as f32 - bias * x_sums[b] as f32);
                    uv += us * x_scales[b] * (ud as f32 - bias * x_sums[b] as f32);
                }
                act_f[r] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            let mut act_q8 = vec![0i32; d_ff];
            let mut act_s = vec![0.0f32; dbpr];
            let mut act_sm = vec![0i32; dbpr];
            for b in 0..dbpr {
                let mut blk = [0.0f32; 32];
                blk.copy_from_slice(&act_f[b * 32..b * 32 + 32]);
                test_fwht32(&mut blk);
                let (qs, d, sm) = test_quant_q8_1_blk32(&blk);
                act_s[b] = d;
                act_sm[b] = sm;
                for k in 0..32 {
                    act_q8[b * 32 + k] = ((qs[k / 4] >> ((k % 4) * 8)) as i8) as i32;
                }
            }
            for r in 0..h {
                let rq = r / 4;
                let ri = r & 3;
                let mut tot = 0.0f32;
                for b in 0..dbpr {
                    let base = rq * dbpr + b;
                    let mut dot = 0i32;
                    for k in 0..32 {
                        let bo = e * dn_sc_stride * 8 + (base * 2 + k / 16) * 4 + ri;
                        let b2 = (dn_b2[bo] >> ((k % 16) * 2)) & 3;
                        let q = if fmt == 1 {
                            let mo = e * dn_sc_stride * 4 + base * 4 + ri;
                            ((b2 << 1) | ((dn_b1[mo] >> k) & 1)) as i32
                        } else {
                            b2 as i32
                        };
                        dot += q * act_q8[b * 32 + k];
                    }
                    let s = test_ue5m3((dn_sc[e * dn_sc_stride + base] >> (ri * 8)) as u8);
                    tot += top_w[slot] * act_s[b] * s * (dot as f32 - bias * act_sm[b] as f32);
                }
                exp[r] += tot;
            }
        }
        assert_close(
            if has_b1 { "moe_u3_sliced" } else { "moe_u2_i8" },
            &got,
            &exp,
            1e-2,
        );
    }

    // UProg24 MoE Stage-1 + Stage-2
    let gu_u24_stride = d_ff * hbpr;
    let dn_u24_stride = h * dbpr;
    let u24_gh: Vec<u32> = (0..n_exp * gu_u24_stride * 2)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let u24_gl: Vec<u32> = (0..n_exp * gu_u24_stride * 2)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let u24_uh: Vec<u32> = (0..n_exp * gu_u24_stride * 2)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let u24_ul: Vec<u32> = (0..n_exp * gu_u24_stride * 2)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let u24_dh: Vec<u32> = (0..n_exp * dn_u24_stride * 2)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let u24_dl: Vec<u32> = (0..n_exp * dn_u24_stride * 2)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let g_u24_gh = dev.create_u32(&u24_gh);
    let g_u24_gl = dev.create_u32(&u24_gl);
    let g_u24_uh = dev.create_u32(&u24_uh);
    let g_u24_ul = dev.create_u32(&u24_ul);
    let g_u24_dh = dev.create_u32(&u24_dh);
    let g_u24_dl = dev.create_u32(&u24_dl);
    assert!(try_moe_stage1_uprog24_sdot4(
        &dev,
        &g_u24_gh,
        &g_u24_gl,
        &g_gu_gsc,
        &g_u24_uh,
        &g_u24_ul,
        &g_gu_usc,
        &g_xqs,
        &g_xsc,
        &g_xsum,
        &g_tidx,
        &g_act_qs,
        &g_act_sc,
        &g_act_sum,
        1,
        h,
        d_ff,
        k_used,
        gu_u24_stride,
        gu_sc_stride,
        1.0,
        0.0,
        0
    ));
    assert!(try_moe_stage2_uprog24_sdot4(
        &dev,
        &g_u24_dh,
        &g_u24_dl,
        &g_dn_sc,
        &g_act_qs,
        &g_act_sc,
        &g_act_sum,
        &g_tidx,
        &g_tw,
        &g_moe_out,
        &g_tw,
        &g_moe_out,
        1,
        h,
        d_ff,
        k_used,
        dn_u24_stride,
        dn_sc_stride,
        false,
        false
    ));
    let got_m24 = dev.read_f32(&g_moe_out).unwrap();
    let mut exp_m24 = vec![0.0f32; h];
    for slot in 0..k_used {
        let e = top_idx[slot] as usize;
        let mut act_f = vec![0.0f32; d_ff];
        for r in 0..d_ff {
            let rq = r / 4;
            let ri = r & 3;
            let (mut gv, mut uv) = (0.0f32, 0.0f32);
            for b in 0..hbpr {
                let (mut gd, mut ud) = (0i32, 0i32);
                for k in 0..32 {
                    let o = (e * gu_u24_stride + r * hbpr + b) * 2 + k / 16;
                    let sh = (k % 16) * 2;
                    let gq = (((u24_gh[o] >> sh) & 3) << 2) | ((u24_gl[o] >> sh) & 3);
                    let uq = (((u24_uh[o] >> sh) & 3) << 2) | ((u24_ul[o] >> sh) & 3);
                    gd += (gq as i32) * x_i8[b * 32 + k];
                    ud += (uq as i32) * x_i8[b * 32 + k];
                }
                let gs = test_ue5m3((gu_gsc[e * gu_sc_stride + rq * hbpr + b] >> (ri * 8)) as u8);
                let us = test_ue5m3((gu_usc[e * gu_sc_stride + rq * hbpr + b] >> (ri * 8)) as u8);
                gv += gs * x_scales[b] * (gd as f32 - 7.5 * x_sums[b] as f32);
                uv += us * x_scales[b] * (ud as f32 - 7.5 * x_sums[b] as f32);
            }
            act_f[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        let mut act_q8 = vec![0i32; d_ff];
        let mut act_s = vec![0.0f32; dbpr];
        let mut act_sm = vec![0i32; dbpr];
        for b in 0..dbpr {
            let mut blk = [0.0f32; 32];
            blk.copy_from_slice(&act_f[b * 32..b * 32 + 32]);
            test_fwht32(&mut blk);
            let (qs, d, sm) = test_quant_q8_1_blk32(&blk);
            act_s[b] = d;
            act_sm[b] = sm;
            for k in 0..32 {
                act_q8[b * 32 + k] = ((qs[k / 4] >> ((k % 4) * 8)) as i8) as i32;
            }
        }
        for r in 0..h {
            let rq = r / 4;
            let ri = r & 3;
            let mut tot = 0.0f32;
            for b in 0..dbpr {
                let mut dot = 0i32;
                for k in 0..32 {
                    let o = (e * dn_u24_stride + r * dbpr + b) * 2 + k / 16;
                    let sh = (k % 16) * 2;
                    let q = (((u24_dh[o] >> sh) & 3) << 2) | ((u24_dl[o] >> sh) & 3);
                    dot += (q as i32) * act_q8[b * 32 + k];
                }
                let s = test_ue5m3((dn_sc[e * dn_sc_stride + rq * dbpr + b] >> (ri * 8)) as u8);
                tot += top_w[slot] * act_s[b] * s * (dot as f32 - 7.5 * act_sm[b] as f32);
            }
            exp_m24[r] += tot;
        }
    }
    assert_close("moe_uprog24", &got_m24, &exp_m24, 1e-2);
}

#[test]
fn hiprtc_64x128_wmma_gemm_parity() {
    let dev = Device::init(BackendPreference::Hip).unwrap();
    if !can_use_hiprtc(&dev) {
        return;
    }
    let mut rng = 0xfeed_face_cafe_beefu64;
    for &(m, n, k) in &[
        (16usize, 64usize, 64usize),
        (33, 130, 64),
        (64, 130, 256),
        (128, 64, 256),
    ] {
        let bpr = k / 32;
        let n_pad = n.div_ceil(4) * 4;
        let rq_cnt = n_pad / 4;
        let x: Vec<f32> = (0..m * k)
            .map(|_| ((test_lcg(&mut rng) % 2001) as f32 - 1000.0) * 0.0005)
            .collect();
        let g_x = dev.create_f32(&x);
        let g_y = dev.empty_f32(m * n);

        // Q8_0 SoA 64x128 & fused gate+up+act 64x64 (when M >= 32)
        if m >= 32 {
            let qst = k / 4;
            let spr_u32 = bpr / 2;
            let make_q8 = |r: &mut u64| -> (Vec<u32>, Vec<u32>, Vec<f32>) {
                let mut qs = vec![0u32; n * qst];
                let mut sc_u32 = vec![0u32; n * spr_u32];
                let mut w_f32 = vec![0.0f32; n * k];
                for row in 0..n {
                    for b in 0..bpr {
                        let d_f = 0.005 + (test_lcg(r) % 20) as f32 * 0.001;
                        let d_h = half::f16::from_f32(d_f);
                        let d = d_h.to_f32();
                        let w_idx = row * spr_u32 + b / 2;
                        sc_u32[w_idx] |= (d_h.to_bits() as u32) << ((b & 1) * 16);
                        for c in 0..32 {
                            let q = ((test_lcg(r) % 63) as i8) - 31;
                            qs[row * qst + b * 8 + c / 4] |= ((q as u8) as u32) << ((c % 4) * 8);
                            w_f32[row * k + b * 32 + c] = (q as f32) * d;
                        }
                    }
                }
                (qs, sc_u32, w_f32)
            };
            let (gqs, gsc, gw) = make_q8(&mut rng);
            let (uqs, usc, uw) = make_q8(&mut rng);
            let g_gqs = dev.create_u32(&gqs);
            let g_gsc = dev.create_u32(&gsc);
            let g_uqs = dev.create_u32(&uqs);
            let g_usc = dev.create_u32(&usc);

            assert!(try_gemm_q8_0_soa(
                &dev, &g_gqs, &g_gsc, &g_x, &g_y, m, n, k, qst, spr_u32
            ));
            let got = dev.read_f32(&g_y).unwrap();
            let mut exp = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut s = 0.0f32;
                    for ki in 0..k {
                        s += x[mi * k + ki] * gw[ni * k + ki];
                    }
                    exp[mi * n + ni] = s;
                }
            }
            let i8_active = runtime()
                .is_some_and(|rt| rt.has_wmma_i8() && rt.has_fn("gemm_q8_0_soa_64x128_bk64_i8"))
                && hiprtc_gemm_enabled()
                && std::env::var_os("DUBU_HIPRTC_NO_I8_WMMA").is_none()
                && g_x.len.is_multiple_of(4);
            if i8_active {
                let mut x_q = vec![0.0f32; m * k];
                for mi in 0..m {
                    for b in 0..bpr {
                        let base = mi * k + b * 32;
                        let amax = x[base..base + 32]
                            .iter()
                            .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                        let da = amax * (1.0f32 / 127.0f32);
                        let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                        for c in 0..32 {
                            let q = (x[base + c] * inv_d).round_ties_even().clamp(-127.0, 127.0);
                            x_q[base + c] = q * da;
                        }
                    }
                }
                let mut exp_q8 = vec![0.0f32; m * n];
                for mi in 0..m {
                    for ni in 0..n {
                        let mut s = 0.0f32;
                        for ki in 0..k {
                            s += x_q[mi * k + ki] * gw[ni * k + ki];
                        }
                        exp_q8[mi * n + ni] = s;
                    }
                }
                assert_close(
                    &format!("q8_64x128_{m}x{n}x{k}_i8_ref"),
                    &got,
                    &exp_q8,
                    5e-3,
                );
                assert_close(&format!("q8_64x128_{m}x{n}x{k}"), &got, &exp, 5e-2);
            } else {
                assert_close(&format!("q8_64x128_{m}x{n}x{k}"), &got, &exp, 2e-2);
            }

            for act_type in [0, 1] {
                assert!(try_gemm_q8_0_soa_gate_up_act(
                    &dev, &g_gqs, &g_gsc, &g_uqs, &g_usc, &g_x, &g_y, m, n, k, qst, spr_u32,
                    act_type
                ));
                let got_f = dev.read_f32(&g_y).unwrap();
                let mut exp_f = vec![0.0f32; m * n];
                for mi in 0..m {
                    for ni in 0..n {
                        let (mut gv, mut uv) = (0.0f32, 0.0f32);
                        for ki in 0..k {
                            let xv = x[mi * k + ki];
                            gv += xv * gw[ni * k + ki];
                            uv += xv * uw[ni * k + ki];
                        }
                        exp_f[mi * n + ni] = if act_type == 1 {
                            let inner = 0.7978845608f32 * gv * (1.0 + 0.044715 * gv * gv);
                            0.5 * gv * (1.0 + inner.tanh()) * uv
                        } else {
                            (gv / (1.0 + (-gv).exp())) * uv
                        };
                    }
                }
                assert_close(
                    &format!("q8_gate_up_a{act_type}_{m}x{n}x{k}"),
                    &got_f,
                    &exp_f,
                    2e-2,
                );
            }
        }

        // UProg24 64x128
        let sa: Vec<u32> = (0..rq_cnt * bpr)
            .map(|_| {
                u32::from_le_bytes([
                    0x50 + (test_lcg(&mut rng) % 16) as u8,
                    0x50 + (test_lcg(&mut rng) % 16) as u8,
                    0x50 + (test_lcg(&mut rng) % 16) as u8,
                    0x50 + (test_lcg(&mut rng) % 16) as u8,
                ])
            })
            .collect();
        let sb: Vec<u32> = (0..rq_cnt * bpr)
            .map(|_| {
                u32::from_le_bytes([
                    0x50 + (test_lcg(&mut rng) % 16) as u8,
                    0x50 + (test_lcg(&mut rng) % 16) as u8,
                    0x50 + (test_lcg(&mut rng) % 16) as u8,
                    0x50 + (test_lcg(&mut rng) % 16) as u8,
                ])
            })
            .collect();
        let hi_w: Vec<u32> = (0..n_pad * bpr * 2).map(|_| test_lcg(&mut rng)).collect();
        let lo_w: Vec<u32> = (0..n_pad * bpr * 2).map(|_| test_lcg(&mut rng)).collect();
        let g_sa = dev.create_u32(&sa);
        let g_sb = dev.create_u32(&sb);
        let g_hi = dev.create_u32(&hi_w);
        let g_lo = dev.create_u32(&lo_w);
        assert!(try_gemm_uprog24_64x128(
            &dev, &g_hi, &g_lo, &g_sa, &g_x, &g_y, m, n, k
        ));
        let got_u24 = dev.read_f32(&g_y).unwrap();
        let mut exp_u24 = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let rq = ni / 4;
                let ri = ni & 3;
                let mut sum = 0.0f32;
                for ki in 0..k {
                    let blk = ki / 32;
                    let kk = ki & 31;
                    let o = (ni * bpr + blk) * 2 + kk / 16;
                    let sh = (kk % 16) * 2;
                    let q = (((hi_w[o] >> sh) & 3) << 2) | ((lo_w[o] >> sh) & 3);
                    let s = test_ue5m3((sa[rq * bpr + blk] >> (ri * 8)) as u8);
                    sum += x[mi * k + ki] * (q as f32 - 7.5) * s;
                }
                exp_u24[mi * n + ni] = sum;
            }
        }
        assert_close(
            &format!("uprog24_64x128_{m}x{n}x{k}"),
            &got_u24,
            &exp_u24,
            2e-2,
        );

        // All 7 Row-Quad formats (fmt_id = 0..=6)
        let pa: Vec<u32> = (0..rq_cnt * bpr * 8 * 4)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let pb: Vec<u32> = (0..rq_cnt * bpr * 2 * 4)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let g_pa = dev.create_u32(&pa);
        let g_pb = dev.create_u32(&pb);
        for fmt_id in 0u32..=6 {
            assert!(try_gemm_rq_64x128(
                &dev, &g_pa, &g_pb, &g_sa, &g_sb, &g_x, &g_y, m, n, k, fmt_id
            ));
            let got_rq = dev.read_f32(&g_y).unwrap();
            let mut exp_rq = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut sum = 0.0f32;
                    for ki in 0..k {
                        sum += x[mi * k + ki]
                            * rq_dequant_elem(fmt_id, &pa, &pb, &sa, &sb, ni, ki, bpr);
                    }
                    exp_rq[mi * n + ni] = sum;
                }
            }
            let tol = if fmt_id == 5 { 1e-1 } else { 3e-2 };
            assert_close(
                &format!("rq_fmt{fmt_id}_{m}x{n}x{k}"),
                &got_rq,
                &exp_rq,
                tol,
            );
        }
    }
}

#[test]
fn hiprtc_paged_lds_flash_attn_parity() {
    let dev = Device::init(BackendPreference::Hip).unwrap();
    if !can_use_hiprtc(&dev) {
        return;
    }
    let mut rng = 0xcafe_babe_1357_2468u64;
    let next_f = |r: &mut u64| -> f32 { ((test_lcg(r) % 2001) as f32 - 1000.0) * 0.001 };
    let block_size = 16usize;
    let n_heads = 8usize;
    let n_kv_heads = 4usize;

    for &head_dim in &[64usize, 128usize, 256usize, 512usize] {
        for &kv_q8 in &[false, true] {
            for &(pos_start, batch, window_size, has_sinks) in &[
                (0usize, 16usize, 0usize, false),
                (73usize, 67usize, 64usize, true),
                (0usize, 128usize, 0usize, true),
            ] {
                let max_kv = pos_start + batch;
                let n_blocks = max_kv.div_ceil(block_size);
                // Permuted block table to test real indirection.
                let mut bt: Vec<u32> = (0..n_blocks as u32).collect();
                bt.reverse();
                let row_stride_u32 = if kv_q8 {
                    (head_dim / 32) * 9
                } else {
                    head_dim / 2
                };
                let total_cache_u32 = n_blocks * block_size * n_kv_heads * row_stride_u32;
                let mut k_cache = vec![0u32; total_cache_u32];
                let mut v_cache = vec![0u32; total_cache_u32];
                for blk in 0..n_blocks {
                    for slot in 0..block_size {
                        for kv_h in 0..n_kv_heads {
                            let base =
                                ((blk * block_size + slot) * n_kv_heads + kv_h) * row_stride_u32;
                            if kv_q8 {
                                for sb in 0..head_dim / 32 {
                                    let sc_h = half::f16::from_f32(
                                        0.01 + (test_lcg(&mut rng) % 20) as f32 * 0.001,
                                    );
                                    k_cache[base + sb * 9] = sc_h.to_bits() as u32;
                                    v_cache[base + sb * 9] = sc_h.to_bits() as u32;
                                    for w in 0..8 {
                                        k_cache[base + sb * 9 + 1 + w] = test_lcg(&mut rng);
                                        v_cache[base + sb * 9 + 1 + w] = test_lcg(&mut rng);
                                    }
                                }
                            } else {
                                for d2 in 0..head_dim / 2 {
                                    let h0 = half::f16::from_f32(next_f(&mut rng)).to_bits() as u32;
                                    let h1 = half::f16::from_f32(next_f(&mut rng)).to_bits() as u32;
                                    k_cache[base + d2] = h0 | (h1 << 16);
                                    let v0 = half::f16::from_f32(next_f(&mut rng)).to_bits() as u32;
                                    let v1 = half::f16::from_f32(next_f(&mut rng)).to_bits() as u32;
                                    v_cache[base + d2] = v0 | (v1 << 16);
                                }
                            }
                        }
                    }
                }
                let q: Vec<f32> = (0..batch * n_heads * head_dim)
                    .map(|_| next_f(&mut rng))
                    .collect();
                let sinks: Vec<f32> = (0..n_heads).map(|_| next_f(&mut rng) * 0.5).collect();
                let scale = 1.0f32 / (head_dim as f32).sqrt();

                let g_q = dev.create_f32(&q);
                let g_bt = dev.create_u32(&bt);
                let g_kc = dev.create_u32(&k_cache);
                let g_vc = dev.create_u32(&v_cache);
                let g_s = dev.create_f32(&sinks);
                let g_new = dev.empty_f32(batch * n_heads * head_dim);
                let g_ref = dev.empty_f32(batch * n_heads * head_dim);

                unsafe {
                    std::env::remove_var("DUBU_DEV_NO_PAGED_LDS_FA");
                }
                assert!(try_causal_flash_attention_prefill(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_kc,
                    &g_vc,
                    &g_s,
                    &g_new,
                    pos_start,
                    batch,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    block_size,
                    row_stride_u32,
                    window_size,
                    scale,
                    has_sinks,
                    kv_q8,
                ));
                unsafe {
                    std::env::set_var("DUBU_DEV_NO_PAGED_LDS_FA", "1");
                }
                assert!(try_causal_flash_attention_prefill(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_kc,
                    &g_vc,
                    &g_s,
                    &g_ref,
                    pos_start,
                    batch,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    block_size,
                    row_stride_u32,
                    window_size,
                    scale,
                    has_sinks,
                    kv_q8,
                ));
                unsafe {
                    std::env::remove_var("DUBU_DEV_NO_PAGED_LDS_FA");
                }
                let got = dev.read_f32(&g_new).unwrap();
                let exp = dev.read_f32(&g_ref).unwrap();
                assert_close(
                    &format!(
                        "paged_fa_d{head_dim}_q8{kv_q8}_ps{pos_start}_b{batch}_w{window_size}_s{has_sinks}"
                    ),
                    &got,
                    &exp,
                    2e-2,
                );
            }
        }
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())) as f32
    }
}

#[test]
fn hiprtc_i8_rq_and_uprog24_wmma_parity() {
    let dev = Device::init(BackendPreference::Hip).unwrap();
    if !can_use_hiprtc(&dev) {
        return;
    }
    let Some(rt) = runtime() else { return };
    if !rt.has_wmma_i8() {
        return;
    }

    struct EnvGuard;
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            unsafe {
                std::env::remove_var("DUBU_DEV_RQ_GEMM_64");
                std::env::remove_var("DUBU_DEV_RQ_GEMM_128");
            }
        }
    }
    let _env_guard = EnvGuard;

    let mut rng = 0x51a7_9e37_79b9_7f4au64;
    let next_f = |r: &mut u64| -> f32 { ((test_lcg(r) % 2001) as f32 - 1000.0) * 0.001 };

    // 1. Direct Q8_1 quantization parity (quantize_f32_to_q8_1_w32 vs CPU reference).
    let m = 130usize;
    let n = 130usize;
    let k = 128usize;
    let bpr = k / 32;
    let total_blocks = m * bpr;
    let x: Vec<f32> = (0..m * k).map(|_| next_f(&mut rng)).collect();
    let g_x = dev.create_f32(&x);
    let g_xq = dev.empty_u32(total_blocks * 8);
    let g_xs = dev.empty_f32(total_blocks);
    assert!(try_quantize_f32_to_q8_1_w32(
        &dev,
        &g_x,
        &g_xq,
        &g_xs,
        total_blocks
    ));
    let got_xq = dev.read_u32(&g_xq).unwrap();
    let got_xs = dev.read_f32(&g_xs).unwrap();
    let mut x_q_deq = vec![0.0f32; m * k];
    for b in 0..total_blocks {
        let mut blk = [0.0f32; 32];
        blk.copy_from_slice(&x[b * 32..(b + 1) * 32]);
        let (exp_q, exp_d, _) = test_quant_q8_1_blk32(&blk);
        assert!(
            (got_xs[b] - exp_d).abs() <= 1e-6,
            "q8_1 scale mismatch at blk {b}: got={} exp={exp_d}",
            got_xs[b]
        );
        for w in 0..8 {
            let g_w = got_xq[b * 8 + w];
            let e_w = exp_q[w];
            for j in 0..4 {
                let gq = ((g_w >> (j * 8)) as i8) as i32;
                let eq = ((e_w >> (j * 8)) as i8) as i32;
                // Allow ±1 tie-break difference between -ffast-math rcp and exact IEEE division.
                assert!(
                    (gq - eq).abs() <= 1,
                    "q8_1 q mismatch blk={b} elem={}: got={gq} exp={eq}",
                    w * 4 + j
                );
                x_q_deq[b * 32 + w * 4 + j] = (gq as f32) * got_xs[b];
            }
        }
    }

    let n_pad = n.div_ceil(4) * 4;
    let rq_cnt = n_pad / 4;
    let sa: Vec<u32> = (0..rq_cnt * bpr)
        .map(|_| {
            u32::from_le_bytes([
                0x54 + (test_lcg(&mut rng) % 12) as u8,
                0x54 + (test_lcg(&mut rng) % 12) as u8,
                0x54 + (test_lcg(&mut rng) % 12) as u8,
                0x54 + (test_lcg(&mut rng) % 12) as u8,
            ])
        })
        .collect();
    let sb: Vec<u32> = (0..rq_cnt * bpr)
        .map(|_| {
            u32::from_le_bytes([
                0x54 + (test_lcg(&mut rng) % 12) as u8,
                0x54 + (test_lcg(&mut rng) % 12) as u8,
                0x54 + (test_lcg(&mut rng) % 12) as u8,
                0x54 + (test_lcg(&mut rng) % 12) as u8,
            ])
        })
        .collect();
    let hi_w: Vec<u32> = (0..n_pad * bpr * 2).map(|_| test_lcg(&mut rng)).collect();
    let lo_w: Vec<u32> = (0..n_pad * bpr * 2).map(|_| test_lcg(&mut rng)).collect();
    let pa: Vec<u32> = (0..rq_cnt * bpr * 8 * 4)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let pb: Vec<u32> = (0..rq_cnt * bpr * 2 * 4)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let g_sa = dev.create_u32(&sa);
    let g_sb = dev.create_u32(&sb);
    let g_hi = dev.create_u32(&hi_w);
    let g_lo = dev.create_u32(&lo_w);
    let g_pa = dev.create_u32(&pa);
    let g_pb = dev.create_u32(&pb);
    let g_y = dev.empty_f32(m * n);

    // 2. UProg24 INT8 WMMA (both 64x128 and 128x128 tiles).
    let mut exp_u24_q = vec![0.0f32; m * n];
    let mut exp_u24_f = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let rq = ni / 4;
            let ri = ni & 3;
            let mut sq = 0.0f32;
            let mut sf = 0.0f32;
            for ki in 0..k {
                let blk = ki / 32;
                let kk = ki & 31;
                let o = (ni * bpr + blk) * 2 + kk / 16;
                let sh = (kk % 16) * 2;
                let q = (((hi_w[o] >> sh) & 3) << 2) | ((lo_w[o] >> sh) & 3);
                let s = test_ue5m3((sa[rq * bpr + blk] >> (ri * 8)) as u8);
                let w = (q as f32 - 7.5) * s;
                sq += x_q_deq[mi * k + ki] * w;
                sf += x[mi * k + ki] * w;
            }
            exp_u24_q[mi * n + ni] = sq;
            exp_u24_f[mi * n + ni] = sf;
        }
    }
    for (tile_env, tile_lbl) in [
        ("DUBU_DEV_RQ_GEMM_64", "64x128"),
        ("DUBU_DEV_RQ_GEMM_128", "128x128"),
    ] {
        unsafe {
            std::env::remove_var("DUBU_DEV_RQ_GEMM_64");
            std::env::remove_var("DUBU_DEV_RQ_GEMM_128");
            std::env::set_var(tile_env, "1");
        }
        assert!(try_gemm_uprog24_i8_from_f32(
            &dev, &g_hi, &g_lo, &g_sa, &g_x, &g_y, m, n, k
        ));
        let got = dev.read_f32(&g_y).unwrap();
        assert_close(&format!("uprog24_i8_{tile_lbl}_q"), &got, &exp_u24_q, 2e-3);
        let cos = cosine_sim(&got, &exp_u24_f);
        assert!(cos >= 0.999, "uprog24_i8_{tile_lbl} cos={cos} < 0.999");

        // 3. Row-Quad INT8 WMMA across all supported formats (0, 1, 3, 4, 5, 6).
        for fmt_id in [0u32, 1, 3, 4, 5, 6] {
            assert!(try_gemm_rq_i8_from_f32(
                &dev, &g_pa, &g_pb, &g_sa, &g_sb, &g_x, &g_y, m, n, k, fmt_id
            ));
            let got_rq = dev.read_f32(&g_y).unwrap();
            let mut exp_q = vec![0.0f32; m * n];
            let mut exp_f = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut sq = 0.0f32;
                    let mut sf = 0.0f32;
                    for ki in 0..k {
                        let w = rq_dequant_elem(fmt_id, &pa, &pb, &sa, &sb, ni, ki, bpr);
                        sq += x_q_deq[mi * k + ki] * w;
                        sf += x[mi * k + ki] * w;
                    }
                    exp_q[mi * n + ni] = sq;
                    exp_f[mi * n + ni] = sf;
                }
            }
            let tol = if fmt_id == 5 { 0.1 } else { 1e-2 };
            assert_close(
                &format!("rq_i8_fmt{fmt_id}_{tile_lbl}_q"),
                &got_rq,
                &exp_q,
                tol,
            );
            let cos = cosine_sim(&got_rq, &exp_f);
            assert!(
                cos >= 0.999,
                "rq_i8_fmt{fmt_id}_{tile_lbl} cos={cos} < 0.999"
            );
        }
    }

    // 4. Muse-Glimmer-like shape (M=66, N=132, K=6656 -> non-multiple M/N, large K=104*64).
    let (gm, gn, gk) = (66usize, 132usize, 6656usize);
    let gbpr = gk / 32;
    let gn_pad = gn.div_ceil(4) * 4;
    let grq_cnt = gn_pad / 4;
    let gx: Vec<f32> = (0..gm * gk).map(|_| next_f(&mut rng)).collect();
    let gsa: Vec<u32> = (0..grq_cnt * gbpr)
        .map(|_| {
            u32::from_le_bytes([
                0x54 + (test_lcg(&mut rng) % 12) as u8,
                0x54 + (test_lcg(&mut rng) % 12) as u8,
                0x54 + (test_lcg(&mut rng) % 12) as u8,
                0x54 + (test_lcg(&mut rng) % 12) as u8,
            ])
        })
        .collect();
    let gpa: Vec<u32> = (0..grq_cnt * gbpr * 4 * 4)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let gpb: Vec<u32> = (0..grq_cnt * gbpr * 2 * 4)
        .map(|_| test_lcg(&mut rng))
        .collect();
    let d_gx = dev.create_f32(&gx);
    let d_gsa = dev.create_u32(&gsa);
    let d_gpa = dev.create_u32(&gpa);
    let d_gpb = dev.create_u32(&gpb);
    let d_gy = dev.empty_f32(gm * gn);
    for fmt_id in [3u32, 4] {
        unsafe {
            std::env::remove_var("DUBU_DEV_RQ_GEMM_128");
            std::env::set_var("DUBU_DEV_RQ_GEMM_64", "1");
        }
        assert!(try_gemm_rq_i8_from_f32(
            &dev, &d_gpa, &d_gpb, &d_gsa, &d_gsa, &d_gx, &d_gy, gm, gn, gk, fmt_id
        ));
        let got = dev.read_f32(&d_gy).unwrap();
        let mut exp = vec![0.0f32; 2 * gn];
        for (ri, &mi) in [0usize, 65usize].iter().enumerate() {
            for ni in 0..gn {
                let mut sum = 0.0f32;
                for ki in 0..gk {
                    sum += gx[mi * gk + ki]
                        * rq_dequant_elem(fmt_id, &gpa, &gpb, &gsa, &gsa, ni, ki, gbpr);
                }
                exp[ri * gn + ni] = sum;
            }
        }
        let got_ends: Vec<f32> = got[0..gn]
            .iter()
            .chain(got[65 * gn..66 * gn].iter())
            .copied()
            .collect();
        let cos = cosine_sim(&got_ends, &exp);
        assert!(
            cos >= 0.999,
            "muse_shape_fmt{fmt_id}_m66_k6656 cos={cos} < 0.999"
        );
    }
}
