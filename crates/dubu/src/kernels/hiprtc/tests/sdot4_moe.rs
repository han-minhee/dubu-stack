use super::*;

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
