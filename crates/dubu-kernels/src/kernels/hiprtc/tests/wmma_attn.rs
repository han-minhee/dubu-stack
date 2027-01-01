use super::*;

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
