use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{DType, dequantize_row, f32_to_f16_bits, quantize_q4_k_row, repack_q4_k};

#[test]
fn gpu_roofline_fused_norm_fwht_q8_1_and_router_topk_parity() {
    let dev = test_device();
    let rows = 2usize;
    let cols = 256usize;
    let eps = 1e-5f32;

    let res: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.019).sin() * 0.8)
        .collect();
    let delta: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.031).cos() * 0.4)
        .collect();
    let w: Vec<f32> = (0..cols)
        .map(|i| 0.9 + 0.2 * ((i as f32) * 0.02).sin())
        .collect();
    let gw = dev.create_f32(&w);

    // 1. rms_norm_fwht_q8_1 vs rms_norm_fwht + quantize_f32_to_q8_1
    {
        let gx = dev.create_f32(&res);
        let gn_ref = dev.empty_f32(rows * cols);
        let gf_ref = dev.empty_f32(rows * cols);
        let gqs_ref = dev.empty_u32(rows * cols / 4);
        let gsc_ref = dev.empty_f32(rows * cols / 32);
        norm::rms_norm_fwht(&dev, &gx, &gw, &gn_ref, &gf_ref, rows, cols, eps);
        gemv::quantize_f32_to_q8_1(&dev, &gf_ref, &gqs_ref, &gsc_ref, rows, cols);

        let gn = dev.empty_f32(rows * cols);
        let gf = dev.empty_f32(rows * cols);
        let gqs = dev.empty_u32(rows * cols / 4);
        let gsc = dev.empty_f32(rows * cols / 32);
        norm::rms_norm_fwht_q8_1(&dev, &gx, &gw, &gn, &gf, &gqs, &gsc, rows, cols, eps);

        assert!(max_abs_diff(&dev.read_f32(&gn).unwrap(), &dev.read_f32(&gn_ref).unwrap()) < 1e-4);
        assert!(max_abs_diff(&dev.read_f32(&gf).unwrap(), &dev.read_f32(&gf_ref).unwrap()) < 1e-4);
        assert!(
            max_abs_diff(
                &dev.read_f32(&gsc).unwrap(),
                &dev.read_f32(&gsc_ref).unwrap()
            ) < 1e-4
        );
        assert_eq!(dev.read_u32(&gqs).unwrap(), dev.read_u32(&gqs_ref).unwrap());
    }

    // 2. fused_add_rms_norm_fwht_q8_1 + fused_add_comm_bf16_rms_norm_fwht_q8_1
    {
        let peer: Vec<f32> = (0..rows * cols)
            .map(|i| half::bf16::from_f32(((i as f32) * 0.043).sin() * 0.3).to_f32())
            .collect();
        let peer_packed: Vec<u32> = peer
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| {
                let lo = half::bf16::from_f32(p[0]).to_bits() as u32;
                let hi = half::bf16::from_f32(p[1]).to_bits() as u32;
                lo | (hi << 16)
            })
            .collect();
        let combined_delta: Vec<f32> = delta.iter().zip(&peer).map(|(a, b)| a + b).collect();

        let gres1 = dev.create_f32(&res);
        let gd1 = dev.create_f32(&combined_delta);
        let gn1 = dev.empty_f32(rows * cols);
        let gf1 = dev.empty_f32(rows * cols);
        let gqs1 = dev.empty_u32(rows * cols / 4);
        let gsc1 = dev.empty_f32(rows * cols / 32);
        norm::fused_add_rms_norm_fwht_q8_1(
            &dev, &gres1, &gd1, &gw, &gn1, &gf1, &gqs1, &gsc1, rows, cols, eps,
        );

        let gres2 = dev.create_f32(&res);
        let gd2 = dev.create_f32(&delta);
        let gp2 = dev.create_u32(&peer_packed);
        let gn2 = dev.empty_f32(rows * cols);
        let gf2 = dev.empty_f32(rows * cols);
        let gqs2 = dev.empty_u32(rows * cols / 4);
        let gsc2 = dev.empty_f32(rows * cols / 32);
        norm::fused_add_comm_bf16_rms_norm_fwht_q8_1(
            &dev, &gres2, &gd2, &gp2, &gw, &gn2, &gf2, &gqs2, &gsc2, rows, cols, eps,
        );

        assert!(
            max_abs_diff(
                &dev.read_f32(&gres1).unwrap(),
                &dev.read_f32(&gres2).unwrap()
            ) < 1e-4
        );
        assert!(max_abs_diff(&dev.read_f32(&gn1).unwrap(), &dev.read_f32(&gn2).unwrap()) < 1e-4);
        assert!(max_abs_diff(&dev.read_f32(&gf1).unwrap(), &dev.read_f32(&gf2).unwrap()) < 1e-4);
        assert!(max_abs_diff(&dev.read_f32(&gsc1).unwrap(), &dev.read_f32(&gsc2).unwrap()) < 1e-4);
    }

    // 3. Fused router GEMV + TopK (sigmoid+bias & softmax) B=1
    {
        let n_exp = 64usize;
        let k_used = 4usize;
        let rw: Vec<f32> = (0..n_exp * cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.25)
            .collect();
        let rx: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.6)
            .collect();
        let bias: Vec<f32> = (0..n_exp).map(|i| (i as f32) * 0.005).collect();
        let grw = dev.create_f32(&rw);
        let grx = dev.create_f32(&rx);
        let gbias = dev.create_f32(&bias);
        let logits_cpu = dubu_core::core::cpu_matvec_f32(&rw, &rx, n_exp, cols, 1);
        let glogits = dev.create_f32(&logits_cpu);

        let ref_idx = dev.empty_u32(k_used);
        let ref_w = dev.empty_f32(k_used);
        let fused_idx = dev.empty_u32(k_used);
        let fused_w = dev.empty_f32(k_used);

        moe::moe_topk_sigmoid_bias(
            &dev,
            &glogits,
            Some(&gbias),
            &ref_idx,
            &ref_w,
            1,
            n_exp,
            k_used,
            true,
            1.0,
        );
        moe::moe_router_gemv_topk_sigmoid_bias_b1(
            &dev,
            &grw,
            &grx,
            Some(&gbias),
            &fused_idx,
            &fused_w,
            n_exp,
            cols,
            k_used,
            true,
            1.0,
        );
        assert_eq!(
            dev.read_u32(&fused_idx).unwrap(),
            dev.read_u32(&ref_idx).unwrap()
        );
        assert!(
            max_abs_diff(
                &dev.read_f32(&fused_w).unwrap(),
                &dev.read_f32(&ref_w).unwrap()
            ) < 1e-4
        );

        moe::moe_topk_softmax(
            &dev, &glogits, &ref_idx, &ref_w, 1, n_exp, k_used, true, 1.0,
        );
        moe::moe_router_gemv_topk_softmax_b1(
            &dev, &grw, &grx, &fused_idx, &fused_w, n_exp, cols, k_used, true, 1.0, 0.0,
        );
        assert_eq!(
            dev.read_u32(&fused_idx).unwrap(),
            dev.read_u32(&ref_idx).unwrap()
        );
        assert!(
            max_abs_diff(
                &dev.read_f32(&fused_w).unwrap(),
                &dev.read_f32(&ref_w).unwrap()
            ) < 1e-4
        );
    }
}

#[test]
fn gpu_roofline_512_expert_tiles_parity() {
    let dev = test_device();

    // 512-expert moe_build_tiles16_gpu (HY4-Flash scale)
    let batch_512 = 4usize;
    let k_512 = 16usize;
    let top_512: Vec<u32> = (0..batch_512 * k_512)
        .map(|i| ((i * 37 + 15) % 512) as u32)
        .collect();
    let g_top512 = dev.create_u32(&top_512);
    let g_tile_meta = dev.empty_u32(512 * 34);
    let g_tile_count = dev.empty_u32(1);
    moe::moe_build_tiles16_gpu(
        &dev,
        &g_top512,
        &g_tile_meta,
        &g_tile_count,
        batch_512 * k_512,
        k_512,
    );
    let tc = dev.read_u32(&g_tile_count).unwrap()[0] as usize;
    assert!(tc > 0 && tc <= 512, "unexpected tile_count={tc}");
    let meta = dev.read_u32(&g_tile_meta).unwrap();
    let mut covered_slots = 0usize;
    for tile in 0..tc {
        let mbase = tile * 34;
        let ex = meta[mbase] as usize;
        let m = meta[mbase + 1] as usize;
        assert!(ex < 512, "tile expert oob {ex}");
        assert!((1..=16).contains(&m), "invalid tile m={m}");
        covered_slots += m;
    }
    assert_eq!(covered_slots, batch_512 * k_512);
}

#[test]
fn gpu_uma_gemv_gemm_parity() {
    let dev = test_device();

    // 1. Split-KV FlashDecoding GQA=4 parity (head_dim=128, ctx=256, F16 & Q8_0 KV, with & without sinks/SWA)
    {
        let n_heads = 8usize;
        let n_kv_heads = 2usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let ctx_len = 256usize;
        let n_blocks = ctx_len / block_size;
        let table: Vec<u32> = (0..n_blocks as u32).collect();
        let g_table = dev.create_u32(&table);

        let q: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| ((i as f32) * 0.017).sin() * 0.4)
            .collect();
        let k_all: Vec<f32> = (0..ctx_len * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.013).cos() * 0.4)
            .collect();
        let v_all: Vec<f32> = (0..ctx_len * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.021).sin() * 0.35)
            .collect();
        let sinks_vec: Vec<f32> = (0..n_heads).map(|h| -0.5 + (h as f32) * 0.1).collect();
        let gq = dev.create_f32(&q);
        let gsinks = dev.create_f32(&sinks_vec);
        let gsplit = dev.empty_f32(n_heads * 32 * (head_dim + 2));

        for kv_q8 in [false, true] {
            let row_stride_u32 = if kv_q8 {
                (head_dim / 32) * 9
            } else {
                head_dim / 2
            };
            let mut kc = vec![0u32; n_blocks * block_size * n_kv_heads * row_stride_u32];
            let mut vc = vec![0u32; n_blocks * block_size * n_kv_heads * row_stride_u32];
            for t in 0..ctx_len {
                for kvh in 0..n_kv_heads {
                    let base = (t * n_kv_heads + kvh) * row_stride_u32;
                    let ks = &k_all
                        [(t * n_kv_heads + kvh) * head_dim..(t * n_kv_heads + kvh + 1) * head_dim];
                    let vs = &v_all
                        [(t * n_kv_heads + kvh) * head_dim..(t * n_kv_heads + kvh + 1) * head_dim];
                    if !kv_q8 {
                        for p in 0..(head_dim / 2) {
                            let lo = f32_to_f16_bits(ks[p * 2]) as u32;
                            let hi = f32_to_f16_bits(ks[p * 2 + 1]) as u32;
                            kc[base + p] = lo | (hi << 16);
                            let vlo = f32_to_f16_bits(vs[p * 2]) as u32;
                            let vhi = f32_to_f16_bits(vs[p * 2 + 1]) as u32;
                            vc[base + p] = vlo | (vhi << 16);
                        }
                    } else {
                        for (dst, src) in [(&mut kc, ks), (&mut vc, vs)] {
                            for sb in 0..(head_dim / 32) {
                                let sl = &src[sb * 32..(sb + 1) * 32];
                                let amax = sl.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                                let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                                dst[base + sb * 9] = f32_to_f16_bits(d) as u32;
                                for wi in 0..8 {
                                    let mut w = 0u32;
                                    for bi in 0..4 {
                                        let qv =
                                            (sl[wi * 4 + bi] * inv).round().clamp(-127.0, 127.0)
                                                as i8;
                                        w |= ((qv as u8) as u32) << (bi * 8);
                                    }
                                    dst[base + sb * 9 + 1 + wi] = w;
                                }
                            }
                        }
                    }
                }
            }
            let gkc = dev.create_u32(&kc);
            let gvc = dev.create_u32(&vc);

            for (window_size, use_sinks) in [(0usize, false), (96usize, true)] {
                let gout = dev.empty_f32(n_heads * head_dim);
                let acfg = attention::AttnConfig {
                    scale: 1.0 / (head_dim as f32).sqrt(),
                    window_size,
                    sinks: if use_sinks { Some(&gsinks) } else { None },
                };
                attention::flash_attention_ex_with_split(
                    &dev,
                    &gq,
                    &g_table,
                    &gkc,
                    &gvc,
                    &gout,
                    Some(&gsplit),
                    ctx_len - 1,
                    1,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                    acfg,
                );
                let got = dev.read_f32(&gout).unwrap();
                let t_start = if window_size > 0 {
                    ctx_len - window_size
                } else {
                    0
                };
                let gqa = n_heads / n_kv_heads;
                let mut exp = vec![0.0f32; n_heads * head_dim];
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let qh = &q[h * head_dim..(h + 1) * head_dim];
                    let mut mx = if use_sinks {
                        sinks_vec[h]
                    } else {
                        f32::NEG_INFINITY
                    };
                    let mut scores = Vec::with_capacity(ctx_len - t_start);
                    for t in t_start..ctx_len {
                        let kh = &k_all[(t * n_kv_heads + kvh) * head_dim
                            ..(t * n_kv_heads + kvh + 1) * head_dim];
                        let s =
                            qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>() * acfg.scale;
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let mut denom = if use_sinks {
                        (sinks_vec[h] - mx).exp()
                    } else {
                        0.0f32
                    };
                    for (idx, &s) in scores.iter().enumerate() {
                        let p = (s - mx).exp();
                        denom += p;
                        let t = t_start + idx;
                        let vh = &v_all[(t * n_kv_heads + kvh) * head_dim
                            ..(t * n_kv_heads + kvh + 1) * head_dim];
                        for d in 0..head_dim {
                            exp[h * head_dim + d] += p * vh[d];
                        }
                    }
                    for d in 0..head_dim {
                        exp[h * head_dim + d] /= denom;
                    }
                }
                let tol = if kv_q8 { 2e-2 } else { 2e-3 };
                let diff = max_abs_diff(&got, &exp);
                assert!(
                    diff < tol,
                    "split_kv gqa4 kv_q8={kv_q8} win={window_size} sinks={use_sinks} diff={diff}"
                );
            }
        }
    }

    // 2. Q4_K Row-Quad B=1 GEMV and Q4_K B=64 Prefill GEMM parity
    {
        let rows = 128usize;
        let cols = 512usize;
        let mut raw = Vec::with_capacity(rows * DType::Q4_K.row_bytes(cols).unwrap());
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row_f: Vec<f32> = (0..cols)
                .map(|c| ((((r * 13 + c * 7) % 101) as f32) - 50.0) * 0.011)
                .collect();
            let qr = quantize_q4_k_row(&row_f).unwrap();
            dequantize_row(DType::Q4_K, &qr, &mut w_deq[r * cols..(r + 1) * cols]).unwrap();
            raw.extend_from_slice(&qr);
        }
        let rep = repack_q4_k(&raw, rows, cols).unwrap();
        let gqs = dev.create_u32(&rep.qs);
        let gsm = dev.create_u32(&rep.scales_mins);

        let x1: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.023).sin() * 0.6)
            .collect();
        let gx1 = dev.create_f32(&x1);
        let gout1 = dev.empty_f32(rows);
        gemv::gemv_q4k_soa(&dev, &gqs, &gsm, &gx1, &gout1, None, rows, cols, 1, 1);
        let got1 = dev.read_f32(&gout1).unwrap();
        let gout1_rp = dev.empty_f32(rows);
        gemv::gemv_q4k_soa_row_pair(&dev, &gqs, &gsm, &gx1, &gout1_rp, rows, cols, 1);
        let got1_rp = dev.read_f32(&gout1_rp).unwrap();
        let drp = max_abs_diff(&got1, &got1_rp);
        assert!(drp < 1e-3, "q4k row4 vs row_pair diff={drp}");
        let exp1 = dubu_core::core::cpu_matvec_f32(&w_deq, &x1, rows, cols, 1);
        let d1 = max_abs_diff(&got1, &exp1);
        assert!(d1 < 5e-2, "q4k row4 b1 gemv diff={d1}");

        let batch = 64usize;
        let xb: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.019).cos() * 0.5)
            .collect();
        let gxb = dev.create_f32(&xb);
        let goutb = dev.empty_f32(batch * rows);
        gemm::gemm_q4k_soa(&dev, &gqs, &gsm, &gxb, &goutb, batch, rows, cols);
        let gotb = dev.read_f32(&goutb).unwrap();
        let expb = dubu_core::core::cpu_matvec_f32(&w_deq, &xb, rows, cols, batch);
        let db = max_abs_diff(&gotb, &expb);
        assert!(db < 5e-2, "q4k b64 gemm diff={db}");
    }

    // 3. U_PROG24 B=64 GEMM tiled parity
    {
        let rows = 64usize;
        let cols = 256usize;
        let batch = 64usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) * 0.012)
            .collect();
        let up = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut rec = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_uprog24_row(
                &up,
                r,
                &mut rec[r * cols..(r + 1) * cols],
                false,
            )
            .unwrap();
        }
        let ghi = dev.create_u32(&up.plane_hi);
        let glo = dev.create_u32(&up.plane_lo);
        let gsc = dev.create_u32(&up.scales);
        let xb: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.027).sin() * 0.5)
            .collect();
        let gxb = dev.create_f32(&xb);
        let gxb_rot = dev.empty_f32(batch * cols);
        quant::fwht_rows_block32(&dev, &gxb, &gxb_rot, batch * cols);
        let goutb = dev.empty_f32(batch * rows);
        quant::gemm_uprog24_full(&dev, &ghi, &glo, &gsc, &gxb_rot, &goutb, batch, rows, cols);
        let gotb = dev.read_f32(&goutb).unwrap();
        let expb = dubu_core::core::cpu_matvec_f32(&rec, &xb, rows, cols, batch);
        let db = max_abs_diff(&gotb, &expb);
        assert!(db < 1e-2, "uprog24 b64 tiled gemm diff={db}");
    }

    // 4. Q6_K B=64 GEMM 64x64 vec4 parity
    {
        let rows = 128usize;
        let cols = 256usize;
        let batch = 64usize;
        let raw_blocks = rows * (cols / 256);
        let mut raw = vec![0u8; raw_blocks * 210];
        for b in 0..raw_blocks {
            let base = b * 210;
            for i in 0..128 {
                raw[base + i] = ((b * 13 + i * 7) & 0xFF) as u8;
            }
            for i in 0..64 {
                raw[base + 128 + i] = ((b * 11 + i * 5) & 0xFF) as u8;
            }
            for i in 0..16 {
                raw[base + 192 + i] = (((i as i32 * 5 + b as i32) % 21) - 10) as i8 as u8;
            }
            let d = half::f16::from_f32(0.05 + ((b % 7) as f32) * 0.015).to_le_bytes();
            raw[base + 208] = d[0];
            raw[base + 209] = d[1];
        }
        let soa = dubu_core::core::repack_q6_k(&raw, rows, cols).unwrap();
        let row_bytes = (cols / 256) * 210;
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_q6_k_row(
                &raw[r * row_bytes..(r + 1) * row_bytes],
                &mut w_deq[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let gql = dev.create_u32(&soa.ql);
        let gqh = dev.create_u32(&soa.qh);
        let gsc = dev.create_u32(&soa.scales);
        let xb: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.4)
            .collect();
        let gxb = dev.create_f32(&xb);
        let goutb = dev.empty_f32(batch * rows);
        gemm::gemm_q6k_soa(&dev, &gql, &gqh, &gsc, &gxb, &goutb, batch, rows, cols);
        let gotb = dev.read_f32(&goutb).unwrap();
        let expb = dubu_core::core::cpu_matvec_f32(&w_deq, &xb, rows, cols, batch);
        let db = max_abs_diff(&gotb, &expb);
        let db_tol = if dev.supports_cmma_f16_f32
            || dev.supports_cmma8_f16_f32
            || dev.supports_cmma_xmx_f16_f32
        {
            1.5e-1
        } else {
            5e-2
        };
        assert!(db < db_tol, "q6k b64 gemm diff={db} (tol={db_tol})");
    }
}

#[test]
fn gpu_comm_norm_fusion_parity() {
    let dev = test_device();
    let rows = 3usize;
    let cols = 128usize;
    let len = rows * cols;
    let eps = 1e-6f32;
    let out_scale = 0.75f32;

    let delta: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.11).sin() * 0.4).collect();
    let peer_f32: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.07).cos() * 0.3).collect();
    let residual_init: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.05).sin() * 0.25).collect();
    let post_w: Vec<f32> = (0..cols).map(|i| 0.8 + (i as f32) * 0.002).collect();
    let pre_w: Vec<f32> = (0..cols).map(|i| 1.1 - (i as f32) * 0.0015).collect();

    // Pack peer_f32 to bf16 u32 on GPU.
    let g_peer_f32 = dev.create_f32(&peer_f32);
    let g_peer_bf16 = dev.empty_u32(len / 2);
    quant::pack_f32_to_bf16_u32(&dev, &g_peer_f32, &g_peer_bf16, len);

    let g_post_w = dev.create_f32(&post_w);
    let g_pre_w = dev.create_f32(&pre_w);

    // 1. fused_add_comm_bf16_rms_norm_inplace vs unfused add_f32_with_bf16_u32 + rms_norm
    let g_ref1 = dev.create_f32(&delta);
    quant::add_f32_with_bf16_u32(&dev, &g_ref1, &g_peer_bf16, &g_ref1, len);
    norm::rms_norm(&dev, &g_ref1, &g_post_w, &g_ref1, rows, cols, eps);

    let g_fus1 = dev.create_f32(&delta);
    norm::fused_add_comm_bf16_rms_norm_inplace(
        &dev,
        &g_fus1,
        &g_peer_bf16,
        &g_post_w,
        rows,
        cols,
        eps,
    );
    let ref1 = dev.read_f32(&g_ref1).unwrap();
    let fus1 = dev.read_f32(&g_fus1).unwrap();
    let d1 = max_abs_diff(&fus1, &ref1);
    assert!(d1 < 1e-5, "fused_add_comm_bf16_rms_norm_inplace diff={d1}");

    // 2. fused_post_add_comm_bf16_scale_pre_rms_norm vs unfused
    let g_ref_d = dev.create_f32(&delta);
    let g_ref_r = dev.create_f32(&residual_init);
    let g_ref_n = dev.empty_f32(len);
    quant::add_f32_with_bf16_u32(&dev, &g_ref_d, &g_peer_bf16, &g_ref_d, len);
    norm::fused_post_add_scale_pre_rms_norm(
        &dev, &g_ref_d, &g_post_w, &g_ref_r, &g_pre_w, &g_ref_n, rows, cols, eps, out_scale,
    );

    let g_fus_d = dev.create_f32(&delta);
    let g_fus_r = dev.create_f32(&residual_init);
    let g_fus_n = dev.empty_f32(len);
    norm::fused_post_add_comm_bf16_scale_pre_rms_norm(
        &dev,
        &g_fus_d,
        &g_peer_bf16,
        &g_post_w,
        &g_fus_r,
        &g_pre_w,
        &g_fus_n,
        rows,
        cols,
        eps,
        out_scale,
    );
    let d2r = max_abs_diff(
        &dev.read_f32(&g_fus_r).unwrap(),
        &dev.read_f32(&g_ref_r).unwrap(),
    );
    let d2n = max_abs_diff(
        &dev.read_f32(&g_fus_n).unwrap(),
        &dev.read_f32(&g_ref_n).unwrap(),
    );
    let d2d = max_abs_diff(
        &dev.read_f32(&g_fus_d).unwrap(),
        &dev.read_f32(&g_ref_d).unwrap(),
    );
    assert!(
        d2r < 1e-5 && d2n < 1e-5 && d2d < 1e-5,
        "fused_post_add_comm_bf16_scale_pre_rms_norm diff r={d2r} n={d2n} d={d2d}"
    );

    // 3. Q8_1 variant parity
    let blocks = len / 32;
    let g_ref_qs = dev.empty_u32(blocks * 8);
    let g_ref_sc = dev.empty_f32(blocks);
    let g_ref_d3 = dev.create_f32(&delta);
    let g_ref_r3 = dev.create_f32(&residual_init);
    quant::add_f32_with_bf16_u32(&dev, &g_ref_d3, &g_peer_bf16, &g_ref_d3, len);
    norm::fused_post_add_scale_pre_rms_norm_q8_1(
        &dev, &g_ref_d3, &g_post_w, &g_ref_r3, &g_pre_w, &g_ref_qs, &g_ref_sc, rows, cols, eps,
        out_scale,
    );

    let g_fus_qs = dev.empty_u32(blocks * 8);
    let g_fus_sc = dev.empty_f32(blocks);
    let g_fus_d3 = dev.create_f32(&delta);
    let g_fus_r3 = dev.create_f32(&residual_init);
    norm::fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1(
        &dev,
        &g_fus_d3,
        &g_peer_bf16,
        &g_post_w,
        &g_fus_r3,
        &g_pre_w,
        &g_fus_qs,
        &g_fus_sc,
        rows,
        cols,
        eps,
        out_scale,
    );
    assert_eq!(
        dev.read_u32(&g_fus_qs).unwrap(),
        dev.read_u32(&g_ref_qs).unwrap()
    );
    let d3s = max_abs_diff(
        &dev.read_f32(&g_fus_sc).unwrap(),
        &dev.read_f32(&g_ref_sc).unwrap(),
    );
    assert!(d3s < 1e-6, "fused q8_1 scale diff={d3s}");
}
